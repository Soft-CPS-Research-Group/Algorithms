"""Replay the *same* packed relational encoder for a single transition on CUDA."""

from collections import Counter
from dataclasses import replace

import torch
from torch.autograd.function import once_differentiable

from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream
from algorithms.ti_marl.policy.networks import TypedSnapshotEncoder


class GraphCall(torch.nn.Module):
    """Keep live Adam storage with fresh autograd leaves on the capture stream."""

    def __init__(self, module, method):
        super().__init__()
        self.module = module
        self.method = method
        self.leaves = {name: p.detach().requires_grad_() for name, p in self.named_parameters()}

    def forward(self, *args):
        return getattr(self.module, self.method)(*args)

    def run(self, *args):
        return torch.func.functional_call(self, self.leaves, args)


class _Encode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, *weights):
        ctx.plan = plan
        ctx.save_for_backward(*weights)
        plan.busy = True
        return plan.forward()

    @staticmethod
    @once_differentiable
    def backward(ctx, local_grad, token_grad):
        plan = ctx.plan
        del ctx.plan
        weights = ctx.saved_tensors  # Enforce PyTorch's parameter version checks.
        plan.upstream[0].copy_(local_grad)
        plan.upstream[1].copy_(token_grad)
        plan.backward_graph.replay()
        # A later transition of the same size must not overwrite .grad.
        owned = plan.flat_grad.clone()
        plan.busy = False
        return (None, *(part.view_as(p) for part, p in zip(owned.split(plan.sizes), weights)))


class _Plan:
    def __init__(self, encoder, prepared, weights, stream):
        self.busy = False
        self.sizes = tuple(p.numel() for p in weights)
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        device = stream.device
        caller = torch.cuda.current_stream(device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.enable_grad():
            # The graph owns its input addresses, never those of the first frame.
            static = replace(prepared, tensors={})
            batch = GraphCall(encoder, "_encode_prepared_batch")
            weights = tuple(batch.leaves.values())
            for _ in range(3):
                outputs = batch.run(static, device)
                self.upstream = tuple(torch.zeros_like(t) for t in outputs)
                torch.autograd.grad(outputs, weights, self.upstream)
            self.fields = tuple((name, t) for (name, _), t in static.tensors.items())
            stream.synchronize()
            self.forward_graph.capture_begin()
            try:
                outputs = batch.run(static, device)
            finally:
                self.forward_graph.capture_end()
            # A single outstanding forward is permitted per plan. Thus the
            # backward can consume its activations without recomputing them.
            self.backward_graph.capture_begin(pool=self.forward_graph.pool())
            try:
                grads = torch.autograd.grad(outputs, weights, self.upstream)
                self.flat_grad = torch.cat([g.reshape(-1) for g in grads])
            finally:
                self.backward_graph.capture_end()
            self.outputs = tuple(t.detach() for t in outputs)
        caller.wait_stream(stream)

    def load(self, prepared):
        for name, dst in self.fields:
            src = prepared.tensor(name, getattr(prepared, name), device=dst.device, dtype=dst.dtype)
            dst.copy_(src)

    def forward(self):
        self.forward_graph.replay()
        return tuple(t.clone() for t in self.outputs)


class RolloutEncoderGraphs:
    """Keep weights live, with bounded shape reuse only until the end of one phase."""

    def __init__(self, encoder):
        self.plans = {}
        self.counts = Counter()
        self.hits = 0
        self.stream = None
        self.weights = tuple(encoder.parameters())
        device = encoder.pool_query.device
        if (
            device.type != "cuda"
            or type(encoder) is not TypedSnapshotEncoder
            or any(
                p.dtype != torch.float32 or p.device != device or not p.requires_grad
                for p in self.weights
            )
            or any(
                layer._forward_hooks
                or layer._forward_pre_hooks
                or layer._backward_hooks
                or layer._backward_pre_hooks
                for layer in encoder.modules()
            )
        ):
            return
        self.stream = _capture_stream(device)

    def encode(self, encoder, prepared):
        if self.stream is None or torch.is_autocast_enabled() or torch.is_inference_mode_enabled():
            return None
        # All feature values, owner indices and masks are copied on every
        # transition, even if the shape matches a different topology.
        shape = (
            prepared.feature_batch.shape,
            prepared.channel_count,
            prepared.sensor_count,
            prepared.request_count,
        )
        plan = self.plans.get(shape)
        if plan is None:
            self.counts[shape] += 1
            if len(self.plans) >= 3 or self.counts[shape] < 4 or not torch.is_grad_enabled():
                return None
            # Avoid retaining a large workspace for rare, very wide frames.
            elements = sum((shape[0][0], *shape[1:])) * encoder.d_model
            estimate = elements * 4 * (24 + 14 * len(encoder.layers))
            if (
                estimate > 256 * 2**20
                or torch.cuda.mem_get_info(self.stream.device)[0] < 3 * estimate + 512 * 2**20
            ):
                return None
            plan = self.plans[shape] = _Plan(encoder, prepared, self.weights, self.stream)
        if plan.busy:
            return None
        self.hits += 1
        plan.load(prepared)
        if not torch.is_grad_enabled():
            return plan.forward()
        return _Encode.apply(plan, *self.weights)

    def discard_unused(self):
        # A step with forced choices only may have no backward at all.
        for plan in self.plans.values():
            plan.busy = False

    def close(self):
        try:
            if self.stream is not None:
                self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        finally:
            self.plans.clear()
            self.stream = None
            self.weights = ()
