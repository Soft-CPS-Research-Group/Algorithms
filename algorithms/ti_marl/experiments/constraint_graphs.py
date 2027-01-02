"""Replay the original per-site constraint propagation, keeping site gradients separate."""

from collections import Counter

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn.modules import module as module_hooks

from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream
from algorithms.ti_marl.experiments.rollout_encoder import GraphCall
from algorithms.ti_marl.policy.joint import ConstraintMessages


class _Propagate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, features, to_limits, to_equipment, linked, tokens, *weights):
        ctx.plan = plan
        prepared = features, to_limits, to_equipment, linked
        ctx.save_for_backward(*prepared, tokens, *weights)
        return plan.forward(tokens, prepared)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        saved = ctx.saved_tensors
        plan = ctx.plan
        del ctx.plan
        plan.load(saved[4], saved[:4])
        plan.upstream.copy_(grad)
        plan.backward_graph.replay()
        # A later site with the same shape immediately reuses these buffers.
        owned = plan.flat_grad.clone()
        gradients = tuple(g.view_as(t) for g, t in zip(owned.split(plan.sizes), saved[4:]))
        return (None, None, None, None, None, *gradients)


class _Plan:
    def __init__(self, module, stream, tokens, prepared, inference=False):
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(tokens.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.set_grad_enabled(not inference):
            self.prepared = tuple(torch.zeros_like(x) for x in prepared)
            self.strides = tuple(x.stride() for x in self.prepared)
            self.tokens = torch.zeros_like(tokens)
            if inference:
                # The decision owner finishes preparing every site before
                # dispatch. No backward or autograd leaves are needed here.
                for _ in range(3):
                    module._propagate(self.tokens, self.prepared)
                stream.synchronize()
                self.forward_graph.capture_begin()
                try:
                    self.output = module._propagate(self.tokens, self.prepared)
                finally:
                    self.forward_graph.capture_end()
                caller.wait_stream(stream)
                return
            self.upstream = torch.zeros_like(tokens)
            x = self.tokens.detach().requires_grad_()
            block = GraphCall(module, "_propagate")
            inputs = (x, *block.leaves.values())
            self.sizes = tuple(t.numel() for t in inputs)

            def forward():
                # The original parameters keep their addresses across Adam steps.
                return block.run(x, self.prepared)

            def backward():
                # Other sites can run between this site's forward and backward.
                # Recompute only its own activations from the original inputs.
                grads = torch.autograd.grad(forward(), inputs, self.upstream)
                return torch.cat([g.reshape(-1) for g in grads])

            for _ in range(3):
                backward()
            stream.synchronize()
            self.forward_graph.capture_begin()
            try:
                self.output = forward().detach()
            finally:
                self.forward_graph.capture_end()
            self.backward_graph.capture_begin(pool=self.forward_graph.pool())
            try:
                self.flat_grad = backward()
            finally:
                self.backward_graph.capture_end()
        caller.wait_stream(stream)

    def load(self, tokens, prepared):
        self.tokens.copy_(tokens)
        for dst, src in zip(self.prepared, prepared):
            dst.copy_(src)

    def forward(self, tokens, prepared):
        self.load(tokens, prepared)
        self.forward_graph.replay()
        return self.output.clone()


def _standard(module):
    if (
        type(module) is not ConstraintMessages
        or "_propagate" in vars(module)
        or "_messages" in vars(module)
        or type(module.limit_encoder) is not nn.Linear
        or module.limit_encoder.in_features != 8
        or module.limit_encoder.bias is None
        or type(module.updates) is not nn.ModuleList
        or not module.updates
    ):
        return False
    width = module.limit_encoder.out_features
    return all(
        type(block) is nn.Sequential
        and len(block) == 3
        and type(block[0]) is nn.Linear
        and block[0].in_features == 2 * width
        and block[0].out_features == width
        and block[0].bias is not None
        and type(block[1]) is nn.GELU
        and block[1].approximate == "none"
        and type(block[2]) is nn.LayerNorm
        and block[2].normalized_shape == (width,)
        and block[2].eps == 1e-5
        and block[2].weight is not None
        and block[2].bias is not None
        for block in module.updates
    )


class ConstraintGraphs:
    """Bounded, serial CUDA plans for a single module in one PPO phase."""

    def __init__(self, module, *, inference=False, stream=None):
        self.inference = inference
        self.plans = {}
        self.counts = Counter()
        self.hits = 0
        self.stream = None
        if not _standard(module):
            return
        self.module = module
        self.layers = tuple(module.modules())
        self.weights = tuple(module.parameters())
        self.device = module.limit_encoder.weight.device
        self.width = module.limit_encoder.out_features
        if (
            self.device.type != "cuda"
            or len(self.weights) != 2 + 4 * len(module.updates)
            or any("forward" in vars(layer) for layer in self.layers)
            or any(
                p.dtype != torch.float32 or p.device != self.device or not p.requires_grad
                for p in self.weights
            )
            or self._hooks()
        ):
            return
        # Reuse the owner's cuBLAS workspace across decisions when possible.
        self.stream = (
            stream
            if inference and stream is not None and stream.device == self.device
            else _capture_stream(self.device)
        )

    def _hooks(self):
        return (
            module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
            or module_hooks._global_backward_hooks
            or module_hooks._global_backward_pre_hooks
            or any(
                layer._forward_hooks
                or layer._forward_pre_hooks
                or layer._backward_hooks
                or layer._backward_pre_hooks
                for layer in self.layers
            )
            or any(p._backward_hooks or p._post_accumulate_grad_hooks for p in self.weights)
        )

    def run(self, tokens, prepared):
        if (
            self.stream is None
            or (self.inference and torch.is_grad_enabled())
            or torch.is_autocast_enabled()
            or torch.is_inference_mode_enabled()
            or prepared is None
            or len(prepared) != 4
            or tokens.ndim != 2
            or tokens.shape[1] != self.width
            or not tokens.is_contiguous()
            or prepared[0].ndim != 2
            or self._hooks()
        ):
            return None
        groups, limits = tokens.shape[0], prepared[0].shape[0]
        features, to_limits, to_equipment, linked = prepared
        if (
            not groups
            or not limits
            or features.shape != (limits, 8)
            or to_limits.shape != (limits, groups)
            or to_equipment.shape != (groups, limits)
            or linked.shape != (groups, 1)
            or linked.dtype != torch.bool
            or any(t.requires_grad for t in prepared)
            or any(
                t.device != self.device or t.layout != torch.strided for t in (*prepared, tokens)
            )
            or any(t.dtype != torch.float32 for t in (tokens, features, to_limits, to_equipment))
        ):
            return None
        key = groups, limits
        plan = self.plans.get(key)
        if plan is None:
            if len(self.plans) >= 4:
                return None
            self.counts[key] += 1
            if self.counts[key] < 4 or not _standard(self.module):
                return None
            plan = self.plans[key] = _Plan(
                self.module, self.stream, tokens, prepared, self.inference
            )
        # In particular the equipment matrix may have a transposed layout.
        if any(t.stride() != stride for t, stride in zip(prepared, plan.strides)):
            return None
        self.hits += 1
        if not torch.is_grad_enabled():
            return plan.forward(tokens, prepared)
        return _Propagate.apply(plan, *prepared, tokens, *self.weights)

    def close(self):
        try:
            if self.stream is not None:
                self.stream.wait_stream(torch.cuda.current_stream(self.device))
        finally:
            self.stream = self.module = None
            self.plans.clear()
            self.counts.clear()
            self.layers = self.weights = ()
