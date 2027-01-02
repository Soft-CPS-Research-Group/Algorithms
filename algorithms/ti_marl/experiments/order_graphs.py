"""Replay the native V5 order GRU for one site at a time during a PPO phase."""

from collections import Counter

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn.modules import module as module_hooks

from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream
from algorithms.ti_marl.policy.joint import PrefixMemory


class _Start(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, groups, context, *weights):
        ctx.plan = plan
        ctx.save_for_backward(groups, context, *weights)
        return plan.forward(groups, context)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        saved = ctx.saved_tensors
        plan = ctx.plan
        del ctx.plan
        plan.load(*saved[:2])
        plan.upstream.copy_(grad)
        plan.backward_graph.replay()
        # Another site's backward can immediately overwrite the same buffers.
        owned = plan.flat_grad.clone()
        grads = tuple(g.view_as(t) for g, t in zip(owned.split(plan.sizes), saved))
        return (None, *grads)


class _Plan:
    def __init__(self, stream, groups, context, weights):
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(context.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.enable_grad():
            self.groups = torch.zeros_like(groups)
            self.context = torch.zeros_like(context)
            self.upstream = torch.zeros_like(context)
            # Use fresh leaves on the capture stream, sharing the live, packed
            # parameter storage. Replacing the GRU's parameters would trigger
            # flatten_parameters and could invalidate an earlier plan's pointers.
            x, h, *params = (
                t.detach().requires_grad_() for t in (self.groups, self.context, *weights)
            )
            inputs = (x, h, *params)
            self.sizes = tuple(t.numel() for t in inputs)

            def forward():
                # nn.GRU.forward's native, batched, unidirectional training call.
                _, hidden = torch._VF.gru(
                    x.unsqueeze(0), h[None, None], params, True, 1, 0.0, True, False, True
                )
                return hidden[0, 0]

            def backward():
                # Recreate this site's cuDNN reserve after intervening forwards.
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

    def load(self, groups, context):
        self.groups.copy_(groups)
        self.context.copy_(context)

    def forward(self, groups, context):
        self.load(groups, context)
        self.forward_graph.replay()
        return self.output.clone()


def _standard(gru):
    return (
        type(gru) is nn.GRU
        and "forward" not in vars(gru)
        and gru.training
        and gru.input_size == gru.hidden_size
        and gru.num_layers == 1
        and gru.batch_first
        and gru.bias
        and not gru.bidirectional
        and gru.dropout == 0
        and tuple(gru._flat_weights_names)
        == ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0")
    )


class OrderGraphs:
    """Bounded plans for repeated group counts, owned by a single PrefixMemory."""

    def __init__(self, memory):
        self.plans = {}
        self.counts = Counter()
        self.hits = 0
        self.stream = None
        if (
            type(memory) is not PrefixMemory
            or "start" in vars(memory)
            or not _standard(memory.order_encoder)
        ):
            return
        self.memory = memory
        self.gru = memory.order_encoder
        self.width = self.gru.hidden_size
        self.weights = tuple(self.gru.parameters())
        if len(self.weights) != 4:
            return
        self.device = self.weights[0].device
        if self.device.type != "cuda" or any(
            p.device != self.device or p.dtype != torch.float32 or not p.is_contiguous()
            for p in self.weights
        ):
            return
        self.addresses = tuple(p.data_ptr() for p in self.weights)
        self.stream = _capture_stream(self.device)

    def _hooks(self):
        return (
            module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
            or module_hooks._global_backward_hooks
            or module_hooks._global_backward_pre_hooks
            or self.gru._forward_hooks
            or self.gru._forward_pre_hooks
            or self.gru._backward_hooks
            or self.gru._backward_pre_hooks
            or any(p._backward_hooks or p._post_accumulate_grad_hooks for p in self.weights)
        )

    def start(self, ordered_groups, context):
        if (
            self.stream is None
            or not ordered_groups
            or torch.is_autocast_enabled()
            or torch.is_inference_mode_enabled()
            or self.memory.order_encoder is not self.gru
            or not _standard(self.gru)
            or self._hooks()
            or len(self.gru._flat_weights) != 4
            or any(
                p is not current or p.data_ptr() != address or not p.requires_grad
                for p, current, address in zip(self.weights, self.gru._flat_weights, self.addresses)
            )
            or any(
                t.shape != (self.width,)
                or t.device != self.device
                or t.dtype != torch.float32
                or not t.is_contiguous()
                for t in (context, *ordered_groups)
            )
        ):
            return None
        length = len(ordered_groups)
        plan = self.plans.get(length)
        if plan is None:
            if len(self.plans) >= 4:
                return None
            self.counts[length] += 1
            if self.counts[length] < 4:
                return None
        # Preserve the original stack backward, including repeated group uses.
        groups = torch.stack(ordered_groups)
        if plan is None:
            plan = self.plans[length] = _Plan(self.stream, groups, context, self.weights)
        self.hits += 1
        if not torch.is_grad_enabled():
            return (plan.forward(groups, context),)
        return (_Start.apply(plan, groups, context, *self.weights),)

    def close(self):
        try:
            if self.stream is not None:
                self.stream.wait_stream(torch.cuda.current_stream(self.device))
        finally:
            self.stream = self.memory = self.gru = None
            self.weights = self.addresses = ()
            self.plans.clear()
            self.counts.clear()
