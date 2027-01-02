"""Replay the individual V5 prefix errors without changing a reduction."""

from collections import Counter

import torch
from torch.autograd.function import once_differentiable

from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream

_MAX_FLOAT = torch.finfo(torch.float32).max


class _Terms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, values, targets):
        ctx.plan = plan
        ctx.save_for_backward(values, targets)
        plan.x.copy_(values)
        plan.y.copy_(targets)
        plan.forward_graph.replay()
        return plan.losses.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        plan = ctx.plan
        del ctx.plan
        values, targets = ctx.saved_tensors
        plan.x.copy_(values)
        plan.y.copy_(targets)
        plan.upstream.copy_(grad)
        plan.backward_graph.replay()
        return None, plan.dx.clone(), None


class _Plan:
    def __init__(self, lengths, stream):
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(stream.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.enable_grad():
            self.x = torch.zeros(sum(lengths), dtype=torch.float32, device=stream.device)
            self.y = self.x.new_zeros(len(lengths))
            self.upstream = torch.zeros_like(self.y)
            x = self.x.detach().requires_grad_()

            def forward():
                # Retain exactly one original 1-D mean per eligible site.
                # Site lengths can differ, including repeated prefix indices.
                return torch.stack(
                    [
                        (row - target).square().mean()
                        for row, target in zip(x.split(lengths), self.y.unbind(), strict=True)
                    ]
                )

            def backward():
                return torch.autograd.grad(forward(), x, self.upstream)[0]

            for _ in range(3):
                backward()
            stream.synchronize()
            self.forward_graph.capture_begin()
            try:
                self.losses = forward().detach()
            finally:
                self.forward_graph.capture_end()
            self.backward_graph.capture_begin(pool=self.forward_graph.pool())
            try:
                self.dx = backward()
            finally:
                self.backward_graph.capture_end()
        caller.wait_stream(stream)


class CriticLossGraphs:
    """Keep up to three frequent sets of eligible prefix lengths per update."""

    def __init__(self, device):
        self.stream = _capture_stream(device) if device.type == "cuda" else None
        self.hits = 0
        self.plans = {}
        self.counts = Counter()

    def loss(self, values, traces, target, base_loss):
        if (
            self.stream is None
            or not torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or torch.is_inference_mode_enabled()
        ):
            return None
        sites = [s for s in values if traces[s].has_policy_decision]
        if not 8 <= len(sites) <= 128:
            return None
        rows = [values[s] for s in sites]
        numbers = [target[s] for s in sites]
        if any(
            v.ndim != 1
            or not 1 <= v.numel() <= 32
            or v.dtype != torch.float32
            or v.device != self.stream.device
            or not v.requires_grad
            for v in rows
        ):
            return None
        if any(type(t) is not float or not abs(t) <= _MAX_FLOAT for t in numbers):
            return None
        lengths = tuple(map(len, rows))
        plan = self.plans.get(lengths)
        if plan is None:
            if len(self.plans) == 3 or (len(self.counts) >= 64 and lengths not in self.counts):
                return None
            self.counts[lengths] += 1
            if self.counts[lengths] < 4:
                return None
            plan = self.plans[lengths] = _Plan(lengths, self.stream)
        self.hits += 1
        # A partial step can skip the fitted site graphs. Queue its current
        # targets on the same stream as the values without waiting for all
        # preceding prefixes. Backward retains its own copy across plan reuse.
        host = torch.tensor(numbers, dtype=rows[0].dtype, device="cpu", pin_memory=True)
        targets = host.to(self.stream.device, non_blocking=True)
        terms = _Terms.apply(plan, torch.cat(rows), targets)
        if base_loss is not None:
            terms = torch.cat((terms, base_loss.reshape(1)))
        return terms.sum()

    def close(self):
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        self.plans.clear()
        self.counts.clear()
        self.stream = None
