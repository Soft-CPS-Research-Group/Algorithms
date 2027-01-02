"""Replay the per-group critic inputs for frequent disjoint V5 layouts."""

from collections import Counter

import torch
from torch.autograd.function import once_differentiable


class _Groups(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, selected, weight):
        ctx.plan = plan
        ctx.save_for_backward(selected, weight)
        plan.selected.copy_(selected)
        plan.forward_graph.replay()
        return plan.output.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        plan = ctx.plan
        del ctx.plan
        _ = ctx.saved_tensors  # Enforce parameter and input version checks.
        plan.upstream.copy_(grad)
        plan.backward_graph.replay()
        return None, plan.rows_grad.clone(), plan.weight_grad.clone()


class _Plan:
    def __init__(self, stream, selected, weight, indices, lengths):
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(stream.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.enable_grad():
            self.selected = torch.zeros_like(selected)
            self.upstream = selected.new_zeros((len(indices), selected.shape[1]))
            x = self.selected.detach().requires_grad_()
            w = weight.detach().requires_grad_()

            def forward():
                # Keep independent select edges, even for repeated group types.
                # Each mean keeps its own length and original position in x.
                tokens = []
                for idx, rows in zip(indices, x.split(lengths), strict=True):
                    token = w[idx]
                    tokens.append(token + rows.mean(0) if len(rows) else token)
                return torch.stack(tokens)

            for _ in range(3):
                torch.autograd.grad(forward(), (x, w), self.upstream)
            stream.synchronize()
            self.forward_graph.capture_begin()
            try:
                output = forward()
            finally:
                self.forward_graph.capture_end()
            # Only the layout determines this linear map's derivative. No
            # activations of an earlier transition enter the backward graph.
            self.backward_graph.capture_begin()
            try:
                self.rows_grad, self.weight_grad = torch.autograd.grad(
                    output, (x, w), self.upstream
                )
            finally:
                self.backward_graph.capture_end()
            self.output = output.detach()
        caller.wait_stream(stream)


class CriticGroupGraphs:
    """Own only scratch space and live parameter references for one critic phase."""

    def __init__(self, critic, stream):
        self.stream = stream
        self.weight = critic.group_type.weight
        self.address = self.weight.data_ptr()
        self.counts = Counter()
        self.plans = {}
        self.hits = 0
        self.fixed_hits = 0
        self.memory_limited = False

    def prepare(self, critic, selected, lengths, groups, *, fixed=False, matrix=False):
        weight = critic.group_type.weight
        training = not fixed
        if (
            self.stream is None
            or torch.is_grad_enabled() != training
            or torch.is_autocast_enabled()
            or torch.is_inference_mode_enabled()
            or weight is not self.weight
            or weight.data_ptr() != self.address
            or not weight.requires_grad
            or weight.dtype != torch.float32
            or not weight.is_contiguous()
            or selected.device != self.stream.device
            or selected.ndim != 2
            or selected.shape[1] != weight.shape[1]
            or selected.dtype != weight.dtype
            or selected.requires_grad != training
            or not selected.is_contiguous()
            or not 8 <= len(lengths) <= 192
            or selected.numel() > 2**20
            or not selected.numel()
        ):
            return None
        indices = tuple(critic.group_index[g.group_type] for row in groups for g in row)
        key = indices, lengths
        plan = self.plans.get(key)
        if fixed:
            # Only reuse a plan already validated during fitting. The live
            # embedding and current observations include the final Adam step.
            if plan is None:
                return None
            plan.selected.copy_(selected)
            plan.forward_graph.replay()
            self.fixed_hits += 1
            return plan.output.clone().split(tuple(map(len, groups)))
        if plan is None:
            if self.memory_limited or len(self.plans) >= 3:
                return None
            self.counts[key] += 1
            if self.counts[key] < 6:
                return None
            if torch.cuda.mem_get_info(self.stream.device)[0] < 768 * 2**20:
                # Keep any existing plans usable but avoid more captures and
                # repeated free-memory queries for the rest of this phase.
                self.memory_limited = True
                return None
            plan = self.plans[key] = _Plan(self.stream, selected, weight, indices, lengths)
        self.hits += 1
        tokens = _Groups.apply(plan, selected, weight)
        return tokens if matrix else tokens.split(tuple(map(len, groups)))

    def close(self):
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        self.plans.clear()
        self.counts.clear()
        self.weight = self.stream = None
