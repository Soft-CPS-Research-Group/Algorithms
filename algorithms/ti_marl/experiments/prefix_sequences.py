"""Replay all attention reads of one V5 site, keeping gradient addition order."""

from functools import lru_cache
from math import sqrt

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from algorithms.ti_marl.policy.joint import Choice, PrefixMemory, SiteTrace


@lru_cache(maxsize=None)
def _capture_stream(device):
    # cuBLAS workspaces are stream-local. No graph or model survives the update.
    return torch.cuda.Stream(device=device)


def _read(tokens, query, weights, norm):
    kw, kb, qw, qb, vw, vb, nw, nb = weights
    scores = F.linear(tokens, kw, kb) @ F.linear(query, qw, qb) / sqrt(query.numel())
    mixed = query + scores.softmax(0) @ F.linear(tokens, vw, vb)
    return F.layer_norm(mixed, norm.normalized_shape, nw, nb, norm.eps)


class _Sequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, tokens, *inputs):
        ctx.plan = plan
        ctx.save_for_backward(tokens, *inputs)
        return plan.forward(tokens, inputs[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        tokens, query, *_ = ctx.saved_tensors
        plan = ctx.plan
        del ctx.plan
        plan.tokens.copy_(tokens)
        plan.query.copy_(query)
        plan.upstream.copy_(grad)
        plan.backward_graph.replay()
        # The next site of equal length may immediately overwrite the buffers.
        owned = plan.flat_grad.clone()
        gradients = tuple(g.view(shape) for g, shape in zip(owned.split(plan.sizes), plan.shapes))
        return (None, *gradients)


class _Plan:
    def __init__(self, critic, tokens, query, stream):
        n = len(tokens)
        mem = critic.memory
        head = critic.value_head
        read = tuple(
            p for layer in (mem.key, mem.query, mem.value, mem.norm) for p in layer.parameters()
        )
        self.weights = (*head.parameters(), *(read * n))
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(query.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.enable_grad():
            self.tokens = torch.zeros_like(tokens)
            self.query = torch.zeros_like(query)
            self.upstream = query.new_zeros(n)
            # Separate leaves share live Adam storage. Keep every attention
            # parameter contribution separate, including the query residual.
            xs = tuple(t.detach().requires_grad_() for t in self.tokens)
            qs = tuple(self.query.detach().requires_grad_() for _ in range(n))
            head_params = tuple(p.detach().requires_grad_() for p in head.parameters())
            params = [tuple(p.detach().requires_grad_() for p in read) for _ in range(n)]
            inputs = (
                *xs,
                *reversed(qs),
                *head_params,
                *(p for group in reversed(params) for p in group),
            )

            def forward():
                states = [
                    _read(torch.stack(xs[: i + 1]), qs[i], params[i], mem.norm) for i in range(n)
                ]
                w1, b1, w2, b2 = head_params
                hidden = F.gelu(F.linear(torch.stack(states), w1, b1))
                return F.linear(hidden, w2, b2).squeeze(-1)

            def backward():
                # Recompute the same activations after another site used the plan.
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
            shapes = (tokens, *qs, *self.weights)
            self.shapes = tuple(t.shape for t in shapes)
            self.sizes = tuple(t.numel() for t in shapes)
        caller.wait_stream(stream)

    def forward(self, tokens, query):
        self.tokens.copy_(tokens)
        self.query.copy_(query)
        self.forward_graph.replay()
        return self.output.clone()


class CriticSequenceGraphs:
    """One bounded, serial, shape-specific cache for the fitting and credit passes."""

    max_length = 10

    def __init__(self, device):
        self.stream = _capture_stream(device)
        self.plans = {}
        self.inputs = {}

    def prepare(self, critic, steps):
        """Upload only immutable prefix inputs once for all epochs and fixed credit.

        Steps retain the exact traces until the credit pass ends. Group contexts,
        hidden states and token projections are rebuilt on every critic call.
        """
        memory = critic.memory
        if not self.supports(critic):
            return
        width = memory.token.in_features
        padding = [0.0] * (-width % 4)
        weight = memory.token.weight
        if weight.dtype != torch.float32:
            return
        # Bound host staging to one transition even on a full rollout.
        for step in steps:
            rows, indices, spans = [], [], []
            for site in step.snapshot.agent_ids:
                trace = step.traces[site]
                if (
                    type(trace) is not SiteTrace
                    or id(trace) in self.inputs
                    or not self._fits(trace)
                    or any(type(c) is not Choice for c in trace.choices)
                ):
                    continue
                first, offset = len(rows), len(indices)
                indices.append(0)
                for choice in trace.choices:
                    if choice.stage != "inapplicable":
                        position = len(rows) - first + 1
                        rows.append(memory.token_features(choice, position) + padding)
                    # Preserve repeated positions and exactly zero credit for skips.
                    indices.append(len(rows) - first)
                spans.append((id(trace), first, len(rows), offset, len(indices)))
            if not spans:
                continue
            features = weight.new_tensor(rows).reshape(-1, width + len(padding))[:, :width]
            picks = torch.tensor(indices, dtype=torch.long, device=weight.device)
            for key, first, last, start, end in spans:
                self.inputs[key] = (features[first:last], picks[start:end])

    def close(self):
        self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        self.plans.clear()
        self.inputs.clear()

    @staticmethod
    def supports(critic):
        # A custom memory can add a per-choice residual. A different head
        # can change activation or ordering. Leave those implementations eager.
        head = critic.value_head
        return (
            type(critic.memory) is PrefixMemory
            and type(head) is torch.nn.Sequential
            and len(head) == 3
            and type(head[0]) is type(head[2]) is torch.nn.Linear
            and type(head[1]) is torch.nn.GELU
            and head[1].approximate == "none"
            and not torch.is_autocast_enabled()
            and critic.memory.key.weight.dtype == torch.float32
        )

    def _fits(self, trace):
        return sum(c.stage != "inapplicable" for c in trace.choices) < self.max_length

    def accepts(self, critic, trace):
        return self.supports(critic) and self._fits(trace)

    def values(self, critic, state, context, trace, query):
        packed = self.inputs.get(id(trace))
        if packed is None:
            indices = [0]
            for choice in trace.choices:
                if choice.stage != "inapplicable":
                    state = critic.memory.extend(state, context[choice.group_id], choice)
                indices.append(len(state) - 1)
        else:
            features, indices = packed
            for choice in trace.choices:
                if choice.stage != "inapplicable":
                    state = critic.memory.extend(
                        state, context[choice.group_id], choice, features=features[len(state) - 1]
                    )
        tokens = torch.stack(state)
        length = len(state)
        plan = self.plans.get(length)
        if plan is None:
            plan = self.plans[length] = _Plan(critic, tokens, query, self.stream)
        if torch.is_grad_enabled():
            # Autograd receives one edge per read in the original reverse order.
            # Pre-summing across reads would regroup sums across sites.
            values = _Sequence.apply(plan, tokens, *((query,) * length), *plan.weights)
        else:
            values = plan.forward(tokens, query)
        return values[indices]
