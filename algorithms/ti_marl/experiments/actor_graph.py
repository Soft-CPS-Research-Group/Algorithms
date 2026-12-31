"""Replay one V5 actor attention read and its domain conditioning on CUDA."""

from math import sqrt

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from algorithms.ti_marl.experiments.density_graph import DensityGraphs
from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream
from algorithms.ti_marl.policy.joint import JointActor, PrefixMemory


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, domain, tokens, residual, query, *weights):
        ctx.plan = plan
        ctx.save_for_backward(domain, tokens, query, *weights)
        plan.load(domain, tokens, query)
        plan.forward_graph.replay()
        return plan.output.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        domain, tokens, query, *_ = ctx.saved_tensors
        plan = ctx.plan
        del ctx.plan
        plan.load(domain, tokens, query)
        plan.upstream.copy_(grad)
        plan.backward_graph.replay()
        # A later read of this length can immediately reuse the static buffers.
        owned = plan.flat_grad.clone()
        gradients = tuple(g.view(shape) for g, shape in zip(owned.split(plan.sizes), plan.shapes))
        return (None, None, *gradients)


class _Plan:
    def __init__(self, layers, weights, stream, domain, tokens, query):
        norm, condition = layers[3], layers[-1]
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(query.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.enable_grad():
            self.domain = torch.zeros_like(domain)
            self.tokens = torch.zeros_like(tokens)
            self.query = torch.zeros_like(query)
            self.upstream = torch.zeros_like(query)
            # Adam updates the same parameter storage. Preserve two edges to the
            # group context, in eager backward order, since it is also used in
            # other choices and tokens. Combining them here would regroup sums.
            inputs = tuple(
                t.detach().requires_grad_() for t in (self.tokens, self.query, self.query, *weights)
            )
            x, residual, q, kw, kb, qw, qb, vw, vb, nw, nb, dw, db, cw, cb = inputs

            def forward():
                scores = F.linear(x, kw, kb) @ F.linear(q, qw, qb) / sqrt(q.numel())
                mixed = residual + scores.softmax(0) @ F.linear(x, vw, vb)
                context = F.layer_norm(mixed, norm.normalized_shape, nw, nb, norm.eps)
                features = context + F.linear(self.domain, dw, db)
                return F.layer_norm(features, condition.normalized_shape, cw, cb, condition.eps)

            def backward():
                # Another choice may already have overwritten all activations.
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
            self.shapes = tuple(t.shape for t in inputs)
            self.sizes = tuple(t.numel() for t in inputs)
        caller.wait_stream(stream)

    def load(self, domain, tokens, query):
        self.domain.copy_(domain)
        self.tokens.copy_(tokens)
        self.query.copy_(query)


class ActorReadGraphs:
    """Bounded cache for serial replay of one actor during a single PPO update."""

    max_length = 10

    def __init__(self, actor):
        self.plans = {}
        self.stream = None
        self.density = None
        if (
            type(actor) is not JointActor
            or type(actor.memory) is not PrefixMemory
            or actor.variant != "V5-Choice-Critic"
            or actor.independent
            or actor.fixed_allocation_modes is not None
            or actor.charger_only
        ):
            return
        mem = actor.memory
        self.layers = (
            mem.key,
            mem.query,
            mem.value,
            mem.norm,
            actor.domain_context,
            actor.condition,
        )
        linear, norm = torch.nn.Linear, torch.nn.LayerNorm
        expected = (linear, linear, linear, norm, linear, norm)
        if any(
            type(layer) is not kind
            or layer.bias is None
            or layer._forward_hooks
            or layer._forward_pre_hooks
            or layer._backward_hooks
            or layer._backward_pre_hooks
            for layer, kind in zip(self.layers, expected)
        ):
            return
        self.weights = tuple(p for layer in self.layers for p in layer.parameters())
        self.device = mem.key.weight.device
        if self.device.type != "cuda" or any(
            p.dtype != torch.float32 or p.device != self.device or not p.requires_grad
            for p in self.weights
        ):
            return
        self.width = actor.d_model
        self.domain_width = actor.domain_context.in_features
        self.stream = _capture_stream(self.device)
        self.density = DensityGraphs(self.device)

    def conditioned(self, state, group_context, domain):
        n = len(state)
        if (
            self.stream is None
            or not 1 <= n <= self.max_length
            or not torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or domain is None
            or domain.requires_grad
            or domain.shape != (self.domain_width,)
            or group_context.shape != (self.width,)
            or any(
                t.dtype != torch.float32 or t.device != self.device or not t.is_contiguous()
                for t in (group_context, domain)
            )
        ):
            return None
        tokens = torch.stack(state)
        if (
            tokens.shape != (n, self.width)
            or tokens.dtype != torch.float32
            or tokens.device != self.device
        ):
            return None
        plan = self.plans.get(n)
        if plan is None:
            plan = self.plans[n] = _Plan(
                self.layers, self.weights, self.stream, domain, tokens, group_context
            )
        return _Read.apply(plan, domain, tokens, group_context, group_context, *self.weights)

    def close(self):
        try:
            if self.density is not None:
                self.density.close()
            if self.stream is not None:
                self.stream.wait_stream(torch.cuda.current_stream(self.device))
        finally:
            self.stream = None
            self.plans.clear()
            self.weights = self.layers = ()
