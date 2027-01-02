"""Replay a single conditioned V5 actor head and its scalar densities on CUDA."""

from math import log

import torch
from torch.autograd.function import once_differentiable
from torch.distributions import Beta, Categorical, kl_divergence
from torch.nn import functional as F

from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream
from algorithms.ti_marl.policy.joint import JointActor, PrefixMemory


class _Head(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, checks, allowed, sample, previous, context, *edges):
        ctx.plan = plan
        # Retain version checks on the live weights and the selected mode row.
        ctx.save_for_backward(allowed, sample, context, *edges)
        plan.load(allowed, sample, context, edges)
        plan.previous.copy_(previous)
        plan.forward_graph.replay()
        # The next site of this shape immediately reuses all static buffers.
        owned = plan.output.clone()
        score, entropy, divergence = owned[:3].unbind()
        current, prior = owned[3:].view(2, -1).unbind()
        checks.record_head(plan.mode, current, prior, sample)
        ctx.mark_non_differentiable(divergence)
        return score, entropy, divergence

    @staticmethod
    @once_differentiable
    def backward(ctx, score_grad, entropy_grad, _):
        plan = ctx.plan
        del ctx.plan
        allowed, sample, context, *edges = ctx.saved_tensors
        plan.load(allowed, sample, context, edges)
        plan.score_grad.copy_(score_grad)
        plan.entropy_grad.copy_(entropy_grad)
        plan.backward_graph.replay()
        owned = plan.flat_grad.clone()
        gradients = tuple(g.view(shape) for g, shape in zip(owned.split(plan.sizes), plan.shapes))
        return (None, None, None, None, None, *gradients)


class _Plan:
    def __init__(self, stream, mode, size, context, condition, weights):
        self.mode = mode
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(stream.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.enable_grad():
            self.context = torch.zeros_like(context)
            self.previous = context.new_ones((size,))
            self.score_grad = context.new_ones(())
            self.entropy_grad = context.new_ones(())
            if mode:
                self.allowed = torch.arange(size, device=stream.device, dtype=torch.long)
                self.sample = context.new_zeros((), dtype=torch.long)
                dynamic = (self.context,)
            else:
                self.selected = torch.zeros_like(context)
                self.sample = context.new_full((), 0.5)
                dynamic = (self.context, self.selected)
            # Separate leaves avoid dependencies on AccumulateGrad nodes on
            # other streams. Adam changes the underlying parameter storage in place.
            inputs = tuple(t.detach().requires_grad_() for t in (*dynamic, *weights))
            self.shapes = tuple(t.shape for t in inputs)
            self.sizes = tuple(t.numel() for t in inputs)

            def distribution():
                if mode:
                    x, w, b = inputs
                    logits = F.linear(x, w, b)
                    return Categorical(logits=logits[self.allowed], validate_args=False)
                x, selected, nw, nb, w, bias = inputs
                y = F.layer_norm(x + selected, condition.normalized_shape, nw, nb, condition.eps)
                a, b = (F.softplus(F.linear(y, w, bias)) + 1.0).unbind()
                return Beta(a, b, validate_args=False)

            def forward():
                dist = distribution()
                score = dist.log_prob(self.sample)
                entropy = dist.entropy()
                with torch.no_grad():
                    if mode:
                        prior = Categorical(logits=self.previous, validate_args=False)
                        params = dist.logits, prior.logits
                    else:
                        prior = Beta(*self.previous.unbind(), validate_args=False)
                        params = dist._dirichlet.concentration, prior._dirichlet.concentration
                    divergence = kl_divergence(prior, dist).clamp_min(0)
                    return torch.cat((torch.stack((score, entropy, divergence)), *params))

            def backward():
                # Recreate this choice's own activations after intervening reads.
                dist = distribution()
                grads = torch.autograd.grad(
                    (dist.log_prob(self.sample), dist.entropy()),
                    inputs,
                    (self.score_grad, self.entropy_grad),
                )
                return torch.cat([g.reshape(-1) for g in grads])

            for _ in range(3):
                forward()
                backward()
            stream.synchronize()
            self.forward_graph.capture_begin()
            try:
                self.output = forward()
            finally:
                self.forward_graph.capture_end()
            self.backward_graph.capture_begin(pool=self.forward_graph.pool())
            try:
                self.flat_grad = backward()
            finally:
                self.backward_graph.capture_end()
        caller.wait_stream(stream)

    def load(self, allowed, sample, context, edges):
        self.context.copy_(context)
        self.sample.copy_(sample)
        if self.mode:
            self.allowed.copy_(allowed)
        else:
            self.selected.copy_(edges[0])


class ActorHeadGraphs:
    """One graph pair per head and mask width in one serial PPO actor phase."""

    def __init__(self, actor):
        self.plans = {}
        self.hits = 0
        self.stream = None
        self.weights = {}
        self.condition = self.selected = None
        if (
            type(actor) is not JointActor
            or type(actor.memory) is not PrefixMemory
            or actor.variant != "V5-Choice-Critic"
            or actor.independent
            or actor.charger_only
            or actor.fixed_allocation_modes is not None
            or any(
                method in vars(actor)
                for method in (
                    "_distribution",
                    "_conditioned_context",
                    "_choice_distribution",
                    "_score",
                )
            )
        ):
            return
        if type(actor.condition) is not torch.nn.LayerNorm or actor.condition.weight is None:
            return
        device = actor.condition.weight.device
        if device.type != "cuda":
            return
        layers = (
            actor.condition,
            actor.selected_mode,
            *actor.mode_heads.values(),
            *actor.beta_heads.values(),
        )
        if (
            type(actor.selected_mode) is not torch.nn.Embedding
            or any(type(layer) is not torch.nn.Linear for layer in layers[2:])
            or any(layer.bias is None for layer in (actor.condition, *layers[2:]))
            or any(
                layer._forward_hooks
                or layer._forward_pre_hooks
                or layer._backward_hooks
                or layer._backward_pre_hooks
                or "forward" in vars(layer)
                for layer in layers
            )
            or any(
                p.dtype != torch.float32
                or p.device != device
                or not p.requires_grad
                or p._backward_hooks
                or p._post_accumulate_grad_hooks
                for layer in layers
                for p in layer.parameters()
            )
        ):
            return
        self.width = actor.d_model
        self.condition = actor.condition
        self.selected = actor.selected_mode.weight
        for kind, head in actor.mode_heads.items():
            self.weights[kind, "mode"] = (head.weight, head.bias)
        for kind, head in actor.beta_heads.items():
            self.weights[kind, "power"] = (
                actor.condition.weight,
                actor.condition.bias,
                head.weight,
                head.bias,
            )
        self.stream = _capture_stream(device)

    def score(self, context, choice, allowed, sample, previous, checks):
        weights = self.weights.get((choice.group_type, choice.stage))
        if (
            self.stream is None
            or checks is None
            or weights is None
            or not torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or not choice.sampled
        ):
            return None
        mode = choice.stage == "mode"
        size = len(choice.allowed) if mode else 2
        device = self.stream.device
        if (
            context.shape != (self.width,)
            or not context.is_contiguous()
            or context.device != device
            or context.dtype != torch.float32
            or len(choice.behavior_parameters) != size
            or sample is None
            or sample.ndim
            or sample.device != device
            or sample.dtype != (torch.long if mode else torch.float32)
            or sample.requires_grad
            or previous is None
            or previous.shape != (size,)
            or previous.device != device
            or previous.dtype != torch.float32
            or previous.requires_grad
        ):
            return None
        if mode:
            if (
                allowed is None
                or allowed.shape != (size,)
                or allowed.dtype != torch.long
                or allowed.device != device
                or size > weights[0].size(0)
            ):
                return None
            edges = weights
        else:
            # Preserve SelectBackward and a distinct edge to the second
            # condition call. Combining it with the first would regroup sums.
            edges = (self.selected[choice.mode], *weights)
            log_width = log((choice.upper - choice.lower) * choice.scale_kw)
            allowed = None
        key = choice.group_type, choice.stage, size
        plan = self.plans.get(key)
        if plan is None:
            plan = self.plans[key] = _Plan(
                self.stream, mode, size, context, self.condition, weights
            )
        self.hits += 1
        score, entropy, divergence = _Head.apply(
            plan, checks, allowed, sample, previous, context, *edges
        )
        if mode:
            return score, entropy, divergence
        return score - log_width, entropy + log_width, divergence

    def close(self):
        try:
            if self.stream is not None:
                self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        finally:
            self.plans.clear()
            self.weights.clear()
            self.stream = self.condition = self.selected = None
