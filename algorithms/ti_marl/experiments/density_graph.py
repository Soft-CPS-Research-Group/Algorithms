"""CUDA replay of the actor's original scalar score, entropy and conditional KL."""

from math import log

import torch
from torch.autograd.function import once_differentiable
from torch.distributions import Beta, Categorical, Dirichlet, kl_divergence

from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream


class _Score(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, parameters, sample, previous):
        ctx.plan = plan
        ctx.save_for_backward(parameters, sample)
        plan.current.copy_(parameters)
        plan.sample.copy_(sample)
        plan.previous.copy_(previous)
        plan.forward_graph.replay()
        score, entropy, divergence = plan.output.clone().unbind()
        ctx.mark_non_differentiable(divergence)
        return score, entropy, divergence

    @staticmethod
    @once_differentiable
    def backward(ctx, score_grad, entropy_grad, _):
        parameters, sample = ctx.saved_tensors
        plan = ctx.plan
        del ctx.plan
        plan.current.copy_(parameters)
        plan.sample.copy_(sample)
        plan.score_grad.copy_(score_grad)
        plan.entropy_grad.copy_(entropy_grad)
        plan.backward_graph.replay()
        return None, plan.gradient.clone(), None, None


class _Plan:
    def __init__(self, stream, mode, size):
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(stream.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.enable_grad():
            parameters = torch.ones(size, dtype=torch.float32, device=stream.device)
            # Start at the original distribution's single common autograd edge.
            # Categorical logits are already normalized. Never normalize twice.
            if mode:
                current = Categorical(logits=parameters, validate_args=False)
                previous = Categorical(logits=parameters, validate_args=False)
                params = current.logits.requires_grad_()
                self.previous = previous.logits
                self.sample = params.new_zeros((), dtype=torch.long)
            else:
                current = Beta(*parameters.unbind(), validate_args=False)
                previous = Beta(*parameters.unbind(), validate_args=False)
                params = current._dirichlet.concentration.requires_grad_()
                self.previous = previous._dirichlet.concentration
                self.sample = params.new_full((), 0.5)
            self.current = params.detach()
            self.score_grad = params.new_ones(())
            self.entropy_grad = params.new_ones(())

            def forward():
                if mode:
                    # Categorical caches softmax on first use. Both softmax
                    # calls must be captured with the rest of the operations.
                    current.__dict__.pop("probs", None)
                    previous.__dict__.pop("probs", None)
                score = current.log_prob(self.sample)
                entropy = current.entropy()
                with torch.no_grad():
                    divergence = kl_divergence(previous, current).clamp_min(0)
                    return torch.stack((score, entropy, divergence))

            def backward():
                # Only the last choice's activations are in the shared buffers.
                if mode:
                    current.__dict__.pop("probs", None)
                outputs = current.log_prob(self.sample), current.entropy()
                return torch.autograd.grad(outputs, params, (self.score_grad, self.entropy_grad))[0]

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
                self.gradient = backward()
            finally:
                self.backward_graph.capture_end()
        caller.wait_stream(stream)


class DensityGraphs:
    """One graph pair per distribution and mask size in prepared V5 replay."""

    def __init__(self, device):
        self.plans = {}
        self.stream = _capture_stream(device) if torch.device(device).type == "cuda" else None

    def score(self, dist, sample, previous_params, c, checks):
        mode = c.stage == "mode"
        size = len(c.allowed) if mode else 2
        if (
            self.stream is None
            or checks is None
            or type(dist) is not (Categorical if mode else Beta)
            or dist._validate_args
            or dist.batch_shape
            or c.stage not in ("mode", "power")
            or len(c.behavior_parameters) != size
            or not torch.is_grad_enabled()
            or torch.is_autocast_enabled()
        ):
            return None
        if not mode and (
            type(getattr(dist, "_dirichlet", None)) is not Dirichlet
            or dist._dirichlet._validate_args
        ):
            return None
        parameters = dist.logits if mode else dist._dirichlet.concentration
        if (
            parameters.shape != (size,)
            or sample.ndim
            or sample.dtype != (torch.long if mode else torch.float32)
            or sample.device != self.stream.device
            or sample.requires_grad
            or previous_params.shape != (size,)
            or previous_params.requires_grad
            or any(
                t.device != self.stream.device or t.dtype != torch.float32
                for t in (parameters, previous_params)
            )
        ):
            return None
        if mode:
            previous = Categorical(logits=previous_params, validate_args=False)
            previous_params = previous.logits
        else:
            log_width = log((c.upper - c.lower) * c.scale_kw)
            previous = Beta(*previous_params.unbind(), validate_args=False)
        # Validation must retain each original choice, never the static buffers.
        checks.record(dist, sample)
        checks.record(previous)
        key = mode, size
        plan = self.plans.get(key)
        if plan is None:
            plan = self.plans[key] = _Plan(self.stream, mode, size)
        score, entropy, divergence = _Score.apply(plan, parameters, sample, previous_params)
        if mode:
            return score, entropy, divergence
        return score - log_width, entropy + log_width, divergence

    def close(self):
        try:
            if self.stream is not None:
                self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        finally:
            self.stream = None
            self.plans.clear()
