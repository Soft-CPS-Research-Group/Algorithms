"""Replay deterministic V5 attention and heads before the per-site NumPy draw."""

import math
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from queue import SimpleQueue
from threading import Lock, current_thread

import torch
from torch import nn
from torch.nn.modules import module as module_hooks

from algorithms.ti_marl.experiments.constraint_graphs import ConstraintGraphs
from algorithms.ti_marl.experiments.constraint_graphs import _standard as standard_connections
from algorithms.ti_marl.policy.joint import Choice, JointActor, PrefixMemory


def _standard(actor):
    return (
        type(actor) is JointActor
        and type(actor.memory) is PrefixMemory
        and actor.variant == "V5-Choice-Critic"
        and not actor.independent
        and not actor.charger_only
        and actor.fixed_allocation_modes is None
        and actor._read_graphs is None
        and actor._head_graphs is None
        and "read" not in vars(actor.memory)
        and not any(
            name in vars(actor)
            for name in ("_distribution", "_conditioned_context", "_choice_distribution")
        )
    )


def _hooks(layer):
    return (
        layer._forward_hooks
        or layer._forward_pre_hooks
        or layer._backward_hooks
        or layer._backward_pre_hooks
        or "forward" in vars(layer)
    )


def _signature(actor, device):
    """Check all captured parameter addresses between complete decisions."""
    m = actor.memory
    linear = (
        m.key,
        m.query,
        m.value,
        actor.domain_context,
        *actor.mode_heads.values(),
        *actor.beta_heads.values(),
    )
    norms = (m.norm, actor.condition)
    if (
        any(type(layer) is not nn.Linear or layer.bias is None for layer in linear)
        or any(type(layer) is not nn.LayerNorm for layer in norms)
        or type(actor.selected_mode) is not nn.Embedding
        or any(_hooks(layer) for layer in actor.modules())
    ):
        return None
    layers = (*linear, *norms, actor.selected_mode)
    params = tuple(p for layer in layers for p in layer.parameters())
    if any(
        p.device != device
        or p.dtype != torch.float32
        or not p.is_contiguous()
        or p._backward_hooks
        or p._post_accumulate_grad_hooks
        for p in params
    ):
        return None
    return (
        tuple(map(id, layers)),
        tuple((p.data_ptr(), p.shape) for p in params),
        tuple((n.eps, n.normalized_shape) for n in norms),
        tuple(actor.mode_heads),
        tuple(actor.beta_heads),
    )


class _Plan:
    def __init__(self, actor, stream, key):
        length, kind, stage, selection = key
        self.mode = stage == "mode"
        # The key contains the only choice-dependent constants used by the
        # head. The real bounds, margins and mask features are loaded per call.
        choice = (
            Choice("", kind, stage, selection[0], selection)
            if self.mode
            else Choice("", kind, stage, selection)
        )
        self.rows = torch.zeros(
            (length + 1, actor.d_model), device=stream.device, dtype=torch.float32
        )
        self.domain = self.rows.new_zeros((actor.domain_context.in_features,))
        self.allowed = (
            torch.tensor(selection, device=stream.device, dtype=torch.long) if self.mode else None
        )
        *prefix, group = self.rows.unbind()
        state = tuple(prefix)

        def forward():
            dist = actor._distribution(
                group, state, choice, domain=self.domain, allowed=self.allowed, validate_args=False
            )
            if self.mode:
                return torch.stack((dist.probs, dist.logits)).detach().double()
            return torch.stack((dist.concentration1, dist.concentration0)).detach()

        self.graph = torch.cuda.CUDAGraph()
        for _ in range(3):
            forward()
        stream.synchronize()
        self.graph.capture_begin(capture_error_mode="thread_local")
        try:
            self.output = forward()
        finally:
            self.graph.capture_end()

    def run(self, state, group, features):
        host = torch.tensor(features, dtype=torch.float32, device="cpu")
        self.domain.copy_(host, non_blocking=True)
        torch.stack((*state, group), out=self.rows)
        self.graph.replay()
        # Complete the transfer before any other site can reuse the buffers.
        # Return exceptional cases to the ordinary validation before drawing.
        if self.mode:
            result = self.output.cpu().numpy()
            return result if all(map(math.isfinite, result[1])) else None
        pair = tuple(self.output.tolist())
        return pair if all(math.isfinite(v) and v > 0.0 for v in pair) else None


class _PowerScore:
    """Score just one physical Beta draw, after the per-site NumPy RNG."""

    def __init__(self, stream):
        self.args = torch.ones(4, dtype=torch.float32, device=stream.device)
        precision = torch.finfo(self.args.dtype)

        def score():
            first, second, sample, log_width = self.args.unbind()
            dist = torch.distributions.Beta(first, second, validate_args=False)
            raw = sample.clamp(precision.tiny, 1.0 - precision.eps)
            return torch.stack((raw, dist.log_prob(raw) - log_width))

        for _ in range(3):
            score()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin(capture_error_mode="thread_local")
        try:
            self.result = score()
        finally:
            self.graph.capture_end()

    def run(self, args):
        self.args.copy_(torch.tensor(args, dtype=torch.float32, device="cpu"), non_blocking=True)
        self.graph.replay()
        return self.result.tolist()


class _InferenceQueue:
    """Let the dispatching thread run CUDA calls while independent solvers run."""

    def __init__(self):
        self.queue = SimpleQueue()
        self.owner = current_thread()
        self.lock = Lock()
        self.waiting = set()
        self.closed = False

    def call(self, fn, *args):
        if current_thread() is self.owner:
            return fn(*args)
        reply = Future()
        with self.lock:
            if self.closed:
                raise RuntimeError("Decision dispatch closed")
            self.waiting.add(reply)
            self.queue.put((reply, fn, args))
        try:
            return reply.result()
        finally:
            with self.lock:
                self.waiting.discard(reply)

    def _finished(self, _):
        self.queue.put(None)

    def serve(self, jobs):
        remaining = len(jobs)
        for job in jobs:
            job.add_done_callback(self._finished)
        while remaining:
            request = self.queue.get()
            if request is None:
                remaining -= 1
                continue
            reply, fn, args = request
            try:
                value = fn(*args)
            except Exception as error:
                reply.set_exception(error)
            else:
                reply.set_result(value)

    def close(self):
        # If submission or dispatch failed, release workers before joining
        # their pool. No further request can wait for an absent owner.
        with self.lock:
            self.closed = True
            for reply in self.waiting:
                reply.cancel()


class DecisionGraphs:
    """One bounded set of inference plans shared by a V5 actor's site threads."""

    def __init__(self, actor):
        self.lock = Lock()
        self.owner = current_thread()
        self.actor = actor if _standard(actor) else None
        self.stream = None
        self.signature = None
        self.plans = {}
        self.counts = Counter()
        self.hits = 0
        self.power = None
        self.score_hits = 0
        self.constraints = self.constraint_signature = None
        self.pool = None
        self.capacity = 0
        self.inference = None

    def site_pool(self, workers):
        """Only reuse threads across complete decisions on the owner's CUDA device."""
        self.inference = None
        if (
            current_thread() is not self.owner
            or self.stream is None
            or self.signature is None
            or not self._eligible()
            or torch.cuda.current_stream(self.stream.device) != torch.cuda.default_stream(self.stream.device)
        ):
            return None
        # Retain full parallelism. Queuing a site behind a slow solver can
        # consume the global decision budget before its local clock starts.
        if self.pool is None or workers != self.capacity:
            if self.pool is not None:
                self.pool.shutdown(wait=True)
            self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ti-marl-site")
            self.capacity = workers
        if (
            workers > 1
            and self.actor.bounded_inference
            and type(self.actor.memory.token) is nn.Linear
            and not any(name in vars(self.actor.memory) for name in ("extend", "token_features"))
            and not any(name in vars(self.actor) for name in ("_choose", "_draw", "_score"))
            and all(p.requires_grad for p in self.actor.parameters())
        ):
            # A CUDA BLAS workspace can outlive the host thread that first
            # used it. Keep CPU solvers parallel and use the owner's existing
            # handle on the same default CUDA stream for the neural calls.
            self.inference = _InferenceQueue()
        return self.pool

    def choose(self, choice, context, state, deterministic, rng):
        if not choice.sampled:
            return choice
        return self.inference.call(self.actor._choose, choice, context, state, deterministic, rng)

    def extend(self, prefix, context, choice):
        return self.inference.call(self.actor.memory.extend, prefix, context, choice)

    def site_constraints(self, module):
        """Reuse only captured operations. Every site's inputs are copied on replay."""
        if (
            current_thread() is not self.owner
            or self.stream is None
            or not self._eligible()
            or not standard_connections(module)
            or self.stream.device != module.limit_encoder.weight.device
        ):
            return None
        layers = tuple(module.modules())
        params = tuple(module.parameters())
        if any(_hooks(layer) for layer in layers) or any(
            p.device != self.stream.device
            or p.dtype != torch.float32
            or not p.requires_grad
            or not p.is_contiguous()
            or p._backward_hooks
            or p._post_accumulate_grad_hooks
            for p in params
        ):
            return None
        caller = torch.cuda.current_stream(self.stream.device)
        signature = (
            caller,
            tuple(map(id, layers)),
            tuple((id(p), p.data_ptr(), p.shape, p.stride()) for p in params),
            torch.get_float32_matmul_precision(),
            torch.get_deterministic_debug_mode(),
        )
        if self.constraint_signature != signature:
            self._release_constraints()
            self.constraints = ConstraintGraphs(module, inference=True, stream=self.stream)
            self.constraint_signature = signature
        return self.constraints

    def _release_constraints(self):
        if self.constraints is not None:
            # The last replay may have run on a different caller stream.
            with torch.cuda.stream(self.constraint_signature[0]):
                self.constraints.close()
            self.constraints = self.constraint_signature = None

    def _eligible(self):
        actor = self.actor
        return (
            _standard(actor)
            and not actor.training
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled()
            and not torch.is_inference_mode_enabled()
            and not module_hooks._global_forward_hooks
            and not module_hooks._global_forward_pre_hooks
            and not module_hooks._global_backward_hooks
            and not module_hooks._global_backward_pre_hooks
        )

    def prepare(self):
        """Call before dispatch, once the previous decision's workers have joined."""
        with self.lock:
            if current_thread() is not self.owner or not self._eligible():
                return
            device = self.actor.domain_context.weight.device
            if device.type != "cuda" or torch.cuda.is_current_stream_capturing():
                return
            signature = _signature(self.actor, device)
            if signature != self.signature:
                self.plans.clear()
                self.counts.clear()
                self.power = None
                self.signature = signature
            if signature is None:
                return
            if self.stream is None or self.stream.device != device:
                if self.actor.bounded_inference:
                    # The serial critic and actor phases release their plans
                    # before the next decision. Keep the stream's workspace.
                    from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream

                    self.stream = _capture_stream(device)
                else:
                    self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
            # Only the owner captures, between decisions. Workers never attempt
            # capture while another site may be using CUDA outside this lock.
            with torch.cuda.stream(self.stream):
                for key in sorted(self.counts, key=lambda k: (-self.counts[k], k)):
                    if len(self.plans) >= 6 or self.counts[key] < 3:
                        break
                    if key not in self.plans:
                        self.plans[key] = _Plan(self.actor, self.stream, key)
                        if (
                            self.actor.prefix_cuda
                            and not self.plans[key].mode
                            and self.power is None
                        ):
                            self.power = _PowerScore(self.stream)

    def score_power(self, parameters, choice, rng):
        # Parameters are immutable host scalars. A different site may have
        # reused the head while this worker waited to acquire the lock.
        with self.lock:
            if self.power is None or not self._eligible():
                return None
            sample = rng.beta(*parameters)
            width = math.log((choice.upper - choice.lower) * choice.scale_kw)
            with torch.cuda.stream(self.stream):
                result = self.power.run((*parameters, sample, width))
            self.score_hits += 1
            return result

    def parameters(self, c, group_context, state):
        with self.lock:
            if (
                self.stream is None
                or self.signature is None
                or not self._eligible()
                or type(c) is not Choice
                or not c.sampled
                or not 1 <= len(state) <= 10
                or c.group_type not in self.actor.group_modes
            ):
                return None
            actor, memory = self.actor, self.actor.memory
            mode = c.stage == "mode"
            count = len(actor.group_modes[c.group_type])
            if type(c.allowed) is not tuple or any(
                type(i) is not int or not 0 <= i < count for i in (*c.allowed, c.mode)
            ):
                return None
            key = len(state), c.group_type, c.stage, c.allowed if mode else c.mode
            head = (actor.mode_heads if mode else actor.beta_heads)[c.group_type]
            if any(
                _hooks(layer)
                for layer in (
                    actor,
                    memory,
                    memory.key,
                    memory.query,
                    memory.value,
                    memory.norm,
                    actor.domain_context,
                    actor.condition,
                    actor.selected_mode,
                    head,
                )
            ) or any(
                t.shape != (actor.d_model,)
                or t.dtype != torch.float32
                or t.device != self.stream.device
                or not t.is_contiguous()
                or t.requires_grad
                for t in (group_context, *state)
            ):
                return None
            plan = self.plans.get(key)
            if plan is None:
                if len(self.plans) < 6 and (key in self.counts or len(self.counts) < 64):
                    self.counts[key] += 1
                return None
            features = c.domain_features(memory.mode_count)
            self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
            with torch.cuda.stream(self.stream):
                result = plan.run(state, group_context, features)
            self.hits += 1
            return result

    def close(self):
        # A worker may still be about to take the lock after a sibling failed.
        if self.inference is not None:
            self.inference.close()
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
        self.inference = None
        self._release_constraints()
        with self.lock:
            self.plans.clear()
            self.counts.clear()
            self.actor = self.stream = self.signature = self.power = None
