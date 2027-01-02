"""Replay a frequent ordered V5 site in one CUDA graph per direction."""

from collections import Counter
from math import log

import torch
from torch.autograd.function import once_differentiable
from torch.distributions import Beta, Categorical, kl_divergence
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks

from algorithms.ti_marl.experiments.actor_inputs import SiteRows
from algorithms.ti_marl.experiments.order_graphs import _standard as standard_gru
from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream, _read
from algorithms.ti_marl.policy.joint import JointActor, PrefixMemory, _last_replay_read


class _Site(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, packed, numbers, indices, groups, latent, *edges):
        ctx.plan = plan
        ctx.packed = packed
        ctx.save_for_backward(numbers, indices, groups, latent, *plan.weights)
        plan.load(numbers, indices, groups, latent)
        plan.forward_graph.replay()
        owned = plan.output.clone()
        size = plan.count
        scores, entropy, info = owned[:size], owned[size : 2 * size], owned[2 * size :]
        ctx.mark_non_differentiable(info)
        return scores, entropy, info

    @staticmethod
    @once_differentiable
    def backward(ctx, score_grad, entropy_grad, _):
        plan = ctx.plan
        del ctx.plan
        saved = ctx.saved_tensors
        plan.load(*saved[:4])
        plan.d_score.copy_(score_grad)
        plan.d_entropy.copy_(entropy_grad)
        plan.backward_graph.replay()
        flat = plan.flat_grad.clone()
        if ctx.packed:
            groups, latent, *rows = flat.split(plan.segments)
            return None, None, None, None, groups.view_as(saved[2]), latent, *rows
        rows = (g.view_as(p) for g, p in zip(flat.split(plan.sizes), saved[2:], strict=True))
        return None, None, None, None, *rows


class _Plan:
    def __init__(self, actor, stream, layout, cache):
        length, choices = layout
        mem = actor.memory
        condition = actor.condition
        self.count = sum(stage is not None for _, stage, _, _ in choices)
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(stream.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.enable_grad():
            size = len(choices)
            self.groups = actor.condition.weight.new_zeros((length, actor.d_model))
            self.latent = self.groups.new_zeros(actor.d_model)
            self.numbers = self.groups.new_ones((size, cache.width))
            self.numbers[:, -1] = 0.5
            self.indices = self.groups.new_zeros((size, 1 + mem.mode_count), dtype=torch.long)
            self.d_score = self.groups.new_ones(self.count)
            self.d_entropy = self.d_score.clone()
            # Each use has a separate autograd edge to live parameter storage.
            # Expose contributions in the reverse order of the forward calls.
            blocks = []

            def leaves(*layers):
                weights = tuple(p for layer in layers for p in layer.parameters())
                params = tuple(t.detach().requires_grad_() for t in weights)
                blocks.append((weights, params))
                return params

            gru = leaves(mem.order_encoder)
            reads, heads, tokens = {}, {}, {}
            for i, (_, stage, kind, _) in enumerate(choices):
                if stage is not None:
                    reads[i] = leaves(
                        mem.key, mem.query, mem.value, mem.norm, actor.domain_context
                    ) + leaves(condition)
                    if stage == "mode":
                        heads[i] = leaves(actor.mode_heads[kind])
                    else:
                        heads[i] = (
                            leaves(actor.selected_mode)
                            + leaves(condition)
                            + leaves(actor.beta_heads[kind])
                        )
                if i < size - 1:
                    tokens[i] = leaves(mem.token)

            self.weights = tuple(p for w, _ in reversed(blocks) for p in w)
            self.blocks = tuple(w for w, _ in reversed(blocks))
            x, initial = (t.detach().requires_grad_() for t in (self.groups, self.latent))
            inputs = (x, initial, *(p for _, params in reversed(blocks) for p in params))
            self.sizes = tuple(t.numel() for t in inputs)
            self.segments = (
                *self.sizes[:2],
                *(sum(p.numel() for p in block) for block in self.blocks),
            )
            domains = self.numbers[:, cache.domain_start : cache.previous_start]
            previous = self.numbers[:, cache.previous_start : -1]
            features = self.numbers[:, : cache.token_width]

            def forward(report):
                _, hidden = torch._VF.gru(
                    x.unsqueeze(0), initial[None, None], list(gru), True, 1, 0.0, True, False, True
                )
                groups = x.unbind()
                states = [hidden[0, 0]]
                scores, entropies, divergences, params = [], [], [], []
                for i, (group_idx, stage, _, selection) in enumerate(choices):
                    group = groups[group_idx]
                    if stage is not None:
                        weights = reads[i]
                        context = _read(torch.stack(states), group, weights[:8], mem.norm)
                        y = context + F.linear(domains[i], *weights[8:10])
                        y = F.layer_norm(
                            y, condition.normalized_shape, *weights[10:], condition.eps
                        )
                        mode = stage == "mode"
                        if mode:
                            logits = F.linear(y, *heads[i])
                            allowed = self.indices[i, 1 : 1 + selection]
                            dist = Categorical(logits=logits[allowed], validate_args=False)
                            sample = self.indices[i, 0]
                        else:
                            selected, nw, nb, w, b = heads[i]
                            y = F.layer_norm(
                                y + selected[selection],
                                condition.normalized_shape,
                                nw,
                                nb,
                                condition.eps,
                            )
                            a, beta = (F.softplus(F.linear(y, w, b)) + 1.0).unbind()
                            dist = Beta(a, beta, validate_args=False)
                            sample = self.numbers[i, -1]
                        scores.append(dist.log_prob(sample))
                        entropies.append(dist.entropy())
                        if report:
                            with torch.no_grad():
                                if mode:
                                    prior = Categorical(
                                        logits=previous[i, :selection], validate_args=False
                                    )
                                    params.extend((dist.logits, prior.logits))
                                else:
                                    prior = Beta(*previous[i, :2].unbind(), validate_args=False)
                                    params.extend(
                                        (
                                            dist._dirichlet.concentration,
                                            prior._dirichlet.concentration,
                                        )
                                    )
                                divergences.append(kl_divergence(prior, dist).clamp_min(0))
                    if i < size - 1:
                        states.append(group + F.linear(features[i], *tokens[i]))
                result = torch.stack(scores), torch.stack(entropies)
                if not report:
                    return result
                return torch.cat((*result, torch.stack(divergences), *params)).detach()

            def backward():
                grads = torch.autograd.grad(forward(False), inputs, (self.d_score, self.d_entropy))
                return torch.cat([g.reshape(-1) for g in grads])

            for _ in range(3):
                forward(True)
                backward()
            stream.synchronize()
            self.forward_graph.capture_begin()
            try:
                self.output = forward(True)
            finally:
                self.forward_graph.capture_end()
            self.backward_graph.capture_begin(pool=self.forward_graph.pool())
            try:
                self.flat_grad = backward()
            finally:
                self.backward_graph.capture_end()
        caller.wait_stream(stream)

    def load(self, numbers, indices, groups, latent):
        self.numbers.copy_(numbers)
        self.indices.copy_(indices)
        self.groups.copy_(groups)
        self.latent.copy_(latent)


class ActorSites:
    """Only capture small, repeated layouts within the current PPO actor phase."""

    def __init__(self, actor):
        self.plans = {}
        self.counts = Counter()
        self.hits = 0
        self.packed_hits = 0
        self.memory_limited = False
        self.stream = None
        mem = actor.memory
        device = actor.condition.weight.device
        if (
            type(actor) is not JointActor
            or type(mem) is not PrefixMemory
            or actor.variant != "V5-Choice-Critic"
            or actor.independent
            or actor.charger_only
            or actor.fixed_allocation_modes is not None
            or not actor.skip_unused_replay_prefixes
            or device.type != "cuda"
            or not standard_gru(mem.order_encoder)
            or any(method in vars(mem) for method in ("start", "read", "extend", "token_features"))
            or any(
                type(layer) is not torch.nn.Linear or layer.bias is None
                for layer in (mem.token, mem.key, mem.query, mem.value, actor.domain_context)
            )
            or type(mem.norm) is not torch.nn.LayerNorm
            or mem.norm.weight is None
            or mem.norm.bias is None
            or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
            or module_hooks._global_backward_hooks
            or module_hooks._global_backward_pre_hooks
            or any(
                m._forward_hooks
                or m._forward_pre_hooks
                or m._backward_hooks
                or m._backward_pre_hooks
                or "forward" in vars(m)
                for m in actor.modules()
            )
            or any(
                p.dtype != torch.float32
                or p.device != device
                or not p.requires_grad
                or p._backward_hooks
                or p._post_accumulate_grad_hooks
                for p in actor.parameters()
            )
        ):
            return
        self.stream = _capture_stream(device)

    def prepare(self, actor, contexts, traces, prepared):
        if (
            self.stream is None
            or type(prepared) is not SiteRows
            or prepared.cache.memory is not actor.memory
            or actor._head_graphs is None
            or torch.cuda.is_current_stream_capturing()
            or not torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or torch.is_inference_mode_enabled()
            or not actor.memory.order_encoder.training
        ):
            return {}
        selected = {}
        complete = True
        for site, (latent, groups) in contexts.items():
            trace = traces[site]
            last = _last_replay_read(trace.choices, True)
            if last < 0:
                continue
            row = self._layout(actor, groups, latent, trace, last, prepared)
            if row is None:
                complete = False
            else:
                selected[site] = row
        # A given parameter must never receive both direct and packed
        # contributions in the same step. Keep repeated uses on distinct edges.
        if complete and len(selected) >= 6:
            bundles = {}
            packed = {}
            for site, (plan, sampled, _) in selected.items():
                if plan not in packed:
                    for block in plan.blocks:
                        if block not in bundles:
                            bundles[block] = torch.cat([p.reshape(-1) for p in block])
                    packed[plan] = tuple(bundles[block] for block in plan.blocks)
                selected[site] = plan, sampled, packed[plan]
            self.packed_hits += len(selected)
        return selected

    def _layout(self, actor, groups, latent, trace, last, prepared):
        if (
            not trace.has_policy_decision
            or not 1 <= len(trace.order) <= 6
            or not 0 <= last < len(trace.choices)
            or last >= 8
            or any(c.group_id not in groups for c in trace.choices)
            or any(
                t.shape != (actor.d_model,)
                or t.device != self.stream.device
                or t.dtype != torch.float32
                or not t.is_contiguous()
                for t in (*groups.values(), latent)
            )
        ):
            return None
        indices = {k: i for i, k in enumerate(trace.order)}
        if len(indices) != len(trace.order):
            return None
        items, sampled = [], []
        for k, c in enumerate(trace.choices[: last + 1]):
            if c.group_id not in indices:
                return None
            if c.stage == "inapplicable":
                continue
            if not c.sampled:
                items.append((indices[c.group_id], None, None, None))
                continue
            mode = c.stage == "mode"
            size = len(c.allowed) if mode else 2
            if (
                len(c.behavior_parameters) != size
                or (c.group_type, c.stage) not in actor._head_graphs.weights
            ):
                return None
            if mode and size > actor.mode_heads[c.group_type].out_features:
                return None
            sampled.append((len(items), k, c, size))
            items.append((indices[c.group_id], c.stage, c.group_type, size if mode else c.mode))
        if not sampled or sampled[-1][0] != len(items) - 1:
            return None
        key = len(trace.order), tuple(items)
        plan = self.plans.get(key)
        if plan is None:
            if (
                self.memory_limited
                or len(self.plans) >= 6
                or (key not in self.counts and len(self.counts) >= 128)
            ):
                return None
            self.counts[key] += 1
            if self.counts[key] < 8:
                return None
            if torch.cuda.mem_get_info(self.stream.device)[0] < 768 * 2**20:
                self.memory_limited = True
                return None
            plan = self.plans[key] = _Plan(actor, self.stream, key, prepared.cache)
        return plan, sampled, None

    def replay(self, row, ordered, latent, prepared, checks):
        plan, sampled, edges = row
        data, ids = prepared.take(len(plan.numbers))
        score, entropy, info = _Site.apply(
            plan,
            edges is not None,
            data,
            ids,
            torch.stack(ordered),
            latent,
            *(edges if edges is not None else plan.weights),
        )
        offset = plan.count
        rows = []
        for j, (i, k, c, size) in enumerate(sampled):
            mode = c.stage == "mode"
            params = info[offset : offset + 2 * size].view(2, size)
            offset += 2 * size
            checks.record_head(mode, params[0], params[1], ids[i, 0] if mode else data[i, -1])
            s, h = score[j], entropy[j]
            if not mode:
                width = log((c.upper - c.lower) * c.scale_kw)
                s, h = s - width, h + width
            rows.append((k, s, h, info[j]))
        self.hits += 1
        return rows

    def close(self):
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        self.plans.clear()
        self.counts.clear()
        self.stream = None
