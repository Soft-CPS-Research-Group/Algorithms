"""Thesis variants. Domains and permutations are data, independent of policy weights."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from math import cos, log, log1p, sin, sqrt
from time import monotonic
from typing import Mapping

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Beta, Categorical, kl_divergence
from torch.nn import functional as F

from algorithms.configuration.agents import canonical_timarl_variant
from algorithms.ti_marl.contracts.models import ActionDecision, InterfaceSnapshot, LocalActionBundle
from algorithms.ti_marl.policy.forecast_encoder import ForecastEncoder
from algorithms.ti_marl.policy.networks import TypedActor, TypedSnapshotEncoder
from algorithms.ti_marl.runtime.charging_view import charging_policy_view
from algorithms.ti_marl.runtime.fixed_allocation import (
    fixed_allocation_domain,
    fixed_allocation_view,
)
from algorithms.ti_marl.runtime.reservation import SiteReservation, group_order_for
from algorithms.ti_marl.runtime.reservation_solver import (
    ReservationInfeasible,
    ReservationUnavailable,
)
from algorithms.ti_marl.runtime.site_dispatch import dispatch_sites


def has_power(mode: str) -> bool:
    return mode.startswith(("CHARGE_", "DISCHARGE_"))


@dataclass(frozen=True)
class Choice:
    """One prefix stage. Power bounds are fractions of the available port rating."""

    group_id: str
    group_type: str
    stage: str
    mode: int
    allowed: tuple[int, ...] = ()
    lower: float = 0.0
    upper: float = 0.0
    scale_kw: float = 0.0
    fraction: float = 0.0
    unit_sample: float = 0.0
    old_log_prob: float = 0.0
    margins_kw: tuple[float | None, float | None] = (None, None)
    # Fractions protected and completion times, learned only after the witness is fixed.
    witness: tuple[float, float, float] = (0.0, 0.0, 0.0)
    behavior_parameters: tuple[float, ...] = ()

    def domain_features(self, mode_count):
        mask = [0.0] * mode_count
        for index in self.allowed:
            mask[index] = 1.0
        margins = []
        for value in self.margins_kw:
            signed = 0.0 if value is None else math.copysign(log1p(abs(value)), value)
            margins.extend((float(value is not None), signed))
        return [
            float(self.stage == "power"),
            self.lower,
            self.upper,
            log1p(self.scale_kw),
            *margins,
            *mask,
        ]

    @property
    def sampled(self) -> bool:
        if self.stage == "mode":
            return len(self.allowed) > 1
        return self.stage == "power" and self.upper > self.lower


@dataclass(frozen=True)
class SiteTrace:
    order: tuple[str, ...]
    choices: tuple[Choice, ...]
    supervised: bool = False
    unresolved: bool = False

    @property
    def has_policy_decision(self):
        return not (self.supervised or self.unresolved)


def _last_replay_read(choices, skip_unused):
    """Keep immutable input packing and replay aligned across site boundaries."""
    end = len(choices)
    if skip_unused:
        end -= 1
        while end >= 0 and not choices[end].sampled:
            end -= 1
    return end


@dataclass
class JointEvaluation:
    bundles: tuple[LocalActionBundle, ...]
    executed: tuple[LocalActionBundle, ...]
    traces: dict[str, SiteTrace]
    diagnostics: dict[str, dict]


class PrefixMemory(nn.Module):
    """Attention over the ordered choices already made in one physical interval."""

    _order_graphs = None

    def __init__(self, width: int, mode_count: int):
        super().__init__()
        self.mode_count = mode_count
        self.token = nn.Linear(2 * mode_count + 15, width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.order_encoder = nn.GRU(width, width, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def start(self, ordered_groups: list[Tensor], context: Tensor) -> tuple[Tensor, ...]:
        if not ordered_groups:
            return (context,)
        if self._order_graphs is not None:
            result = self._order_graphs.start(ordered_groups, context)
            if result is not None:
                return result
        _, hidden = self.order_encoder(
            torch.stack(ordered_groups).unsqueeze(0), context[None, None]
        )
        return (hidden[0, 0],)

    def read(self, prefix: tuple[Tensor, ...], query: Tensor) -> Tensor:
        tokens = torch.stack(prefix)
        scores = self.key(tokens) @ self.query(query) / sqrt(query.numel())
        return self.norm(query + scores.softmax(0) @ self.value(tokens))

    def token_features(self, choice: Choice, position: int):
        selected = [0.0] * self.mode_count
        selected[choice.mode] = 1.0
        return [
            *selected,
            *choice.domain_features(self.mode_count),
            choice.fraction,
            log1p(position),
            sin(position),
            cos(position),
            *choice.witness,
        ]

    def extend(
        self, prefix: tuple[Tensor, ...], group: Tensor, choice: Choice, *, features=None
    ) -> tuple[Tensor, ...]:
        if choice.stage == "inapplicable":
            return prefix
        if features is None:
            features = group.new_tensor(self.token_features(choice, len(prefix)))
        token = group + self.token(features)
        return (*prefix, token)


class ConstraintMessages(nn.Module):
    """Pass equipment messages along the declared shared-limit memberships."""

    def __init__(self, width: int, layers: int):
        super().__init__()
        self.limit_encoder = nn.Linear(8, width)
        self.updates = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.LayerNorm(width))
            for _ in range(layers)
        )

    @staticmethod
    def _fields(keys, limits):
        by_key = {key: i for i, key in enumerate(keys)}
        incidence, fields = [], []
        for limit in limits:
            if not limit.active:
                continue
            members = limit.member_group_ids or keys
            weights = dict(limit.member_group_coefficients) or dict.fromkeys(members, 1.0)
            edges = [0.0] * len(keys)
            for key in members:
                if key in by_key:
                    edges[by_key[key]] = weights.get(key, 0.0)
            if not any(edges):
                continue
            incidence.append(edges)
            kind = limit.constraint_type
            bounds = []
            for v in (limit.lower_bound, limit.upper_bound):
                valid = v is not None and math.isfinite(v)
                bounds.extend((float(valid), math.copysign(log1p(abs(v)), v) if valid else 0.0))
            fields.append(
                (
                    float("export" in kind),
                    float("phase" in kind),
                    float("group" in kind),
                    log1p(sum(x != 0 for x in edges)),
                    *bounds,
                )
            )
        return incidence, fields

    @staticmethod
    def _routing(adjacency):
        to_limits = adjacency / adjacency.abs().sum(1, keepdim=True).clamp_min(1e-9)
        to_equipment = adjacency.T / adjacency.abs().sum(0).clamp_min(1e-9)[:, None]
        linked = adjacency.abs().sum(0)[:, None] > 0
        return to_limits, to_equipment, linked

    def forward(self, contexts: Mapping[str, Tensor], limits, *, prepared=None, graphs=None):
        if not contexts or (not limits and prepared is None):
            return contexts
        keys = tuple(contexts)
        if prepared is None:
            incidence, fields = self._fields(keys, limits)
            if not incidence:
                return contexts
        tokens = torch.stack([contexts[key] for key in keys])
        if prepared is None:
            adjacency = tokens.new_tensor(incidence)
            limits = self.limit_encoder(tokens.new_tensor(fields))
            to_limits, to_equipment, linked = self._routing(adjacency)
            tokens = self._messages(tokens, limits, to_limits, to_equipment, linked)
        else:
            if graphs is None:
                graphs = getattr(self, "_rollout_graphs", None)
            result = graphs.run(tokens, prepared) if graphs is not None else None
            tokens = self._propagate(tokens, prepared) if result is None else result
        return dict(zip(keys, tokens.unbind()))

    def _propagate(self, tokens, prepared):
        features, to_limits, to_equipment, linked = prepared
        return self._messages(tokens, self.limit_encoder(features), to_limits, to_equipment, linked)

    def _messages(self, tokens, limits, to_limits, to_equipment, linked):
        for update in self.updates:
            messages = to_equipment @ (limits + to_limits @ tokens)
            tokens = tokens + update(torch.cat((tokens, messages), dim=-1)) * linked
        return tokens


class SiteInventory(nn.Linear):
    """Preserve counts and rated power by type alongside attentive pooling."""

    def __init__(self, group_index, width):
        super().__init__(4 * len(group_index), width, bias=False)
        self.group_index = group_index
        nn.init.zeros_(self.weight)

    def _rows(self, groups_by_site):
        rows = []
        for groups in groups_by_site:
            totals = [[0.0] * 4 for _ in self.group_index]
            for group in groups:
                values = totals[self.group_index[group.group_type]]
                values[0] += 1
                values[1] += group.max_charge_power_kw
                values[2] += group.max_discharge_power_kw
                values[3] += group.activation_power_kw
            rows.append([log1p(value) for values in totals for value in values])
        return rows

    def forward(self, groups_by_site, *, prepared=None):
        if prepared is None:
            prepared = self.weight.new_tensor(self._rows(groups_by_site))
        return super().forward(prepared)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # A previous checkpoint starts with exactly its original representation.
        state_dict.setdefault(prefix + "weight", torch.zeros_like(self.weight))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class JointActor(TypedActor):
    """Sample all modes first, fix a witness, then sample each required power."""

    _read_graphs = None
    _actor_sites = None
    _head_graphs = None
    _decision_graphs = None
    _routes = None
    action_cuda = False
    assemble_actions = False
    direct_mode_proofs = False
    calendar_checks = False
    bounded_inference = False
    prefix_cuda = False

    def __init__(self, *args, variant: str, operating_bounds=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = canonical_timarl_variant(variant)
        self.skip_unused_replay_prefixes = False
        self.reuse_verification_inputs = False
        self.reuse_action_density = False
        self.pack_action_draws = False
        self.batch_replay_validation = False
        if operating_bounds is None:  # Older actor bundles only encoded the bounds for V1.
            operating_bounds = self.variant == "V1-Independent"
        self.forecasts = ForecastEncoder(self.d_model, operating_bounds=operating_bounds)
        self.site_inventory = SiteInventory(self.group_index, self.d_model)
        self.connections = ConstraintMessages(self.d_model, kwargs["relation_layers"])
        self.independent = self.variant == "V1-Independent"
        self.step_seconds = 900.0
        self.tolerance_soc = 0.05
        self.rolling_service_reserve = False
        self.shared_ev_charge_margin = False
        self.departure_margin_seconds = 0.0
        self.reserve_programmes_in_certified_window = False
        self.reservation_failure = "no_action"
        self.order_seed = 0
        self.fixed_allocation_modes = None
        self.charger_only = False
        self.memory = PrefixMemory(self.d_model, max(map(len, self.group_modes.values())))
        self.domain_context = nn.Linear(8 + self.memory.mode_count, self.d_model)
        self.selected_mode = nn.Embedding(self.memory.mode_count, self.d_model)
        self.condition = nn.LayerNorm(self.d_model)

    def _contexts(self, snapshot):
        if self.fixed_allocation_modes is not None:
            snapshot = fixed_allocation_view(snapshot)
        if self.charger_only:
            snapshot = charging_policy_view(snapshot)
        requests = [(snapshot, site) for site in snapshot.agent_ids]
        if not requests:
            return {}
        device = next(self.parameters()).device
        local, parts = self._encode_actor_requests(requests, device)
        groups = [snapshot.groups_for(site) for site in snapshot.agent_ids]
        prepared = None
        if self._routes is not None:
            prepared = self._routes.get(self, snapshot, groups, local)
        elif self.action_cuda and type(self.memory) is PrefixMemory and not torch.is_grad_enabled():
            from algorithms.ti_marl.experiments.actor_routes import ActorRoutes

            # This decision's local routes have no lifetime beyond _contexts.
            prepared = ActorRoutes(self).get(self, snapshot, groups, local)
        local = local + self.forecasts(snapshot, snapshot.agent_ids)
        if prepared is None:
            local = local + self.site_inventory(groups)
        else:
            local = local + self.site_inventory(groups, prepared=prepared.inventory)
        flat = self._group_contexts_many(requests, groups, local, device, preencoded_parts=parts)
        if (
            self.prefix_cuda and prepared is not None and len(groups) >= 12
            and type(self) is JointActor and type(self.memory) is PrefixMemory
            and type(self.connections) is ConstraintMessages
            and not self.training and not torch.is_grad_enabled() and local.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            from algorithms.ti_marl.experiments.constraint_graphs import ConstraintGraphs

            if self.assemble_actions and self._decision_graphs is not None:
                graphs = self._decision_graphs.site_constraints(self.connections)
                if graphs is not None:
                    return self._site_contexts(snapshot, groups, local, flat, prepared, graphs)
            # First decision or no eligible owner for longer-lived plans.
            stream = getattr(self._decision_graphs, "stream", None)
            graphs = ConstraintGraphs(self.connections, inference=True, stream=stream)
            try:
                return self._site_contexts(snapshot, groups, local, flat, prepared, graphs)
            finally:
                graphs.close()
        return self._site_contexts(snapshot, groups, local, flat, prepared)

    def _site_contexts(self, snapshot, groups, local, flat, prepared, graphs=None):
        offset, result = 0, {}
        for i, (site, site_groups) in enumerate(zip(snapshot.agent_ids, groups)):
            group_context = {g.group_id: flat[offset + j] for j, g in enumerate(site_groups)}
            if prepared is None:
                limits = [limit for limit in snapshot.constraints if limit.owner_agent_id == site]
                result[site] = local[i], self.connections(group_context, limits)
            elif graphs is not None:
                result[site] = local[i], self.connections(
                    group_context, (), prepared=prepared.connections[i], graphs=graphs
                )
            else:
                result[site] = local[i], self.connections(group_context, (), prepared=prepared.connections[i])
            offset += len(site_groups)
        return result

    def _distribution(
        self, group_context: Tensor, state: tuple[Tensor, ...], c: Choice, *,
        domain=None, allowed=None, validate_args=None,
    ):
        context = self._conditioned_context(group_context, state, c, domain)
        return self._choice_distribution(context, c, allowed, validate_args)

    def _conditioned_context(self, group_context, state, c, domain):
        context = None
        if self._read_graphs is not None and domain is not None:
            context = self._read_graphs.conditioned(state, group_context, domain)
        if context is None:
            context = group_context if self.independent else self.memory.read(state, group_context)
            if domain is None:
                domain = context.new_tensor(c.domain_features(self.memory.mode_count))
            context = self.condition(context + self.domain_context(domain))
        return context

    def _choice_distribution(self, context, c, allowed, validate_args):
        if c.stage == "mode":
            logits = self.mode_heads[c.group_type](context)
            index = list(c.allowed) if allowed is None else allowed
            return Categorical(logits=logits[index], validate_args=validate_args)
        context = self.condition(context + self.selected_mode.weight[c.mode])
        a, b = (F.softplus(self.beta_heads[c.group_type](context)) + 1.0).unbind()
        return Beta(a, b, validate_args=validate_args)

    @staticmethod
    def _score(dist, c: Choice, ref: Tensor, *, sample=None, checks=None, with_entropy=True):
        if c.stage == "mode":
            if sample is None:
                sample = torch.tensor(c.allowed.index(c.mode), device=ref.device)
            if checks is not None:
                checks.record(dist, sample)
            return dist.log_prob(sample), dist.entropy() if with_entropy else None
        log_width_kw = log((c.upper - c.lower) * c.scale_kw)
        # EV power heads can sample in float64 while the actor context is float32.
        # Rounding an interior draw to 1 changes its density and breaks PPO replay.
        if sample is None or sample.dtype != dist.concentration1.dtype:
            sample = dist.concentration1.new_tensor(c.unit_sample)
        if checks is not None:
            checks.record(dist, sample)
        return (
            dist.log_prob(sample) - log_width_kw,
            dist.entropy() + log_width_kw if with_entropy else None,
        )

    @staticmethod
    def _draw(distribution, deterministic, rng, *, beta_parameters=None):
        categorical = isinstance(distribution, Categorical)
        if deterministic:
            return distribution.probs.argmax() if categorical else distribution.mean
        if rng is None:
            return distribution.sample()
        # Parallel sites draw independently. Replay scores each recorded sample
        # under the original categorical or physical Beta density.
        if categorical:
            probabilities = distribution.probs.detach().double().cpu().numpy()
            return rng.choice(len(probabilities), p=probabilities / probabilities.sum())
        if beta_parameters is None:
            alpha, beta = distribution.concentration1, distribution.concentration0
            sample = alpha.new_tensor(rng.beta(float(alpha), float(beta)))
        else:
            sample = distribution.concentration1.new_tensor(rng.beta(*beta_parameters))
        precision = torch.finfo(sample.dtype)
        return sample.clamp(precision.tiny, 1.0 - precision.eps)

    def _choose(self, c, group_context, state, deterministic, rng=None):
        if not c.sampled:
            return c
        # Experimental readouts can override both the draw and the density.
        fast_density = self.reuse_action_density and type(self) is JointActor
        packed = (
            fast_density
            and self.pack_action_draws
            and group_context.is_cuda
            and group_context.dtype == torch.float32
            and not torch.is_autocast_enabled()
            and not deterministic
            and rng is not None
            and self._draw is JointActor._draw
        )
        # A scalar CUDA distribution can synchronize once per constraint.
        # The same values must come to the host for the NumPy draw. Check
        # them there, before consuming RNG, and delegate all exceptional
        # values to the original distribution for its exact validation.
        host_checks = packed and (
            getattr(self._distribution, "__func__", None) is JointActor._distribution
        )
        captured = None
        if host_checks and self._decision_graphs is not None:
            captured = self._decision_graphs.parameters(c, group_context, state)
        if captured is not None and c.stage == "mode":
            probabilities, logits = captured
            idx = rng.choice(len(probabilities), p=probabilities / probabilities.sum())
            mode = c.allowed[int(idx)]
            parameters = tuple(logits.tolist())
            return replace(c, mode=mode, old_log_prob=parameters[c.allowed.index(mode)],
                           behavior_parameters=parameters)
        if captured is not None and self.prefix_cuda and self._score is JointActor._score:
            result = self._decision_graphs.score_power(captured, c, rng)
            if result is not None:
                sample, log_prob = result
                if not 0.0 <= sample <= 1.0:
                    strict = self._distribution(group_context, state, c)
                    self._score(strict, c, group_context, sample=group_context.new_tensor(sample),
                                with_entropy=False)
                return replace(c, unit_sample=sample, fraction=c.lower + (c.upper - c.lower) * sample,
                               old_log_prob=log_prob, behavior_parameters=captured)
        if captured is not None:
            dist = Beta(*group_context.new_tensor(captured).unbind(), validate_args=False)
        elif host_checks:
            dist = self._distribution(group_context, state, c, validate_args=False)
        else:
            dist = self._distribution(group_context, state, c)
        if c.stage == "mode":
            if packed and type(dist) is Categorical and not dist.batch_shape:
                # The NumPy draw and the PPO trace need the same host transfer.
                # As in _draw, convert probabilities to double before normalizing.
                host = torch.stack((dist.probs, dist.logits)).detach().double().cpu().numpy()
                probabilities, logits = host
                parameters = tuple(logits.tolist())
                if host_checks and not all(map(math.isfinite, parameters)):
                    dist = self._distribution(group_context, state, c)
                idx = rng.choice(len(probabilities), p=probabilities / probabilities.sum())
            else:
                idx = self._draw(dist, deterministic, rng)
                parameters = tuple(dist.logits.detach().tolist())
            c = replace(c, mode=c.allowed[int(idx)])
            if (
                fast_density
                and type(dist) is Categorical
                and not dist.batch_shape
                and len(parameters) == len(c.allowed)
            ):
                # Categorical.log_prob gathers one normalized logit. Match
                # _score's mask lookup, which yields an in-support integer
                # for this scalar distribution. The trace already owns it.
                index = c.allowed.index(c.mode)
                return replace(c, old_log_prob=parameters[index], behavior_parameters=parameters)
        else:
            if packed and type(dist) is Beta and not dist.batch_shape:
                if captured is None:
                    pair = torch.stack((dist.concentration1, dist.concentration0))
                    parameters = tuple(pair.detach().tolist())
                else:
                    parameters = captured
                if host_checks and not all(math.isfinite(v) and v > 0.0 for v in parameters):
                    dist = self._distribution(group_context, state, c)
                raw = self._draw(dist, deterministic, rng, beta_parameters=parameters)
                # Score the clamped GPU draw directly. Neither the fraction nor
                # the Python scalar is needed until we construct the final choice.
                score, _ = self._score(dist, c, group_context, sample=raw, with_entropy=False)
                sample, log_prob = torch.stack((raw, score)).detach().tolist()
                # The clamped float32 sample and its complement are on the
                # two-entry simplex. NaN survives clamp, so replay validation
                # on the very same draw in that case, never drawing twice.
                if host_checks and not 0.0 <= sample <= 1.0:
                    strict = self._distribution(group_context, state, c)
                    self._score(strict, c, group_context, sample=raw, with_entropy=False)
                return replace(
                    c,
                    unit_sample=sample,
                    fraction=c.lower + (c.upper - c.lower) * sample,
                    old_log_prob=log_prob,
                    behavior_parameters=parameters,
                )
            if fast_density and not deterministic and rng is not None:
                # The per-site NumPy draw needs the same two host scalars as the trace.
                parameters = (
                    float(dist.concentration1.detach()),
                    float(dist.concentration0.detach()),
                )
                sample = float(self._draw(dist, deterministic, rng, beta_parameters=parameters))
            else:
                sample = float(self._draw(dist, deterministic, rng))
                parameters = (
                    float(dist.concentration1.detach()),
                    float(dist.concentration0.detach()),
                )
            c = replace(c, unit_sample=sample, fraction=c.lower + (c.upper - c.lower) * sample)
        # PPO still needs entropy on replay. Collection stores just the density.
        if fast_density:
            score, _ = self._score(dist, c, group_context, with_entropy=False)
        else:
            score, _ = self._score(dist, c, group_context)
        return replace(c, old_log_prob=float(score.detach()), behavior_parameters=parameters)

    def _decode_site(
        self, snapshot, site, domain, site_latent, contexts, deterministic, *, rule_decisions, rng=None,
    ):
        groups = {g.group_id: g for g in snapshot.groups_for(site)}
        order = tuple(domain.group_order)
        if getattr(self, "fixed_allocation_modes", None) is not None:
            order = tuple(key for key in order if not groups[key].retired_pending_service)
        policy_order = tuple(key for key in order if key in contexts)
        state = self.memory.start([contexts[key] for key in policy_order], site_latent)
        choose, extend = self._choose, self.memory.extend
        graphs = self._decision_graphs
        if (
            self.bounded_inference
            and graphs is not None
            and graphs.inference is not None
            and not self.training
            and not deterministic
            and rng is not None
        ):
            choose, extend = graphs.choose, graphs.extend
        modes, fractions, log_probs, choices = {}, {}, {}, []
        skip_tail = (
            self.pack_action_draws
            and type(self) is JointActor
            and type(self.memory) is PrefixMemory
            and site_latent.is_cuda
            and not deterministic
        )
        last_power = None
        for key in order:
            group = groups[key]
            vocabulary = self.group_modes[group.group_type]
            if key in rule_decisions:
                mode = rule_decisions[key].mode
                domain.select_mode(key, mode)
                modes[key] = vocabulary.index(mode)
                log_probs[key] = 0.0
                continue
            preselected = key in domain.fixed_modes
            if preselected:
                allowed = (domain.fixed_modes[key],)
            elif self.independent:
                allowed = domain.equipment_modes(key)
            else:
                allowed = domain.admissible_modes(key)
            indices = tuple(i for i, name in enumerate(vocabulary) if name in allowed)
            if not indices:
                raise ValueError(f"No registered admissible mode for {key}: {allowed}")
            margins = (None, None) if self.independent else domain.remaining_margin_kw(key)
            c = Choice(
                key, group.group_type, "mode", indices[0], allowed=indices, margins_kw=margins
            )
            c = choose(c, contexts[key], state, deterministic, rng)
            modes[key] = c.mode
            log_probs[key] = c.old_log_prob
            if not self.independent:
                if not preselected:
                    domain.select_mode(key, vocabulary[c.mode])
                if key == order[-1]:
                    if self.direct_mode_proofs and type(self) is JointActor:
                        # The final mode already fixed and verified the calendar.
                        # Only the two service summaries enter this prefix.
                        levels = domain.protected.values()
                        completion = domain.early.values()
                    else:
                        verified = domain.diagnostics
                        levels = verified["protected_fractions"].values()
                        completion = verified["earliest_completion_seconds"].values()
                    c = replace(
                        c,
                        witness=(
                            1.0,
                            min(levels, default=1.0),
                            max(completion, default=0.0) / 86400.0,
                        ),
                    )
                # Keep the witness and every physical selection. Only a later
                # neural read requires the corresponding prefix token.
                if skip_tail and has_power(vocabulary[c.mode]):
                    last_power = key
                if not skip_tail or key != order[-1] or last_power is not None:
                    state = extend(state, contexts[key], c)
            choices.append(c)
        for key in order:
            group = groups[key]
            vocabulary = self.group_modes[group.group_type]
            idx = modes[key]
            mode = vocabulary[idx]
            if key in rule_decisions:
                value = rule_decisions[key].fraction
                domain.select_fraction(key, value)
                fractions[key] = value
                continue
            value = 0.0 if mode == "IDLE" else 1.0
            if has_power(mode):
                lo, hi = (
                    domain.equipment_fraction_bounds(key, mode)
                    if self.independent
                    else domain.fraction_bounds(key)
                )
                scale = domain.power_scale_kw(key, mode)
                if scale <= 0 and hi > lo:
                    raise ValueError(f"Non-positive physical power range for {key}/{mode}")
                c = Choice(
                    key,
                    group.group_type,
                    "power",
                    idx,
                    lower=lo,
                    upper=hi,
                    scale_kw=scale,
                    fraction=lo,
                    margins_kw=(None, None)
                    if self.independent
                    else domain.remaining_margin_kw(key),
                )
                c = choose(c, contexts[key], state, deterministic, rng)
                value = c.fraction
                log_probs[key] += c.old_log_prob
                choices.append(c)
                if not self.independent and (not skip_tail or key != last_power):
                    state = extend(state, contexts[key], c)
            elif any(has_power(name) for name in vocabulary):
                choices.append(Choice(key, group.group_type, "inapplicable", idx))
            if not self.independent:
                domain.select_fraction(key, value)
            fractions[key] = value
        bundle = LocalActionBundle(
            site,
            tuple(
                ActionDecision(
                    key,
                    self.group_modes[groups[key].group_type][modes[key]],
                    fractions[key],
                    modes[key],
                    log_probs[key],
                )
                for key in order
            ),
        )
        final = domain.reconcile(bundle) if self.independent else bundle
        return bundle, final, SiteTrace(policy_order, tuple(choices)), domain.diagnostics

    def _site_reservation(self, snapshot, site, budget, supervised, rule_decisions):
        reservation = SiteReservation
        if self.direct_mode_proofs and type(self) is JointActor:
            from algorithms.ti_marl.experiments.actor_reservation import (
                CalendarReservation,
                DecisionReservation,
            )

            reservation = CalendarReservation if self.calendar_checks else DecisionReservation
        # LinearModel now maintains the live bounds itself. Older timing
        # trials retain their separate copy and its original cost.
        if self.reuse_verification_inputs and not self.assemble_actions and type(self) is JointActor:
            from algorithms.ti_marl.experiments.reservation_checks import ActorReservation

            reservation = ActorReservation
        return reservation.from_snapshot(
            snapshot,
            site,
            step_seconds=self.step_seconds,
            order_seed=self.order_seed,
            tolerance_soc=self.tolerance_soc,
            departure_margin_seconds=self.departure_margin_seconds,
            reserve_programmes_in_certified_window=self.reserve_programmes_in_certified_window,
            budget_seconds=budget,
            rolling_service_reserve=self.rolling_service_reserve,
            shared_ev_charge_margin=self.shared_ev_charge_margin,
            allow_partial_forecast_horizon=supervised or self.reserve_programmes_in_certified_window,
            charging_rule_decisions=rule_decisions,
        )

    def verify_charging_dispatch(self, snapshot, bundle, rule_decisions, prior, budget):
        """Check the rule's response to the selected EV requests before dispatch."""
        domain = self._site_reservation(snapshot, bundle.agent_id, budget, False, rule_decisions)
        for key, fraction in prior["protected_fractions"].items():
            if domain.protected.get(key, 0.0) + 1e-8 < fraction:
                raise ReservationInfeasible(f"{key}: Local RBC response reduced protected service")
        requests = {}
        for decision in bundle.decisions:
            key, mode = decision.group_id, decision.mode
            scale = domain.power_scale_kw(key, mode) if has_power(mode) else 0.0
            requests[key] = mode, decision.fraction * scale
        domain.check_request(requests)
        return domain.diagnostics

    def forward(
        self, snapshot: InterfaceSnapshot, *, deterministic: bool = False,
        decision_deadline=None, rule_decisions=None, audit_witnesses=None,
    ):
        if self.charger_only and rule_decisions is None:
            raise RuntimeError("The charger-only policy requires Local RBC dispatch")
        supervised = self.reservation_failure == "verified_fallback"
        if decision_deadline is None:
            decision_deadline = monotonic() + 10.0

        def decide(site):
            latent, groups = contexts[site]
            return self._construct_site(
                snapshot, site, latent, groups, deterministic, decision_deadline, supervised,
                None if rule_decisions is None else rule_decisions[site],
                np.random.default_rng(seeds[site]) if site in seeds else None,
                collect_witness=audit_witnesses is not None,
            )

        try:
            contexts = self._contexts(snapshot)
            seeds = {}
            if not deterministic and len(contexts) > 1:
                draws = torch.randint(0, 2**63 - 1, (len(contexts),), device="cpu").tolist()
                seeds = dict(zip(sorted(contexts), draws, strict=True))
            pool = None
            if (
                self.action_cuda and type(self) is JointActor and type(self.memory) is PrefixMemory
                and seeds and self.domain_context.weight.is_cuda and not self.training
                and not torch.is_grad_enabled()
            ):
                from algorithms.ti_marl.experiments.decision_graphs import DecisionGraphs

                if self._decision_graphs is None:
                    self._decision_graphs = DecisionGraphs(self)
                self._decision_graphs.prepare()
                if self.assemble_actions:
                    pool = self._decision_graphs.site_pool(len(contexts))
            if pool is None:
                results = dispatch_sites(contexts, decide)
            elif self._decision_graphs.inference is not None:
                results = dispatch_sites(
                    contexts, decide, pool=pool, serve=self._decision_graphs.inference.serve
                )
                self._decision_graphs.inference = None
            else:
                results = dispatch_sites(contexts, decide, pool=pool)
        except BaseException:
            self.release_decision_graphs()
            raise
        if audit_witnesses is not None:
            for site, row in zip(contexts, results, strict=True):
                if row[4] is not None:
                    audit_witnesses[site] = row[4]
        return JointEvaluation(
            tuple(row[0] for row in results), tuple(row[1] for row in results),
            {site: row[2] for site, row in zip(contexts, results)},
            {site: row[3] for site, row in zip(contexts, results)},
        )

    def release_decision_graphs(self):
        graphs = self._decision_graphs
        if graphs is not None:
            try:
                # A sibling site may still need the same plans while the
                # pool drains after an exception in another worker.
                graphs.close()
            finally:
                self._decision_graphs = None

    @torch.no_grad()
    def _construct_site(
        self, snapshot, site, latent, contexts, deterministic, decision_deadline, supervised,
        rule_decisions, rng, *, collect_witness=False,
    ):
        site_rule = rule_decisions or {}
        site_started = monotonic()
        domain = None
        try:
            budget = min(5.0, decision_deadline - site_started)
            if budget <= 0.0:
                raise ReservationUnavailable("Complete decision time budget expired")
            if self.fixed_allocation_modes is not None:
                domain = fixed_allocation_domain(
                    snapshot, site, self.fixed_allocation_modes,
                    tolerance_soc=self.tolerance_soc,
                    reserve_programmes=self.reserve_programmes_in_certified_window,
                    budget=budget,
                )
            else:
                domain = self._site_reservation(
                    snapshot, site, budget, supervised,
                    rule_decisions,
                )
            proposal, verified, trace, diagnostics = self._decode_site(
                snapshot, site, domain, latent, contexts, deterministic, rule_decisions=site_rule, rng=rng,
            )
            if monotonic() > min(site_started + 5.0, decision_deadline):
                raise ReservationUnavailable("Decision time budget expired")
        except ReservationUnavailable as error:
            proposal = LocalActionBundle(site, tuple(site_rule.values()))
            order = (
                tuple(sorted(self.fixed_allocation_modes))
                if self.fixed_allocation_modes is not None
                else tuple(
                    key for key in group_order_for(snapshot, site, self.order_seed)
                    if key in contexts
                )
            )
            fallback = None
            reason = str(error)
            if supervised and domain is not None and monotonic() < decision_deadline:
                try:
                    candidate = domain.verified_fallback(site)
                    if monotonic() <= decision_deadline:
                        fallback = candidate
                except ReservationUnavailable as fallback_error:
                    reason = str(fallback_error)
            if fallback is None:
                verified = proposal
                trace = SiteTrace(order, (), unresolved=True)
                diagnostics = {
                    "no_action": True,
                    "verified": False,
                    "status": "infeasible" if isinstance(error, ReservationInfeasible) else "unresolved",
                    "reason": reason,
                }
            else:
                verified = fallback
                trace = SiteTrace(order, (), supervised=True)
                diagnostics = {"supervised": True, "verified": True, "reason": reason}
        elapsed = monotonic() - site_started
        diagnostics.update(construction_seconds=elapsed, site_budget_reached=elapsed >= 5.0)
        result = proposal, verified, trace, diagnostics
        if collect_witness:
            candidate = None
            if trace.has_policy_decision and diagnostics.get("verified"):
                candidate = domain.witness.copy()
            return (*result, candidate)
        return result

    def replay(
        self, snapshot: InterfaceSnapshot, traces: Mapping[str, SiteTrace], *, include_kl=False,
        prepared=None,
    ):
        """Evaluate only sampled choices using the recorded order, mask and interval."""
        if type(self) is not JointActor:
            # Alternative readouts may change the parameter dtype, sample or score.
            prepared = None
        elif self.batch_replay_validation and include_kl and Categorical._validate_args and Beta._validate_args:
            from algorithms.ti_marl.experiments.replay_validation import ReplayValidation

            checks = ReplayValidation()
            result = self._replay(snapshot, traces, include_kl, checks, prepared)
            if checks.valid():
                return result
            # Replay eagerly for the original first exception. The input
            # iterator has already been consumed and must not be used twice.
            del result, checks
            prepared = None
        return self._replay(snapshot, traces, include_kl, prepared=prepared)

    def _replay(self, snapshot, traces, include_kl, checks=None, prepared=None):
        result = {}
        validate_args = None if checks is None else False
        sites = self._contexts(snapshot)
        plans = {}
        if self._actor_sites is not None and include_kl and checks is not None:
            plans = self._actor_sites.prepare(self, sites, traces, prepared)
        for site, (latent, contexts) in sites.items():
            trace = traces[site]
            # Only a sampled choice reads the actor's prefix. Forced choices
            # before that read still contribute to its context and gradients.
            # Keep the full order in the GRU and leave the critic untouched.
            last_read = _last_replay_read(trace.choices, self.skip_unused_replay_prefixes)
            ordered = [contexts[g] for g in trace.order]
            if site in plans:
                result[site] = self._actor_sites.replay(plans[site], ordered, latent, prepared, checks)
                continue
            state = self.memory.start(ordered, latent) if last_read >= 0 else ()
            scores = []
            for k, choice in enumerate(trace.choices):
                group = contexts[choice.group_id]
                if k > last_read:
                    continue
                token = None
                if prepared is not None and choice.stage != "inapplicable":
                    token, domain, previous_params, unit, indices = next(prepared)
                if choice.sampled:
                    packed_scores = None
                    if prepared is None and checks is None:
                        dist = self._distribution(group, state, choice)
                        score, entropy = self._score(dist, choice, group)
                    elif prepared is None:
                        dist = self._distribution(group, state, choice, validate_args=False)
                        score, entropy = self._score(dist, choice, group, checks=checks)
                    else:
                        allowed = indices[1 : 1 + len(choice.allowed)]
                        sample = indices[0] if choice.stage == "mode" else unit
                        if include_kl and self._head_graphs is not None and checks is not None:
                            context = self._conditioned_context(group, state, choice, domain)
                            packed_scores = self._head_graphs.score(
                                context, choice, allowed, sample,
                                previous_params[:len(choice.behavior_parameters)], checks,
                            )
                            if packed_scores is None:
                                dist = self._choice_distribution(context, choice, allowed, validate_args)
                        else:
                            dist = self._distribution(
                                group, state, choice, domain=domain, allowed=allowed,
                                validate_args=validate_args,
                            )
                        if packed_scores is None and include_kl and self._read_graphs is not None and self._read_graphs.density is not None:
                            packed_scores = self._read_graphs.density.score(
                                dist, sample, previous_params[: len(choice.behavior_parameters)],
                                choice, checks,
                            )
                        if packed_scores is None:
                            score, entropy = self._score(dist, choice, group, sample=sample, checks=checks)
                        else:
                            score, entropy, divergence = packed_scores
                    recorded_score = (k, score, entropy)
                    if packed_scores is not None:
                        recorded_score = (*recorded_score, divergence)
                    elif include_kl:
                        if choice.behavior_parameters:
                            if prepared is not None and previous_params.dtype == score.dtype:
                                parameters = previous_params[: len(choice.behavior_parameters)]
                            else:
                                parameters = score.new_tensor(choice.behavior_parameters)
                            previous = (
                                Categorical(logits=parameters, validate_args=validate_args)
                                if choice.stage == "mode"
                                else Beta(*parameters.unbind(), validate_args=validate_args)
                            )
                            if checks is not None:
                                checks.record(previous)
                            with torch.no_grad():
                                divergence = kl_divergence(previous, dist).clamp_min(0)
                        else:
                            log_ratio = score.detach() - choice.old_log_prob
                            divergence = log_ratio.expm1() - log_ratio
                        recorded_score = (*recorded_score, divergence)
                    scores.append(recorded_score)
                if not self.independent and k < last_read:
                    if token is None:
                        state = self.memory.extend(state, group, choice)
                    else:
                        state = self.memory.extend(state, group, choice, features=token)
            result[site] = scores
        return result


class PrefixCritic(nn.Module):
    """One value head for every prefix, with an independent central encoder."""

    _sequence_graphs = None
    _site_inputs = None
    _site_graphs = None

    def __init__(
        self, type_registry, *, d_model: int, relation_layers: int, centralised: bool = True, operating_bounds: bool = False
    ):
        super().__init__()
        self.encoder = TypedSnapshotEncoder(type_registry, d_model, relation_layers)
        self.forecasts = ForecastEncoder(d_model, operating_bounds=operating_bounds)
        self.connections = ConstraintMessages(d_model, relation_layers)
        types = type_registry["action_group_types"]
        self.group_index = {name: i for i, name in enumerate(sorted(types))}
        self.site_inventory = SiteInventory(self.group_index, d_model)
        self.group_type = nn.Embedding(len(types), d_model)
        self.memory = PrefixMemory(d_model, max(len(data["modes"]) for data in types.values()))
        self.centralised = centralised
        self.site_score = nn.Linear(d_model, 1) if centralised else None
        self.site_query = nn.Linear(d_model * 2 + 3 if centralised else d_model, d_model)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )
        self.community_reward_value = nn.Linear(d_model, 1)
        nn.init.zeros_(self.community_reward_value.weight)
        nn.init.zeros_(self.community_reward_value.bias)
        self.order_seed = 0
        self.fixed_allocation = False
        self.charger_only = False

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for key, value in self.community_reward_value.state_dict().items():
            state_dict.setdefault(prefix + "community_reward_value." + key, torch.zeros_like(value))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @staticmethod
    def _counts(snapshot):
        return [
            log1p(len(snapshot.agent_ids)),
            log1p(len(snapshot.action_groups)),
            log1p(
                sum(
                    max(g.max_charge_power_kw, g.max_discharge_power_kw, g.activation_power_kw)
                    for g in snapshot.action_groups
                )
            ),
        ]

    @staticmethod
    def _part_indices(group, parts, offset):
        return [
            offset + j
            for j, part in enumerate(parts)
            if TypedActor._group_part_relation(group, part) == 0
        ]

    def prefix_values(self, snapshot, traces=None, *, include_community=False, _fit=None):
        if self.fixed_allocation:
            snapshot = fixed_allocation_view(snapshot)
        if self.charger_only:
            snapshot = charging_policy_view(snapshot)
        sites = snapshot.agent_ids
        if not sites:
            return ({}, self.community_reward_value.weight.new_zeros(())) if include_community else {}
        device = next(self.parameters()).device
        requests = [(snapshot, site) for site in sites]
        groups_by_site = [snapshot.groups_for(site) for site in sites]
        local, parts, encoded = self.encoder.forward_many_with_parts(requests, device)
        prepared = None
        if self._site_inputs is not None:
            prepared = self._site_inputs.get(self, snapshot, groups_by_site, parts, local)
        local = local + self.forecasts(snapshot, sites)
        if prepared is None:
            local = local + self.site_inventory(groups_by_site)
        else:
            local = local + self.site_inventory(groups_by_site, prepared=prepared.inventory)
        if self.centralised:
            community = torch.sum(self.site_score(local).softmax(dim=0) * local, dim=0)
            counts = local.new_tensor(self._counts(snapshot)) if prepared is None else prepared.counts
            counts = counts.expand(len(sites), -1)
            queries = self.site_query(
                torch.cat((local, community.expand_as(local), counts), dim=-1)
            )
        else:
            queries = self.site_query(local)
        values, offset = {}, 0
        packed_step = None
        if self._site_graphs is not None and prepared is not None and traces is not None:
            packed_step = self._site_graphs.packed_step(
                self, sites, groups_by_site, prepared.connections, traces, queries
            )
        selected = None
        fitting = _fit is not None and packed_step is not None
        remaining_sites = sites
        if fitting:
            fit_groups = []
            matrices = None
        if prepared is not None and prepared.disjoint is not None:
            picks, counts = prepared.disjoint
            rows = encoded[picks]
            if fitting and self._site_inputs.group_graphs is not None:
                matrix = self._site_graphs.typed
                captured = self._site_inputs.group_graphs.prepare(
                    self, rows, counts, groups_by_site, matrix=matrix
                )
                if captured is not None:
                    if matrix:
                        matrices = (captured, queries)
                        fit_groups = captured.detach().split(tuple(map(len, groups_by_site)))
                    else:
                        fit_groups = captured
                    remaining_sites = ()
            elif (
                not torch.is_grad_enabled()
                and traces is not None
                and self._site_graphs is not None
                and self._site_inputs.group_graphs is not None
            ):
                fixed = self._site_graphs.fixed_values(
                    self,
                    sites,
                    groups_by_site,
                    prepared.connections,
                    traces,
                    queries,
                    self._site_inputs.group_graphs,
                    rows,
                    counts,
                )
                if fixed is not None:
                    values = fixed
                    remaining_sites = ()
            if remaining_sites:
                selected = iter(rows.split(counts))
        for i, site in enumerate(remaining_sites):
            groups = groups_by_site[i]
            context = {}
            for k, g in enumerate(groups):
                indices = (
                    self._part_indices(g, parts[i], offset)
                    if prepared is None else prepared.indices[i][k]
                )
                # Keep independent selections. Reusing an unbound row can
                # regroup gradient additions when several groups share a type.
                token = self.group_type.weight[self.group_index[g.group_type]]
                if selected is not None:
                    rows = next(selected)
                    if len(rows):
                        token = token + rows.mean(0)
                elif len(indices):
                    token = token + encoded[indices].mean(0)
                context[g.group_id] = token
            offset += len(parts[i])
            if fitting:
                fit_groups.append(torch.stack(tuple(context.values())))
                continue
            if self._site_graphs is not None and prepared is not None and traces is not None:
                result = self._site_graphs.values(
                    self, context, prepared.connections[i], traces[site], queries, i, packed_step
                )
                if result is not None:
                    values[site] = result
                    continue
            if prepared is None:
                limits = [limit for limit in snapshot.constraints if limit.owner_agent_id == site]
                context = self.connections(context, limits)
            else:
                context = self.connections(context, (), prepared=prepared.connections[i])
            trace = (
                traces[site]
                if traces is not None
                else SiteTrace(
                    tuple(sorted(context))
                    if self.fixed_allocation
                    else group_order_for(snapshot, site, self.order_seed),
                    (),
                )
            )
            state = self.memory.start([context[key] for key in trace.order], queries[i])
            if self._sequence_graphs is not None and self._sequence_graphs.accepts(self, trace):
                values[site] = self._sequence_graphs.values(self, state, context, trace, queries[i])
                continue
            states = [self.memory.read(state, queries[i])]
            prefix_indices = [0]
            for choice in trace.choices:
                if choice.stage != "inapplicable":
                    state = self.memory.extend(state, context[choice.group_id], choice)
                    states.append(self.memory.read(state, queries[i]))
                # An inapplicable stage must receive exactly zero prefix credit.
                prefix_indices.append(len(states) - 1)
            prefix_values = self.value_head(torch.stack(states)).squeeze(-1)
            values[site] = prefix_values[prefix_indices]
        if fitting:
            values = _fit.evaluate(sites, fit_groups, prepared.connections, packed_step, matrices)
        if include_community:
            base_context = community if self.centralised else local.mean(dim=0)
            return values, self.community_reward_value(base_context).squeeze(-1)
        return values

    def forward(self, snapshot):
        return {key: value[0] for key, value in self.prefix_values(snapshot).items()}
