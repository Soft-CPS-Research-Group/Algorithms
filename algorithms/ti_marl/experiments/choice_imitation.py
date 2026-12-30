"""Experimental, supervised loss on a V5 actor's own admissible choice traces.

The producer must project the demonstration through the student's reservation
and record that exact prefix, including forced choices. These labels are never
on-policy transitions. Neither a simulator nor a teacher is called here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Set
from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.distributions import Beta, Categorical
from torch.nn import functional as F

from algorithms.ti_marl.contracts.models import ActionDecision, InterfaceSnapshot, LocalActionBundle
from algorithms.ti_marl.policy.joint import Choice, JointActor, PrefixMemory, SiteTrace, has_power

Head = tuple[str, str]  # group type, stage
Label = tuple[str, str, str]  # site, group id, stage
HEADS = tuple(
    (kind, stage) for kind in ("ev_session", "stationary_storage") for stage in ("mode", "power")
)


@dataclass(frozen=True)
class ImitationLoss:
    """Means for populated heads, counts including zeros. An empty batch has no loss."""

    means: dict[Head, Tensor]
    counts: dict[Head, int]

    def balanced_mean(self) -> Tensor | None:
        if not self.means:
            return None
        return torch.stack(list(self.means.values())).mean()


def _validate(actor: JointActor, snapshot: InterfaceSnapshot, site: str, trace: SiteTrace) -> None:
    """Reject malformed traces. Physical feasibility belongs to the upstream constructor."""
    kinds = {group.group_id: group.group_type for group in snapshot.groups_for(site)}
    if len(set(trace.order)) != len(trace.order) or not set(trace.order) <= kinds.keys():
        raise ValueError(f"Unknown or duplicate group in {site} demonstration")
    modes = trace.choices[: len(trace.order)]
    powers = trace.choices[len(trace.order) :]
    if tuple(c.group_id for c in modes) != trace.order:
        raise ValueError(f"Incomplete or unordered mode prefix for {site}")
    expected = []
    for choice in modes:
        kind = kinds[choice.group_id]
        vocabulary = actor.group_modes[kind]
        if (
            choice.stage != "mode"
            or choice.group_type != kind
            or choice.mode not in choice.allowed
            or len(set(choice.allowed)) != len(choice.allowed)
            or not all(0 <= i < len(vocabulary) for i in choice.allowed)
        ):
            raise ValueError(f"Invalid demonstration mode or mask for {choice.group_id}")
        if any(has_power(name) for name in vocabulary):
            stage = "power" if has_power(vocabulary[choice.mode]) else "inapplicable"
            expected.append((choice.group_id, kind, choice.mode, stage))
    if [(c.group_id, c.group_type, c.mode, c.stage) for c in powers] != expected:
        raise ValueError(f"Power stages do not match the recorded prefix for {site}")
    for c in powers:
        if c.stage == "power" and not (
            0 <= c.lower <= c.fraction <= c.upper <= 1
            and math.isfinite(c.scale_kw)
            and c.scale_kw >= 0
            and (not c.sampled or c.scale_kw > 0)
        ):
            raise ValueError(f"Invalid demonstrated power or interval for {c.group_id}")


@dataclass(frozen=True)
class _TeacherChoices:
    """Pass demonstrated choices to the native site decoder, without patching the actor."""

    group_modes: Mapping[str, tuple[str, ...]]
    memory: PrefixMemory
    decisions: Mapping[str, ActionDecision]
    independent = False
    fixed_allocation_modes = None

    def _choose(self, c: Choice, group_context, state, deterministic, rng=None) -> Choice:
        target = self.decisions[c.group_id]
        if c.stage == "mode":
            i = target.mode_index
            if i not in c.allowed or self.group_modes[c.group_type][i] != target.mode:
                raise ValueError(f"Inadmissible demonstrated mode for {c.group_id}")
            if not has_power(target.mode) and target.fraction != float(target.mode != "IDLE"):
                raise ValueError(f"Inconsistent demonstrated fraction for {c.group_id}")
            return replace(c, mode=i)
        if c.stage != "power" or not c.lower <= target.fraction <= c.upper:
            raise ValueError(f"Power outside the V5 interval for {c.group_id}")
        u = (target.fraction - c.lower) / (c.upper - c.lower) if c.sampled else 0.0
        return replace(c, fraction=target.fraction, unit_sample=u)


@torch.no_grad()
def demonstration_trace(
    actor: JointActor,
    snapshot: InterfaceSnapshot,
    bundle: LocalActionBundle,
) -> SiteTrace:
    """Reconstruct one complete local demonstration under the current V5 settings.

    Provide the original typed dispatch, including intervention flags, and the
    same causal snapshot and order seed. Invalid prefixes or reservation failures
    propagate to the caller. No repairs, fallback or sampling are performed.
    The returned trace carries no behaviour density and must never enter PPO.
    """
    if (
        actor.variant != "V5-Choice-Critic"
        or actor.fixed_allocation_modes is not None
        or actor.charger_only
    ):
        raise ValueError("Demonstration reconstruction requires the standard V5-Choice-Critic")
    if bundle.interventions:
        raise ValueError("Interventions and fallback are not demonstrations")
    site = bundle.agent_id
    if site not in snapshot.agent_ids:
        raise ValueError("Unknown demonstration site")
    decisions = {d.group_id: d for d in bundle.decisions}
    latent, contexts = actor._contexts(snapshot)[site]
    if len(decisions) != len(bundle.decisions) or decisions.keys() != contexts.keys():
        raise ValueError(f"Expected one decision for each group at {site}")
    domain = actor._site_reservation(
        snapshot,
        site,
        budget=5.0,
        supervised=actor.reservation_failure == "verified_fallback",
        rule_decisions=None,
    )
    decoder = _TeacherChoices(actor.group_modes, actor.memory, decisions)
    _, _, trace, _ = JointActor._decode_site(
        decoder, snapshot, site, domain, latent, contexts, True, rule_decisions={}
    )
    _validate(actor, snapshot, site, trace)
    return trace


def choice_imitation_loss(
    actor: JointActor,
    snapshot: InterfaceSnapshot,
    demonstrations: Mapping[str, SiteTrace],
    *,
    labels: Set[Label] | None = None,
    targets: Mapping[Label, int | float] | None = None,
    huber_delta: float = 0.1,
) -> ImitationLoss:
    """Score only free EV and battery decisions. No actor, optimizer or RNG updates.

    Missing sites have no labels. To supervise only part of a trace pass a set
    of (site, group_id, stage) labels, keeping the complete prefix in the trace.
    Explicit targets supervise visited prefixes without rewriting the actor
    history. Only mapped stages are scored when targets are present.
    A power label is conditioned on its demonstrated mode. The error is measured
    in kW divided by the current port rating, so narrower domains carry less
    physical error. The Huber threshold uses those same units.
    """
    if actor.variant != "V5-Choice-Critic":
        raise ValueError("This experiment requires a V5-Choice-Critic actor")
    if not math.isfinite(huber_delta) or huber_delta <= 0:
        raise ValueError("huber_delta must be finite and positive")
    if set(demonstrations) - set(snapshot.agent_ids):
        raise ValueError("Unknown demonstration site")
    terms: dict[Head, list[Tensor]] = {head: [] for head in HEADS}
    # Follow JointActor.replay up to the distribution. Its PPO density cannot
    # score endpoint targets, and clamping them would bias demonstrated power.
    for site, (latent, contexts) in actor._contexts(snapshot).items():
        trace = demonstrations.get(site)
        if trace is None or not trace.has_policy_decision or not trace.choices:
            continue
        _validate(actor, snapshot, site, trace)
        if set(trace.order) != contexts.keys():
            raise ValueError(f"Incomplete group context for {site}")
        state = actor.memory.start([contexts[g] for g in trace.order], latent)
        for choice in trace.choices:
            group = contexts[choice.group_id]
            head = (choice.group_type, choice.stage)
            key = (site, choice.group_id, choice.stage)
            labeled = (labels is None or key in labels) and (targets is None or key in targets)
            if choice.sampled and head in terms and labeled:
                dist = actor._distribution(group, state, choice)
                if choice.stage == "mode":
                    if not isinstance(dist, Categorical):
                        raise ValueError("Expected masked categorical mode")
                    index = choice.allowed.index(choice.mode if targets is None else targets[key])
                    loss = -dist.log_prob(group.new_tensor(index, dtype=torch.long))
                else:
                    if not isinstance(dist, Beta):
                        raise ValueError("Expected continuous Beta power head")
                    # Both quantities equal physical power magnitude / scale_kw.
                    mean = choice.lower + (choice.upper - choice.lower) * dist.mean
                    fraction = choice.fraction if targets is None else targets[key]
                    if not choice.lower <= fraction <= choice.upper:
                        raise ValueError("Power target outside the visited interval")
                    target = mean.new_tensor(fraction)
                    loss = F.huber_loss(mean, target, delta=huber_delta)
                terms[head].append(loss)
            state = actor.memory.extend(state, group, choice)
    return ImitationLoss(
        means={h: torch.stack(v).mean() for h, v in terms.items() if v},
        counts={h: len(v) for h, v in terms.items()},
    )
