"""Evaluate the local teacher directly, with deterministic control V5 on abstention.

A separate reference, never a learned policy. Every rule choice and every
fallback is conditioned on the prefix actually executed in this reference,
including the native feasibility masks and witness. No precomputed actor
dispatch survives a change in prefix. This is not a deployment adapter.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import torch

from algorithms.ti_marl.experiments.choice_imitation import HEADS
from algorithms.ti_marl.experiments.teacher_pretrain import teacher_targets, weights_sha256
from algorithms.ti_marl.policy.joint import JointActor, SiteTrace


class _ReferenceSite:
    """One instance per site decision. Parallel sites share no mutable prefix."""

    independent = False

    def __init__(self, actor, snapshot, site):
        self.actor, self.snapshot, self.site = actor, snapshot, site
        self.group_modes, self.memory = actor.group_modes, actor.memory
        self.prefix = []
        self.counts = Counter()

    def _choose(self, c, group_context, state, deterministic, rng=None):
        target = None
        if c.sampled and (c.group_type, c.stage) in HEADS:
            # Only the visited choices and the current support are known.
            # teacher_targets never reads the current fraction for its own label.
            trace = SiteTrace((), (*self.prefix, c))
            labels, *_ = teacher_targets(self.actor, self.snapshot, {self.site: trace})
            target = labels.get((self.site, c.group_id, c.stage))
        if target is None:
            selected = self.actor._choose(c, group_context, state, True)
            source = "control" if c.sampled else "forced"
        elif c.stage == "mode":
            selected = replace(c, mode=target)
            source = "teacher"
        else:
            selected = replace(
                c, fraction=target, unit_sample=(target - c.lower) / (c.upper - c.lower)
            )
            source = "teacher"
        self.counts[f"{source}_{c.group_type}_{c.stage}"] += 1
        self.prefix.append(selected)
        return selected


class _Reference:
    def __init__(self, agent):
        self.agent = agent
        self.actor = agent.actor
        self._forward = self.actor.forward
        self._load = agent.learner.load_state_dict
        self._start = agent.on_episode_start
        self._policy = agent._operating_policy_state
        self.actor_sha256 = None
        self.counts = Counter()

    def load(self, state, *, restore_optimizers, restore_rollout):
        self.actor_sha256 = None
        if self.agent.checkpoint_training_step != 1631 or "teacher_pretrain" in state:
            raise ValueError("Reference requires a V5 control checkpoint at step 1631")
        self._load(state, restore_optimizers=False, restore_rollout=False)
        self.actor_sha256 = weights_sha256(self.actor.state_dict())

    def policy_state(self):
        settings, weights = self._policy()
        return {**settings, "teacher_reference": "local_price_service_v1_control_1631"}, weights

    def start(self, *, episode, training):
        if training:
            raise RuntimeError("The teacher reference is evaluation only")
        for name in self.counts:
            self.agent._latest_diagnostics.pop(f"TI_MARL/teacher_reference_{name}", None)
        self.counts.clear()
        self._start(episode=episode, training=False)

    @staticmethod
    def update(*args, **kwargs):
        raise RuntimeError("The teacher reference is evaluation only")

    @torch.no_grad()
    def forward(
        self, snapshot, *, deterministic=False, decision_deadline=None, rule_decisions=None
    ):
        if not self.actor_sha256 or self.agent.checkpoint_training_step != 1631:
            raise RuntimeError("Load a V5 control checkpoint at step 1631 before evaluation")
        if (
            not deterministic
            or self.actor.training
            or self.agent._current_episode_is_training
            or self.actor.step_seconds != 900
            or rule_decisions is not None
        ):
            raise RuntimeError(
                "Expected deterministic quarter-hour evaluation of the teacher reference"
            )
        result = self._forward(snapshot, deterministic=True, decision_deadline=decision_deadline)
        for site, data in result.diagnostics.items():
            if result.traces[site].has_policy_decision:
                self.counts.update(data["teacher_reference"])
            else:
                self.counts["reservation_fallback_or_unresolved"] += 1
        self.agent._latest_diagnostics.update(
            {
                f"TI_MARL/teacher_reference_{name}": float(count)
                for name, count in self.counts.items()
            }
        )
        return result

    def decode(
        self,
        snapshot,
        site,
        domain,
        site_latent,
        contexts,
        deterministic,
        *,
        rule_decisions,
        rng=None,
    ):
        decoder = _ReferenceSite(self.actor, snapshot, site)
        proposal, final, trace, diag = JointActor._decode_site(
            decoder, snapshot, site, domain, site_latent, contexts, True, rule_decisions={}
        )
        return proposal, final, trace, {**diag, "teacher_reference": dict(decoder.counts)}


def install_reference(agent):
    """Install on this development agent only, before standard checkpoint loading."""
    actor = agent.actor
    if (
        actor.variant != "V5-Choice-Critic"
        or actor.charger_only
        or actor.fixed_allocation_modes is not None
        or agent.behavior_cloning is not None
        or hasattr(agent, "teacher_pretrain")
        or hasattr(agent, "teacher_reference")
        or hasattr(agent, "checkpoint_training_step")
    ):
        raise ValueError("Install once before loading the standard V5 control checkpoint")
    agent.teacher_reference = ref = _Reference(agent)
    # Preserve the control actor's CUDA kernel selection. Inference is
    # under no_grad and both training entry points are blocked instead.
    actor.eval()
    agent.critic.eval().requires_grad_(False)
    actor._decode_site = ref.decode
    actor.forward = ref.forward
    agent._operating_policy_state = ref.policy_state
    agent.update = ref.update
    agent.on_episode_start = ref.start
    agent.learner.load_state_dict = ref.load
    return ref
