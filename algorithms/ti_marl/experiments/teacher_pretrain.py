"""Development only. Partial price/service teacher on the actor's visited V5 prefixes.

The actor acts throughout. No demonstration, trajectory or return enters PPO.
The teacher abstains on missing data, infeasible suggestions and unsupported
choices. It never uses realised future observations, rewards or other sites.
This is a local heuristic, not the full rule comparator or a deployed constraint.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from statistics import median

import torch

from algorithms.ti_marl.experiments.choice_imitation import HEADS, choice_imitation_loss
from algorithms.ti_marl.runtime.forecasts import MISSING, PUBLISHED, policy_forecast_series
from algorithms.ti_marl.runtime.reservation_inputs import physical_reading


def weights_sha256(state):
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _market(snapshot, site):
    curves = [c for c in getattr(snapshot, "outlooks", ()) if c.site == site]
    if len(curves) != 1:
        return None
    curve = curves[0]
    for stamp in (curve.issued_at_seconds, curve.received_at_seconds):
        if stamp is not None and not stamp <= snapshot.clock_seconds:
            return None
    values, quality = policy_forecast_series(curve)
    if len(values) != 3 or len(quality) != 3:
        return None
    prices = []
    for price, mask in zip(values[0], quality[0]):
        if mask != PUBLISHED or not math.isfinite(price):
            break
        prices.append(price)
    if len(prices) < 2:
        return None
    for series, mask in zip(values[1:], quality[1:]):
        if not len(series) or not len(mask) or mask[0] == MISSING or not 0 <= series[0] < math.inf:
            return None
    return prices, float(values[2][0] - values[1][0])


def _advice(group, readings, prices, surplus):
    """Desired mode and grid kW before projection onto the current V5 support."""
    if (
        not group.enabled
        or group.output_unconfirmed
        or group.retired_pending_service
        or group.fallback_reason
        or group.forced_mode
        or group.forced_fraction is not None
    ):
        return None
    if not all(map(math.isfinite, readings.values())):
        return None
    eta = dict(group.reservation_profile).get("battery_efficiency", 0)
    if not 0 < eta <= 1:
        return None
    now = prices[0]
    if group.group_type == "stationary_storage":
        soc = readings.get("electrical_storage_soc_ratio", readings.get("soc"))
        if soc is None or not 0 <= soc <= 1:
            return None
        reference = median(prices[1:])
        if surplus > 0 and soc < 1:
            return "CHARGE_STATIONARY", surplus
        if surplus < 0 and now * eta > reference and now > 0 and soc > 0:
            return "DISCHARGE_STATIONARY", -surplus
        if now < reference * eta and soc < 1 and group.max_charge_power_kw > 0:
            return "CHARGE_STATIONARY", group.max_charge_power_kw
        return "IDLE", 0.0
    if group.group_type != "ev_session" or readings.get("connected_state") != 1:
        return None
    soc = readings.get("connected_ev_soc", -1)
    target = readings.get("connected_ev_required_soc_departure", -1)
    capacity = readings.get("connected_ev_battery_capacity_kwh", 0)
    hours = readings.get("hours_until_departure", 0)
    charger = readings.get(
        "charge_efficiency_at_max_ratio", readings.get("charger_efficiency_ratio", 0)
    )
    rating = group.max_charge_power_kw
    if not (
        0 <= soc <= 1 and 0 <= target <= 1 and 0 < charger <= 1 and min(capacity, hours, rating) > 0
    ):
        return None
    if soc >= target:
        return "IDLE", 0.0
    need = (target - soc) * capacity / (charger * math.sqrt(eta))
    slots = math.ceil(4 * hours)
    urgent = need > max(0, hours - 0.25) * rating
    cheap = sum(p < now for p in prices[1:slots]) < math.ceil(4 * need / rating)
    if urgent or cheap:
        return "CHARGE_EV", min(rating, need * 4)
    if surplus > 0:
        return "CHARGE_EV", min(surplus, need * 4, rating)
    return "IDLE", 0.0


def teacher_targets(actor, snapshot, traces):
    targets, eligible, labels, modes = {}, Counter(), Counter(), Counter()
    for site, trace in traces.items():
        if not trace.has_policy_decision:
            continue
        market = _market(snapshot, site)
        groups = {g.group_id: g for g in snapshot.groups_for(site)}
        readings = {}
        for part in snapshot.parts_for(site):
            if (
                part.policy_input
                and part.scope == "local"
                and part.owner_agent_id == site
                and part.use not in ("trace_only", "excluded")
                and physical_reading(part)
            ):
                values = readings.setdefault(part.sensor_id, {})
                if part.observation_id in values:
                    values[part.observation_id] = float("nan")
                else:
                    values[part.observation_id] = float(part.values[0])
        surplus = market[1] if market else 0.0
        for c in trace.choices:
            if (c.group_type, c.stage) not in HEADS:
                continue
            group = groups[c.group_id]
            head = f"{c.group_type}.{c.stage}"
            names = actor.group_modes[c.group_type]
            advice = (
                _advice(group, readings.get(group.module_id, {}), market[0], surplus)
                if c.sampled and market
                else None
            )
            if c.stage == "power":
                surplus += (
                    c.scale_kw * c.fraction * (-1 if names[c.mode].startswith("CHARGE") else 1)
                )
            if not c.sampled:
                continue
            eligible[head] += 1
            if advice is None:
                continue
            mode, kw = advice
            key = site, c.group_id, c.stage
            if c.stage == "mode" and mode in names and names.index(mode) in c.allowed:
                targets[key] = names.index(mode)
                modes[f"{c.group_type}.{mode}"] += 1
            elif c.stage == "power" and names[c.mode] == mode and c.scale_kw > 0:
                targets[key] = max(c.lower, min(c.upper, kw / c.scale_kw))
            else:
                continue
            labels[head] += 1
    return targets, eligible, labels, modes


class TeacherPretrain:
    """One online supervised pass. Checkpoints export the actor, never the BC Adam."""

    def __init__(self, agent):
        self.agent = agent
        learner = agent.learner
        self.original_end = agent.on_episode_end
        self.original_state = learner.state_dict
        self.optimizer = torch.optim.Adam(
            agent.actor.parameters(), lr=learner.actor_optimizer.param_groups[0]["lr"]
        )
        self.steps = self.labelled_steps = self.updates = self.batch = 0
        self.episodes = []
        self.episode_labelled_steps = []
        self.labels = Counter({".".join(h): 0 for h in HEADS})
        self.eligible = self.labels.copy()
        self.modes = Counter()
        self.digest = hashlib.sha256()
        self.initial = {}
        self._check()

    def _check(self):
        agent = self.agent
        learner = agent.learner
        manager = getattr(agent, "manager", None)
        if (
            agent.actor.variant != "V5-Choice-Critic"
            or agent.actor.step_seconds != 900
            or agent.behavior_cloning is not None
            or len(learner.rollout)
            or learner.actor_optimizer.state
            or learner.critic_optimizer.state
            or (manager is not None and manager.phase != "local")
        ):
            raise RuntimeError("Expected local V5, quarter-hour steps and pristine PPO state")

    def accumulate(self, snapshot, traces):
        self._check()
        if not self.steps:
            for name in ("actor", "critic"):
                self.initial[name + "_initial_sha256"] = weights_sha256(
                    getattr(self.agent, name).state_dict()
                )
        actor = self.agent.actor
        targets, eligible, labels, modes = teacher_targets(actor, snapshot, traces)
        self.steps += 1
        self.eligible.update(eligible)
        self.labels.update(labels)
        self.modes.update(modes)
        self.digest.update(json.dumps(sorted(targets.items()), allow_nan=False).encode())
        if not targets:
            return
        # cuDNN recurrent kernels require training mode for the replay graph.
        was_training = actor.training
        try:
            actor.train()
            result = choice_imitation_loss(actor, snapshot, traces, targets=targets)
        finally:
            actor.train(was_training)
        if any(result.counts[h] != labels[".".join(h)] for h in HEADS):
            raise RuntimeError("Inconsistent supervised choice count")
        # Huber / delta has a unit linear slope, comparable to mode CE.
        loss = torch.stack(
            [x if stage == "mode" else x / 0.1 for (_, stage), x in result.means.items()]
        ).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite teacher loss")
        loss.backward()
        self.agent._latest_training_metrics["TI_MARL/teacher_loss"] = float(loss.detach())
        self.batch += 1
        self.labelled_steps += 1

    def flush(self):
        if not self.batch:
            return
        self._check()
        for parameter in self.agent.actor.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(self.batch)
        torch.nn.utils.clip_grad_norm_(
            self.agent.actor.parameters(), self.agent.learner.max_grad_norm, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.updates += 1
        self.batch = 0

    def update(
        self, observations, actions, rewards, next_observations, terminated, truncated, **kwargs
    ):
        from algorithms.ti_marl.agent import TypedController

        a = self.agent
        if not a._current_episode_is_training or a._next_snapshot is None or a._pending is None:
            raise RuntimeError("Expected complete training transition")
        self._check()
        current, traces = a._pending["snapshot"], a._pending["prefix_traces"]
        if a.manager is not None:
            a._advance_manager(rewards, training=True, terminated=terminated, truncated=truncated)
        if a.reward_profile != "environment":
            a._real_reward(current, rewards)
        TypedController.observe_transition(
            a, observations, actions, rewards, next_observations, terminated, truncated
        )
        self.accumulate(current, traces)
        if self.batch >= a.learner.minibatch_steps or terminated or truncated:
            self.flush()
        a._latest_training_metrics.update(
            {
                "TI_MARL/teacher_updates": float(self.updates),
                "TI_MARL/teacher_labelled_steps": float(self.labelled_steps),
            }
        )

    def end(self, *, episode, training):
        if training:
            self._check()
            self.flush()
            self.episodes.append(self.steps - sum(self.episodes))
            self.episode_labelled_steps.append(
                self.labelled_steps - sum(self.episode_labelled_steps)
            )
            if not self.episode_labelled_steps[-1]:
                raise RuntimeError("No causal teacher labels available")
        return self.original_end(episode=episode, training=training)

    def state_dict(self):
        self._check()
        proof = dict(
            version=1,
            seed=self.agent.seed,
            steps=self.steps,
            labelled_steps=self.labelled_steps,
            updates=self.updates,
            episodes=list(self.episodes),
            episode_labelled_steps=list(self.episode_labelled_steps),
            labels=dict(self.labels),
            eligible=dict(self.eligible),
            modes=dict(self.modes),
            target_sha256=self.digest.hexdigest(),
            actor_sha256=weights_sha256(self.agent.actor.state_dict()),
            critic_sha256=weights_sha256(self.agent.critic.state_dict()),
            **self.initial,
        )
        return {**self.original_state(), "teacher_pretrain": proof}


def install_teacher(agent):
    """Call once at controller construction, only in the isolated BC experiment."""
    if hasattr(agent, "teacher_pretrain"):
        raise RuntimeError("Teacher already installed")
    agent.teacher_pretrain = trainer = TeacherPretrain(agent)
    agent.update = trainer.update
    agent.on_episode_end = trainer.end
    agent.learner.state_dict = trainer.state_dict
    return trainer
