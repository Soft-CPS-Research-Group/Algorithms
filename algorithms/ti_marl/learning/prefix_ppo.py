"""PPO on recorded choices with critic-first fitting and physical-time returns."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import torch

from algorithms.configuration.agents import canonical_timarl_variant
from algorithms.ti_marl.learning.rollout import TypedRolloutBuffer


def credit_for_stages(variant, values, target):
    """All credits are fixed while the actor is updated (ch. 6 and §7.2)."""
    variant = canonical_timarl_variant(variant)
    values = values.detach()
    if variant == "V5-Choice-Critic":
        return values[1:] - values[:-1]
    if variant == "V4-Choice-Return":
        return torch.as_tensor(target, dtype=values.dtype, device=values.device).detach() - values[:-1]
    if variant == "V3-Site-Critic":
        return (values[-1] - values[0]).expand(len(values) - 1)
    if variant in {"V1-Independent", "V2-Site-Return"}:
        return (target - values[0]).expand(len(values) - 1)
    raise ValueError(f"Unknown TI-MARL credit variant {variant!r}")


@dataclass(frozen=True)
class PrefixStep:
    snapshot: object
    traces: Mapping
    community_reward: float
    local_adjustments: Mapping[str, float]
    next_values: Mapping[str, float] | None
    terminated: bool
    truncated: bool
    seconds: float
    next_community_value: float | None = None

    @property
    def fits_community(self):
        # A skipped next-state forward (None) does not remove this step's
        # community objective. Keep the original marker for existing rollouts.
        if self.next_values is None:
            return bool(self.local_adjustments)
        return self.next_community_value is not None


def return_targets(steps, gamma_per_hour, timebase_seconds, *, include_community=False):
    """Bootstrap at rollout boundaries; do not cut the community return on site departure."""
    targets = [{} for _ in steps]
    community_targets = [0.0 for _ in steps]
    community_tail = 0.0
    local_tail = {}
    for index in range(len(steps) - 1, -1, -1):
        step = steps[index]
        if index == len(steps) - 1 or step.terminated or step.truncated:
            bootstrap = {} if step.terminated else step.next_values
            if bootstrap is None:
                raise RuntimeError("Missing bootstrap at a nonterminal rollout boundary")
            if not step.terminated and step.next_community_value is not None:
                community_tail = step.next_community_value
            else:
                community_tail = sum(bootstrap.values()) / max(1, len(bootstrap))
            local_tail = {site: value - community_tail for site, value in bootstrap.items()}
        discount = gamma_per_hour ** (step.seconds / timebase_seconds)
        community_tail = step.community_reward + discount * community_tail
        community_targets[index] = community_tail
        local_tail = {
            site: step.local_adjustments.get(site, 0.0) + discount * local_tail.get(site, 0.0)
            for site in step.snapshot.agent_ids
        }
        targets[index] = {site: community_tail + value for site, value in local_tail.items()}
    return (targets, community_targets) if include_community else targets


class PrefixPPO:
    def __init__(self, actor, critic, hyper):
        self.actor = actor
        self.critic = critic
        self.variant = actor.variant
        self.gamma_reference = float(hyper.get("gamma", 0.99))
        self.timebase = float(hyper.get("discount_timebase_seconds") or 3600.0)
        self.ppo_epochs = int(hyper.get("ppo_epochs", 4))
        self.clip_eps = float(hyper.get("clip_eps", 0.2))
        self.entropy_coeff = float(hyper.get("entropy_coeff", 0.01))
        self.max_grad_norm = float(hyper.get("max_grad_norm", 0.5))
        self.scale_floor = float(hyper.get("value_target_scale_floor", 1.0))
        self.rollout_steps = int(hyper.get("rollout_steps", 256))
        self.minibatch_steps = int(hyper.get("minibatch_steps", 32))
        self.target_kl = hyper.get("target_kl", 0.03)
        lr = float(hyper.get("learning_rate", 3e-4))
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=lr)
        self.rollout = TypedRolloutBuffer()
        self.set_seconds_per_time_step(900.0)

    def set_seconds_per_time_step(self, seconds):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("The TI-MARL decision duration must be positive and finite")
        self.actor.step_seconds = float(seconds)
        self.gamma = self.gamma_reference ** (seconds / self.timebase)
        # This branch uses bootstrapped Monte Carlo returns.
        self.gae_lambda = 1.0

    def ready(self):
        return len(self.rollout) >= self.rollout_steps

    def needs_bootstrap(self, *, terminated, truncated, update_step):
        """Called before appending. A truncation bootstraps even on a partial rollout."""
        if not update_step:
            raise ValueError("Boundary bootstrap requires updates scheduled every step")
        return not terminated and (truncated or len(self.rollout) + 1 >= self.rollout_steps)

    def _minibatches(self, size):
        return torch.randperm(size).split(self.minibatch_steps)

    def update(self, *, progress_callback=None):
        steps = self.rollout.steps
        if not steps:
            return {}
        targets, community_targets = return_targets(
            steps, self.gamma_reference, self.timebase, include_community=True
        )
        reference = next(self.critic.parameters())
        amounts = [value for target in targets for value in target.values()]
        scale = (
            max(self.scale_floor, float(reference.new_tensor(amounts).std(unbiased=False)))
            if amounts
            else self.scale_floor
        )
        if not any(
            step.fits_community
            or any(trace.has_policy_decision for trace in step.traces.values())
            for step in steps
        ):
            self.rollout.clear()
            return {"sampled_choices": 0.0}
        # Restricted policy views are rebuilt on demand, so their identities
        # cannot safely index the replay preparation cache.
        if not (self.actor.fixed_allocation_modes is not None or self.actor.charger_only):
            self.actor.encoder.begin_replay_preparation_cache()
            self.critic.encoder.begin_replay_preparation_cache()
        try:
            for _ in range(self.ppo_epochs):
                value_loss = 0.0
                for batch in self._minibatches(len(steps)):
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    has_loss = False
                    for index in batch.tolist():
                        step, target = steps[index], targets[index]
                        if not step.fits_community:
                            values = self.critic.prefix_values(step.snapshot, step.traces)
                            base_loss = None
                        else:
                            values, base = self.critic.prefix_values(
                                step.snapshot, step.traces, include_community=True
                            )
                            base_loss = (base - community_targets[index]).square()
                        terms = [
                            (value - target[site]).square().mean()
                            for site, value in values.items()
                            if step.traces[site].has_policy_decision
                        ]
                        if base_loss is not None and step.snapshot.agent_ids:
                            terms.append(base_loss)
                        if terms:
                            loss = torch.stack(terms).sum()
                            (loss / len(batch)).backward()
                            value_loss += float(loss.detach()) / len(steps)
                            has_loss = True
                    if has_loss:
                        torch.nn.utils.clip_grad_norm_(
                            self.critic.parameters(), self.max_grad_norm, error_if_nonfinite=True
                        )
                        self.critic_optimizer.step()

            with torch.no_grad():
                fixed = []
                for step, target in zip(steps, targets):
                    values = self.critic.prefix_values(step.snapshot, step.traces)
                    fixed.append(
                        {
                            site: credit_for_stages(self.variant, v, target[site]) / scale
                            for site, v in values.items()
                        }
                    )
            policy_loss, sampled, conditional_kl = 0.0, 0, 0.0
            incentivised_updates = 0
            stopped = False
            for epoch in range(self.ppo_epochs):
                epoch_loss, epoch_sampled = 0.0, 0
                for batch in self._minibatches(len(steps)):
                    self.actor_optimizer.zero_grad(set_to_none=True)
                    loss, count, conditional_kl, incentivised = self._actor_minibatch(steps, fixed, batch)
                    if not count:
                        continue
                    if self.target_kl is not None and conditional_kl > self.target_kl:
                        self.actor_optimizer.zero_grad(set_to_none=True)
                        stopped = True
                        break
                    torch.nn.utils.clip_grad_norm_(
                        self.actor.parameters(), self.max_grad_norm, error_if_nonfinite=True
                    )
                    self.actor_optimizer.step()
                    incentivised_updates += int(incentivised)
                    epoch_loss += loss / len(steps)
                    epoch_sampled += count
                if epoch_sampled:
                    policy_loss, sampled = epoch_loss, epoch_sampled
                if progress_callback:
                    progress_callback({"phase": "prefix_ppo", "epoch": epoch + 1})
                if stopped:
                    break
            metrics = {
                "actor_loss": policy_loss,
                "critic_loss": value_loss,
                "sampled_choices": float(sampled),
                "conditional_kl": conditional_kl,
                "kl_stopped": float(stopped),
                "rollout_steps": float(len(steps)),
                "return_scale": scale,
                "incentivised_updates": float(incentivised_updates),
            }
            self.rollout.clear()
            return metrics
        finally:
            self.actor.encoder.end_replay_preparation_cache()
            self.critic.encoder.end_replay_preparation_cache()

    def _actor_minibatch(self, steps, fixed, batch):
        policy_loss, sampled, kl = 0.0, 0, 0.0
        incentivised = False
        for index in batch.tolist():
            step, credits = steps[index], fixed[index]
            terms, divergences = [], []
            curves = getattr(step.snapshot, "incentives_by_site", {})
            for site, choices in self.actor.replay(step.snapshot, step.traces, include_kl=True).items():
                incentivised |= bool(choices) and any(curves.get(site, ()))
                for k, log_prob, entropy, divergence in choices:
                    old = step.traces[site].choices[k].old_log_prob
                    log_ratio = log_prob - old
                    ratio = log_ratio.exp()
                    clipped = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
                    advantage = credits[site][k]
                    terms.append(
                        -torch.minimum(ratio * advantage, clipped * advantage)
                        - self.entropy_coeff * entropy
                    )
                    divergences.append(divergence)
            if terms:
                loss = torch.stack(terms).sum()
                (loss / len(batch)).backward()
                policy_loss += float(loss.detach())
                sampled += len(terms)
                kl += float(torch.stack(divergences).sum())
        return policy_loss, sampled, kl / sampled if sampled else 0.0, incentivised

    def state_dict(self):
        return {
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "rollout": self.rollout.state_dict(),
        }

    def load_state_dict(self, state, *, restore_optimizers, restore_rollout):
        if restore_optimizers:
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
            self.critic_optimizer.load_state_dict(state["critic_optimizer"])
            self.actor.forecasts.restore_optimizer_columns(self.actor_optimizer)
            self.critic.forecasts.restore_optimizer_columns(self.critic_optimizer)
        if restore_rollout:
            self.rollout.load_state_dict(state["rollout"])
        else:
            self.rollout.clear()
