"""Entity-MAPPO safety comparator with reward and cost critics."""

import math
from pathlib import Path

import torch

from algorithms.comparators.interface import ComparatorInterface, IndividualDomain
from algorithms.configuration.comparators import LagrangianSettings
from algorithms.offline_rl.checkpoint_utils import atomic_save
from algorithms.ti_marl.learning.operating_reward import operating_reward
from algorithms.ti_marl.learning.prefix_ppo import PrefixStep, return_targets
from algorithms.ti_marl.policy.joint import JointActor, PrefixCritic
from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback


class MAPPOLagrangian(ComparatorInterface):
    supports_dynamic_topology = True
    handles_cross_topology_transitions = True
    requires_deterministic_transition_observation = True

    def __init__(self, config):
        settings = LagrangianSettings.model_validate(config["algorithm"]["hyperparameters"])
        super().__init__(config, settings)
        registry = self.compiler.type_registry
        self.actor = JointActor(
            registry,
            variant="v0",
            d_model=settings.hidden_size,
            attention_heads=settings.attention_heads,
            relation_layers=settings.attention_layers,
            group_context_kind="action_conditioned",
        )
        self.reward_critic = PrefixCritic(
            registry, d_model=settings.hidden_size, relation_layers=settings.attention_layers
        )
        self.cost_critic = PrefixCritic(
            registry, d_model=settings.hidden_size, relation_layers=settings.attention_layers
        )
        self.optimizers = (
            torch.optim.Adam(self.actor.parameters(), lr=settings.actor_lr),
            torch.optim.Adam(self.reward_critic.parameters(), lr=settings.critic_lr),
            torch.optim.Adam(self.cost_critic.parameters(), lr=settings.critic_lr),
        )
        self.multiplier = 0.0
        self.last_requested_exceedance_kwh = None
        self.rollout = []
        self.penalties = settings.reward_penalties.model_copy(
            update={"proposal_exceedance_kwh": 0.0}
        )
        self.interval_reward_feedback = SoftCPSRewardFeedback(
            measure_ev_excess=self.penalties.ev_excess_kwh > 0,
            measure_terminal_stock=self.penalties.stationary_terminal_deficit_kwh > 0,
        ).transition_info

    def attach_environment(self, **kwargs):
        super().attach_environment(**kwargs)
        seconds = self.forecasts.step_seconds
        self.actor.step_seconds = seconds
        self.reward_critic.step_seconds = self.cost_critic.step_seconds = seconds

    @torch.no_grad()
    def predict(self, observations, deterministic=None, *, context=None):
        snapshot = self.snapshot
        self.bundles, self.traces = [], {}
        for site, (latent, contexts) in self.actor._contexts(snapshot).items():
            domain = IndividualDomain(
                snapshot,
                site,
                self.actor.step_seconds,
                self.settings.ev_service_tolerance_ratio,
                self.actor.order_seed,
            )
            bundle, _, self.traces[site], _ = self.actor._decode_site(
                snapshot, site, domain, latent, contexts, bool(deterministic)
            )
            self.bundles.append(bundle)
        return self.codec.encode(snapshot, self.bundles)

    def set_entity_transition_context(self, *, observation_payload, next_observation_payload, info):
        self.info = info or {}
        self.following = self._prepare_outlook(
            self.compiler.compile(next_observation_payload), next_observation_payload, self.info
        )

    def _requested_exceedance(self):
        reported = self.info.get("thesis_reward_terms", {}).get("proposal_exceedance_kwh")
        if reported is not None:
            return reported
        measured = [
            prelimit_exceedance_kwh(
                self.snapshot,
                b,
                step_seconds=self.forecasts.step_seconds,
                declared=self.compiler.interface_registry.for_agent(b.agent_id).constraints,
            )
            for b in self.bundles
        ]
        if any(value is None for value in measured):
            return None
        return math.fsum(measured)

    def observe_transition(self, **kwargs):
        self.last_requested_exceedance_kwh = self._requested_exceedance()

    def _term_pair(self):
        self.observe_transition()
        cost = self.last_requested_exceedance_kwh
        if cost is None:
            raise ValueError("The simulator did not provide complete requested-exceedance evidence")
        info = dict(self.info)
        terms = dict(info.get("thesis_reward_terms", {}))
        terms["proposal_exceedance_kwh"] = cost
        info["thesis_reward_terms"] = terms
        reward = operating_reward(
            info, reference_sites=self.initial_population, penalties=self.penalties
        ).value
        return reward, cost / self.initial_population

    def update(
        self,
        observations,
        actions,
        rewards,
        next_observations,
        terminated,
        truncated,
        *,
        update_target_step,
        global_learning_step,
        update_step,
        initial_exploration_done,
    ):
        reward_cost = self._term_pair()
        with torch.no_grad():
            steps = tuple(
                PrefixStep(
                    self.snapshot,
                    self.traces,
                    term,
                    {},
                    {key: float(value) for key, value in critic(self.following).items()},
                    terminated,
                    truncated,
                    self.forecasts.step_seconds,
                )
                for critic, term in zip(
                    (self.reward_critic, self.cost_critic), reward_cost, strict=True
                )
            )
        self.rollout.append(steps)
        if (
            terminated
            or truncated
            or (update_step and len(self.rollout) >= self.settings.rollout_steps)
        ):
            self._learn()

    def _learn(self):
        settings = self.settings
        reward_steps, cost_steps = map(list, zip(*self.rollout, strict=True))
        self.rollout.clear()
        count = sum(len(step.traces) for step in reward_steps)
        if not count:
            return
        self.multiplier = max(
            0.0,
            self.multiplier
            + settings.multiplier_lr
            * (
                sum(s.community_reward for s in cost_steps) / len(cost_steps)
                - settings.cost_tolerance_kwh / self.initial_population
            ),
        )
        targets = [
            return_targets(steps, settings.gamma_per_hour, 3600.0)
            for steps in (reward_steps, cost_steps)
        ]
        critics = self.reward_critic, self.cost_critic
        advantages = []
        with torch.no_grad():
            for i, step in enumerate(reward_steps):
                values = [model(step.snapshot) for model in critics]
                advantages.append(
                    {
                        site: targets[0][i][site]
                        - values[0][site]
                        - self.multiplier * (targets[1][i][site] - values[1][site])
                        for site in step.traces
                    }
                )
        for _ in range(settings.ppo_epochs):
            order = torch.randperm(len(reward_steps)).tolist()
            mean_kl_sum = 0.0
            for start in range(0, len(order), settings.minibatch_size):
                indices = order[start : start + settings.minibatch_size]
                for optimizer in self.optimizers:
                    optimizer.zero_grad()
                for i in indices:
                    step = reward_steps[i]
                    for j, critic in enumerate(critics):
                        values = critic(step.snapshot)
                        losses = [
                            (value - targets[j][i][site]).square() for site, value in values.items()
                        ]
                        if losses:
                            (0.5 * torch.stack(losses).mean() / len(indices)).backward()
                    losses, estimates = [], []
                    for site, scores in self.actor.replay(step.snapshot, step.traces).items():
                        if not scores:
                            continue
                        changes = torch.stack(
                            [
                                score - step.traces[site].choices[k].old_log_prob
                                for k, score, _ in scores
                            ]
                        )
                        # V1-Independent applies the site advantage to each
                        # sampled choice, clipping each probability ratio.
                        ratio = changes.exp()
                        detached = changes.detach()
                        estimates.append((detached.expm1() - detached).mean())
                        adv = advantages[i][site] / (1.0 + self.multiplier)
                        clipped = ratio.clamp(1 - settings.clip_eps, 1 + settings.clip_eps)
                        entropy = torch.stack([e for _, _, e in scores])
                        losses.append(
                            (
                                -torch.minimum(ratio * adv, clipped * adv)
                                - settings.entropy_coeff * entropy
                            ).sum()
                        )
                    if losses:
                        (torch.stack(losses).sum() / len(indices)).backward()
                        mean_kl_sum += float(torch.stack(estimates).mean())
                for model in (self.actor, *critics):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                for optimizer in self.optimizers:
                    optimizer.step()
            if mean_kl_sum / len(order) > settings.target_kl:
                break

    def save_checkpoint(self, output_dir, step):
        path = Path(output_dir) / f"mappo-lagrangian-{step}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {
                "model": self.state_dict(),
                "multiplier": self.multiplier,
                "optimizers": [opt.state_dict() for opt in self.optimizers],
            },
            path,
        )
        return str(path)

    def load_checkpoint(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.load_state_dict(state["model"])
        self.multiplier = state["multiplier"]
        for optimizer, saved in zip(self.optimizers, state["optimizers"], strict=True):
            optimizer.load_state_dict(saved)

    def get_diagnostic_metrics(self):
        metrics = {"MAPPOLagrangian/cost_multiplier": self.multiplier}
        if self.last_requested_exceedance_kwh is not None:
            metrics["MAPPOLagrangian/requested_exceedance_kwh"] = self.last_requested_exceedance_kwh
        return metrics

    def export_artifacts(self, output_dir, context=None):
        path = Path(self.save_checkpoint(output_dir, 0))
        return {
            "format": "research_torch",
            "deployable": False,
            "runtime_only_reason": "requires the CityLearn typed observation adapter",
            "artifacts": [{"agent_index": 0, "path": path.name, "format": "research_torch"}],
        }
