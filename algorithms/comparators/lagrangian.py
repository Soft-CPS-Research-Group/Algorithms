"""Entity-MAPPO safety comparator with reward and cost critics."""

import math
from pathlib import Path

import torch

from algorithms.comparators.interface import ComparatorInterface, IndividualDomain
from algorithms.comparators.on_policy import choice_objective, minibatches, return_scale
from algorithms.configuration.comparators import LagrangianSettings
from algorithms.configuration.episodes import episode_plan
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
            variant="V1-Independent",
            d_model=settings.hidden_size,
            attention_heads=settings.attention_heads,
            relation_layers=settings.attention_layers,
            group_context_kind="action_conditioned",
        )
        # Reuse the normalized categorical logit already saved in the trace.
        # Only replay needs the entropy term of the PPO objective.
        self.actor.reuse_action_density = True
        self.reward_critic = PrefixCritic(
            registry,
            d_model=settings.hidden_size,
            relation_layers=settings.attention_layers,
            operating_bounds=True,
        )
        self.cost_critic = PrefixCritic(
            registry,
            d_model=settings.hidden_size,
            relation_layers=settings.attention_layers,
            operating_bounds=True,
        )
        self.optimizers = (
            torch.optim.Adam(self.actor.parameters(), lr=settings.actor_lr),
            torch.optim.Adam(self.reward_critic.parameters(), lr=settings.critic_lr),
            torch.optim.Adam(self.cost_critic.parameters(), lr=settings.critic_lr),
        )
        self.multiplier = 0.0
        self.last_requested_exceedance_kwh = None
        self.rollout = []
        self.seed = config["training"]["seed"]
        self.training_episodes = episode_plan(config)["training"]
        self.penalties = settings.reward_penalties.model_copy(
            update={"proposal_exceedance_kwh": 0.0}
        )
        self.interval_reward_feedback = SoftCPSRewardFeedback(
            measure_ev_excess=self.penalties.ev_excess_kwh > 0,
            measure_terminal_stock=self.penalties.stationary_terminal_deficit_kwh > 0,
        ).transition_info

    def on_episode_start(self, *, episode, training):
        super().on_episode_start(episode=episode, training=training)
        self.episode = episode
        if training:
            self.checkpoint_training_seed = self.job_training_seed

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
                snapshot, site, domain, latent, contexts, bool(deterministic), rule_decisions={}
            )
            self.bundles.append(bundle)
        return self.codec.encode(snapshot, self.bundles)

    def set_entity_transition_context(self, *, observation_payload, next_observation_payload, info):
        self.info = info or {}
        self.following = self._compile_outlook(next_observation_payload, self.info)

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
        limit_per_site = self.settings.cost_tolerance_kwh / self.initial_population
        self.rollout.append((*steps, limit_per_site))
        final_training_boundary = (
            terminated or truncated
        ) and self.episode + 1 == self.training_episodes
        if final_training_boundary or (
            update_step and len(self.rollout) >= self.settings.rollout_steps
        ):
            self._learn()

    def _learn(self):
        settings = self.settings
        reward_steps, cost_steps, cost_limits = zip(*self.rollout, strict=True)
        self.rollout.clear()
        count = sum(len(step.traces) for step in reward_steps)
        if not count:
            return
        self.multiplier = max(
            0.0,
            self.multiplier
            + settings.multiplier_lr
            * (
                math.fsum(
                    step.community_reward - limit
                    for step, limit in zip(cost_steps, cost_limits, strict=True)
                )
                / len(cost_steps)
            ),
        )
        targets = [
            return_targets(steps, settings.gamma_per_hour, 3600.0)
            for steps in (reward_steps, cost_steps)
        ]
        critics = self.reward_critic, self.cost_critic
        for _ in range(settings.ppo_epochs):
            for indices in minibatches(len(reward_steps), settings.minibatch_size):
                for critic, critic_targets, optimizer in zip(
                    critics, targets, self.optimizers[1:], strict=True
                ):
                    optimizer.zero_grad()
                    for i in indices:
                        step = reward_steps[i]
                        prefix_values = critic.prefix_values(step.snapshot, step.traces)
                        losses = [
                            (values - critic_targets[i][site]).square().mean()
                            for site, values in prefix_values.items()
                        ]
                        if losses:
                            (torch.stack(losses).sum() / len(indices)).backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                    optimizer.step()

        with torch.no_grad():
            combined_targets = [
                torch.tensor(
                    [value - self.multiplier * targets[1][i][site] for site, value in sites.items()]
                )
                for i, sites in enumerate(targets[0])
                if sites
            ]
            scale = return_scale(combined_targets).item()
            advantages = []
            for i, step in enumerate(reward_steps):
                values = [critic(step.snapshot) for critic in critics]
                advantages.append(
                    {
                        site: (
                            targets[0][i][site]
                            - values[0][site]
                            - self.multiplier * (targets[1][i][site] - values[1][site])
                        )
                        / scale
                        for site in step.traces
                    }
                )
        actor_optimizer = self.optimizers[0]
        for _ in range(settings.ppo_epochs):
            for indices in minibatches(len(reward_steps), settings.minibatch_size):
                kl_sum, choice_count = 0.0, 0
                actor_optimizer.zero_grad()
                for i in indices:
                    step = reward_steps[i]
                    scores_by_site = self.actor.replay(step.snapshot, step.traces)
                    site_losses = []
                    for site, samples in scores_by_site.items():
                        if not samples:
                            continue
                        scores = torch.stack([score for _, score, _ in samples])
                        old_scores = scores.new_tensor(
                            [step.traces[site].choices[k].old_log_prob for k, _, _ in samples]
                        )
                        entropy = torch.stack([value for _, _, value in samples])
                        loss, kl = choice_objective(
                            scores, old_scores, entropy, advantages[i][site], settings
                        )
                        site_losses.append(loss)
                        kl_sum += kl
                        choice_count += len(samples)
                    if site_losses:
                        (torch.stack(site_losses).sum() / len(indices)).backward()
                if not choice_count:
                    continue
                if kl_sum / choice_count > settings.target_kl:
                    actor_optimizer.zero_grad(set_to_none=True)
                    return
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                actor_optimizer.step()

    def evaluation_policy_state(self):
        identity = (
            "MAPPOLagrangian",
            self.actor.order_seed,
            self.acting_settings(),
        )
        return identity, self.actor.state_dict()

    def save_checkpoint(self, output_dir, step):
        path = Path(output_dir) / f"mappo-lagrangian-{step}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {
                "chapter7_schema": "lagrangian-observed-critic-first-v4",
                "training_seed": self.checkpoint_training_seed,
                "acting_settings": self.acting_settings(),
                "order_seed": self.actor.order_seed,
                "model": self.state_dict(),
                "multiplier": self.multiplier,
                "optimizers": [opt.state_dict() for opt in self.optimizers],
            },
            path,
        )
        return str(path)

    def load_checkpoint(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if state.get("chapter7_schema") != "lagrangian-observed-critic-first-v4":
            raise ValueError(
                "MAPPO-Lagrangian requires a checkpoint trained with the critic-first Chapter 7 update"
            )
        if (
            state.get("acting_settings") != self.acting_settings()
            or state.get("order_seed") != self.actor.order_seed
        ):
            raise ValueError("MAPPO-Lagrangian checkpoint actor architecture or order differs")
        self.load_state_dict(state["model"])
        self.checkpoint_training_seed = state["training_seed"]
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
