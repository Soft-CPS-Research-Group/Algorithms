"""Entity-MAPPO safety comparator with reward and cost critics."""

import math
from pathlib import Path

import torch

from algorithms.comparators.interface import ComparatorInterface
from algorithms.configuration.agents import TIMARLRewardPenalties
from algorithms.configuration.comparators import LagrangianSettings
from algorithms.offline_rl.checkpoint_utils import atomic_save
from algorithms.ti_marl.learning.operating_reward import operating_reward
from algorithms.ti_marl.learning.prefix_ppo import PrefixStep, return_targets
from algorithms.ti_marl.policy.joint import JointActor, PrefixCritic
from algorithms.ti_marl.runtime.reservation import SiteReservation, group_order_for
from algorithms.ti_marl.runtime.reservation_inputs import _parts_by_sensor, _profiles
from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback


class IndividualDomain:
    """Mask equipment modes without reconciling any shared power or service limit."""

    equipment_fraction_bounds = SiteReservation.equipment_fraction_bounds
    power_scale_kw = SiteReservation.power_scale_kw

    def __init__(self, snapshot, site, seconds, tolerance, seed):
        obs = _parts_by_sensor(snapshot, site)
        self.group_order = group_order_for(snapshot, site, seed)
        self.dt = seconds
        self.units = {
            g.group_id: _profiles(g, obs.get(g.module_id, {}), seconds, tolerance, [])
            for g in snapshot.groups_for(site)
        }
        self.modes = {key: {m.name: m for m in unit.modes} for key, unit in self.units.items()}
        self.diagnostics = {"verified": False, "reconciled": False}

    def equipment_modes(self, key):
        options = []
        for name, mode in self.modes[key].items():
            if mode.available_now:
                lo, hi = self.equipment_fraction_bounds(key, name)
                if hi >= lo and (name == "IDLE" or hi > 0):
                    options.append(name)
        return options

    @staticmethod
    def reconcile(bundle):
        # The constrained learner sends its independent proposals to SoftCPS.
        return bundle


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
        self.rollout = []
        self.penalties = TIMARLRewardPenalties(proposal_exceedance_kwh=0.0, ev_excess_kwh=0.05)
        self.interval_reward_feedback = SoftCPSRewardFeedback(
            measure_ev_excess=True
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

    def _term_pair(self):
        info = dict(self.info)
        terms = dict(info.get("thesis_reward_terms", {}))
        measured = [
            prelimit_exceedance_kwh(
                self.snapshot,
                b,
                step_seconds=self.forecasts.step_seconds,
                declared=self.compiler.interface_registry.for_agent(b.agent_id).constraints,
            )
            for b in self.bundles
        ]
        cost = terms.get("proposal_exceedance_kwh")
        if cost is None:
            if any(value is None for value in measured):
                raise ValueError(
                    "The simulator did not provide complete requested-exceedance evidence"
                )
            cost = terms["proposal_exceedance_kwh"] = math.fsum(measured)
        info["thesis_reward_terms"] = terms
        reward = operating_reward(
            info, reference_sites=self.settings.reference_sites, penalties=self.penalties
        ).value
        return reward, cost / self.settings.reference_sites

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
                - settings.cost_tolerance_kwh / settings.reference_sites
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
            for optimizer in self.optimizers:
                optimizer.zero_grad()
            for i, step in enumerate(reward_steps):
                for j, critic in enumerate(critics):
                    values = critic(step.snapshot)
                    losses = [
                        (value - targets[j][i][site]).square() for site, value in values.items()
                    ]
                    if losses:
                        (torch.stack(losses).sum() / count).backward()
                losses = []
                for site, scores in self.actor.replay(step.snapshot, step.traces).items():
                    if scores:
                        log = torch.stack([score for _, score, _ in scores]).sum()
                        old = sum(step.traces[site].choices[k].old_log_prob for k, _, _ in scores)
                        ratio = (log - old).exp()
                        adv = advantages[i][site] / (1.0 + self.multiplier)
                        clipped = ratio.clamp(1 - settings.clip_eps, 1 + settings.clip_eps)
                        entropy = torch.stack([e for _, _, e in scores]).sum()
                        losses.append(
                            -torch.minimum(ratio * adv, clipped * adv)
                            - settings.entropy_coeff * entropy
                        )
                if losses:
                    (torch.stack(losses).sum() / count).backward()
            for model in (self.actor, *critics):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            for optimizer in self.optimizers:
                optimizer.step()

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
        return {"MAPPOLagrangian/cost_multiplier": self.multiplier}

    def export_artifacts(self, output_dir, context=None):
        path = Path(self.save_checkpoint(output_dir, 0))
        return {
            "format": "chapter7_torch",
            "deployable": False,
            "runtime_only_reason": "requires the CityLearn typed observation adapter",
            "artifacts": [{"agent_index": 0, "path": path.name, "format": "chapter7_torch"}],
        }
