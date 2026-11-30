"""PASPO on the thesis's fixed-mode, continuous charging allocation."""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch import nn
from torch.nn import functional as F

from algorithms.agents.baseline_policies import NormalTargetPolicy
from algorithms.comparators.constructor import MODES
from algorithms.comparators.hybrid_layout import outlook_vector
from algorithms.comparators.hybrid_networks import mlp
from algorithms.comparators.interface import ComparatorInterface
from algorithms.configuration.agents import TIMARLRewardPenalties
from algorithms.configuration.comparators import PASPOSettings
from algorithms.offline_rl.checkpoint_utils import atomic_save
from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle
from algorithms.ti_marl.learning.operating_reward import operating_reward
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_inputs import (
    _parts_by_sensor,
    read_site_inputs,
)
from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
from algorithms.ti_marl.runtime.reservation_solver import ReservationInfeasible
from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

MAX_DOMAINS = 256
SAMPLES_PER_DOMAIN = 256
MAX_DOMAIN_PROPOSALS = 100_000
MAX_TOTAL_PROPOSALS = 1_000_000


@contextmanager
def fixed_power(model, col, value):
    old = model.bounds[col]
    model.bound(col, value, value)
    try:
        yield
    finally:
        model.bound(col, *old)


def projected_bounds(model, columns):
    return {j: (float(model.solve({j: 1})[j]), float(model.solve({j: -1})[j])) for j in columns}


def normalised_sample(model, ordered, sample, index=0):
    if index == len(ordered):
        model.solve()
        return []
    key, col = ordered[index]
    lo, hi = projected_bounds(model, (col,))[col]
    value = sample[col]
    if value < lo - 1e-6 or value > hi + 1e-6:
        raise ReservationInfeasible("Uniform proposal is outside the sampled continuation")
    unit = None if hi - lo <= 1e-7 else (value - lo) / (hi - lo)
    with fixed_power(model, col, value):
        tail = normalised_sample(model, ordered, sample, index + 1)
    return [(key, unit), *tail]


def debias_samples(model, ordered, rng, budget):
    bounds = projected_bounds(model, [col for _, col in ordered])
    lo = {col: bounds[col][0] for _, col in ordered}
    variable = [col for _, col in ordered if bounds[col][1] - lo[col] > 1e-7]
    if not variable or len(variable) != len(ordered):
        return None, 0
    scale = sum(bounds[col][1] - lo[col] for col in variable)
    result = []
    for attempt in range(1, min(budget, MAX_DOMAIN_PROPOSALS) + 1):
        simplex = rng.dirichlet(np.ones(len(variable) + 1))
        value = {**lo, **{col: lo[col] + scale * x for col, x in zip(variable, simplex)}}
        if any(value[col] > bounds[col][1] for col in variable):
            continue
        try:
            result.append(normalised_sample(model, ordered, value))
        except ReservationInfeasible:
            continue
        if len(result) == SAMPLES_PER_DOMAIN:
            return result, attempt
    raise ValueError("PASPO de-biasing unavailable within the declared proposal budget")


class AllocationPolicy(nn.Module):
    def __init__(self, slots):
        super().__init__()
        inputs = 576 + 6 * slots
        self.encoder = mlp(inputs, 128, 128)
        self.heads = nn.ModuleList(mlp(128 + 2 * slots + 2, 128, 2) for _ in range(slots))
        self.critic = mlp(inputs, 128, 1)

    def distribution(self, context, index, prefix, interval):
        parameters = self.heads[index](torch.cat((context, prefix, interval)))
        return torch.distributions.Beta(*(F.softplus(parameters) + 1e-4))

    def initialise_from_domains(self, keys, payload):
        if len(payload["domains"]) != MAX_DOMAINS or payload["attempts"] > MAX_TOTAL_PROPOSALS:
            raise ValueError(
                "PASPO initialization requires the complete chronological preparation replay"
            )
        observations = {key: [] for key in keys}
        for domain in payload["domains"]:
            if len(domain["samples"]) != SAMPLES_PER_DOMAIN:
                raise ValueError("PASPO sample count differs from the protocol")
            for sample in domain["samples"]:
                for key, value in sample:
                    if value is not None:
                        observations[key].append(value)
        with torch.no_grad():
            for key, head in zip(keys, self.heads, strict=True):
                x = np.asarray(observations[key], dtype=float)
                if len(x) < 2 or not np.isfinite(x).all() or np.ptp(x) <= 1e-6:
                    raise ValueError(f"PASPO initialization has no usable samples for {key}")
                fit = np.asarray(stats.beta.fit(x.clip(1e-6, 1 - 1e-6), floc=0, fscale=1)[:2])
                fit -= 1e-4
                if not np.isfinite(fit).all() or np.min(fit) <= 0:
                    raise ValueError(f"PASPO failed to fit Beta shapes for {key}")
                # Stable inverse of softplus.
                head[-1].bias.copy_(torch.from_numpy(fit + np.log(-np.expm1(-fit))))


@dataclass
class Allocation:
    view: torch.Tensor
    prefix_intervals: tuple
    previous_log: float
    bundle: LocalActionBundle


class PASPO(ComparatorInterface):
    requires_deterministic_transition_observation = True

    def __init__(self, config):
        settings = PASPOSettings.model_validate(config["algorithm"]["hyperparameters"])
        super().__init__(config, settings)
        self.modes = settings.fixed_modes
        self.slots = tuple(sorted(key for key, mode in self.modes.items() if mode == "CHARGE_EV"))
        if not self.slots:
            raise ValueError("PASPO requires explicitly fixed charging modes")
        self.network = AllocationPolicy(len(self.slots))
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=settings.learning_rate)
        self.samples = {"attempts": 0, "domains": []}
        self.gather = settings.phase == "gather"
        self.teacher = (
            NormalTargetPolicy(
                {
                    **config,
                    "algorithm": {
                        "name": "NormalTargetPolicy",
                        "hyperparameters": {"storage_min_soc": 0.10, "storage_max_soc": 1.0},
                    },
                }
            )
            if self.gather
            else None
        )
        self.rng = np.random.default_rng(settings.preparation_seed)
        self.rollout = []
        self.penalties = TIMARLRewardPenalties(ev_excess_kwh=0.05)
        self.interval_reward_feedback = SoftCPSRewardFeedback(
            measure_ev_excess=True
        ).transition_info

    def prepare_training(self, output_dir, context=None):
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.sample_output = path / "paspo-bau-domains.json"
        if self.settings.phase == "train":
            if not self.settings.samples_path:
                raise ValueError(
                    "PASPO train requires the de-biasing archive generated by the BAU replay"
                )
            data = json.loads(Path(self.settings.samples_path).read_text())
            self.network.initialise_from_domains(self.slots, data)

    def attach_environment(self, **kwargs):
        super().attach_environment(**kwargs)
        if len(self.codec.building_names) != 1 or self.forecasts.step_seconds != 900:
            raise ValueError("PASPO requires one fixed-layout site with 15-minute decisions")
        if self.teacher is not None:
            self.teacher.attach_environment(**kwargs)

    def _domain(self, site):
        status = self.snapshot
        options = self.settings
        inputs = read_site_inputs(status, site, 900, options.ev_service_tolerance_ratio)
        domain = SiteReservation.plan(
            inputs,
            step_seconds=900,
            group_order=tuple(sorted(u.key for u in inputs.equipment)),
            reserve_programmes_in_certified_window=options.reserve_programmes_in_certified_window,
            budget_seconds=options.sample_domain_budget_seconds
            if self.gather
            else options.reservation_budget_seconds,
        )
        if set(domain.units) != set(self.modes):
            raise ValueError("PASPO fixed mode map differs from the declared equipment inventory")
        for key in domain.group_order:
            requested = self.modes[key]
            available = domain.equipment_modes(key)
            mode = requested if requested in available else "IDLE"
            domain.select_mode(key, mode)
        return domain

    def _view(self, snapshot, site):
        obs = _parts_by_sensor(snapshot, site)
        groups = {g.group_id: g for g in snapshot.groups_for(site)}
        names = (
            "connected_ev_soc",
            "connected_ev_required_soc_departure",
            "connected_ev_battery_capacity_kwh",
            "hours_until_departure",
            "connected_state",
            "last_applied_power_kw",
        )
        values = []
        for key in self.slots:
            row = obs.get(groups[key].module_id, {})
            values.extend(np.arcsinh(row.get(field, 0.0)) for field in names)
        (curve,) = (c for c in snapshot.outlooks if c.site == site)
        return torch.tensor(np.concatenate((values, outlook_vector(curve))), dtype=torch.float32)

    @torch.no_grad()
    def predict(self, observations, deterministic=None, *, context=None):
        (site,) = self.snapshot.agent_ids
        if self.gather and len(self.samples["domains"]) >= MAX_DOMAINS:
            return self.teacher.predict(observations, deterministic=True)
        domain = self._domain(site)
        if self.gather:
            ordered = [
                (key, domain.controls[key, 0, "CHARGE_EV"])
                for key in self.slots
                if domain.fixed_modes[key] == "CHARGE_EV"
            ]
            if len(ordered) == len(self.slots):
                batch, attempts = debias_samples(
                    domain.model, ordered, self.rng, MAX_TOTAL_PROPOSALS - self.samples["attempts"]
                )
                self.samples["attempts"] += attempts
                if batch is not None:
                    self.samples["domains"].append(
                        {"interval_seconds": self.snapshot.clock_seconds, "samples": batch}
                    )
            return self.teacher.predict(observations, deterministic=True)

        view = self._view(self.snapshot, site)
        state = self.network.encoder(view)
        prefix = torch.zeros(len(self.slots) * 2)
        decisions, trace = {}, []
        for i, key in enumerate(self.slots):
            mode = domain.fixed_modes[key]
            lower, upper = domain.fraction_bounds(key)
            scale = domain.power_scale_kw(key, mode) if mode != "IDLE" else 0.0
            width = upper - lower
            interval = torch.tensor([lower * scale, upper * scale], dtype=torch.float32)
            if width * scale > 1e-7:
                distribution = self.network.distribution(state, i, prefix, interval)
                sample = (distribution.mean if deterministic else distribution.sample()).clamp(
                    1e-6, 1 - 1e-6
                )
                fraction = lower + width * float(sample)
                trace.append(
                    (i, prefix.clone(), interval, sample, float(distribution.log_prob(sample)))
                )
            else:
                fraction = (lower + upper) / 2
            domain.select_fraction(key, fraction)
            prefix[2 * i : 2 * i + 2] = torch.tensor((fraction * scale, 1.0))
            decisions[key] = ActionDecision(key, mode, fraction, MODES["ev_session"].index(mode))

        for group in self.snapshot.groups_for(site):
            key = group.group_id
            if key not in decisions:
                mode = domain.fixed_modes[key]
                lower, upper = domain.fraction_bounds(key)
                if lower != upper:
                    raise ValueError("Non-charging power must be fixed in the PASPO comparison")
                domain.select_fraction(key, lower)
                decisions[key] = ActionDecision(
                    key, mode, lower, MODES[group.group_type].index(mode)
                )
        bundle = LocalActionBundle(site, tuple(decisions[key] for key in domain.group_order))
        self.sample = Allocation(view, tuple(trace), sum(choice[-1] for choice in trace), bundle)
        return self.codec.encode(self.snapshot, (bundle,))

    def set_entity_transition_context(self, *, observation_payload, next_observation_payload, info):
        if self.gather:
            return
        self.info = info or {}
        self.following = self._prepare_outlook(
            self.compiler.compile(next_observation_payload), next_observation_payload, self.info
        )

    def on_episode_end(self, *, episode, training):
        if self.gather:
            self.sample_output.write_text(json.dumps(self.samples), encoding="utf-8")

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
        if self.settings.phase != "train":
            raise ValueError("Only the PASPO train phase updates the policy")
        bundle = self.sample.bundle
        info = dict(self.info)
        terms = dict(info.get("thesis_reward_terms", {}))
        if terms.get("proposal_exceedance_kwh") is None:
            terms["proposal_exceedance_kwh"] = prelimit_exceedance_kwh(
                self.snapshot,
                bundle,
                step_seconds=900,
                declared=self.compiler.interface_registry.for_agent(bundle.agent_id).constraints,
            )
        info["thesis_reward_terms"] = terms
        reward = operating_reward(info, reference_sites=1, penalties=self.penalties).value
        with torch.no_grad():
            bootstrap = (
                0.0
                if terminated
                else float(self.network.critic(self._view(self.following, bundle.agent_id)))
            )
        done = terminated or truncated
        self.rollout.append((self.sample, reward, bootstrap, done))
        if done or (update_step and len(self.rollout) >= self.settings.rollout_steps):
            self._learn()

    def _learn(self):
        steps, self.rollout = self.rollout, []
        gamma = self.settings.gamma_per_hour**0.25
        outputs, future = [], 0.0
        for i, (sample, reward, bootstrap, boundary) in reversed(list(enumerate(steps))):
            future = reward + gamma * (bootstrap if boundary or i == len(steps) - 1 else future)
            outputs.append((sample, future))
        sizes = len(steps)
        with torch.no_grad():
            advantages = torch.tensor(
                [target - float(self.network.critic(s.view)) for s, target in outputs]
            )
            advantages = (advantages - advantages.mean()) / advantages.std(
                unbiased=False
            ).clamp_min(1e-8)
        for _ in range(self.settings.ppo_epochs):
            self.optimizer.zero_grad()
            for (sample, target), adv in zip(outputs, advantages, strict=True):
                hidden = self.network.encoder(sample.view)
                loss = (self.network.critic(sample.view).squeeze() - target).square()
                if sample.prefix_intervals:
                    distributions = [
                        (self.network.distribution(hidden, i, p, bounds), unit)
                        for i, p, bounds, unit, _ in sample.prefix_intervals
                    ]
                    log = sum(distribution.log_prob(unit) for distribution, unit in distributions)
                    entropy = sum(distribution.entropy() for distribution, _ in distributions)
                    ratio = (log - sample.previous_log).exp()
                    clip = self.settings.clip_eps
                    loss = 0.5 * loss - torch.minimum(
                        ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv
                    )
                    loss -= self.settings.entropy_coeff * entropy
                (loss / sizes).backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
            self.optimizer.step()

    def save_checkpoint(self, output_dir, step):
        path = Path(output_dir) / f"paspo-{step}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {
                "slots": self.slots,
                "policy": self.network.state_dict(),
                "opt": self.optimizer.state_dict(),
            },
            path,
        )
        return str(path)

    def load_checkpoint(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if self.slots != state["slots"]:
            raise ValueError("PASPO checkpoint slot order differs")
        self.network.load_state_dict(state["policy"])
        self.optimizer.load_state_dict(state["opt"])

    def export_artifacts(self, output_dir, context=None):
        if self.gather:
            return {
                "format": "chapter7_torch",
                "deployable": False,
                "artifacts": [],
                "runtime_only_reason": "preparation rollout produces a de-biasing archive",
            }
        path = Path(self.save_checkpoint(output_dir, 0))
        return {
            "format": "chapter7_torch",
            "deployable": False,
            "runtime_only_reason": "requires the fixed-mode reservation model",
            "artifacts": [{"agent_index": 0, "path": path.name, "format": "chapter7_torch"}],
        }
