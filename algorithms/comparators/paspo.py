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
from algorithms.comparators.interface import (
    ComparatorInterface,
    policy_meter_values,
    preparation_artifact,
)
from algorithms.configuration.comparators import PASPOSettings
from algorithms.offline_rl.checkpoint_utils import atomic_save
from algorithms.runtime.atomic import atomic_json
from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle
from algorithms.ti_marl.learning.operating_reward import operating_reward
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_inputs import (
    read_site_inputs,
)
from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
from algorithms.ti_marl.runtime.reservation_solver import ReservationInfeasible
from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

PREPARATION_SCHEMA = "paspo-debias-v2"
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
    unit = None if hi - lo <= 1e-7 else float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))
    with fixed_power(model, col, value):
        tail = normalised_sample(model, ordered, sample, index + 1)
    return [(key, unit), *tail]


def full_dimensional_projection(model, columns):
    """Check the affine dimension in power space, keeping continuation variables free."""
    size = len(columns)
    if size < 2:
        return bool(size)  # Caller has already removed coordinates of zero width.
    # Extremal dispatches give independent directions of the affine hull.
    # A constant projection on an orthogonal direction certifies deficient rank.
    basis_vectors = []
    for rank in range(size):
        if not basis_vectors:
            normal = np.eye(size)[0]
        else:
            q, _ = np.linalg.qr(np.column_stack(basis_vectors), mode="complete")
            normal = q[:, rank]
        cost = dict(zip(columns, normal, strict=True))
        minimum = model.solve(cost)[columns]
        maximum = model.solve({col: -value for col, value in cost.items()})[columns]
        span = maximum - minimum
        if np.dot(normal, span) <= 1e-7:
            return False
        basis_vectors.append(span)
    return True


def debias_samples(model, ordered, rng, budget):
    bounds = projected_bounds(model, [col for _, col in ordered])
    lo = {col: bounds[col][0] for _, col in ordered}
    variable = [col for _, col in ordered if bounds[col][1] - lo[col] > 1e-7]
    if not full_dimensional_projection(model, variable):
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


SLOT_METERS = (
    "connected_ev_soc",
    "connected_ev_required_soc_departure",
    "connected_ev_battery_capacity_kwh",
    "hours_until_departure",
    "connected_state",
    "last_applied_power_kw",
    "electrical_storage_soc",
    "remaining_energy_kwh",
)
SLOT_LIMITS = ("charging_headroom_kw", "charging_phase_headroom_kw", "group_import_limit_kw")
FIXED_MODES = ("IDLE", "START", "CHARGE_EV")


class AllocationPolicy(nn.Module):
    def __init__(self, slots):
        super().__init__()
        inputs = 576 + slots * (2 * (len(SLOT_METERS) + len(SLOT_LIMITS)) + len(FIXED_MODES) + 2)
        self.encoder = mlp(inputs, 128, 128)
        self.heads = nn.ModuleList(mlp(128 + 2 * slots + 2, 128, 2) for _ in range(slots))
        self.critic = mlp(inputs, 128, 1)

    def distribution(self, context, index, prefix, interval):
        parameters = self.heads[index](torch.cat((context, prefix, interval)))
        return torch.distributions.Beta(*(F.softplus(parameters) + 1e-4))

    def initialise_from_fit(self, keys, shapes):
        with torch.no_grad():
            for key, head in zip(keys, self.heads, strict=True):
                if key in shapes:
                    # Invert the distribution head's softplus and shape floor.
                    shifted = np.asarray(shapes[key], dtype=np.float64) - 1e-4
                    head[-1].bias.copy_(torch.from_numpy(shifted + np.log(-np.expm1(-shifted))))


def fit_preparation(payload, modes, seed):
    if (
        payload.get("schema") != PREPARATION_SCHEMA
        or payload.get("seed") != seed
        or payload.get("fixed_modes") != modes
    ):
        raise ValueError("PASPO requires the matching v2 preparation, fixed modes and seed")
    domains = payload["domains"]
    if len(domains) != MAX_DOMAINS:
        raise ValueError(
            f"PASPO preparation unavailable: obtained {len(domains)} of {MAX_DOMAINS} domains"
        )
    total = sum(domain["attempts"] for domain in domains)
    if total != payload["attempts"] or total > MAX_TOTAL_PROPOSALS:
        raise ValueError("PASPO preparation proposal count differs from its budget")
    observations = {key: [] for key, mode in modes.items() if mode == "CHARGE_EV"}
    previous = -np.inf
    for domain in domains:
        now = domain["interval_seconds"]
        if (
            not previous < now
            or len(domain["samples"]) != SAMPLES_PER_DOMAIN
            or not SAMPLES_PER_DOMAIN <= domain["attempts"] <= MAX_DOMAIN_PROPOSALS
        ):
            raise ValueError(
                "PASPO needs complete samples from chronological domains within budget"
            )
        previous = now
        for sample in domain["samples"]:
            for key, unit in sample:
                if key not in observations:
                    raise ValueError(f"Unexpected PASPO sample slot {key}")
                if unit is not None:
                    if not 0 <= unit <= 1:
                        raise ValueError(f"Invalid PASPO normalised sample for {key}")
                    observations[key].append(unit)
    shapes = {}
    for key, values in observations.items():
        x = np.asarray(values, dtype=float)
        if len(x) < 2 or np.ptp(x) <= 1e-6:
            raise ValueError(f"PASPO initialization has no usable samples for {key}")
        fit = np.asarray(stats.beta.fit(x.clip(1e-6, 1 - 1e-6), floc=0, fscale=1)[:2])
        if not np.isfinite(fit).all() or np.min(fit) <= 1e-4:
            raise ValueError(f"PASPO failed to fit Beta shapes for {key}")
        shapes[key] = fit.tolist()
    return shapes


@dataclass
class Allocation:
    view: torch.Tensor
    prefix_intervals: tuple
    bundle: LocalActionBundle


def joint_ratio_and_kl(log_ratios):
    """Likelihood ratio and sampled KL for one site's joint allocation."""
    joint = torch.stack(log_ratios).sum()
    detached = joint.detach()
    return joint.exp(), float(detached.expm1() - detached)


class PASPO(ComparatorInterface):
    requires_deterministic_transition_observation = True

    def __init__(self, config):
        settings = PASPOSettings.model_validate(config["algorithm"]["hyperparameters"])
        super().__init__(config, settings)
        self.modes = settings.fixed_modes
        self.slots = tuple(sorted(self.modes))
        if "CHARGE_EV" not in self.modes.values():
            raise ValueError("PASPO requires explicitly fixed charging modes")
        self.network = AllocationPolicy(len(self.slots))
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=settings.learning_rate)
        self.preparation_seed = (
            config["training"]["seed"]
            if settings.preparation_seed is None
            else settings.preparation_seed
        )
        self.samples = {
            "schema": PREPARATION_SCHEMA,
            "seed": self.preparation_seed,
            "fixed_modes": self.modes,
            "attempts": 0,
            "replay_steps": 0,
            "domains": [],
        }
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
        self.rng = np.random.default_rng(self.preparation_seed)
        self.rollout = []
        self.penalties = settings.reward_penalties
        self.interval_reward_feedback = SoftCPSRewardFeedback(
            measure_ev_excess=self.penalties.ev_excess_kwh > 0,
            measure_terminal_stock=self.penalties.stationary_terminal_deficit_kwh > 0,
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
            shapes = fit_preparation(data, self.modes, self.preparation_seed)
            recorded = data.get("beta_shapes", {})
            if recorded.keys() != shapes.keys() or any(
                not np.allclose(recorded[key], value) for key, value in shapes.items()
            ):
                raise ValueError("PASPO recorded Beta fit differs from its preparation samples")
            self.network.initialise_from_fit(self.slots, recorded)

    def attach_environment(self, **kwargs):
        super().attach_environment(**kwargs)
        if len(self.codec.building_names) != 1 or self.forecasts.step_seconds != 900:
            raise ValueError("PASPO requires one fixed-layout site with 15-minute decisions")
        if self.teacher is not None:
            self.teacher.attach_environment(**kwargs)

    def _domain(self, site):
        status = self.snapshot
        options = self.settings
        group_types = {g.group_id: g.group_type for g in status.groups_for(site)}
        if group_types.keys() != self.modes.keys():
            raise ValueError("PASPO fixed mode map differs from the declared equipment inventory")
        for key, mode in self.modes.items():
            if mode not in MODES[group_types[key]]:
                raise ValueError(
                    f"PASPO fixed mode {mode} is incompatible with {key} ({group_types[key]})"
                )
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
        obs = policy_meter_values(snapshot, site)
        groups = {g.group_id: g for g in snapshot.groups_for(site)}
        values = []
        for key in self.slots:
            group = groups[key]
            row = obs.get(group.module_id, {})
            for field in SLOT_METERS:
                values.extend((np.arcsinh(row.get(field, 0.0)), float(field in row)))
            for kind in SLOT_LIMITS:
                bounds = [
                    c.upper_bound
                    for c in snapshot.constraints
                    if c.owner_agent_id == site
                    and c.active
                    and c.constraint_type == kind
                    and c.upper_bound is not None
                    and (not c.member_group_ids or key in c.member_group_ids)
                ]
                values.extend((np.arcsinh(min(bounds)) if bounds else 0.0, float(bool(bounds))))
            values.extend(float(self.modes[key] == mode) for mode in FIXED_MODES)
            values.extend((float(group.enabled), np.arcsinh(group.max_charge_power_kw)))
        (curve,) = (c for c in snapshot.outlooks if c.site == site)
        return torch.tensor(np.concatenate((values, outlook_vector(curve))), dtype=torch.float32)

    @torch.no_grad()
    def predict(self, observations, deterministic=None, *, context=None):
        (site,) = self.snapshot.agent_ids
        if self.gather:
            self.samples["replay_steps"] += 1
            if len(self.samples["domains"]) >= MAX_DOMAINS:
                return self.teacher.predict(observations, deterministic=True)
        domain = self._domain(site)
        if self.gather:
            ordered = [
                (key, domain.controls[key, 0, "CHARGE_EV"])
                for key in self.slots
                if domain.fixed_modes[key] == "CHARGE_EV"
            ]
            batch, attempts = debias_samples(
                domain.model, ordered, self.rng, MAX_TOTAL_PROPOSALS - self.samples["attempts"]
            )
            self.samples["attempts"] += attempts
            if batch is not None:
                self.samples["domains"].append(
                    {
                        "interval_seconds": self.snapshot.clock_seconds,
                        "attempts": attempts,
                        "samples": batch,
                    }
                )
            return self.teacher.predict(observations, deterministic=True)

        view = self._view(self.snapshot, site)
        state = self.network.encoder(view)
        prefix = torch.zeros(len(self.slots) * 2)
        decisions, trace = {}, []
        groups = {g.group_id: g for g in self.snapshot.groups_for(site)}
        for i, key in enumerate(self.slots):
            mode = domain.fixed_modes[key]
            lower, upper = domain.fraction_bounds(key)
            scale = domain.power_scale_kw(key, mode) if mode != "IDLE" else 0.0
            if mode == "START":
                scale = domain.units[key].programme_kw[0]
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
            decisions[key] = ActionDecision(
                key, mode, fraction, MODES[groups[key].group_type].index(mode)
            )
        bundle = LocalActionBundle(site, tuple(decisions[key] for key in domain.group_order))
        self.sample = Allocation(view, tuple(trace), bundle)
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
            self.samples["beta_shapes"] = fit_preparation(
                self.samples, self.modes, self.preparation_seed
            )
            atomic_json(self.sample_output, self.samples)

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
            order = torch.randperm(sizes).tolist()
            epoch_kl = 0.0
            for start in range(0, sizes, self.settings.minibatch_size):
                indices = order[start : start + self.settings.minibatch_size]
                self.optimizer.zero_grad()
                for i in indices:
                    sample, target = outputs[i]
                    loss = 0.5 * (self.network.critic(sample.view).squeeze() - target).square()
                    if sample.prefix_intervals:
                        hidden = self.network.encoder(sample.view)
                        scores, entropies = [], []
                        for index, prefix, bounds, unit, old_log in sample.prefix_intervals:
                            distribution = self.network.distribution(hidden, index, prefix, bounds)
                            scores.append(distribution.log_prob(unit) - old_log)
                            entropies.append(distribution.entropy())
                        ratio, kl = joint_ratio_and_kl(scores)
                        epoch_kl += kl
                        clip = self.settings.clip_eps
                        adv = advantages[i]
                        loss -= torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
                        loss -= self.settings.entropy_coeff * torch.stack(entropies).sum()
                    (loss / len(indices)).backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()
            if epoch_kl / sizes > self.settings.target_kl:
                break

    def save_checkpoint(self, output_dir, step):
        path = Path(output_dir) / f"paspo-{step}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {
                "slots": self.slots,
                "fixed_modes": self.modes,
                "policy": self.network.state_dict(),
                "opt": self.optimizer.state_dict(),
            },
            path,
        )
        return str(path)

    def load_checkpoint(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if self.slots != state["slots"] or state.get("fixed_modes") != self.modes:
            raise ValueError("PASPO checkpoint fixed-mode inventory differs")
        self.network.load_state_dict(state["policy"])
        self.optimizer.load_state_dict(state["opt"])

    def export_artifacts(self, output_dir, context=None):
        if self.gather:
            return preparation_artifact(self.sample_output, output_dir)
        path = Path(self.save_checkpoint(output_dir, 0))
        return {
            "format": "research_torch",
            "deployable": False,
            "runtime_only_reason": "requires the fixed-mode reservation model",
            "artifacts": [{"agent_index": 0, "path": path.name, "format": "research_torch"}],
        }
