"""PASPO on the thesis's fixed-mode, continuous charging allocation."""

import json
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch import nn
from torch.nn import functional as F

from algorithms.agents.baseline_policies import NormalTargetPolicy
from algorithms.comparators.archive_source import (
    check_source,
    civil_interval,
    collect_source,
    read_sources,
)
from algorithms.comparators.constructor import MODES
from algorithms.comparators.hybrid_networks import mlp
from algorithms.comparators.interface import (
    ComparatorInterface,
    IndividualDomain,
    preparation_artifact,
)
from algorithms.comparators.observation_features import READING_WIDTH
from algorithms.comparators.reduced_views import (
    EQUIPMENT_FIELDS,
    FAULT_MODES,
    HORIZON,
    fault_flags,
    meter_vector,
    released_parts,
    site_context,
    site_fields,
    site_width,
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

PREPARATION_SCHEMA = "paspo-debias-v3"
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
    unit = None if hi - lo <= 1e-7 else float((value - lo) / (hi - lo))
    if unit is not None and not 0.0 < unit < 1.0:
        raise ReservationInfeasible("Uniform proposal is on the boundary of a continuous slot")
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


FIXED_MODES = ("IDLE", "START", "CHARGE_EV")


class AllocationView:
    """Fixed-layout observation shared with other policies in the allocation comparison."""

    def __init__(self, slots, site, registry):
        self.slots = slots
        self.fields = site_fields(registry)
        declared = registry.for_agent(site).constraints
        names = [
            "charging_headroom_kw",
            "export_headroom_kw",
            *(
                f"{direction}_phase_{phase}_headroom_kw"
                for direction in ("charging", "export")
                for phase in ("L1", "L2", "L3")
            ),
            *(
                name
                for name, cfg in declared.items()
                if isinstance(cfg, dict) and cfg.get("members")
            ),
        ]
        self.limits = tuple(sorted({f"{site}:{name}" for name in names}))
        self.width = (
            site_width(self.fields, incentive=True)
            + len(slots)
            * (len(EQUIPMENT_FIELDS) * READING_WIDTH + len(FAULT_MODES) + len(FIXED_MODES) + 2)
            + len(self.limits) * (2 * HORIZON + 3 + len(slots))
        )

    def encode(self, snapshot, site, fixed_modes):
        shared, equipment = released_parts(snapshot, site)
        groups = {g.group_id: g for g in snapshot.groups_for(site)}
        curve = next(c for c in snapshot.outlooks if c.site == site)
        values = list(site_context(snapshot, site, curve, self.fields, shared, incentive=True))
        for key in self.slots:
            group = groups[key]
            parts = equipment.get(group.module_id, {})
            values.extend(meter_vector(parts, EQUIPMENT_FIELDS))
            values.extend(fault_flags(snapshot, site, parts))
            values.extend(float(fixed_modes[key] == mode) for mode in FIXED_MODES)
            values.extend((float(group.enabled), np.arcsinh(group.max_charge_power_kw)))
        limits = {
            c.constraint_id: c
            for c in snapshot.constraints
            if c.owner_agent_id == site and c.active
        }
        if set(limits) - set(self.limits):
            raise ValueError("Unexpected constraint in the reduced fixed layout")
        for key in self.limits:
            limit = limits.get(key)
            exists = limit is not None
            values.extend(
                (
                    float(exists),
                    np.arcsinh(limit.upper_bound or 0.0) if exists else 0.0,
                    np.arcsinh(limit.nameplate_kw or 0.0) if exists else 0.0,
                )
            )
            weights = {} if not exists else dict(limit.member_group_coefficients)
            members = set(limit.member_group_ids or self.slots) if exists else set()
            values.extend(weights.get(slot, float(slot in members)) for slot in self.slots)
            envelope = snapshot.reservation_envelopes.get(key, ())
            for j in range(HORIZON):
                values.extend((np.arcsinh(envelope[j]), 1.0) if j < len(envelope) else (0.0, 0.0))
        return torch.tensor(values, dtype=torch.float32)


class AllocationPolicy(nn.Module):
    def __init__(self, slots, inputs):
        super().__init__()
        self.encoder = mlp(inputs, 128, 128)
        self.heads = nn.ModuleList(mlp(128 + 2 * slots + 2, 128, 2) for _ in range(slots))
        self.critic = mlp(inputs, 128, 1)

    def distribution(self, context, index, prefix, interval):
        parameters = self.heads[index](torch.cat((context, prefix, interval.to(context.dtype))))
        return torch.distributions.Beta(*(F.softplus(parameters.double()) + 1e-4))

    def initialise_from_fit(self, keys, shapes):
        with torch.no_grad():
            for key, head in zip(keys, self.heads, strict=True):
                if key in shapes:
                    # Invert the distribution head's softplus and shape floor.
                    shifted = np.asarray(shapes[key], dtype=np.float64) - 1e-4
                    head[-1].bias.copy_(torch.from_numpy(shifted + np.log(-np.expm1(-shifted))))


def fit_preparation(payload, modes, seed, manifest, site, reservation_contract):
    if (
        payload.get("schema") != PREPARATION_SCHEMA
        or payload.get("seed") != seed
        or payload.get("fixed_modes") != modes
        or payload.get("reservation_contract") != reservation_contract
    ):
        raise ValueError(
            "PASPO requires the matching v3 preparation, reservation settings, fixed modes and seed"
        )
    check_source(payload["provenance"], manifest, teacher="bau", site=site)
    start, stop = payload["replay_start"], payload["replay_end_exclusive"]
    if stop - start != payload["replay_steps"] or stop <= start:
        raise ValueError("PASPO replay length differs from its source interval")
    for step in range(start, stop):
        civil_interval(payload["provenance"], step, "train")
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
            or not start * 900 <= now < stop * 900
            or now % 900 != 0
            or len(domain["samples"]) != SAMPLES_PER_DOMAIN
            or not SAMPLES_PER_DOMAIN <= domain["attempts"] <= MAX_DOMAIN_PROPOSALS
        ):
            raise ValueError(
                "PASPO needs complete samples from chronological domains within budget"
            )
        previous = now
        order = domain["charging_slots"]
        if not order or order != sorted(set(order)) or set(order) - observations.keys():
            raise ValueError("Invalid PASPO preparation charging-slot order")
        for sample in domain["samples"]:
            if [key for key, _ in sample] != order:
                raise ValueError("PASPO preparation sample differs from its fixed-mode domain")
            for key, unit in sample:
                if key not in observations:
                    raise ValueError(f"Unexpected PASPO sample slot {key}")
                if unit is not None:
                    if not 0 < unit < 1:
                        raise ValueError(f"Invalid PASPO normalised sample for {key}")
                    observations[key].append(unit)
    shapes = {}
    for key, values in observations.items():
        x = np.asarray(values, dtype=float)
        if len(x) == 0:
            continue  # This control was always a singleton in preparation.
        if len(x) < 2 or np.ptp(x) <= 1e-6:
            raise ValueError(f"PASPO initialization has no usable samples for {key}")
        fit = np.asarray(stats.beta.fit(x, floc=0, fscale=1)[:2])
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


def fixed_allocation_domain(status, site, modes, options, *, preparation=False):
    """Build the same current modes, lexicographic slots and reservations for every reduced policy."""
    group_types = {g.group_id: g.group_type for g in status.groups_for(site)}
    if group_types.keys() != modes.keys():
        raise ValueError("PASPO fixed mode map differs from the declared equipment inventory")
    for key, mode in modes.items():
        if mode not in MODES[group_types[key]]:
            raise ValueError(
                f"PASPO fixed mode {mode} is incompatible with {key} ({group_types[key]})"
            )
    inputs = read_site_inputs(status, site, 900, options.ev_service_tolerance_ratio)
    # Optimise protected service inside the fixed-mode problem. An unrestricted
    # service optimum can require starting the washer in a slot declared IDLE.
    individual = IndividualDomain(status, site, 900, options.ev_service_tolerance_ratio, 0)
    fixed = {}
    equipment = []
    for unit in inputs.equipment:
        options_now = individual.equipment_modes(unit.key)
        requested = modes[unit.key]
        mode = requested if requested in options_now else "IDLE"
        if mode not in options_now:
            raise ReservationInfeasible(f"{unit.key} cannot take its fixed mode {mode}")
        fixed[unit.key] = mode
        equipment.append(
            replace(
                unit,
                modes=tuple(
                    replace(port, available_now=port.available_now and port.name == mode)
                    for port in unit.modes
                ),
            )
        )
    inputs = replace(inputs, equipment=tuple(equipment))
    domain = SiteReservation.plan(
        inputs,
        step_seconds=900,
        group_order=tuple(sorted(u.key for u in inputs.equipment)),
        reserve_programmes_in_certified_window=options.reserve_programmes_in_certified_window,
        budget_seconds=options.sample_domain_budget_seconds
        if preparation
        else options.reservation_budget_seconds,
    )
    if set(domain.units) != set(modes):
        raise ValueError("PASPO fixed mode map differs from the declared equipment inventory")
    for key in domain.group_order:
        domain.select_mode(key, fixed[key])
    return domain


def deterministic_beta(distribution, statistic):
    if statistic == "mean":
        return distribution.mean
    alpha, beta = distribution.concentration1, distribution.concentration0
    # Conditional heads produce a scalar. At two boundary modes use the lower
    # allocation; the uniform distribution also admits its mean as a mode.
    if alpha == 1 and beta == 1:
        return distribution.mean
    if alpha < 1 and beta < 1:
        return alpha.new_tensor(0.0)
    if alpha <= 1 and beta >= 1:
        return alpha.new_tensor(0.0)
    if beta <= 1:
        return alpha.new_tensor(1.0)
    return (alpha - 1) / (alpha + beta - 2)


class PASPO(ComparatorInterface):
    requires_deterministic_transition_observation = True

    def __init__(self, config):
        settings = PASPOSettings.model_validate(config["algorithm"]["hyperparameters"])
        super().__init__(config, settings)
        self.modes = settings.fixed_modes
        self.slots = tuple(sorted(self.modes))
        if "CHARGE_EV" not in self.modes.values():
            raise ValueError("PASPO requires explicitly fixed charging modes")
        sites = (
            config["simulator"].get("building_ids") or self.compiler.interface_registry.agent_ids
        )
        if len(sites) != 1:
            raise ValueError("Select exactly one reduced site")
        self.site = sites[0]
        self.view = AllocationView(self.slots, self.site, self.compiler.interface_registry)
        self.network = AllocationPolicy(len(self.slots), self.view.width)
        self.manifest = (
            read_sources(settings.archive_sources_path) if settings.phase != "evaluate" else None
        )
        self.training_steps = 0
        self.checkpoint_training_seed = config["training"]["seed"]
        self.training_episodes = config["training"]["episodes"]
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=settings.learning_rate)
        self.preparation_seed = (
            config["training"]["seed"]
            if settings.preparation_seed is None
            else settings.preparation_seed
        )
        self.reservation_contract = settings.model_dump(
            include={
                "ev_service_tolerance_ratio",
                "reservation_error_kw",
                "metered_export_reserve",
                "reserve_programmes_in_certified_window",
                "coordinator_condition",
            }
        )
        self.samples = {
            "schema": PREPARATION_SCHEMA,
            "seed": self.preparation_seed,
            "fixed_modes": self.modes,
            "reservation_contract": self.reservation_contract,
            "short_budget": settings.short_budget_transitions,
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
        if self.settings.phase in {"gather", "train"}:
            self.provenance = collect_source(
                context["config"], self.manifest, teacher="bau" if self.gather else "paspo"
            )
            check_source(
                self.provenance,
                self.manifest,
                teacher="bau" if self.gather else "paspo",
                site=self.site,
            )
        if self.gather:
            self.samples["provenance"] = self.provenance
        if self.settings.phase == "train":
            if not self.settings.samples_path:
                raise ValueError(
                    "PASPO train requires the de-biasing archive generated by the BAU replay"
                )
            data = json.loads(Path(self.settings.samples_path).read_text())
            if (
                data["provenance"]["operating_inputs_sha256"]
                != self.provenance["operating_inputs_sha256"]
            ):
                raise ValueError("PASPO requires the reservation inputs used in BAU preparation")
            shapes = fit_preparation(
                data,
                self.modes,
                self.preparation_seed,
                self.manifest,
                self.site,
                self.reservation_contract,
            )
            if data["short_budget"] != self.settings.short_budget_transitions:
                raise ValueError("PASPO preparation and PPO must declare the same short budget")
            self.online_budget = self.settings.short_budget_transitions - data["replay_steps"]
            if self.online_budget <= 0:
                raise ValueError("BAU preparation exhausts PASPO's short training budget")
            self.budget_evidence = {
                "short_budget": self.settings.short_budget_transitions,
                "bau_transitions": data["replay_steps"],
                "rejection_proposals": data["attempts"],
                "ppo_transitions": self.online_budget,
                "preparation_source": data["provenance"],
            }
            atomic_json(path / "paspo-training-budget.json", self.budget_evidence)
            recorded = data.get("beta_shapes", {})
            if recorded.keys() != shapes.keys() or any(
                not np.allclose(recorded[key], value) for key, value in shapes.items()
            ):
                raise ValueError("PASPO recorded Beta fit differs from its preparation samples")
            self.fitted_slots = set(shapes)
            self.network.initialise_from_fit(self.slots, recorded)

    def attach_environment(self, **kwargs):
        super().attach_environment(**kwargs)
        if len(self.codec.building_names) != 1 or self.forecasts.step_seconds != 900:
            raise ValueError("PASPO requires one fixed-layout site with 15-minute decisions")
        if self.teacher is not None:
            self.teacher.attach_environment(**kwargs)

    def _domain(self, status, site):
        return fixed_allocation_domain(
            status, site, self.modes, self.settings, preparation=self.gather
        )

    @torch.no_grad()
    def predict(self, observations, deterministic=None, *, context=None):
        (site,) = self.snapshot.agent_ids
        if site != self.site:
            raise ValueError("Reduced site differs from the declared fixed inventory")
        if self.gather or (self.settings.phase == "train" and not deterministic):
            clock = int(self.snapshot.clock_seconds // 900)
            civil_interval(self.provenance, clock, "train")
        if self.gather:
            if self.samples["replay_steps"] + 1 >= self.settings.short_budget_transitions:
                raise ValueError("BAU preparation exhausts PASPO’s short interaction budget")
            expected = self.samples.setdefault("replay_start", clock) + self.samples["replay_steps"]
            if expected != clock:
                raise ValueError("PASPO BAU preparation must be one consecutive replay")
            self.samples["replay_steps"] += 1
            self.samples["replay_end_exclusive"] = clock + 1
            if len(self.samples["domains"]) >= MAX_DOMAINS:
                return self.teacher.predict(observations, deterministic=True)
        if (
            self.settings.phase == "train"
            and not deterministic
            and self.training_steps >= self.online_budget
        ):
            raise ValueError("PASPO exceeds the short budget after counting BAU preparation")
        try:
            domain = self._domain(self.snapshot, site)
        except ReservationInfeasible:
            if not self.gather:
                raise
            # Empty fixed-mode polytopes are ineligible for de-biasing. Preserve the
            # BAU transition in the short-budget accounting and continue chronologically.
            return self.teacher.predict(observations, deterministic=True)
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
                        "charging_slots": [key for key, _ in ordered],
                        "attempts": attempts,
                        "samples": batch,
                    }
                )
            return self.teacher.predict(observations, deterministic=True)

        view = self.view.encode(self.snapshot, site, domain.fixed_modes)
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
            interval = torch.tensor([lower * scale, upper * scale], dtype=torch.float64)
            if width * scale > 1e-7:
                if key not in self.fitted_slots:
                    raise ValueError(
                        f"{key} has a stochastic interval without a fitted preparation head"
                    )
                distribution = self.network.distribution(state, i, prefix, interval)
                # Score the latent that was drawn. Clamping before log_prob would turn
                # continuous Beta tails into atoms while still scoring their densities.
                if deterministic:
                    sample = deterministic_beta(distribution, self.settings.deterministic_statistic)
                else:
                    sample = distribution.sample()
                fraction = lower + width * float(sample)
                if not deterministic:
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

    def _prepare_outlook(self, snapshot, payload, info):
        snapshot = super()._prepare_outlook(snapshot, payload, info)
        if self.settings.coordinator_condition == "neutral":
            return snapshot
        record = self.archive.at(snapshot.clock_seconds).get(self.site, {}) if self.archive else {}
        values = record.get("coordinator_curve")
        if values is None:
            raise ValueError("Missing issued coordinator curve for the reduced allocation")
        start = float(record["valid_from_seconds"])
        if record["interval_seconds"] != 900:
            raise ValueError("PASPO coordinator curve must use quarter-hour intervals")
        elapsed = (snapshot.clock_seconds - start) / 900
        first = int(elapsed)
        if first < 0 or first != elapsed:
            raise ValueError("Issued coordinator curve is not aligned with the current interval")
        signal = tuple(float(v) for v in values[first : first + HORIZON])
        if len(signal) != HORIZON or not np.isfinite(signal).all():
            raise ValueError("Issued coordinator curve must cover the next 96 intervals")
        return replace(snapshot, incentive=signal)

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
                self.samples,
                self.modes,
                self.preparation_seed,
                self.manifest,
                self.site,
                self.reservation_contract,
            )
            atomic_json(self.sample_output, self.samples)
        if (
            training
            and episode + 1 == self.training_episodes
            and self.training_steps != self.online_budget
        ):
            raise ValueError(
                f"PASPO completed {self.training_steps} online transitions; its remaining short budget is {self.online_budget}"
            )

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
        self.training_steps += 1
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
            bootstrap = 0.0
            ending_rollout = truncated or (
                update_step and len(self.rollout) + 1 >= self.settings.rollout_steps
            )
            if not terminated and ending_rollout:
                next_domain = self._domain(self.following, bundle.agent_id)
                next_view = self.view.encode(
                    self.following, bundle.agent_id, next_domain.fixed_modes
                )
                bootstrap = float(self.network.critic(next_view))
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
                            entropies.append(
                                distribution.entropy() + (bounds[1] - bounds[0]).double().log()
                            )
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

    def evaluation_policy_state(self):
        if self.gather:
            return ("bau", self.provenance["teacher_parameters"]), {}
        identity = {
            "schema": PREPARATION_SCHEMA,
            "fixed_modes": self.modes,
            "slots": self.slots,
            "site_fields": self.view.fields,
            "limit_keys": self.view.limits,
            "reservation": self.reservation_contract,
            "fitted_slots": sorted(self.fitted_slots),
            "deterministic_statistic": self.settings.deterministic_statistic,
        }
        return identity, {
            key: value
            for key, value in self.network.state_dict().items()
            if not key.startswith("critic.")
        }

    def save_checkpoint(self, output_dir, step):
        path = Path(output_dir) / f"paspo-{step}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {
                "view_schema": PREPARATION_SCHEMA,
                "training_seed": self.checkpoint_training_seed,
                "reservation_contract": self.reservation_contract,
                "fitted_slots": sorted(self.fitted_slots),
                "coordinator_condition": self.settings.coordinator_condition,
                "site_fields": self.view.fields,
                "limit_keys": self.view.limits,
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
        if (
            state.get("view_schema") != PREPARATION_SCHEMA
            or state.get("reservation_contract") != self.reservation_contract
            or state.get("site_fields") != self.view.fields
            or state.get("limit_keys") != self.view.limits
            or self.slots != state["slots"]
            or state.get("fixed_modes") != self.modes
        ):
            raise ValueError("PASPO checkpoint fixed-mode inventory differs")
        if self.settings.coordinator_condition != state["coordinator_condition"]:
            raise ValueError("PASPO evaluation must retain its trained coordinator condition")
        self.checkpoint_training_seed = state["training_seed"]
        self.fitted_slots = set(state["fitted_slots"])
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
