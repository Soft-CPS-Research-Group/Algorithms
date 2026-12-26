"""Paired seven-day evaluation from a continuous BAU history on the static SoftCPS panel."""

import hashlib
import json
import math
import time
from pathlib import Path

from citylearn.internal.comparison import context, digest, inventory
from loguru import logger

from algorithms.runtime.atomic import atomic_json
from algorithms.runtime.weekly_ev_service import WeeklyEVService, paired_ev_service, session_key
from algorithms.ti_marl.runtime.reward_feedback import _settled_cost

STEPS_PER_DAY = 96
WEEK = 7 * STEPS_PER_DAY


def training_tariff(path):
    """One tariff per quarter hour, in dataset order from 1 Jan 2023 to 31 Dec 2024."""
    import numpy as np
    import pandas as pd

    prices = pd.read_parquet(path, columns=["electricity_pricing"])["electricity_pricing"]
    days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    if len(prices) != len(days) * STEPS_PER_DAY:
        raise ValueError("Expected the complete 2023–2024 quarter-hour training tariff series")
    eligible = ~(days.month.isin([2, 5, 8, 11]) & (days.day <= 15))
    values = prices.to_numpy(dtype=float).reshape(len(days), STEPS_PER_DAY)[eligible]
    positive = values[values > 0]
    if not np.isfinite(values).all() or not positive.size:
        raise ValueError("Training tariffs must be finite and include positive prices")
    return float(positive.mean())


def stationary_energy(env):
    values = {
        b.name: float(b.electrical_storage.energy_init)
        for b in env.buildings
        if b.electrical_storage is not None and b.electrical_storage.capacity > 0
    }
    if any(not math.isfinite(value) or value < 0 for value in values.values()):
        raise ValueError("Invalid stationary battery inventory at the week boundary")
    return values


def programme_key(row):
    return (row["member_id"], row["appliance_id"], row["cycle_id"])


def handover_state(env, records, action_digest):
    # Hash physical inputs independently of the selected agent and its checkpoint.
    files = {name: row["sha256"] for name, row in env._input_snapshot.items()}
    pairing = context(env, files)
    plugs = sorted(
        (b.name, c.charger_id, getattr(c.connected_electric_vehicle, "name", None))
        for b in env.buildings
        for c in b.electric_vehicle_chargers
    )
    return digest(
        {
            "context": pairing,
            "inventory": inventory(env),
            "connected_evs": plugs,
            "programmes": sorted(records, key=programme_key),
            "bau_actions_sha256": action_digest,
        }
    )


def run_bau_prefix(controller, start, payload, info):
    """Use the same raw observations, physical action mapping and BAU as the catalogue."""
    actions_hash = hashlib.sha256()
    if start == 0:
        return payload, info, actions_hash.hexdigest()

    from citylearn.base import Environment

    from algorithms.agents.baseline_policies import NormalTargetPolicy
    from algorithms.configuration.agents import RuleBasedAlgorithmConfig

    hp = RuleBasedAlgorithmConfig(
        algorithm="NormalTargetPolicy",
        hyperparameters=dict(storage_min_soc=0.1, storage_max_soc=1.0),
    ).hyperparameters.model_dump(exclude_none=True)
    bau = NormalTargetPolicy({**controller.config, "algorithm": {"hyperparameters": hp}})
    controller._attach_model_environment_metadata(model=bau)
    bau.on_episode_start(episode=0, training=False)
    feedback = getattr(controller.model, "interval_reward_feedback", None)
    logger.info("Replaying {} BAU steps to the weekly handover", start)
    log_interval = controller.config.get("tracking", {}).get("log_progress_interval_seconds", 60.0)
    next_log_at = time.monotonic() + log_interval
    for step in range(start):
        rows, _, _ = controller._entity_adapter.to_agent_observations(payload)
        actions = controller._clip_actions(bau.predict(rows, deterministic=True))
        actions_hash.update(
            json.dumps(actions, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        )
        result = controller.simulator.step(controller._to_env_actions(actions))
        Environment.next_time_step(controller)
        controller.global_step += 1
        if result.terminated or result.truncated:
            raise ValueError("BAU prefix ended before the weekly comparison")
        payload, info = result.observations, dict(result.info)
        if callable(feedback):
            # Stateful post-action meters need an uninterrupted physical history.
            info.update(feedback(controller.env, step, info))
        now = time.monotonic()
        if now >= next_log_at:
            logger.info("BAU handover replay | step {}/{}", step + 1, start)
            next_log_at = now + log_interval
        if step % STEPS_PER_DAY == 0:
            controller._write_phase_progress(
                phase="bau_prefix",
                episode=0,
                step=step,
                episode_total=1,
                step_total=start,
                global_step_total=None,
                force=True,
            )
    logger.info("Reached weekly handover at step {}", start)
    return payload, info, actions_hash.hexdigest()


def pass_service_boundary(controller, initial, records):
    """Supply measured inventory and only already-running appliance profiles at handover."""
    env = controller.env
    accept = getattr(controller.model, "accept_bau_boundary", None)
    if callable(accept):
        running = {programme_key(r) for r in records if r["state"] == "running"}
        profiles = {
            (b.name, a.name, c["cycle_id"]): c["load_profile"]
            for b in env.buildings
            for a in b.deferrable_appliances
            for c in a.deferrable_appliance_simulation.flexibility_schedule
            if (b.name, a.name, c["cycle_id"]) in running
        }
        accept(initial, records, profiles)


class ComparisonWeek:
    """Account settled intervals only; the additional day is for outstanding service."""

    def __init__(self, config):
        self.start = config["start_time_step"]
        self.price = training_tariff(config["training_tariffs_path"])
        path = config.get("bau_result_path")
        self.reference = json.loads(Path(path).expanduser().read_text()) if path else None
        if path and not isinstance(self.reference, dict):
            raise ValueError("Expected a completed BAU weekly result")
        self.costs = []
        self.cohort = set()
        self.evs = WeeklyEVService()
        self.next_step = self.start

    def begin(self, controller, payload, info):
        env = controller.env
        if env.seconds_per_time_step != 900 or env.episode_tracker.episode_start_time_step != 0:
            raise ValueError("Weekly comparisons require quarter hours and a common dataset origin")
        payload, info, history = run_bau_prefix(controller, self.start, payload, info)
        if env.time_step != self.start:
            raise ValueError(
                "BAU prefix reached a different handover interval from the scored week"
            )
        self.evs.begin(env)
        records = [r for r in env.get_deferrable_service_audit()["records"] if r["included"]]
        self.previous_resolved = {
            programme_key(r) for r in records if r["state"] in {"completed", "missed", "cancelled"}
        }
        initial = stationary_energy(env)
        self.initial_by_site = initial
        self.initial = math.fsum(initial.values())
        self.boundary = handover_state(env, records, history)
        if self.reference is not None:
            ref = self.reference
            if (
                ref.get("controller") != "NormalTargetPolicy"
                or ref.get("schema") != "comparison-week-v2"
                or not isinstance(ref.get("ev_sessions"), list)
                or not ref.get("programme_cohort_sha256")
                or ref["start_time_step"] != self.start
                or ref["scored_steps"] != WEEK
                or ref["continuation_steps"] != STEPS_PER_DAY
                or ref["boundary_sha256"] != self.boundary
                or ref["reference_eur_per_kwh"] != self.price
            ):
                raise ValueError("The BAU result has a different handover state, window or tariff")
        pass_service_boundary(controller, initial, records)
        return payload, info

    def record(self, env, step):
        if (
            step != self.next_step
            or env.time_step != step + 1
            or step >= self.start + WEEK + STEPS_PER_DAY
        ):
            raise ValueError("Weekly accounting must follow every completed interval exactly once")
        self.evs.record(env, step, enrol=step < self.start + WEEK)
        if step < self.start + WEEK:
            cost = _settled_cost(env, step)
            if cost is None or not math.isfinite(cost):
                raise ValueError(f"Missing or unordered weekly settlement at step {step}")
            self.costs.append(cost)
        if step + 1 == self.start + WEEK:
            self.final_by_site = stationary_energy(env)
            self.final = math.fsum(self.final_by_site.values())
            records = env.get_deferrable_service_audit()["records"]
            self.cohort = {
                programme_key(r) for r in records if r["included"]
            } - self.previous_resolved
            self.week_service = self.programme_service(records)
            self.week_ev_service = self.evs.summary()
            # Preserve the measured handover for a separate feasibility check.
            # A controller's chosen next-day actions can leave a feasible request unmet.
            for building in env.buildings:
                for charger in getattr(building, "electric_vehicle_chargers", ()):
                    row = self.evs.open.get((building.name, charger.charger_id))
                    if row is None:
                        continue
                    ev = charger.connected_electric_vehicle
                    energy = getattr(getattr(ev, "battery", None), "energy_init", None)
                    if (
                        ev is not None
                        and row["vehicle"] == ev.name
                        and energy is not None
                        and math.isfinite(energy)
                    ):
                        row["week_end_kwh"] = float(energy)
        self.next_step += 1

    def programme_service(self, records, cohort=None):
        cohort = self.cohort if cohort is None else cohort
        states = {state: 0 for state in ("completed", "missed", "pending", "running", "cancelled")}
        energies = {
            name: []
            for name in (
                "requested_energy_kwh",
                "served_energy_kwh",
                "final_unserved_energy_kwh",
                "outstanding_energy_kwh",
            )
        }
        found = set()
        for row in records:
            key = programme_key(row)
            if key in cohort:
                if key in found or not row["included"]:
                    raise ValueError("Duplicate or excluded programme in the weekly service cohort")
                states[row["state"]] += 1
                found.add(key)
                for name, observed in energies.items():
                    value = row.get(name)
                    if value is not None and math.isfinite(value) and value >= 0:
                        observed.append(value)
        if cohort != found:
            raise ValueError("Incomplete weekly programme service audit")
        return {
            **states,
            **{
                name: math.fsum(values) if len(values) == len(cohort) else None
                for name, values in energies.items()
            },
        }

    def finish(self, controller):
        env = controller.env
        if (
            env.time_step != self.start + WEEK + STEPS_PER_DAY
            or self.next_step != env.time_step
            or len(self.costs) != WEEK
        ):
            raise ValueError("Incomplete comparison week or continuation")
        billed = math.fsum(self.costs)
        ev_service = self.evs.summary()
        ev_keys = [session_key(r) for r in self.evs.sessions]
        cohort_hash = digest(sorted(ev_keys, key=lambda key: json.dumps(key)))
        programme_hash = digest(sorted(self.cohort))
        reference = self.reference
        if reference is not None and (
            reference.get("ev_cohort_sha256") != cohort_hash
            or reference.get("programme_cohort_sha256") != programme_hash
        ):
            raise ValueError("The service cohort differs from the paired BAU week")
        paired = paired_ev_service(
            self.evs.sessions,
            reference["ev_sessions"] if reference is not None else self.evs.sessions,
        )
        after = stationary_energy(env)
        if (
            self.initial_by_site.keys() != self.final_by_site.keys()
            or after.keys() != self.initial_by_site.keys()
        ):
            raise ValueError("Stationary batteries changed during a static comparison week")
        adjustment = -self.price * (self.final - self.initial)
        deficit_cost = ev_service["deficit_cost_eur"] if not ev_service["pending_count"] else None
        net = env.net_electricity_consumption
        scored_net = net[self.start : self.start + WEEK] if net is not None else []
        if len(scored_net) != WEEK or not all(math.isfinite(value) for value in scored_net):
            raise ValueError("Missing or non-finite grid exchange in the scored week")
        scored_import_peak = max(0.0, max(scored_net)) * 3600 / env.seconds_per_time_step
        records = env.get_deferrable_service_audit()["records"]
        due = (
            {
                programme_key(r)
                for r in records
                if r["included"] and self.start <= r["deadline_time_step"] < self.start + WEEK
            }
            if all(r.get("deadline_time_step") is not None for r in records if r["included"])
            else None
        )
        result = {
            "schema": "comparison-week-v2",
            "ev_cohort_sha256": cohort_hash,
            "programme_cohort_sha256": programme_hash,
            "matched_ev_service": paired,
            "ev_service_at_week_end": self.week_ev_service,
            "same_evs_after_continuation": ev_service,
            "ev_sessions": self.evs.sessions,
            "equal_service_billed_eur": billed + deficit_cost if deficit_cost is not None else None,
            "equal_service_adjusted_eur": billed + adjustment + deficit_cost
            if deficit_cost is not None
            else None,
            "controller": controller.config["pipeline"][0]["algorithm"],
            "start_time_step": self.start,
            "scored_steps": WEEK,
            "continuation_steps": STEPS_PER_DAY,
            "boundary_sha256": self.boundary,
            "reference_eur_per_kwh": self.price,
            "billed_eur": billed,
            "scored_import_peak_kw": scored_import_peak,
            "initial_stationary_kwh": self.initial,
            "final_stationary_kwh": self.final,
            "adjusted_eur": billed + adjustment,
            "stationary_kwh_by_site": {
                site: {
                    "initial": initial,
                    "week_end": self.final_by_site[site],
                    "after_continuation": after[site],
                    "restoration_deficit": max(0.0, initial - after[site]),
                }
                for site, initial in self.initial_by_site.items()
            },
            "programme_requests": [
                {
                    name: r.get(name)
                    for name in (
                        "member_id",
                        "appliance_id",
                        "cycle_id",
                        "deadline_time_step",
                        "start_time_step",
                        "state",
                        "requested_energy_kwh",
                        "final_unserved_energy_kwh",
                        "outstanding_energy_kwh",
                    )
                }
                for r in records
                if programme_key(r) in self.cohort
            ],
            "programme_service_at_week_end": self.week_service,
            "same_programmes_after_continuation": self.programme_service(records),
            "programmes_due_in_scored_week": self.programme_service(records, due)
            if due is not None
            else None,
        }
        hp = controller.config["pipeline"][0].get("hyperparameters", {})
        if hp.get("forecast") == "perfect_week":
            result["oracle_scope"] = {
                "objective": "minimum_weekly_deadline_deficit_then_adjusted_weekly_cost",
                "continuation": "outstanding_requests_and_per_battery_restoration",
                "optimised_intervals": WEEK + STEPS_PER_DAY,
                "billed_intervals": WEEK,
                "weekly_adjusted_bill_lower_bound_certified": False,
            }
        atomic_json(
            Path(controller.config["runtime"]["job_dir"]) / "results/comparison-week.json", result
        )
