"""Paired seven-day evaluation from a continuous BAU history on the static SoftCPS panel."""

import hashlib
import json
import math
from pathlib import Path

from citylearn.internal.comparison import context, digest, inventory

from algorithms.runtime.atomic import atomic_json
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
    return payload, info, actions_hash.hexdigest()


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

    def begin(self, controller, payload, info):
        env = controller.env
        if env.seconds_per_time_step != 900 or env.episode_tracker.episode_start_time_step != 0:
            raise ValueError("Weekly comparisons require quarter hours and a common dataset origin")
        payload, info, history = run_bau_prefix(controller, self.start, payload, info)
        records = [r for r in env.get_deferrable_service_audit()["records"] if r["included"]]
        self.previous_resolved = {
            programme_key(r) for r in records if r["state"] in {"completed", "missed", "cancelled"}
        }
        initial = stationary_energy(env)
        self.initial = math.fsum(initial.values())
        self.boundary = handover_state(env, records, history)
        if self.reference is not None:
            ref = self.reference
            if (
                ref["controller"] != "NormalTargetPolicy"
                or ref["schema"] != "comparison-week-v1"
                or ref["start_time_step"] != self.start
                or ref["scored_steps"] != WEEK
                or ref["continuation_steps"] != STEPS_PER_DAY
                or ref["boundary_sha256"] != self.boundary
                or ref["reference_eur_per_kwh"] != self.price
            ):
                raise ValueError("The BAU result has a different handover state, window or tariff")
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
        return payload, info

    def record(self, env, step):
        if env.time_step != step + 1:
            raise ValueError("Weekly accounting must follow the completed physical interval")
        if step < self.start + WEEK:
            cost = _settled_cost(env, step)
            if cost is None or not math.isfinite(cost) or step != self.start + len(self.costs):
                raise ValueError(f"Missing or unordered weekly settlement at step {step}")
            self.costs.append(cost)
        if step + 1 == self.start + WEEK:
            self.final = math.fsum(stationary_energy(env).values())
            records = env.get_deferrable_service_audit()["records"]
            self.cohort = {
                programme_key(r) for r in records if r["included"]
            } - self.previous_resolved
            self.week_service = self.programme_service(records)

    def programme_service(self, records):
        states = {state: 0 for state in ("completed", "missed", "pending", "running", "cancelled")}
        found = set()
        for row in records:
            key = programme_key(row)
            if key in self.cohort:
                if key in found or not row["included"]:
                    raise ValueError("Duplicate or excluded programme in the weekly service cohort")
                states[row["state"]] += 1
                found.add(key)
        if self.cohort != found:
            raise ValueError("Incomplete weekly programme service audit")
        return states

    def finish(self, controller):
        env = controller.env
        if env.time_step != self.start + WEEK + STEPS_PER_DAY or len(self.costs) != WEEK:
            raise ValueError("Incomplete comparison week or continuation")
        billed = math.fsum(self.costs)
        result = {
            "schema": "comparison-week-v1",
            "controller": controller.config["pipeline"][0]["algorithm"],
            "start_time_step": self.start,
            "scored_steps": WEEK,
            "continuation_steps": STEPS_PER_DAY,
            "boundary_sha256": self.boundary,
            "reference_eur_per_kwh": self.price,
            "billed_eur": billed,
            "initial_stationary_kwh": self.initial,
            "final_stationary_kwh": self.final,
            "adjusted_eur": billed - self.price * (self.final - self.initial),
            "programme_service_at_week_end": self.week_service,
            "same_programmes_after_continuation": self.programme_service(
                env.get_deferrable_service_audit()["records"]
            ),
        }
        atomic_json(
            Path(controller.config["runtime"]["job_dir"]) / "results/comparison-week.json", result
        )
