"""Score a frozen policy on a complete block of physical transitions."""

import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from algorithms.configuration.comparators import LearnedSettings, thesis_penalties
from algorithms.runtime.atomic import atomic_json
from algorithms.runtime.inputs import dataset_digest
from algorithms.runtime.resume import leaves
from algorithms.ti_marl.contracts.models import content_hash
from algorithms.ti_marl.learning.operating_reward import (
    THESIS_PROFILE,
    MissingRewardEvidence,
    operating_reward,
)
from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback


def _calendar_origin(inputs):
    calendar_records = [
        item for item in inputs["files"] if "time_axis.calendar_file" in item["references"]
    ]
    records = calendar_records or [
        item
        for item in inputs["files"]
        if any(ref.endswith(".pricing") for ref in item["references"])
    ]
    origins = set()
    for item in records:
        calendar = item.get("table", {}).get("calendar", {})
        if calendar.get("kind") == "timestamp":
            start = datetime.fromisoformat(calendar["start"])
            if start.tzinfo is None:
                if calendar.get("column") == "timestamp_utc":
                    start = start.replace(tzinfo=timezone.utc)
                else:
                    return None
            origins.add(start.astimezone(timezone.utc))
    if len(origins) == 1:
        return origins.pop()
    if origins:
        return None
    schema = inputs["resolved_schema"]
    if schema.get("start_date") and schema.get("timezone"):
        start = datetime.fromisoformat(schema["start_date"])
        if start.tzinfo is None:
            start = start.replace(tzinfo=ZoneInfo(schema["timezone"]))
        return start.astimezone(timezone.utc)
    return None


def _validation_identity(controller, count, seconds):
    runtime = controller.config["runtime"]
    path = Path(runtime["job_dir"]) / "inputs.json"
    fields = dict.fromkeys(
        ("dataset_sha256", "pairing_sha256", "civil_start", "civil_end_exclusive")
    )
    if not path.is_file():
        return fields
    inputs = json.loads(path.read_text(encoding="utf-8"))
    if inputs.get("version") == "algorithms.community_inputs.v1":
        active = controller.community_episode
        entries = [item for item in inputs["episodes"] if item["calendar_episode"] == active.index]
        if len(entries) != 1 or entries[0]["input_identity"] != active.metadata["input_identity"]:
            raise ValueError("Missing or inconsistent input record for the evaluated community")
        entry = entries[0]
        inputs = json.loads((path.parent / entry["report"]).read_text(encoding="utf-8"))
        if inputs["identity_sha256"] != active.metadata["input_identity"]:
            raise ValueError("Validation input report differs from the active community")
    digest = dataset_digest(inputs)
    window = controller.evaluated_policy["window"]
    start, end = window
    origin = _calendar_origin(inputs)
    if origin is not None and start is not None and end == start + count:
        first = origin + timedelta(seconds=int(start) * seconds)
        fields["civil_start"] = first.isoformat()
        fields["civil_end_exclusive"] = (first + timedelta(seconds=count * seconds)).isoformat()
    simulator = controller.config["simulator"]
    fields["dataset_sha256"] = digest
    fields["schema_sha256"] = next(
        item["sha256"] for item in inputs["files"] if "simulator.dataset_path" in item["references"]
    )
    fields["pairing_sha256"] = content_hash(
        {
            "dataset": digest,
            "window": window,
            "members": inputs["building_order"],
            "tracker_episode": controller._episode_execution_history[-1]["tracker_episode"],
            "seed": simulator.get("random_seed"),
            "settlement": simulator.get("community_market"),
            "topology": simulator.get("topology_mode"),
            "seconds": seconds,
            "observation_inputs": sorted(
                (ref, item["sha256"])
                for item in inputs["files"]
                for ref in item["references"]
                if ref.startswith("tracking.action_audit.")
                or ref.rsplit(".", 1)[-1]
                in {"typed_interfaces_dir", "simulator_bindings_path", "issued_forecasts_path"}
            ),
        }
    )
    return fields


class ValidationReturn:
    @classmethod
    def for_episode(cls, controller, *, audited):
        stages = [getattr(unit, "settings", None) for _, unit in leaves(controller.model)]
        learned = next(
            (settings for settings in stages if isinstance(settings, LearnedSettings)), None
        )
        if learned is None and not audited:
            return None
        return cls(
            learned.reward_penalties if learned else thesis_penalties(),
            learned.gamma_per_hour if learned else 0.99,
            len(controller.env.buildings),
            controller.env.seconds_per_time_step,
        )

    def __init__(self, penalties, gamma_per_hour, population, step_seconds):
        self.penalties = penalties
        self.population = population
        self.gamma_per_hour = gamma_per_hour
        self.step_seconds = step_seconds
        self.gamma = gamma_per_hour ** (step_seconds / 3600)
        self.discount = 1.0
        self.count = 0
        self.discounted = self.total = 0.0
        self.missing = Counter()
        self.feedback = SoftCPSRewardFeedback(
            measure_ev_excess=penalties.ev_excess_kwh > 0,
            measure_terminal_stock=penalties.stationary_terminal_deficit_kwh > 0,
        ).transition_info

    def observe(self, info):
        try:
            reward = operating_reward(
                info, reference_sites=self.population, penalties=self.penalties
            )
        except MissingRewardEvidence as error:
            self.missing.update(error.terms)
        else:
            self.discounted += self.discount * reward.value
            self.total += reward.value
        self.discount *= self.gamma
        self.count += 1

    def finish(self, controller, episode):
        valid = self.count > 0 and not self.missing
        runtime = controller.config["runtime"]
        training_seed = next(
            (
                unit.checkpoint_training_seed
                for _, unit in leaves(controller.model)
                if getattr(unit, "checkpoint_training_seed", None) is not None
            ),
            controller.config.get("training", {}).get("seed"),
        )
        trained = any(row["training"] for row in controller._episode_execution_history)
        stage = controller.config["pipeline"][-1]
        payload = {
            **_validation_identity(controller, self.count, self.step_seconds),
            "training_seed": training_seed,
            "fixed_training_inventory": next(
                (
                    unit.validation_training_inventory
                    for _, unit in leaves(controller.model)
                    if getattr(unit, "validation_training_inventory", None) is not None
                ),
                None,
            ),
            "algorithm": stage["algorithm"],
            "observed_view": next(
                (
                    unit.compiler.observed_view
                    for _, unit in leaves(controller.model)
                    if getattr(getattr(unit, "compiler", None), "observed_view", None)
                ),
                None,
            ),
            "actor_readout": next(
                (
                    unit.actor_readout
                    for _, unit in leaves(controller.model)
                    if hasattr(unit, "actor_readout")
                ),
                None,
            ),
            "ev_initialisation_sha256": next(
                (
                    unit.ev_initialisation_sha256
                    for _, unit in leaves(controller.model)
                    if getattr(unit, "ev_initialisation_sha256", None)
                ),
                None,
            ),
            "method_variant": stage.get("hyperparameters", {}).get("method_variant"),
            "training_phase": (stage.get("hyperparameters", {}).get("hierarchy") or {}).get(
                "training_phase"
            ),
            "checkpoint_training_step": next(
                (
                    unit.checkpoint_training_step
                    for _, unit in leaves(controller.model)
                    if getattr(unit, "checkpoint_training_step", None) is not None
                ),
                None,
            ),
            "return_percentile": next(
                (
                    unit.selected_percentile
                    for _, unit in leaves(controller.model)
                    if getattr(unit, "selected_percentile", None) is not None
                ),
                None,
            ),
            "checkpoint_path": None if trained else runtime.get("loaded_checkpoint"),
            "checkpoint_sha256": None if trained else runtime.get("loaded_checkpoint_sha256"),
            "objective": THESIS_PROFILE,
            "policy_sha256": controller.evaluated_policy["sha256"],
            "window": controller.evaluated_policy["window"],
            "reference_sites": self.population,
            "transitions": self.count,
            "seconds_per_step": self.step_seconds,
            "gamma_per_hour": self.gamma_per_hour,
            "penalties": self.penalties.model_dump(),
            "complete": valid,
            "missing_terms_by_interval": dict(self.missing),
            "discounted_return": self.discounted if valid else None,
            "reward_sum": self.total if valid else None,
        }
        folder = Path(controller.config["runtime"]["job_dir"]) / "results" / "validation-return"
        atomic_json(folder / f"episode-{episode}.json", payload)
        return (
            {"Chapter7/validation_return": self.discounted, "Chapter7/reward_sum": self.total}
            if valid
            else {}
        )
