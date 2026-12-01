"""Pair a Stage 4 reset with a dated measurement from an uninterrupted BAU job."""

import hashlib
import json
import math
from datetime import timedelta
from pathlib import Path

from algorithms.runtime.atomic import atomic_json
from algorithms.runtime.comparison_week import stationary_energy
from algorithms.runtime.inputs import dataset_digest
from algorithms.runtime.validation_return import _calendar_origin


def _energy(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid measured energy at BAU handover")
    return value


def inventory(env):
    step = env.time_step
    absolute = env.episode_tracker.episode_start_time_step + step
    connected = []
    for building in env.buildings:
        for charger in building.electric_vehicle_chargers or ():
            ev = charger.connected_electric_vehicle
            if ev is None:
                continue
            schedule = charger.charger_simulation
            audit = env._kpi_service
            session = audit._normal_ev_id(
                audit._safe_sequence_value(schedule.electric_vehicle_session_id, step)
            )
            remaining = audit._safe_sequence_value(schedule.electric_vehicle_departure_time, step)
            target = audit._safe_sequence_value(
                schedule.electric_vehicle_required_soc_departure, step
            )
            connected.append(
                {
                    "site": building.name,
                    "charger": charger.charger_id,
                    "vehicle": ev.name,
                    "session": session,
                    "departure_in_steps": _energy(remaining),
                    "target_soc": _energy(target),
                    "energy_kwh": _energy(ev.battery.energy_init),
                    "capacity_kwh": _energy(ev.battery.capacity),
                }
            )
    programmes = []
    profiles = {
        (building.name, appliance.name, cycle["cycle_id"]): cycle["load_profile"]
        for building in env.buildings
        for appliance in building.deferrable_appliances or ()
        for cycle in appliance.deferrable_appliance_simulation.flexibility_schedule
    }
    for row in env.get_deferrable_service_audit()["records"]:
        # A cycle completed before the handover can still be offered by a sliced
        # input file. Include its status through the original service deadline.
        if row["earliest_start_time_step"] >= absolute or row["deadline_time_step"] < absolute:
            continue
        key = (row["member_id"], row["appliance_id"], row["cycle_id"])
        remaining_profile = []
        if row["state"] in {"running", "pending"}:
            profile = profiles.get(key)
            if profile is None or len(profile) == 0:
                raise ValueError(f"No physical programme profile for {key}")
            elapsed = absolute - row["start_time_step"] if row["state"] == "running" else 0
            if not 0 <= elapsed < len(profile):
                raise ValueError(f"Invalid running programme position for {key}")
            remaining_profile = [_energy(value) for value in profile[elapsed:]]
        programmes.append(
            {
                "site": row["member_id"],
                "appliance": row["appliance_id"],
                "cycle": row["cycle_id"],
                "state": row["state"],
                "remaining_profile_kwh": remaining_profile,
                "earliest_in_steps": min(0, row["earliest_start_time_step"] - absolute),
                "latest_in_steps": row["latest_start_time_step"] - absolute,
                "deadline_in_steps": row["deadline_time_step"] - absolute,
                "since_start": absolute - row["start_time_step"]
                if row["start_time_step"] is not None
                else None,
                "requested_kwh": _energy(row["requested_energy_kwh"]),
                "served_kwh": _energy(row["served_energy_kwh"]),
            }
        )
    return {
        "members": sorted(b.name for b in env.buildings),
        "stationary_kwh": stationary_energy(env),
        "connected_evs": sorted(connected, key=lambda x: (x["site"], x["charger"])),
        "programmes": sorted(programmes, key=lambda x: (x["site"], x["appliance"], x["cycle"])),
    }


def _same_state(expected, actual):
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            _same_state(expected[k], actual[k]) for k in expected
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _same_state(a, b) for a, b in zip(expected, actual)
        )
    if type(expected) in (float, int) and type(actual) in (float, int):
        return math.isclose(expected, actual, rel_tol=0, abs_tol=1e-6)
    return type(expected) is type(actual) and expected == actual


def _dated_inputs(controller):
    inputs = json.loads((Path(controller.config["runtime"]["job_dir"]) / "inputs.json").read_text())
    origin = _calendar_origin(inputs)
    if origin is None or controller.env.seconds_per_time_step != 900:
        raise ValueError(
            "The annual BAU handover requires an unambiguous UTC quarter-hour calendar"
        )
    return origin, inputs


class BAUHandoverRecorder:
    def __init__(self, controller, boundary):
        self.origin, self.inputs = _dated_inputs(controller)
        self.boundary = boundary
        self.actions = hashlib.sha256()
        self.transitions = 0
        self.written = False
        if controller.env.episode_tracker.episode_start_time_step != 0:
            raise ValueError("The BAU history must begin at the source dataset origin")

    def observe(self, controller, actions):
        if self.written:
            return
        step = controller.env.time_step
        if step != self.transitions:
            raise ValueError("Discontinuous BAU history")
        if step < self.boundary:
            self.actions.update(
                json.dumps(actions, separators=(",", ":"), allow_nan=False).encode() + b"\n"
            )
            self.transitions += 1
            return
        record = {
            "schema": "chapter7-bau-handover-v1",
            "policy": "NormalTargetPolicy",
            "source_dataset_sha256": dataset_digest(self.inputs),
            "source_input_sha256": self.inputs["identity_sha256"],
            "history_start_utc": self.origin.isoformat(),
            "handover_utc": (self.origin + timedelta(minutes=15 * step)).isoformat(),
            "history_intervals": step,
            "requested_actions_sha256": self.actions.hexdigest(),
            "state": inventory(controller.env),
        }
        atomic_json(
            Path(controller.config["runtime"]["job_dir"]) / "results/bau-handover.json", record
        )
        self.written = True


def verify_annual_origin(controller):
    import re
    from datetime import datetime

    hp = controller.model.settings
    if not hp.bau_handover_path:
        return {"initial_state": "measured_dataset_reset", "bau_origin_verified": False}
    content = Path(hp.bau_handover_path).expanduser().read_bytes()
    fingerprint = hashlib.sha256(content).hexdigest()
    if fingerprint != hp.bau_handover_sha256:
        raise ValueError("BAU handover SHA-256 mismatch")
    record = json.loads(content)
    origin, _ = _dated_inputs(controller)
    if (
        record.get("schema") != "chapter7-bau-handover-v1"
        or record.get("policy") != "NormalTargetPolicy"
        or any(
            not re.fullmatch(r"[a-f0-9]{64}", str(record.get(k, "")))
            for k in ("source_dataset_sha256", "source_input_sha256", "requested_actions_sha256")
        )
        or type(record.get("history_intervals")) is not int
        or record["history_intervals"] < 1
        or datetime.fromisoformat(record["handover_utc"]) != origin
        or datetime.fromisoformat(record["history_start_utc"])
        + timedelta(minutes=15 * record["history_intervals"])
        != origin
        or controller.env.episode_tracker.episode_start_time_step != 0
        or controller.env.time_step != 0
    ):
        raise ValueError("Invalid history or date on the annual BAU handover")
    actual = inventory(controller.env)
    for key, value in actual.items():
        if not _same_state(record["state"].get(key), value):
            raise ValueError(f"Annual dataset reset differs from measured BAU history: {key}")
    return {
        "initial_state": "measured_community_bau",
        "bau_origin_verified": True,
        "bau_handover_sha256": fingerprint,
    }
