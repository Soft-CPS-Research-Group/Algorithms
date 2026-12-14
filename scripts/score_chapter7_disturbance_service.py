"""Pair service loss and check sustained recovery for each Stage 5 disturbance."""

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.runtime.atomic import file_hash
from scripts.audit_chapter7_disturbance_windows import audit
from scripts.score_chapter7_annual import BATTERY_COLUMNS, EPSILON, export_table, read_json, score

CORRECTION_STATUS = {"no_equipment": 0, "unchanged": 1, "disturbance": 1, "corrected": 2}


def key_for_ev(row):
    return row["site"], "ev", row["charger"], row["session"]


def service_ledger(results, schema, steps):
    ev = score(results, schema, expected_annual_steps=steps, include_session_ledger=True)
    return recorded_requests(results, ev["ev_sessions"])


def recorded_requests(results, ev_sessions):
    rows = {
        key_for_ev(item): {
            "start": item["start"], "stop": item["stop"],
            "request": (item["vehicle"], item["target_soc"], item["capacity_kwh"]),
            "deficit": item["deficit_kwh"],
            "missed": (
                item["departure_soc"] + EPSILON < max(0.0, item["target_soc"] - 0.05)
                if item["departure_soc"] is not None else None
            ),
        }
        for item in ev_sessions
    }
    if len(rows) != len(ev_sessions):
        raise ValueError(f"{results}: duplicate EV session identity")
    audit_path, = results.glob("simulation_data/*/exported_kpis.deferrable_service.json")
    for cycle in read_json(audit_path)["records"]:
        if not cycle["included"]:
            continue
        key = cycle["member_id"], "programme", cycle["appliance_id"], cycle["cycle_id"]
        if key in rows:
            raise ValueError(f"{results}: duplicate programme identity {key}")
        rows[key] = {
            "start": cycle["earliest_start_time_step"], "stop": cycle["deadline_time_step"] + 1,
            "request": (cycle["requested_energy_kwh"],),
            "deficit": cycle["final_unserved_energy_kwh"]
            if cycle["state"] in {"completed", "missed"} else None,
            "missed": {"completed": False, "missed": True}.get(cycle["state"]),
            "programme_start": cycle["start_time_step"],
            "served": cycle["served_energy_kwh"],
        }
    return rows


def affected_requests(ledger, event, steps):
    sites = set(event["sites"])
    return {
        key for key, row in ledger.items()
        if key[0] in sites and row["start"] < event["clearance_step"]
        and (row["stop"] if row["stop"] is not None else steps) > event["start_step"]
    }


def published_requests(scenario):
    schema = read_json(scenario / "schema.json")
    root = scenario / schema.get("root_directory", ".")
    sessions = pd.read_parquet(scenario / "catalogs" / "charging_sessions.parquet")
    requests = {
        (row.site_id, "ev", row.charger_id, row.session_id): {
            "start": row.arrival_time_step, "stop": row.observed_end_time_step,
            "energy": row.requested_energy_reference_kwh,
        }
        for row in sessions.itertuples(index=False)
    }
    if len(requests) != len(sessions):
        raise ValueError(f"{scenario}: duplicate identity in the charging-session catalogue")
    for site, building in schema["buildings"].items():
        for equipment, spec in (building.get("deferrable_appliances") or {}).items():
            schedule = pd.read_parquet(root / spec["flexibility_schedule_file"])
            profiles = pd.read_parquet(root / spec["cycle_profiles_file"]).set_index("profile_id")
            for row in schedule.itertuples(index=False):
                key = site, "programme", equipment, row.cycle_id
                if key in requests:
                    raise ValueError(f"{scenario}: duplicate published programme {key}")
                requests[key] = {
                    "start": row.earliest_start_time_step, "stop": row.deadline_time_step + 1,
                    "energy": profiles.at[row.profile_id, "total_energy_kwh"],
                }
    return requests


def pair(normal, disturbed, event, steps, *, published=None):
    normal_keys = affected_requests(normal, event, steps)
    disturbed_keys = affected_requests(disturbed, event, steps)
    expected = normal_keys | disturbed_keys
    if published is not None:
        expected = affected_requests(published, event, steps)
        risk = math.fsum(published[key]["energy"] for key in expected)
        if not math.isclose(risk, event["service_at_risk_kwh"], rel_tol=0, abs_tol=0.000501):
            raise ValueError(f"{event['cause_id']}: published requests do not reconcile to service at risk")
    paired = []
    unresolved = []
    for key in sorted(normal_keys | disturbed_keys | expected):
        base, outcome = normal.get(key), disturbed.get(key)
        if (
            key not in expected or key not in normal_keys or key not in disturbed_keys
            or any(base[field] != outcome[field] for field in ("start", "stop", "request"))
            or base["deficit"] is None or outcome["deficit"] is None
        ):
            unresolved.append(key)
        else:
            paired.append((base["deficit"], outcome["deficit"]))
    base_total = math.fsum(base for base, _ in paired)
    fault_total = math.fsum(outcome for _, outcome in paired)
    complete = not unresolved and event["clearance_step"] <= steps
    result = {
        "cause_id": event["cause_id"], "channel": event["channel"],
        "service_at_risk_kwh": event["service_at_risk_kwh"],
        "paired_requests": len(paired), "unresolved_requests": unresolved,
        "normal_unserved_kwh": base_total if complete else None,
        "disturbed_unserved_kwh": fault_total if complete else None,
        "additional_unserved_kwh": fault_total - base_total if complete else None,
    }
    return result


def correction_trace(results, steps):
    paths = sorted(results.glob("action-audit/evaluation-*.jsonl"))
    if not paths:
        return None
    if len(paths) != 1:
        raise ValueError(f"{results}: expected one action trace for the comparison")
    recorded = {}
    with paths[0].open() as stream:
        for expected, line in enumerate(stream):
            entry = json.loads(line)
            if entry["step"] != expected or expected >= steps:
                raise ValueError(f"{results}: expected a contiguous action trace")
            for site, data in entry["sites"].items():
                if site not in recorded:
                    recorded[site] = np.full(steps, -1, dtype=np.int8)
                if entry["execution_available"]:
                    recorded[site][expected] = CORRECTION_STATUS.get(data["correction"], -1)
    return recorded


def correction_holds(normal, disturbed, event, steps):
    first = event["clearance_step"]
    stop = min(event["stop_step_exclusive"], steps)
    if stop - first < 4:
        return [], []

    def counts(trace):
        unknown = np.full(steps, -1, dtype=np.int8)
        states = np.stack([trace.get(site, unknown)[first:stop] for site in event["sites"]])
        four = np.ones(4, dtype=int)
        return [
            np.convolve(test.sum(axis=0), four, mode="valid")
            for test in (states == -1, states > 0, states == 2)
        ]

    base_unknown, base_opportunities, base_corrected = counts(normal)
    fault_unknown, fault_opportunities, fault_corrected = counts(disturbed)
    valid = (
        (base_unknown == 0) & (fault_unknown == 0)
        & (base_opportunities > 0) & (fault_opportunities > 0)
    )
    no_increase = fault_corrected * base_opportunities <= base_corrected * fault_opportunities
    return (
        (np.flatnonzero(valid & no_increase) + first).tolist(),
        (np.flatnonzero(~valid) + first).tolist(),
    )


def delivery_records(results, schema_path, ledger):
    schema = read_json(schema_path)
    root = schema_path.parent / schema.get("root_directory", ".")
    manifest_path, = results.glob("simulation_data/*/exported_kpis.manifest.json")
    manifest = read_json(manifest_path)
    folder = manifest_path.parent
    clock = pd.date_range("2025-01-01", periods=manifest["completed_intervals"], freq="15min", tz="UTC")

    @lru_cache(maxsize=None)
    def verified_table(filename):
        path = root / filename
        if file_hash(path) != manifest["data_files_sha256"].get(filename):
            raise ValueError(f"{path}: recovery input differs from the native export manifest")
        return pd.read_parquet(path)

    @lru_cache(maxsize=None)
    def battery_trace(vehicle):
        return export_table(folder, vehicle, BATTERY_COLUMNS).reindex(clock)

    @lru_cache(maxsize=None)
    def programmes(site, equipment):
        spec = schema["buildings"][site]["deferrable_appliances"][equipment]
        schedule = verified_table(spec["flexibility_schedule_file"]).set_index("cycle_id")
        profiles = verified_table(spec["cycle_profiles_file"]).set_index("profile_id")
        return schedule, profiles

    @lru_cache(maxsize=None)
    def cumulative(key):
        site, kind, equipment, request_id = key
        item = ledger[key]
        first, stop = item["start"], min(item["stop"], len(clock))
        if kind == "ev":
            # Only use a measured boundary from the exact published input. In a
            # carryover run the audit can override it with the preserved SOC.
            if manifest.get("ev_soc_carryover") is not False:
                return None
            charger = schema["buildings"][site]["chargers"][equipment]
            schedule = verified_table(charger["charger_simulation"])
            arrival = schedule["electric_vehicle_current_soc"].iat[first]
            vehicle, _, capacity = item["request"]
            state = battery_trace(vehicle).iloc[first:stop]
            soc = state["electric_vehicle_soc"].to_numpy()
            if (
                not 0 <= arrival <= 1 or not np.all((0 <= soc) & (soc <= 1))
                or not np.all(state["Battery capacity"].to_numpy() == capacity)
            ):
                return None
            return (soc.astype(float) - float(arrival)) * capacity

        # A completed, noninterruptible cycle has the published fixed profile.
        # Reconcile the profile energy with the measured native service first.
        schedule, profiles = programmes(site, equipment)
        row = schedule.loc[request_id]
        load_profile = profiles.at[row["profile_id"], "load_profile"]
        if isinstance(load_profile, str):
            load_profile = json.loads(load_profile)
        profile = np.asarray(load_profile, dtype=float)
        begin = item["programme_start"]
        if (
            item["missed"] is not False or begin is None or profile.ndim != 1
            or not len(profile) or not first <= begin <= stop - len(profile)
            or not np.all(np.isfinite(profile) & (profile >= 0))
            or not math.isclose(math.fsum(profile), item["served"], abs_tol=EPSILON)
        ):
            return None
        delivered = np.zeros(stop - first)
        start = begin - first
        delivered[start:start + len(profile)] = profile
        return np.cumsum(delivered)

    net = export_table(folder, "community", ("timestamp", "Net Electricity Consumption-kWh"))
    power = net.reindex(clock)["Net Electricity Consumption-kWh"].clip(lower=0).to_numpy() * 4
    return cumulative, power


def recovery(normal, disturbed, event, steps, outcome, corrections, delivery):
    keys = affected_requests(disturbed, event, steps)
    missed = sorted(key for key in keys if disturbed[key]["missed"] is True)
    evidence = {
        "status": "unverified", "hold_start_step": None, "recovery_minutes": None,
        "holding_peak_kw": None, "first_verified_hold_step": None, "missed_commitments": missed,
    }
    if missed:
        evidence["status"] = "unresolved"
        return evidence
    if outcome["additional_unserved_kwh"] is None or corrections is None:
        return evidence
    starts, unknown_windows = corrections
    if not starts:
        evidence["status"] = "unverified" if unknown_windows else "unresolved"
        return evidence

    base_delivery, fault_delivery, power = delivery
    first = event["clearance_step"]
    stop = min(event["stop_step_exclusive"], steps)
    backlog = np.zeros(stop - first)
    for key in keys:
        item = normal[key]
        start, end = max(first, item["start"]), min(stop, item["stop"])
        if start >= end:
            continue
        base, fault = base_delivery(key), fault_delivery(key)
        if base is None or fault is None:
            backlog[start - first:end - first] = np.nan
            continue
        segment = slice(start - item["start"], end - item["start"])
        backlog[start - first:end - first] += np.maximum(base[segment] - fault[segment], 0)
    for start in starts:
        offset = start - first
        holding = backlog[offset:offset + 4]
        if not np.all(np.isfinite(holding)):
            unknown_windows = [*unknown_windows, start]
        elif np.all(holding <= EPSILON):
            peak = power[start:start + 4]
            if not np.all(np.isfinite(peak)):
                return evidence
            evidence.update(status="confirmed", first_verified_hold_step=start)
            if not any(window < start for window in unknown_windows):
                evidence.update(
                    hold_start_step=start, recovery_minutes=15 * offset,
                    holding_peak_kw=float(peak.max()),
                )
            return evidence
    evidence["status"] = "unverified" if unknown_windows else "unresolved"
    return evidence


def compare(normal_results, normal_scenario, disturbed_results, disturbed_scenario, *, steps=35040):
    policies = [
        read_json(path / "result.json")["evaluated_policy"]
        for path in (normal_results, disturbed_results)
    ]
    for attr in ("sha256", "seed"):
        if policies[0].get(attr) is None or policies[0][attr] != policies[1].get(attr):
            raise ValueError(f"The paired controllers must share their recorded {attr}")
    normal = service_ledger(normal_results, normal_scenario / "schema.json", steps)
    disturbed = service_ledger(disturbed_results, disturbed_scenario / "schema.json", steps)
    published = published_requests(disturbed_scenario)
    normal_corrections = correction_trace(normal_results, steps)
    disturbed_corrections = correction_trace(disturbed_results, steps)
    has_corrections = normal_corrections is not None and disturbed_corrections is not None
    delivery = None
    if has_corrections:
        base_delivery, _ = delivery_records(normal_results, normal_scenario / "schema.json", normal)
        fault_delivery, power = delivery_records(disturbed_results, disturbed_scenario / "schema.json", disturbed)
        delivery = base_delivery, fault_delivery, power
    events = []
    for event in audit(disturbed_scenario)["windows"]:
        if event["start_step"] >= steps:
            continue
        outcome = pair(normal, disturbed, event, steps, published=published)
        corrections = (
            correction_holds(normal_corrections, disturbed_corrections, event, steps)
            if has_corrections else None
        )
        outcome["correction_holds_start_steps"] = corrections[0] if corrections is not None else None
        outcome["recovery"] = recovery(normal, disturbed, event, steps, outcome, corrections, delivery)
        events.append(outcome)
    channels = {}
    for channel in sorted({event["channel"] for event in events}):
        population = [event for event in events if event["channel"] == channel]
        complete = [event for event in population if event["additional_unserved_kwh"] is not None]
        covered_risk = math.fsum(event["service_at_risk_kwh"] for event in complete)
        additional = math.fsum(event["additional_unserved_kwh"] for event in complete)
        channels[channel] = {
            "events": len(population), "events_with_complete_cohort": len(complete),
            "total_service_at_risk_kwh": math.fsum(event["service_at_risk_kwh"] for event in population),
            "service_at_risk_of_complete_events_kwh": covered_risk,
            "additional_unserved_in_complete_events_kwh": additional if complete else None,
            "additional_share_of_covered_risk": additional / covered_risk if covered_risk else None,
            "recovery_confirmed": sum(event["recovery"]["status"] == "confirmed" for event in population),
            "recovery_unresolved": sum(event["recovery"]["status"] == "unresolved" for event in population),
            "recovery_unverified": sum(event["recovery"]["status"] == "unverified" for event in population),
        }
    return {
        "observed_intervals": steps, "channels": channels, "events": events,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normal_results", type=Path)
    parser.add_argument("normal_scenario", type=Path)
    parser.add_argument("disturbed_results", type=Path)
    parser.add_argument("disturbed_scenario", type=Path)
    parser.add_argument("--probe", action="store_true", help="Score the two-day instrumentation probe")
    args = parser.parse_args()
    print(json.dumps(compare(
        args.normal_results, args.normal_scenario, args.disturbed_results, args.disturbed_scenario,
        steps=192 if args.probe else 35040,
    ), indent=2, allow_nan=False))
