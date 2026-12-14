"""Measure service around the Chapter 7 membership and equipment changes."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from scripts.score_chapter7_annual import read_json, score
from scripts.score_chapter7_disturbance_service import recorded_requests

INTERVALS_PER_DAY = 96
CONTROLLABLE_ASSETS = {"charger", "deferrable_appliance", "electrical_storage"}
ACTION_NAMES = {
    "charger": "electric_vehicle_storage",
    "deferrable_appliance": "start",
    "electrical_storage": "electrical_storage",
}


def added_equipment(schema, event):
    site = event["target_member_id"]
    operation = event["operation"]
    if operation == "add_member":
        building = schema["buildings"][site]
        devices = [
            (site, kind, asset)
            for kind, field in (("charger", "chargers"), ("deferrable_appliance", "deferrable_appliances"))
            for asset in (building.get(field) or {})
        ]
        storage = (building.get("electrical_storage") or {}).get("attributes", {})
        if storage.get("capacity", 0) > 0 and storage.get("nominal_power", 0) > 0:
            devices.append((site, "electrical_storage", f"{site}-BESS"))
        return sorted(devices)
    if operation == "add_asset" and event["target_asset_type"] in CONTROLLABLE_ASSETS:
        return [(site, event["target_asset_type"], event["target_asset_id"])]
    return []


def change_windows(schema, total_steps, window_steps):
    """Keep simultaneous changes together and record overlaps with later changes."""
    events = defaultdict(lambda: defaultdict(list))
    for event in schema["topology_events"]:
        step = event["time_step"]
        if 0 < step < total_steps:
            events[event["target_member_id"]][step].append(event)
    windows = []
    for site, site_events in sorted(events.items()):
        changes = sorted(site_events)
        for start, next_step in zip(changes, changes[1:] + [None]):
            stop = min(start + window_steps, total_steps)
            entries = site_events[start]
            windows.append({
                "site": site,
                "event_ids": [event["id"] for event in entries],
                "operations": [event["operation"] for event in entries],
                "start_step": start,
                "stop_step_exclusive": stop,
                "next_site_change_in_window": next_step if next_step is not None and next_step < stop else None,
                "in_site_service_total": all(event["operation"] != "remove_member" for event in entries),
                "added_equipment": sorted({
                    asset for event in entries for asset in added_equipment(schema, event)
                }),
            })
    return windows


def merge_windows(windows):
    merged = []
    for first, stop in sorted(windows):
        if merged and first <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(stop, merged[-1][1])
        else:
            merged.append((first, stop))
    return merged


def request_slice(ledger, sites, windows):
    # EV service is scored at the last connected interval and appliance service
    # at its contractual deadline, consistently with the native annual audits.
    return {
        key: row for key, row in ledger.items()
        if key[0] in sites and row["stop"] is not None
        and any(first < row["stop"] <= stop for first, stop in windows)
    }


def service(entries):
    known = [row for row in entries.values() if row["deficit"] is not None]
    return {
        "requests": len(entries),
        "observed": len(known),
        "unserved_kwh": math.fsum(row["deficit"] for row in known)
        if len(known) == len(entries) else None,
    }


def compare_requests(base, scenario):
    report = {}
    for kind in ("ev", "programme"):
        normal = {key: row for key, row in base.items() if key[1] == kind}
        changed = {key: row for key, row in scenario.items() if key[1] == kind}
        common = normal.keys() & changed.keys()
        matched = {
            key for key in common
            if all(normal[key][field] == changed[key][field] for field in ("start", "stop", "request"))
        }
        observed = {
            key for key in matched
            if normal[key]["deficit"] is not None and changed[key]["deficit"] is not None
        }
        report[kind] = {
            "normal": service(normal),
            "scenario": service(changed),
            "matched": len(matched),
            "matched_with_observed_service": len(observed),
            "normal_only": len(normal.keys() - common),
            "scenario_only": len(changed.keys() - common),
            "changed_request": len(common - matched),
            "additional_unserved_matched_kwh": math.fsum(
                changed[key]["deficit"] - normal[key]["deficit"] for key in sorted(observed)
            ) if observed else None,
        }
    return report


def control_coverage(windows, fallback_log):
    assets = [
        {
            "asset": asset,
            "event_ids": window["event_ids"],
            "start_step": window["start_step"],
            "stop_step_exclusive": window["next_site_change_in_window"] or window["stop_step_exclusive"],
            "policy_intervals": 0,
            "bau_fallback_intervals": 0,
        }
        for window in windows
        for asset in window["added_equipment"]
    ]
    if fallback_log is not None:
        targets = []
        for item in assets:
            site, kind, equipment = item["asset"]
            names = {equipment, "electrical_storage"} if kind == "electrical_storage" else {equipment}
            targets.append((item, {(site, name, ACTION_NAMES[kind]) for name in names}))
        with fallback_log.open() as stream:
            previous = -1
            for line in stream:
                row = json.loads(line)
                step = row["interval"]
                if row["episode"] != 0 or step <= previous or "bau_fallback_bindings" not in row:
                    raise ValueError("The coverage trace must be one ordered evaluation with native BAU bindings")
                previous = step
                active = [
                    (item, bindings) for item, bindings in targets
                    if item["start_step"] <= step < item["stop_step_exclusive"]
                ]
                if not active:
                    continue
                fallback = {
                    (site, owner.removeprefix(f"{site}/"), action)
                    for site, owner, action in row["bau_fallback_bindings"]
                }
                execution = row.get("execution") or {}
                requested = {
                    (entry["agent_id"], entry["owner_module_id"].removeprefix(f"{entry['agent_id']}/"),
                     entry["action_name"])
                    for entry in execution.get("entries", [])
                    if entry["requested_value"] is not None and math.isfinite(entry["requested_value"])
                } if execution.get("time_step") == step else set()
                for item, bindings in active:
                    if fallback & bindings:
                        item["bau_fallback_intervals"] += 1
                    elif requested & bindings:
                        item["policy_intervals"] += 1
    for item in assets:
        expected = item["stop_step_exclusive"] - item["start_step"]
        missing = expected - item["policy_intervals"] - item["bau_fallback_intervals"]
        item["unverified_intervals"] = missing
        if missing:
            item["status"] = "unverified"
        elif not item["policy_intervals"]:
            item["status"] = "bau_only"
        elif item["bau_fallback_intervals"]:
            item["status"] = "intermittent"
        else:
            item["status"] = "policy"
    missing_assets = sum(item["status"] == "unverified" for item in assets)
    verified_bau_only = sum(item["status"] == "bau_only" for item in assets)
    return {
        "added": len(assets),
        "bau_only": verified_bau_only if not missing_assets else None,
        "confirmed_bau_only": verified_bau_only,
        "intermittent": sum(item["status"] == "intermittent" for item in assets),
        "unverified": missing_assets,
        "equipment": assets,
    }


def summarize(normal_schema, scenario_schema, normal, scenario, window_steps, total_steps):
    windows = change_windows(scenario_schema, total_steps, window_steps)
    base_sites = {site for site, node in normal_schema["buildings"].items() if node.get("include", True)}
    for window in windows:
        site = window["site"]
        steps = [(window["start_step"], window["stop_step_exclusive"])]
        window["normal_site_present"] = site in base_sites
        window["services"] = compare_requests(
            request_slice(normal, {site}, steps), request_slice(scenario, {site}, steps)
        )
    untouched = base_sites - {window["site"] for window in windows}
    periods = merge_windows(
        (window["start_step"], window["stop_step_exclusive"]) for window in windows
    )
    active_windows = defaultdict(list)
    for window in windows:
        if window["in_site_service_total"]:
            active_windows[window["site"]].append((window["start_step"], window["stop_step_exclusive"]))
    affected = {
        key: row
        for site, site_windows in active_windows.items()
        for key, row in request_slice(scenario, {site}, merge_windows(site_windows)).items()
    }
    return {
        "requested_window_intervals": window_steps,
        "added_controllable_equipment": sum(len(window["added_equipment"]) for window in windows),
        "affected_site_services": {
            kind: service({key: row for key, row in affected.items() if key[1] == kind})
            for kind in ("ev", "programme")
        },
        "unchanged_sites": sorted(untouched),
        "unchanged_site_intervals": periods,
        "unchanged_site_services": compare_requests(
            request_slice(normal, untouched, periods), request_slice(scenario, untouched, periods)
        ),
        "windows": windows,
    }


def evaluate(normal_results, normal_path, scenario_results, scenario_path, window_days, *,
             steps=35040, fallback_log=None):
    if not 0 < window_days <= 365:
        raise ValueError("The post-change window must specify a positive number of days")
    normal_schema = read_json(normal_path)
    scenario_schema = read_json(scenario_path)
    if normal_schema.get("topology_events") or not scenario_schema["dataset_id"].startswith(("stage2_", "stage3_")):
        raise ValueError("Use the Normal reference and a Stage 2 or Stage 3 scenario")
    base_sites, scenario_sites = (
        {site for site, node in schema["buildings"].items() if node.get("include", True)}
        for schema in (normal_schema, scenario_schema)
    )
    if base_sites != scenario_sites:
        raise ValueError("The Normal and change scenarios require the same starting membership")
    for site in base_sites:
        normal_battery, scenario_battery = (
            (schema["buildings"][site].get("electrical_storage") or {}).get("attributes", {})
            for schema in (normal_schema, scenario_schema)
        )
        if normal_battery.get("capacity", 0) > 0 and scenario_battery.get("capacity", 0) > 0:
            if any(normal_battery.get(field) != scenario_battery.get(field) for field in ("capacity", "initial_soc")):
                raise ValueError(f"{site}: the same initial stationary storage is required in both runs")
    runs = [
        read_json(path / "result.json")["evaluated_policy"]
        for path in (normal_results, scenario_results)
    ]
    for attribute in ("seed", "sha256", "window"):
        if runs[0].get(attribute) is None or runs[0][attribute] != runs[1].get(attribute):
            raise ValueError(f"The comparison requires the same recorded policy {attribute}")
    base = score(normal_results, normal_path, expected_annual_steps=steps, include_session_ledger=True)
    changed = score(scenario_results, scenario_path, expected_annual_steps=steps, include_session_ledger=True)
    normal = recorded_requests(normal_results, base.pop("ev_sessions"))
    scenario = recorded_requests(scenario_results, changed.pop("ev_sessions"))
    report = summarize(normal_schema, scenario_schema, normal, scenario, window_days * INTERVALS_PER_DAY, steps)
    return {
        "normal_annual": base,
        "scenario_annual": changed,
        **report,
        "equipment_coverage": control_coverage(report["windows"], fallback_log),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normal_results", type=Path)
    parser.add_argument("normal_schema", type=Path)
    parser.add_argument("scenario_results", type=Path)
    parser.add_argument("scenario_schema", type=Path)
    parser.add_argument("--window-days", type=int, required=True)
    parser.add_argument("--fallback-log", type=Path, help="Evaluator's chapter7-actions.jsonl for the change scenario")
    args = parser.parse_args()
    print(json.dumps(evaluate(
        args.normal_results, args.normal_schema, args.scenario_results, args.scenario_schema,
        args.window_days, fallback_log=args.fallback_log,
    ), indent=2, allow_nan=False))
