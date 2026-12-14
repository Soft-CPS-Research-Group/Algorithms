"""Normalise the Stage 6 measurements by member-days and charging requests."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from scripts.score_chapter7_annual import EPSILON, read_json, score
from scripts.score_chapter7_disturbance_service import recorded_requests
from scripts.score_chapter7_limit_profiles import (
    matched_deficits,
    native_manifest,
    physical_scenario,
)


def member_intervals(schema, steps):
    present = {site for site, building in schema["buildings"].items() if building.get("include", True)}
    changes = [
        event for event in schema.get("topology_events", [])
        if event["operation"] in {"add_member", "remove_member"} and event["time_step"] < steps
    ]
    current = 0
    total = 0
    for event in sorted(changes, key=lambda change: change["time_step"]):
        step = event["time_step"]
        site = event["target_member_id"]
        joining = event["operation"] == "add_member"
        if site not in schema["buildings"] or not current <= step < steps or joining == (site in present):
            raise ValueError(f"{schema['dataset_id']}: inconsistent membership change {event['id']}")
        total += (step - current) * len(present)
        if joining:
            present.add(site)
        else:
            present.remove(site)
        current = step
    return total + (steps - current) * len(present)


def measured_charging_requests(catalogue, observed_sessions):
    completed = {
        (row.site_id, row.charger_id, row.session_id): row
        for row in catalogue.loc[~catalogue["right_censored"]].itertuples(index=False)
    }
    if len(completed) != (~catalogue["right_censored"]).sum():
        raise ValueError("The published charging-session catalogue contains duplicate completed requests")
    seen = set()
    deficits = []
    for row in observed_sessions:
        if row["stop"] is None:
            continue
        key = row["site"], row["charger"], row["session"]
        scheduled = completed.get(key)
        if (
            key in seen or scheduled is None
            or scheduled.departure_time_step != row["stop"]
            or not math.isclose(scheduled.target_soc, row["target_soc"], rel_tol=0, abs_tol=EPSILON)
            or not 0 <= scheduled.arrival_soc_reference <= 1
        ):
            raise ValueError(f"The physical departure does not match the published charging request {key}")
        seen.add(key)
        if scheduled.target_soc > scheduled.arrival_soc_reference:
            deficits.append(row["deficit_kwh"])
    if seen != completed.keys():
        raise ValueError("The physical result does not cover the published completed requests")
    return len(deficits), math.fsum(deficits)


def load_transfer(results, schema_path):
    schema = read_json(schema_path)
    if not schema["dataset_id"].startswith("stage6_"):
        raise ValueError("Use one of the published Stage 6 scenarios")
    report = score(results, schema_path, include_session_ledger=True)
    if report["equal_service_eur"] is None:
        raise ValueError(f"{results}: the exported EV departures cannot be fully reconciled")
    catalogue = pd.read_parquet(schema_path.parent / "catalogs" / "charging_sessions.parquet")
    sessions = report.pop("ev_sessions")
    count, missing_energy = measured_charging_requests(catalogue, sessions)
    days = member_intervals(schema, report["intervals"]) / 96
    return {
        **report,
        "member_days": days,
        "equal_service_eur_per_member_day": report["equal_service_eur"] / days,
        "positive_charging_requests": count,
        "unserved_kwh_in_positive_requests": missing_energy,
        "unserved_kwh_per_charging_request": missing_energy / count if count else None,
    }, sessions


def transfer_score(results, schema_path):
    report, _ = load_transfer(results, schema_path)
    return report


def compare_transfer(results, reference_results, schema_path):
    if physical_scenario(native_manifest(results)) != physical_scenario(native_manifest(reference_results)):
        raise ValueError("The transfer run and its reference use different physical inputs, seed or settlement")
    actual, sessions = load_transfer(results, schema_path)
    baseline, reference_sessions = load_transfer(reference_results, schema_path)
    return {
        "reference": baseline,
        "controller": actual,
        "matched": matched_deficits(recorded_requests(reference_results, reference_sessions),
                                     recorded_requests(results, sessions)),
        "delta_equal_service_eur_per_member_day": (
            actual["equal_service_eur_per_member_day"] - baseline["equal_service_eur_per_member_day"]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("schema", type=Path)
    parser.add_argument("--reference", type=Path, help="Compare against the completed native BAU result for this community")
    args = parser.parse_args()
    report = (compare_transfer(args.results, args.reference, args.schema) if args.reference
              else transfer_score(args.results, args.schema))
    print(json.dumps(report, indent=2, allow_nan=False))
