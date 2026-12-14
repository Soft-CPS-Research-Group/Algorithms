"""Compare completed Chapter 7 runs on the same physical scenario and requests."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from scripts.score_chapter7_annual import EPSILON, read_json, score
from scripts.score_chapter7_disturbance_service import recorded_requests
from scripts.score_chapter7_limit_profiles import (
    matched_deficits,
    native_manifest,
    physical_scenario,
    restricted_scores,
)
from scripts.score_chapter7_transfer import load_transfer

PEAK_TOLERANCE_KW = 0.0001


def losses_by_request(reference, controller):
    """Keep individual service regressions visible even when net service improves."""
    totals = matched_deficits(reference, controller)
    added_shortfalls = defaultdict(list)
    for kind in ("ev", "programme"):
        totals[kind].update(newly_missed=0, newly_met=0, different_observation_coverage=0)
    for key, base in reference.items():
        measured = controller[key]
        kind = key[1]
        outcome = totals[kind]
        if (base["deficit"] is None) != (measured["deficit"] is None):
            outcome["different_observation_coverage"] += 1
        if base["missed"] is False and measured["missed"] is True:
            outcome["newly_missed"] += 1
        if base["missed"] is True and measured["missed"] is False:
            outcome["newly_met"] += 1
        if base["deficit"] is not None and measured["deficit"] is not None:
            added = measured["deficit"] - base["deficit"]
            if added > EPSILON:
                added_shortfalls[kind].append(added)
    for kind, outcome in totals.items():
        outcome["requests_with_higher_deficit"] = len(added_shortfalls[kind])
        outcome["sum_of_higher_deficits_kwh"] = math.fsum(added_shortfalls[kind])
    return totals


def load_run(results, schema_path, *, transfer, validation_block):
    if transfer:
        summary, sessions = load_transfer(results, schema_path)
    else:
        summary = score(results, schema_path, include_session_ledger=True, validation_block=validation_block)
        sessions = summary.pop("ev_sessions")
        if summary["equal_service_eur"] is None:
            raise ValueError(f"{results}: the exported EV departures cannot be fully reconciled")
        if summary["scenario"].startswith("stage4_limits_"):
            summary["site_groups"] = restricted_scores(results, schema_path, sessions, summary)
    return summary, recorded_requests(results, sessions)


def run_status(results):
    path = results / "result.json"
    return read_json(path)["status"] if path.is_file() else "pending"


def paired_metrics(baseline, measured, matched):
    savings = baseline["equal_service_eur"] - measured["equal_service_eur"]
    peak_delta = measured["peak_kw"] - baseline["peak_kw"]
    commitments_preserved = not any(
        item["newly_missed"] or item["different_observation_coverage"] for item in matched.values()
    )
    return {
        "matched": matched,
        "bill_saving_eur": baseline["billed_eur"] - measured["billed_eur"],
        "equal_service_saving_eur": savings,
        "equal_service_saving_pct": 100 * savings / baseline["equal_service_eur"]
        if baseline["equal_service_eur"] > 0 else None,
        "peak_change_kw": peak_delta,
        "peak_not_higher": peak_delta <= PEAK_TOLERANCE_KW,
        "applied_phase_change_kwh": measured["applied_phase_kwh"] - baseline["applied_phase_kwh"],
        "observed_commitments_preserved": commitments_preserved,
        "no_higher_deficit_on_closed_requests": commitments_preserved and all(
            not item["requests_with_higher_deficit"] for item in matched.values()
        ),
    }


def compare_ladder(reference, alternatives, schema_path, *, validation_block=False, focus=None):
    scenario = read_json(schema_path)["dataset_id"]
    options = {"transfer": scenario.startswith("stage6_"), "validation_block": validation_block}
    status = run_status(reference)
    report = {
        "scenario": scenario, "peak_tolerance_kw": PEAK_TOLERANCE_KW,
        "reference": {"status": status}, "controllers": [],
    }
    if status != "completed":
        return report

    try:
        baseline, base_requests = load_run(reference, schema_path, **options)
        base_inputs = physical_scenario(native_manifest(reference))
    except (OSError, ValueError, KeyError) as error:
        report["reference"].update(status="unpaired", reason=str(error))
        return report
    report["reference"].update(baseline)
    completed = {}
    for name, results in alternatives:
        status = run_status(results)
        row = {"controller": name, "status": status}
        report["controllers"].append(row)
        if status != "completed":
            continue
        try:
            if physical_scenario(native_manifest(results)) != base_inputs:
                raise ValueError("Physical scenario, seed, simulator or settlement differs from BAU")
            measured, requests = load_run(results, schema_path, **options)
            matched = losses_by_request(base_requests, requests)
            for name_group, group in measured.get("site_groups", {}).items():
                base = baseline["site_groups"][name_group]
                members = set(base["sites"])
                if members != set(group["sites"]):
                    raise ValueError("The restricted sites differ from BAU")
                group["matched"] = losses_by_request(
                    {k: v for k, v in base_requests.items() if k[0] in members},
                    {k: v for k, v in requests.items() if k[0] in members},
                )
                group["equal_service_saving_eur"] = base["equal_service_eur"] - group["equal_service_eur"]
        except (OSError, ValueError, KeyError) as error:
            row.update(status="unpaired", reason=str(error))
            continue
        row.update(measured, **paired_metrics(baseline, measured, matched))
        if focus is not None:
            completed[name] = (row, requests)
    if focus in completed:
        row, requests = completed[focus]
        row["relative_to"] = {
            name: paired_metrics(peer, row, losses_by_request(peer_requests, requests))
            for name, (peer, peer_requests) in completed.items() if name != focus
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schema", type=Path)
    parser.add_argument("reference", type=Path, help="Native BAU results")
    parser.add_argument("--controller", action="append", nargs=2, metavar=("NAME", "RESULTS"), required=True)
    parser.add_argument("--focus", help="Compare this controller with every other paired controller as well as BAU")
    parser.add_argument("--validation-block", action="store_true", help="Use the official 14-day validation clock")
    args = parser.parse_args()
    report = compare_ladder(args.reference, [(name, Path(path)) for name, path in args.controller],
                            args.schema, validation_block=args.validation_block, focus=args.focus)
    print(json.dumps(report, indent=2, allow_nan=False))
