"""Summarise the paired Chapter 7 week without including the BAU prefix in the peak."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.score_chapter7_annual import export_table, read_json

PAIRING = (
    "boundary_sha256", "ev_cohort_sha256", "programme_cohort_sha256",
    "start_time_step", "scored_steps", "continuation_steps", "reference_eur_per_kwh",
)


def weekly_result(results):
    if read_json(results / "result.json")["status"] != "completed":
        raise ValueError(f"{results}: the job did not finish")
    row = read_json(results / "comparison-week.json")
    if row["schema"] != "comparison-week-v2" or (row["scored_steps"], row["continuation_steps"]) != (672, 96):
        raise ValueError(f"{results}: expected a scored week and one day of service follow-up")
    return row


def scored_peak(results, week):
    recorded = week.get("scored_import_peak_kw")
    if recorded is not None and (not math.isfinite(recorded) or recorded < 0):
        raise ValueError(f"{results}: the recorded native import peak is invalid")
    start = week["start_time_step"]
    stop = start + week["scored_steps"]
    end = stop + week["continuation_steps"]
    manifests = list(results.glob("simulation_data/*/exported_kpis.manifest.json"))
    origin = None
    if manifests:
        manifest_path, = manifests
        manifest = read_json(manifest_path)
        if (manifest["simulator_version"], manifest["seconds_per_time_step"]) != ("3.0.2", 900):
            raise ValueError(f"{results}: unexpected native export simulator or resolution")
        first = manifest["episode_start_time_step"]
        episode_end = manifest["episode_end_time_step"]
        completed = manifest["completed_intervals"]
        folder = manifest_path.parent
    else:
        folders = {path.parent for path in results.glob("simulation_data/*/exported_data_community_ep0_part*.parquet")}
        if not folders:
            return recorded
        result = read_json(results / "result.json")
        episodes = result.get("episode_execution", [])
        if (
            len(folders) != 1 or len(episodes) != 1 or result["status"] != "completed"
            or result.get("kpi_source") != "not_collected"
        ):
            raise ValueError(f"{results}: ambiguous native trace without a KPI manifest")
        episode, = episodes
        if (episode["episode"], episode["start_time_step"], episode["training"]) != (0, 0, False):
            raise ValueError(f"{results}: the trace needs a single evaluation from the common origin")
        folder, = folders
        first = episode["start_time_step"]
        episode_end = episode["end_time_step"]
        completed = episode["time_steps"] - 1
        origin = pd.Timestamp("2025-01-01", tz="UTC")
    net = export_table(folder, "community", ("timestamp", "Net Electricity Consumption-kWh"))
    if net is None:
        return recorded
    if (
        not first <= start or episode_end != end or len(net) != end - first or len(net) != completed
    ):
        raise ValueError(f"{results}: the native trace differs from the scored week and follow-up")
    trace_start = origin if origin is not None else net.index[0]
    if not net.index.equals(pd.date_range(trace_start, periods=len(net), freq="15min")):
        raise ValueError(f"{results}: the native trace has a different quarter-hour clock")
    scored = net["Net Electricity Consumption-kWh"].iloc[start - first:stop - first].to_numpy()
    if len(scored) != week["scored_steps"] or not np.isfinite(scored).all():
        raise ValueError(f"{results}: the scored native import has missing observations")
    peak = max(0.0, float(scored.max()) * 4)
    if recorded is not None and not math.isclose(recorded, peak, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"{results}: the scored peak and native export disagree")
    return peak


def summarise(results, run, reference):
    ev = run["same_evs_after_continuation"]
    matched = run["matched_ev_service"]
    programmes = run["same_programmes_after_continuation"]
    due = run["programmes_due_in_scored_week"]
    cost = run["equal_service_adjusted_eur"]
    baseline = reference["equal_service_adjusted_eur"]
    return {
        "controller": run["controller"],
        "priced_week_eur": run["billed_eur"],
        "equal_service_week_eur": cost,
        "saving_vs_bau_eur": baseline - cost if baseline is not None and cost is not None else None,
        "week_import_peak_kw": scored_peak(results, run),
        "ev_departures": ev["departures_count"],
        "ev_pending": ev["pending_count"],
        "ev_minimum": [matched["controller"]["minimum_service_met_count"], matched["matched_feasible_observed_count"]],
        "ev_target": [ev["target_feasible_service_met_count"], ev["target_feasible_service_observed_count"]],
        "ev_unserved_on_matched_requests_kwh": matched["controller"]["deficit_kwh"],
        "programme_cohort_completed": [programmes["completed"], sum(
            programmes[state] for state in ("completed", "missed", "pending", "running", "cancelled")
        )],
        "programme_cohort_final_unserved_kwh": programmes["final_unserved_energy_kwh"],
        "programme_due_in_week": due,
        "oracle_scope": run.get("oracle_scope"),
    }


def score_week(reference_results, comparisons):
    reference = weekly_result(reference_results)
    if reference["controller"] != "NormalTargetPolicy":
        raise ValueError("The reference must be the paired BAU")
    scores = [summarise(reference_results, reference, reference)]
    for results in comparisons:
        row = weekly_result(results)
        if any(row[label] != reference[label] for label in PAIRING):
            raise ValueError(f"{results}: the boundary, service cohort, window or tariff changed")
        scores.append(summarise(results, row, reference))
    return {
        "start_time_step": reference["start_time_step"],
        "scored_steps": reference["scored_steps"],
        "continuation_steps": reference["continuation_steps"],
        "boundary_sha256": reference["boundary_sha256"],
        "scores": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_results", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(score_week(args.reference_results, args.results), indent=2, allow_nan=False))
