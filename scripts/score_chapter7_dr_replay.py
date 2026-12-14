"""Measure credited service, additional response and rebound for a withheld request."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.runtime.atomic import file_hash
from scripts.score_chapter7_annual import export_table, read_json

NET_ENERGY = "Net Electricity Consumption-kWh"
QUARTER_HOURS = 0.25
YEAR_STEPS = 35040


def native_episode(results):
    if read_json(results / "result.json")["status"] != "completed":
        raise ValueError(f"Incomplete result in {results}")
    path, = results.glob("simulation_data/*/exported_kpis.manifest.json")
    manifest = read_json(path)
    if (
        manifest["simulator_version"], manifest["seconds_per_time_step"],
        manifest["episode_start_time_step"], manifest["completed_intervals"],
    ) != ("3.0.2", 900, 0, YEAR_STEPS):
        raise ValueError(f"Unexpected engine or annual calendar in {path}")
    data = export_table(path.parent, "community", ("timestamp", NET_ENERGY))
    if data is None or len(data) != YEAR_STEPS or not data.index.equals(
        pd.date_range(data.index[0], periods=YEAR_STEPS, freq="15min")
    ) or not np.isfinite(data[NET_ENERGY]).all():
        raise ValueError(f"Incomplete community power series in {results}")
    return manifest, data[NET_ENERGY], file_hash(path)


def verified_requests(manifest, schema_path):
    schema = read_json(schema_path)
    filename = schema["demand_response"]["requests_file"]
    path = schema_path.parent / filename
    if file_hash(path) != manifest["data_files_sha256"].get(filename):
        raise ValueError(f"Request catalogue and native replay differ in {path}")
    requests = pd.read_parquet(path).set_index("request_id", verify_integrity=True).sort_index()
    return filename, requests


def response(request, with_request, without_request, topology_events):
    start, end = int(request.start_time_step), int(request.end_time_step)
    stop, rebound_stop = end + 1, end + 97
    if not 4 <= start < stop < rebound_stop <= len(with_request):
        raise ValueError("The request and 24-hour rebound must fit the measured calendar")
    if not np.array_equal(with_request.iloc[:start], without_request.iloc[:start]):
        raise ValueError("The counterfactual has a different pre-request import trajectory")
    direction = {"down": 1, "up": -1}[request.direction]
    delta = direction * (without_request.to_numpy() - with_request.to_numpy())
    target_kw = float(request.target_power_kw)
    tolerance_kw = float(request.tolerance_power_kw)
    if not all(math.isfinite(x) and x >= 0.0 for x in (target_kw, tolerance_kw)):
        raise ValueError("Invalid demand response target or tolerance")
    baseline = float(with_request.iloc[start - 4:start].mean())
    changes = [int(event["time_step"]) for event in topology_events if start - 4 <= event["time_step"] <= end]
    scored_stop = max(start, min(changes, default=stop))
    signed_delivery_kw = direction * (baseline - with_request.iloc[start:scored_stop].to_numpy()) / QUARTER_HOURS
    return {
        "direction": request.direction,
        "start_step": start,
        "end_step_inclusive": end,
        "start_utc": with_request.index[start].isoformat(),
        "prefix_intervals_equal": start,
        "baseline_intervals_valid": scored_stop - start,
        "requested_kwh": target_kw * (stop - start) * QUARTER_HOURS,
        "credited_kwh": float(np.clip(signed_delivery_kw, 0, target_kw).sum() * QUARTER_HOURS),
        "shortfall_kwh": float(np.maximum(target_kw - signed_delivery_kw - tolerance_kw, 0).sum() * QUARTER_HOURS),
        "additional_response_kwh": float(delta[start:stop].sum()),
        "rebound_24h_kwh": -float(delta[stop:rebound_stop].sum()),
    }


def score_request(combined, replay, combined_schema, replay_schema, request_id):
    full, with_request, full_sha = native_episode(combined)
    omitted, without_request, omitted_sha = native_episode(replay)
    if full["random_seed"] != omitted["random_seed"] or not with_request.index.equals(without_request.index):
        raise ValueError("The replay changed the seed or calendar")
    exclude = {"dataset_id", "root_directory", "demand_response"}
    schemas = [{k: v for k, v in run["effective_schema"].items() if k not in exclude} for run in (full, omitted)]
    if schemas[0] != schemas[1]:
        raise ValueError("The replay changed the simulator configuration outside demand response")
    original_path, original = verified_requests(full, combined_schema)
    replay_path, remainder = verified_requests(omitted, replay_schema)
    request_paths = {original_path, replay_path}
    physical_files = [
        {name: digest for name, digest in run["data_files_sha256"].items() if name not in request_paths}
        for run in (full, omitted)
    ]
    if physical_files[0] != physical_files[1]:
        raise ValueError("The replay changed physical input files")
    if request_id not in original.index or not original.drop(index=request_id).equals(remainder):
        raise ValueError("The counterfactual must omit exactly the selected request")
    return {
        "request_id": request_id,
        "combined_manifest_sha256": full_sha,
        "replay_manifest_sha256": omitted_sha,
        **response(original.loc[request_id], with_request, without_request, schemas[0].get("topology_events", [])),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("combined", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("combined_schema", type=Path)
    parser.add_argument("replay_schema", type=Path)
    parser.add_argument("request_id")
    args = parser.parse_args()
    print(json.dumps(score_request(**vars(args)), indent=2, allow_nan=False))
