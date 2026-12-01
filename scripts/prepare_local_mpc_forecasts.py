"""Replace demand/PV in a causal forecast archive with a thesis Local MPC candidate."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.comparators.mpc_forecasts import ExpectedArrivals, SiteHistory
from algorithms.oracles.citylearn_total_energy import _dataset_root
from scripts.prepare_ti_marl_forecasts import new_archive


def record_key(record):
    return record["site"], record["issued_at_seconds"]


def prepare(schema_path, source, output, candidate, *, irradiance_path=None, arrivals_path=None):
    schema = json.loads(schema_path.read_text())
    if schema["seconds_per_time_step"] != 900:
        raise ValueError("The Chapter 7 MPC candidates use 15-minute intervals")
    first = date.fromisoformat(schema["start_date"][:10])
    root = _dataset_root(schema_path, schema)
    if candidate != "previous_day" and irradiance_path is None:
        raise ValueError("The matched-day candidates need a received irradiance forecast archive")
    if candidate == "four_matching_days_with_ev" and arrivals_path is None:
        raise ValueError("The EV-augmented candidate needs training-only arrival profiles")
    # An irradiance record is matched by site and issue, and must have arrived
    # by the corresponding decision. A later record cannot repair a gap.
    irradiance = {}
    if irradiance_path is not None:
        with irradiance_path.open(encoding="utf-8") as readings:
            for line in readings:
                record = json.loads(line)
                key = record_key(record)
                if key in irradiance:
                    raise ValueError(f"Duplicate irradiance forecast: {key}")
                irradiance[key] = record
    arrival_profiles = json.loads(arrivals_path.read_text()) if arrivals_path else {}
    histories = {}
    arrivals = {}
    with source.open(encoding="utf-8") as records, new_archive(output) as dest:
        for line in records:
            record = json.loads(line)
            site, seconds = record_key(record)
            if (
                seconds % 900
                or record["interval_seconds"] != 900
                or record["valid_from_seconds"] != seconds
            ):
                raise ValueError("Expected native, issue-aligned 15-minute forecast records")
            if record["received_at_seconds"] != seconds:
                raise ValueError(
                    "Historical candidates are produced at issue time, before dispatch"
                )
            if site not in histories:
                b = schema["buildings"][site]
                energy = pd.read_parquet(root / b["energy_simulation"])
                raw = energy[["non_shiftable_load", "solar_generation"]].to_numpy(dtype=float) * 4
                if candidate == "previous_day":
                    past_irradiance = np.zeros(len(raw))
                else:
                    weather = pd.read_parquet(root / b["weather"])
                    past_irradiance = (
                        weather[["direct_solar_irradiance", "diffuse_solar_irradiance"]]
                        .sum(axis=1)
                        .to_numpy()
                    )
                if len(past_irradiance) != len(raw) or not np.isfinite(raw).all():
                    raise ValueError(f"Invalid historical profiles for {site}")
                histories[site] = SiteHistory(raw[:, 0], np.abs(raw[:, 1]), past_irradiance, first)
                if arrival_profiles:
                    model = arrival_profiles[site]
                    arrivals[site] = ExpectedArrivals(
                        first_day=first,
                        training_days=model["training_days"],
                        sessions=model["sessions"],
                    )
            sunshine = irradiance.get((site, seconds))
            if sunshine is not None and not (
                sunshine["received_at_seconds"] <= seconds
                and sunshine["valid_from_seconds"] == seconds
                and sunshine["interval_seconds"] == 900
            ):
                raise ValueError(f"Irradiance forecast was unavailable or misaligned for {site}")
            load, pv = histories[site].forecast(
                seconds // 900,
                candidate,
                irradiance=sunshine["irradiance"] if sunshine else None,
                arrivals=arrivals.get(site),
            )
            record.update(
                non_shiftable_kw=load.tolist(),
                solar_kw=pv.tolist(),
                mpc_candidate=candidate,
            )
            # The protocol fixes both MPC contrasts to the same site margins
            # as the reservation constructor. Changing the point forecaster
            # must not recalibrate its safety reserve on validation or test.
            errors = record.get("calibration_error_kw")
            if (
                errors is None
                or len(errors) != 2
                or not np.isfinite(errors).all()
                or min(errors) < 0
                or not 0 <= record.get("calibration_end_seconds", -1) <= seconds
            ):
                raise ValueError(f"{site}: missing or invalid frozen reference calibration")
            dest.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schema", type=Path)
    parser.add_argument("source", type=Path, help="Issued tariff archive")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "candidate", choices=("previous_day", "four_matching_days", "four_matching_days_with_ev")
    )
    parser.add_argument("--irradiance", type=Path, help="Issued 96-slot irradiance JSONL")
    parser.add_argument("--arrivals", type=Path, help="Site training-days and arrival-profile JSON")
    args = parser.parse_args()
    prepare(
        args.schema,
        args.source,
        args.output,
        args.candidate,
        irradiance_path=args.irradiance,
        arrivals_path=args.arrivals,
    )


if __name__ == "__main__":
    main()
