"""Replace demand/PV in a causal forecast archive with a thesis Local MPC candidate."""

import argparse
import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.comparators.mpc_data import (
    INTERVAL,
    admitted_sites,
    apply_pv_nameplates,
    calendar_origin,
)
from algorithms.comparators.mpc_forecasts import ExpectedArrivals, SiteHistory
from algorithms.oracles.citylearn_total_energy import _dataset_root
from algorithms.runtime.forecast_publication import disturbed, publication_path
from algorithms.runtime.forecast_tariff_points import TariffPoints, tariff_events
from scripts.prepare_ti_marl_forecasts import new_archive
from scripts.received_predictor import import_release, observed_meters, public_vector


def record_key(record):
    return record["site"], record["issued_at_seconds"]


def read_history(schema, root, site, needs_irradiance, begin, end=None):
    building = schema["buildings"].get(site) or admitted_sites(schema)[site]
    energy = pd.read_parquet(
        root / building["energy_simulation"], columns=["non_shiftable_load", "solar_generation"]
    )
    if end is not None and end > len(energy):
        raise ValueError(f"{site}: historical release has a gap before the scenario")
    end = len(energy) if end is None else end
    raw = energy.iloc[begin:end].to_numpy(dtype=float) * 4
    apply_pv_nameplates(raw, schema, site, begin)
    if needs_irradiance:
        fields = ["direct_solar_irradiance", "diffuse_solar_irradiance"]
        weather = pd.read_parquet(root / building["weather"], columns=fields)
        historical = weather.iloc[begin:end].to_numpy(dtype=float).sum(axis=1)
    else:
        historical = np.zeros(len(raw))
    if (
        len(raw) != len(historical)
        or not np.isfinite(raw).all()
        or not np.isfinite(historical).all()
        or (historical < 0).any()
    ):
        raise ValueError(f"Invalid historical profiles for {site}")
    return np.column_stack((raw, historical))


@contextmanager
def irradiance_reader(path):
    if path is None:
        yield lambda key: None
        return
    # Annual archives contain millions of 96-value vectors. Index file offsets,
    # then decode a single vector for the corresponding tariff issue.
    with path.open("rb") as stream:
        index = {}
        offset = 0
        for line in stream:
            if line.strip():
                key = record_key(json.loads(line))
                if key in index:
                    raise ValueError(f"Duplicate irradiance forecast: {key}")
                index[key] = offset
            offset += len(line)

        def lookup(key):
            if key not in index:
                return None
            stream.seek(index[key])
            return json.loads(stream.readline())

        yield lookup


def prepare(
    schema_path,
    source,
    output,
    candidate,
    *,
    irradiance_path=None,
    arrivals_path=None,
    history_schema=None,
    published_release=None,
    development_meters=None,
):
    schema = json.loads(schema_path.read_text())
    root = _dataset_root(schema_path, schema)
    if published_release is not None:
        if any((irradiance_path, arrivals_path, history_schema, development_meters)):
            raise ValueError("Released MPC deliveries already contain the selected candidate")
        capture = json.loads(publication_path(published_release).read_text())
        first, last = capture["coverage_steps"]
        return import_release(
            published_release,
            output,
            schema_path,
            schema,
            root,
            candidate,
            first,
            last,
            reference=source,
        )
    if disturbed(schema) and development_meters is None:
        raise ValueError(
            "Disturbed MPC needs --published-release or --development-meters with site-received observations"
        )
    origin = calendar_origin(schema, root)
    first = origin
    history_end = prefix = 0
    if history_schema is not None:
        earlier = json.loads(history_schema.read_text())
        if disturbed(earlier):
            raise ValueError(
                "Disturbed warm-up meters require an already captured Predictor publication"
            )
        earlier_root = _dataset_root(history_schema, earlier)
        earlier_origin = calendar_origin(earlier, earlier_root)
        if earlier.get("seconds_per_time_step") != 900:
            raise ValueError("Historical MPC release must use 15-minute intervals")
        delta = origin - earlier_origin
        if delta <= pd.Timedelta(0) or delta % INTERVAL != pd.Timedelta(0):
            raise ValueError("Historical release must precede the scenario on the same UTC grid")
        history_end = delta // INTERVAL
        # Four previous Saturdays/Sundays need at most four complete weeks plus one day.
        prefix = min(history_end, 29 * 96)
        first = origin - prefix * INTERVAL
    if schema["seconds_per_time_step"] != 900:
        raise ValueError("The Chapter 7 MPC candidates use 15-minute intervals")
    if candidate != "previous_day" and irradiance_path is None:
        raise ValueError("The matched-day candidates need a received irradiance forecast archive")
    if candidate == "four_matching_days_with_ev" and arrivals_path is None:
        raise ValueError("The EV-augmented candidate needs training-only arrival profiles")
    # An irradiance record is matched by site and issue, and must have arrived
    # by the corresponding decision. A later record cannot repair a gap.
    arrival_profiles = json.loads(arrivals_path.read_text()) if arrivals_path else {}
    histories = {}
    arrivals = {}
    events = tariff_events(schema, root) if disturbed(schema) else []
    tariffs = {}
    site_models = admitted_sites(schema)
    if disturbed(schema) and len({b["pricing"] for b in site_models.values()}) != 1:
        raise ValueError(
            "Disturbed development requires one shared native district tariff or a received release"
        )
    with (
        source.open(encoding="utf-8") as records,
        new_archive(output) as dest,
        irradiance_reader(irradiance_path) as irradiance,
    ):
        for line in records:
            record = json.loads(line)
            site, seconds = record_key(record)
            if (
                type(seconds) is not int
                or seconds < 0
                or seconds % 900
                or record["interval_seconds"] != 900
                or record["valid_from_seconds"] != seconds
            ):
                raise ValueError("Expected native, issue-aligned 15-minute forecast records")
            if record["received_at_seconds"] != seconds:
                raise ValueError(
                    "Historical candidates are produced at issue time, before dispatch"
                )
            if site not in histories:
                solar_history = candidate != "previous_day"
                if development_meters:
                    raw = observed_meters(
                        development_meters,
                        site,
                        0,
                        int(schema["simulation_end_time_step"]) + 1,
                        irradiance=solar_history,
                    )
                    if solar_history and not np.isfinite(raw[:, 2]).all():
                        raise ValueError(
                            "Matched-day development needs complete received historical irradiance"
                        )
                    if not solar_history:
                        raw = np.column_stack((raw, np.zeros(len(raw))))
                else:
                    raw = read_history(schema, root, site, solar_history, 0)
                if history_schema is not None:
                    past = read_history(
                        earlier,
                        earlier_root,
                        site,
                        solar_history,
                        history_end - prefix,
                        history_end,
                    )
                    raw = np.concatenate((past, raw))
                histories[site] = SiteHistory(
                    raw[:, 0],
                    raw[:, 1],
                    raw[:, 2],
                    first.date(),
                    (first.hour * 60 + first.minute) // 15,
                )
                if arrival_profiles:
                    model = arrival_profiles[site]
                    arrivals[site] = ExpectedArrivals(
                        first_day=date.fromisoformat(model["first_day"])
                        if "first_day" in model
                        else (earlier_origin if history_schema else origin).date(),
                        training_days=model["training_days"],
                        sessions=model["sessions"],
                    )
            if disturbed(schema):
                name = site_models[site]["pricing"]
                earlier_name = earlier["buildings"][site]["pricing"] if history_schema else None
                key = (name, earlier_name)
                if key not in tariffs:
                    before = None
                    if earlier_name:
                        past_prices = pd.read_parquet(earlier_root / earlier_name)
                        before = TariffPoints(
                            earlier, past_prices.iloc[history_end - 96 : history_end], []
                        )
                    tariffs[key] = (
                        TariffPoints(schema, pd.read_parquet(root / name), events),
                        before,
                    )
                native, before = tariffs[key]
                expected = native.development_curve(seconds // 900, before)
                if record.get("price_eur_per_kwh") != expected:
                    raise ValueError(
                        "Disturbed development MPC needs the same native tariff as the common publisher"
                    )
            sunshine = irradiance((site, seconds))
            if sunshine is not None and not (
                sunshine["received_at_seconds"] <= seconds
                and sunshine["valid_from_seconds"] == seconds
                and sunshine["interval_seconds"] == 900
            ):
                raise ValueError(f"Irradiance forecast was unavailable or misaligned for {site}")
            load, pv, expected_arrivals = histories[site].forecast_components(
                prefix + seconds // 900,
                candidate,
                irradiance=sunshine["irradiance"] if sunshine else None,
                arrivals=arrivals.get(site),
            )
            record.update(
                non_shiftable_kw=public_vector(load),
                solar_kw=public_vector(pv),
                mpc_candidate=candidate,
                mpc_calendar_origin_utc=origin.isoformat(),
            )
            if expected_arrivals is not None:
                record["expected_arrivals_kw"] = public_vector(expected_arrivals)
            # The protocol fixes both MPC contrasts to the same site margins
            # as the reservation constructor. Changing the point forecaster
            # must not recalibrate its safety reserve on validation or test.
            errors = record.get("calibration_error_kw")
            if (
                errors is None
                or len(errors) != 2
                or not np.isfinite(errors).all()
                or min(errors) < 0
                or not np.isfinite(record.get("calibration_end_seconds", np.inf))
                or record["calibration_end_seconds"] > seconds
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
    parser.add_argument(
        "--history-schema",
        type=Path,
        help="Earlier UTC-aligned observed site release, covering the start of this scenario",
    )
    parser.add_argument("--arrivals", type=Path, help="Site training-days and arrival-profile JSON")
    parser.add_argument(
        "--published-release",
        type=Path,
        help="Delivered candidate JSONL with its supplier's .publication.json manifest",
    )
    parser.add_argument(
        "--development-meters",
        type=Path,
        help="Parquet of site-received meter history, including missing readings",
    )
    args = parser.parse_args()
    prepare(
        args.schema,
        args.source,
        args.output,
        args.candidate,
        irradiance_path=args.irradiance,
        arrivals_path=args.arrivals,
        history_schema=args.history_schema,
        published_release=args.published_release,
        development_meters=args.development_meters,
    )


if __name__ == "__main__":
    main()
