"""Integrity boundary for released Predictor deliveries in disturbed Chapter 7 runs."""

import json
import math
from itertools import zip_longest
from pathlib import Path

from algorithms.runtime.atomic import file_hash

CHANNELS = ("price_eur_per_kwh", "non_shiftable_kw", "solar_kw")
TIMES = ("issued_at_seconds", "received_at_seconds", "valid_from_seconds", "interval_seconds")
COMMON_FIELDS = (
    *TIMES,
    "site",
    "price_eur_per_kwh",
    "published_price",
    "calibration_error_kw",
    "calibration_end_seconds",
)
PUBLIC_FIELDS = {
    *COMMON_FIELDS,
    *CHANNELS,
    "coordinator_curve",
    "mpc_candidate",
    "expected_arrivals_kw",
    "mpc_calendar_origin_utc",
    "passive_export_upper_kw",
    "passive_export_history_end_seconds",
    "programme_meter_envelope",
}
VERSION = "algorithms.received-predictor.v1"


def enabled(value):
    if isinstance(value, dict):
        value = value.get("enabled", True)
    if type(value) is str:
        value = value.strip().lower()
        if value in ("yes", "on", "true", "1"):
            return True
        if value in ("no", "off", "false", "0"):
            return False
    if value in (True, False):
        return bool(value)
    raise ValueError(f"Unrecognised robustness flag {value!r}")


def confirmed_reference_path(config):
    """The audit and each policy reading the common Predictor use the same release."""
    audit = (config.get("tracking") or {}).get("action_audit") or {}
    if audit.get("issued_forecasts_path"):
        return audit["issued_forecasts_path"]
    for stage in config.get("pipeline", ()):
        path = (stage.get("hyperparameters") or {}).get("issued_forecasts_path")
        if path and stage["algorithm"] != "LocalMPC":
            return path
    return None


def disturbed(schema):
    flags = schema.get("robustness") or {}
    return enabled(flags.get("enabled", False))


def publication_path(archive):
    return Path(str(archive) + ".publication.json")


def deliveries(source):
    for line in source:
        if line.strip():
            yield json.loads(line)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _vector(value, length):
    return isinstance(value, list) and len(value) == length and all(_number(v) for v in value)


def _check_envelopes(row, issue):
    if {"passive_export_upper_kw", "passive_export_history_end_seconds"} & row.keys():
        cutoff = row.get("passive_export_history_end_seconds")
        if (
            not _vector(row.get("passive_export_upper_kw"), 12)
            or not _number(cutoff)
            or cutoff > issue
        ):
            raise ValueError("Invalid historical passive export envelope")
    if "programme_meter_envelope" in row:
        env = row["programme_meter_envelope"]
        times = ("history_start", "fit_end", "validation_end")
        channels = {"import_upper_kw": 13, "export_upper_kw": 13, "all_quarters_upper_kw": 2}
        if (
            not isinstance(env, dict)
            or set(env) != {*times, *channels}
            or not all(_number(env[t]) for t in times)
            or not env["history_start"] <= env["fit_end"] <= env["validation_end"] <= issue
            or not all(_vector(env[k], n) for k, n in channels.items())
        ):
            raise ValueError("Invalid published programme meter envelope")


def check_deliveries(
    source, sites, method, period, gaps, cutoff_limit, origin, reference=None, points=None
):
    """A sparse delivery stream can retain an earlier issue during an outage.

    Rows are ordered by issue within site. The common and MPC streams use the
    same row order, public tariff, receipt clock and frozen reservation margins.
    """
    prior, margins = {}, {}
    unissued = {site: [] for site in sites}
    readings = deliveries(source)
    if reference is not None:
        pairs = zip_longest(readings, deliveries(reference))
    else:
        pairs = ((row, None) for row in readings)
    for row, other in pairs:
        if not isinstance(row, dict) or set(row) - PUBLIC_FIELDS:
            raise ValueError("Expected only public Predictor fields in each delivery")
        if reference is not None and (
            other is None or any(row.get(k) != other.get(k) for k in COMMON_FIELDS)
        ):
            raise ValueError("MPC and reference Predictor tariff, timing or calibration differ")
        site = row["site"]
        issue, receipt, start, interval = (row[k] for k in TIMES)
        if (
            site not in sites
            or interval != 900
            or any(type(t) is not int or t % 900 for t in (issue, start))
            or not _number(receipt)
            or not period[0] * 900 <= issue <= period[1] * 900
            or receipt < issue
            or issue <= prior.get(site, -math.inf)
        ):
            raise ValueError(f"{site}: invalid issue order, site, coverage or delivery clock")
        if row.get("mpc_candidate", "reference") != method:
            raise ValueError(f"{site}: incorrect released forecast method")
        if row.get("mpc_calendar_origin_utc", origin) != origin:
            raise ValueError(f"{site}: MPC calendar differs from the release origin")
        _check_envelopes(row, issue)
        channels = CHANNELS
        if "expected_arrivals_kw" in row:
            if method != "four_matching_days_with_ev":
                raise ValueError(f"{site}: unexpected EV arrivals for {method}")
            channels = (*channels, "expected_arrivals_kw")
        for key in channels:
            curve = row[key]
            if (
                not isinstance(curve, list)
                or len(curve) != 96
                or any(
                    v is not None and (not _number(v) or (key != "price_eur_per_kwh" and v < 0))
                    for v in curve
                )
            ):
                raise ValueError(f"{site}: invalid 96-quarter {key}")
        if "coordinator_curve" in row and not _vector(row["coordinator_curve"], 96):
            raise ValueError(f"{site}: invalid issued coordinator curve")
        firm = row.get("published_price")
        if firm is not None and (
            not isinstance(firm, list) or len(firm) != 96 or any(type(v) is not bool for v in firm)
        ):
            raise ValueError(f"{site}: invalid published_price")
        errors, cutoff = row["calibration_error_kw"], row["calibration_end_seconds"]
        if (
            not isinstance(errors, list)
            or len(errors) != 2
            or not all(_number(v) and v >= 0 for v in errors)
            or not _number(cutoff)
            or cutoff > cutoff_limit
            or margins.setdefault(site, (errors, cutoff)) != (errors, cutoff)
        ):
            raise ValueError(f"{site}: invalid frozen Predictor calibration")
        if points is not None:
            points.check_native_changes(row, period[0])
        next_step = prior.get(site, (period[0] - 1) * 900) // 900 + 1
        if next_step < issue // 900:
            unissued[site].append([next_step, issue // 900 - 1])
        prior[site] = issue
    for site in sites:
        next_step = prior.get(site, (period[0] - 1) * 900) // 900 + 1
        if next_step <= period[1]:
            unissued[site].append([next_step, period[1]])
    if {s: ranges for s, ranges in unissued.items() if ranges} != gaps:
        raise ValueError("Predictor capture has undeclared missing issues or sites")


def verify_release(
    archive,
    schema_path,
    schema,
    root,
    method,
    first,
    last,
    *,
    archive_hash=None,
    reference=None,
    reference_hash=None,
):
    """Check the supplier's independent release manifest against the mounted files."""
    import pandas as pd

    from algorithms.comparators.mpc_data import INTERVAL, admitted_sites, calendar_origin
    from algorithms.runtime.forecast_tariff_points import TariffPoints, tariff_events

    sidecar = publication_path(archive)
    if not sidecar.is_file():
        raise ValueError(f"Need the received Predictor publication manifest {sidecar}")
    release = json.loads(sidecar.read_text())
    digest = archive_hash or file_hash(archive)
    ledger = (schema.get("robustness") or {}).get("events_file")
    event_digest = file_hash(Path(root) / ledger) if disturbed(schema) else None
    if (
        release.get("version") != VERSION
        or release.get("publication_boundary") != "site_received_after_disturbances"
        or not isinstance(release.get("publisher"), str)
        or not release["publisher"].strip()
        or release.get("method") != method
        or release.get("archive_sha256") != digest
        or release.get("schema_sha256") != file_hash(schema_path)
        or "events_sha256" not in release
        or release["events_sha256"] != event_digest
    ):
        raise ValueError(
            f"{archive}: released publisher, method, scenario, events or archive mismatch"
        )
    period = release["coverage_steps"]
    if (
        not isinstance(period, list)
        or len(period) != 2
        or any(type(t) is not int for t in period)
        or not 0
        <= period[0]
        <= first
        <= last
        <= period[1]
        <= int(schema["simulation_end_time_step"])
    ):
        raise ValueError(f"{archive}: Predictor capture does not cover the requested issue window")
    declared = admitted_sites(schema)
    origin = calendar_origin(schema, root)
    cutoff_limit = period[0] * 900
    first_test = pd.Timestamp("2025-01-01", tz="UTC")
    if origin + period[0] * INTERVAL >= first_test:
        cutoff_limit = min(cutoff_limit, (first_test - origin).total_seconds())
    gaps = release.get("no_issue_ranges", {})
    events = tariff_events(schema, root)
    points = None
    if events:
        # The thesis communities publish one shared tariff in the district table.
        tariffs = {b["pricing"] for b in declared.values()}
        if len(tariffs) == 1:
            raw = pd.read_parquet(Path(root) / next(iter(tariffs)))
            points = TariffPoints(schema, raw, events, verifying=True)
    with Path(archive).open("rb") as stream:
        if method == "reference":
            check_deliveries(
                stream,
                set(declared),
                method,
                period,
                gaps,
                cutoff_limit,
                origin.isoformat(),
                points=points,
            )
        else:
            if reference is None or release.get("reference_archive_sha256") != (
                reference_hash or file_hash(reference)
            ):
                raise ValueError("MPC release must identify its common reference Predictor archive")
            with Path(reference).open("rb") as common:
                check_deliveries(
                    stream,
                    set(declared),
                    method,
                    period,
                    gaps,
                    cutoff_limit,
                    origin.isoformat(),
                    common,
                    points,
                )

    return release


def check_confirmation(config, schema, root, records, asset_records, start, end):
    if (config.get("experiment_protocol") or {}).get("phase") != "confirmation":
        return
    inputs = {}
    reference = confirmed_reference_path(config)
    if reference:
        inputs[Path(reference).expanduser().resolve()] = "reference"
    for stage in config.get("pipeline", []):
        settings = stage.get("hyperparameters") or {}
        path = settings.get("issued_forecasts_path")
        if path:
            key = Path(path).expanduser().resolve()
            method = (
                settings["forecast_candidate"] if stage["algorithm"] == "LocalMPC" else "reference"
            )
            if key in inputs and method != inputs[key]:
                raise ValueError(
                    "MPC and reference require their respective released Predictor archives"
                )
            inputs[key] = method
    if not inputs:
        return
    baseline = Path(reference).expanduser().resolve() if reference else None
    if baseline is not None and any(
        asset_records[path]["sha256"] != asset_records[baseline]["sha256"]
        for path, method in inputs.items()
        if method == "reference"
    ):
        raise ValueError(
            "The controller and its action audit must use the same received reference curves"
        )
    if not disturbed(schema):
        return
    last = min(int(end) - 1, int(schema["simulation_end_time_step"]))
    schema_path = Path(config["simulator"]["dataset_path"]).expanduser()
    source_schema = json.loads(schema_path.read_text())
    for path, method in inputs.items():
        verify_release(
            path,
            schema_path,
            source_schema,
            root,
            method,
            start,
            last,
            archive_hash=asset_records[path]["sha256"],
            reference=baseline,
            reference_hash=asset_records[baseline]["sha256"] if baseline else None,
        )
        sidecar = publication_path(path)
        records.append(
            dict(
                path=str(sidecar),
                bytes=sidecar.stat().st_size,
                sha256=file_hash(sidecar),
                references=[f"experiment_protocol.forecast_publication.{method}"],
            )
        )
