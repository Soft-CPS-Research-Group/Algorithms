"""Validate and identify local simulator inputs before constructing learners.

Absolute dates/units cannot be recovered from anonymous numeric columns. The
report records the CityLearn positional/unit convention and marks absent calendar
metadata explicitly; an optional data contract makes those expectations strict.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.configuration.assets import configuration_asset
from algorithms.runtime.atomic import atomic_json, file_hash

TIME_SERIES = {
    "energy_simulation",
    "weather",
    "pricing",
    "carbon_intensity",
    "charger_simulation",
    "available_grid_power",
}
FILE_KEYS = TIME_SERIES | {
    "filename",
    "parameters_filename",
    "cycle_profiles_file",
    "flexibility_schedule_file",
    "events_file",
    "schedule_file",
}
REQUIRED_FINITE = {
    "month",
    "hour",
    "day_type",
    "non_shiftable_load",
    "solar_generation",
    "dhw_demand",
    "cooling_demand",
    "heating_demand",
    "outdoor_dry_bulb_temperature",
    "outdoor_relative_humidity",
    "diffuse_solar_irradiance",
    "direct_solar_irradiance",
    "electricity_pricing",
    "carbon_intensity",
    "electric_vehicle_charger_state",
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate dataset schema key/identity: {key}")
        result[key] = value
    return result


def references(value, prefix=""):
    if isinstance(value, dict):
        if value.get("include") is False or value.get("enabled") is False:
            return
        for key, child in value.items():
            label = f"{prefix}.{key}" if prefix else key
            if (
                isinstance(child, str)
                and child
                and (key in FILE_KEYS or key.endswith(("_filename", "_filepath", "_file")))
            ):
                yield label, key, child
            elif isinstance(child, (dict, list)):
                yield from references(child, label)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from references(child, f"{prefix}[{index}]")


def validate_table(path, *, required_end=None, seconds=3600, contract=None, clock_table=False):
    contract = contract or {}
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            columns = next(csv.reader(handle))
        if len(set(columns)) != len(columns):
            raise ValueError(f"Duplicate columns in {path}")
        frame = pd.read_csv(path, nrows=None if required_end is None else required_end + 1)
    else:
        frame = pd.read_parquet(path)
        if required_end is not None:
            frame = frame.iloc[: required_end + 1]
    if required_end is not None and len(frame) <= required_end:
        raise ValueError(
            f"Dataset has a gap/short horizon: {path} has {len(frame)} rows, needs {required_end + 1}"
        )
    columns = list(frame.columns)
    if not columns or len(columns) != len(set(columns)):
        raise ValueError(f"Empty/duplicate columns in {path}")
    if contract.get("columns") is not None and columns != contract["columns"]:
        raise ValueError(f"Dataset columns/order mismatch: {path}")
    required_columns = (
        set(contract.get("required_finite", []))
        | set(contract.get("bounds", {}))
        | set(contract.get("units", {}) if isinstance(contract.get("units"), dict) else [])
    )
    if not required_columns.issubset(columns):
        raise ValueError(
            f"Missing columns required by data contract: {sorted(required_columns - set(columns))} in {path}"
        )
    null_counts = {}
    for name in columns:
        series = frame[name]
        if pd.api.types.is_numeric_dtype(series):
            values = series.to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(values).any():
                raise ValueError(f"Infinite dataset values in {path}:{name}")
            missing = int(np.isnan(values).sum())
            if missing:
                null_counts[name] = missing
                if name in REQUIRED_FINITE or name in contract.get("required_finite", []):
                    raise ValueError(f"Missing/non-finite dataset values in {path}:{name}")
            bounds = contract.get("bounds", {}).get(name)
            if bounds is None:
                bounds = {"month": [1, 12], "hour": [0, 24], "day_type": [1, 8]}.get(name)
            if bounds is not None:
                finite = values[np.isfinite(values)]
                if ((finite < bounds[0]) | (finite > bounds[1])).any():
                    raise ValueError(f"Dataset bounds violated in {path}:{name}")
        elif name in REQUIRED_FINITE or name in contract.get("required_finite", []):
            raise ValueError(f"Dataset column must be numeric: {path}:{name}")
    calendar = {"kind": "indexed", "timezone": None, "absolute_dates": "not_declared"}
    column = contract.get("timestamp_column")
    if column is None:
        candidates = ("timestamp", "datetime", "date_time")
        if clock_table:
            candidates = ("timestamp_utc", *candidates)
        column = next((name for name in candidates if name in columns), None)
    if column:
        if column not in columns:
            raise ValueError(f"Missing timestamp column {column} in {path}")
        dates = pd.to_datetime(frame[column], errors="raise")
        if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
            raise ValueError(f"Missing/duplicate/unordered timestamps in {path}")
        timezone = str(dates.dt.tz) if dates.dt.tz is not None else None
        if contract.get("timezone") is not None and timezone != contract["timezone"]:
            raise ValueError(f"Timezone mismatch in {path}: {timezone}")
        if len(dates) > 1 and not (dates.diff().iloc[1:].dt.total_seconds() == seconds).all():
            raise ValueError(f"Timestamp gaps or resolution mismatch in {path}")
        calendar = {
            "kind": "timestamp",
            "column": column,
            "timezone": timezone,
            "start": str(dates.iloc[0]),
            "end": str(dates.iloc[-1]),
        }
    elif contract.get("timezone") is not None:
        raise ValueError(f"Cannot validate timezone without timestamps: {path}")
    return {
        "columns": columns,
        "rows_checked": len(frame),
        "nullable_columns": null_counts,
        "calendar": calendar,
        "units": contract.get(
            "units", "CityLearn schema conventions; no per-column unit metadata supplied"
        ),
    }


def validated_agent_assets(config):
    # Agent-specific input assets share the same integrity record. Output paths
    # (e.g. traces) are deliberately not treated as inputs.
    asset_keys = {
        "tokenizer_config_path",
        "typed_interfaces_dir",
        "simulator_bindings_path",
        "model_dir",
        "dataset_path",
        "schedule_path",
        "bc_oracle_schedule_path",
        "issued_forecasts_path",
        "native_forecast_calibration_path",
        "mpc_operating_profile_path",
        "mpc_window_inputs_path",
        "perfect_continuation_path",
        "samples_path",
        "archive_path",
        "archive_sources_path",
        "validation_archive_path",
        "training_tariffs_path",
        "bau_result_path",
        "bau_handover_path",
        "selection_record_path",
    }

    def agent_assets(value, label):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in asset_keys and isinstance(child, str) and child:
                    path = (
                        configuration_asset(child)
                        if key in {"tokenizer_config_path", "archive_sources_path"}
                        else Path(child)
                    )
                    yield f"{label}.{key}", path.expanduser().resolve()
                elif isinstance(child, (dict, list)):
                    yield from agent_assets(child, f"{label}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from agent_assets(child, f"{label}[{index}]")

    assets = []
    for index, stage in enumerate(config.get("pipeline", [])):
        parameters = stage.get("hyperparameters") or {}
        ignored = set()
        if stage.get("algorithm") == "GNNDT" and parameters.get("phase") == "evaluate":
            ignored.update(("archive_path", "validation_archive_path", "archive_sources_path"))
        if stage.get("algorithm") == "PASPO" and parameters.get("phase") == "evaluate":
            ignored.update(("samples_path", "archive_sources_path"))
        for label, path in agent_assets(stage, f"pipeline[{index}]"):
            if label.rsplit(".", 1)[-1] not in ignored:
                assets.append((label, path))
    assets.extend(agent_assets(config.get("evaluation", {}), "evaluation"))
    assets.extend(agent_assets(config.get("experiment_protocol", {}), "experiment_protocol"))
    assets.extend(
        agent_assets((config.get("tracking") or {}).get("action_audit"), "tracking.action_audit")
    )
    file_fields = {
        "issued_forecasts_path",
        "native_forecast_calibration_path",
        "mpc_operating_profile_path",
        "mpc_window_inputs_path",
        "perfect_continuation_path",
        "simulator_bindings_path",
        "samples_path",
        "archive_path",
        "archive_sources_path",
        "validation_archive_path",
        "training_tariffs_path",
        "bau_result_path",
        "bau_handover_path",
        "selection_record_path",
    }
    missing = {}
    for label, path in assets:
        field = label.rsplit(".", 1)[-1]
        if field == "typed_interfaces_dir":
            present = path.is_dir()
        elif field in file_fields:
            present = path.is_file()
        else:
            present = path.exists()
        if not present:
            missing.setdefault(path, label)
    if missing:
        detail = "\n".join(f"  {label}: {path}" for path, label in missing.items())
        raise FileNotFoundError(f"Missing agent input mounts:\n{detail}")
    return assets


def dataset_digest(inputs):
    # Stable across mounts, episode windows, teachers and algorithms. Includes the source
    # schema and actual CSV/parquet bytes for every simulator data dependency.
    files = sorted(
        (ref, item["sha256"])
        for item in inputs["files"]
        for ref in item["references"]
        if not ref.startswith(("pipeline[", "evaluation.", "tracking.", "experiment_protocol."))
    )
    if not any(ref == "simulator.dataset_path" for ref, _ in files):
        raise ValueError("A local simulator dataset and its input integrity report are required")
    return hashlib.sha256(
        json.dumps(files, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _legacy_calendar(table, path, required_end, seconds, contract):
    # Rebuild metadata only. The identity still covers all current file hashes and references.
    old = table["calendar"]
    if old["column"] == "timestamp_utc" and not contract.get("timestamp_column"):
        if any(c in table["columns"] for c in ("timestamp", "datetime", "date_time")):
            try:
                old = validate_table(
                    path, required_end=required_end, seconds=seconds, contract=contract
                )["calendar"]
            except (ValueError, TypeError, AttributeError):
                return None
        elif contract.get("timezone") is None:
            return {"kind": "indexed", "timezone": None, "absolute_dates": "not_declared"}
        else:
            return None
    return {k: v for k, v in old.items() if k != "column"}


def _input_identity(report):
    return hashlib.sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_inputs(config, schema):
    if not isinstance(schema, dict):
        raise ValueError(
            "Jobs require an existing local JSON dataset schema; remote dataset names are not resolved implicitly"
        )
    assets = validated_agent_assets(config)
    simulator = config["simulator"]
    root = Path(schema.get("root_directory", ".")).resolve()
    seconds = float(schema.get("seconds_per_time_step", 3600))
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Dataset seconds_per_time_step must be finite and positive")
    start = simulator.get("simulation_start_time_step")
    end = simulator.get("simulation_end_time_step")
    start = schema.get("simulation_start_time_step", 0) if start is None else start
    end = schema.get("simulation_end_time_step") if end is None else end
    contract_path = simulator.get("data_contract_path")
    contracts = json.loads(Path(contract_path).read_text()) if contract_path else {}
    records, checked = [], {}
    runtime = config.setdefault("runtime", {})
    runtime.pop("legacy_calendar_identity", None)
    check_legacy = (config.get("checkpointing") or {}).get("resume_mode") == "episode"
    legacy_calendars = {}
    declared_references = list(references(schema))
    future_building_ids = []
    if simulator.get("topology_mode", "static") == "dynamic":
        # Initially excluded members can be loaded by later events or supply
        # equipment to active members. Their declared assets are also inputs.
        referenced_members = {
            event[key]
            for event in schema.get("topology_events", [])
            for key in ("target_member_id", "source_member_id")
            if isinstance(event, dict) and event.get(key)
        }
        for member_id, member in schema.get("buildings", {}).items():
            if member_id in referenced_members and member.get("include") is False:
                future_building_ids.append(member_id)
                declared_references.extend(
                    references({**member, "include": True}, f"buildings.{member_id}")
                )
    for label, kind, filename in declared_references:
        path = (root / filename).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing dataset/auxiliary input {label}: {path}")
        if path not in checked:
            record = {
                "path": str(path),
                "sha256": file_hash(path),
                "bytes": path.stat().st_size,
                "references": [],
            }
            if path.suffix.lower() in {".csv", ".parquet", ".pq"}:
                # Dynamic member windows can be shorter than the district horizon;
                # alignment/identity rules remain owned by the Simulator loader.
                required_end = (
                    end
                    if kind in TIME_SERIES and simulator.get("topology_mode", "static") == "static"
                    else None
                )
                if simulator.get("terminal_observation_padding") and required_end is not None:
                    required_end -= 1
                contract = contracts.get("files", {}).get(filename) or {}
                record["table"] = validate_table(
                    path,
                    required_end=required_end,
                    clock_table=kind in TIME_SERIES or kind == "calendar_file",
                    seconds=seconds,
                    contract=contract,
                )
                if check_legacy and record["table"]["calendar"]["kind"] == "timestamp":
                    old = _legacy_calendar(record["table"], path, required_end, seconds, contract)
                    if old is None:
                        check_legacy = False  # These inputs could not pass the old validator.
                    else:
                        legacy_calendars[str(path)] = old
            checked[path] = record
            records.append(record)
        checked[path]["references"].append(label)
    for key in ("dataset_path", "electrical_service_overrides_path", "data_contract_path"):
        value = simulator.get(key)
        if value and Path(value).is_file():
            path = Path(value).resolve()
            records.append(
                {
                    "path": str(path),
                    "sha256": file_hash(path),
                    "bytes": path.stat().st_size,
                    "references": [f"simulator.{key}"],
                }
            )
    asset_records = {}
    calibrations = {
        path for label, path in assets if label.endswith(".native_forecast_calibration_path")
    }
    if calibrations:
        from algorithms.comparators.mpc_data import calendar_origin
        from algorithms.ti_marl.runtime.forecasts import load_native_calibration

        schema_digest = file_hash(simulator["dataset_path"])
        origin = calendar_origin(schema, root)
        for path in calibrations:
            record = json.loads(path.read_text())
            margins, startup = load_native_calibration(path)
            if startup:
                manifest = root / "manifest.json"
                if not manifest.is_file() or not startup.keys() <= set(
                    json.loads(manifest.read_text()).get("base_sites", [])
                ):
                    raise ValueError(
                        f"Startup meter history includes a site outside the initial community: {path}"
                    )
            if (
                record.get("schema_sha256") != schema_digest
                or pd.Timestamp(record["start_utc"]) != origin
                or set(margins) != set(schema["buildings"])
            ):
                raise ValueError(f"Native forecast calibration does not match this episode: {path}")
    for label, asset in assets:
        files = (
            sorted(path for path in asset.rglob("*") if path.is_file())
            if asset.is_dir()
            else [asset]
        )
        for path in files:
            if path not in asset_records:
                asset_records[path] = {
                    "path": str(path),
                    "sha256": file_hash(path),
                    "bytes": path.stat().st_size,
                }
            # Keep the existing per-reference provenance and checkpoint digest
            # while hashing a shared forecast archive only once.
            records.append({**asset_records[path], "references": [label]})
    if (config.get("experiment_protocol") or {}).get("phase") == "confirmation":
        from algorithms.runtime.forecast_publication import check_confirmation

        check_confirmation(config, schema, root, records, asset_records, start, end)
    report = {
        "version": "algorithms.inputs.v1",
        "resolved_schema": schema,
        "seconds_per_time_step": seconds,
        "window": [start, end],
        "building_order": [
            name for name, item in schema.get("buildings", {}).items() if item.get("include", True)
        ],
        "files": records,
    }
    if future_building_ids:
        report["future_building_ids"] = future_building_ids
    if check_legacy and legacy_calendars:
        legacy_files = [
            {**r, "table": {**r["table"], "calendar": legacy_calendars[r["path"]]}}
            if "table" in r and r["path"] in legacy_calendars
            else r
            for r in records
        ]
        runtime["legacy_calendar_identity"] = _input_identity({**report, "files": legacy_files})
    report["identity_sha256"] = _input_identity(report)
    runtime["input_identity"] = report["identity_sha256"]
    directory = config.get("runtime", {}).get("job_dir")
    if directory:
        atomic_json(Path(directory) / "inputs.json", report)
    return report
