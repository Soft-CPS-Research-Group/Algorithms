"""Physical units, calendar and measured forecast boundary for the local MPC."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from algorithms.comparators.mpc_inventory import current_declarations
from algorithms.oracles.citylearn_total_energy import _dataset_root

INTERVAL = pd.Timedelta(minutes=15)
MEASUREMENTS = ("non_shiftable_load_kwh", "solar_generation_kwh")


def calendar_origin(schema, root):
    """UTC timestamp of row zero in this release, checked against its actual grid."""
    clock = (schema.get("time_axis") or {}).get("calendar_file")
    if clock:
        frame = pd.read_parquet(root / clock, columns=["timestamp_utc"])
        timestamps = pd.DatetimeIndex(pd.to_datetime(frame["timestamp_utc"], utc=True))
        if (
            not len(timestamps)
            or timestamps.hasnans
            or not (timestamps[1:] - timestamps[:-1] == INTERVAL).all()
        ):
            raise ValueError(f"{clock} must be a complete 15-minute UTC calendar")
        return timestamps[0]
    if not schema.get("start_date") or not schema.get("timezone"):
        raise ValueError(
            "MPC needs timestamp_utc in time_axis.calendar_file or start_date and timezone"
        )
    start = pd.Timestamp(schema["start_date"])
    if start.tz is None:
        start = start.tz_localize(schema["timezone"])
    return start.tz_convert("UTC")


def pv_scale(pv):
    """Convert native solar_generation to kWh/interval using SoftCPS's PV model."""
    if not pv:
        return 0.0
    attrs = pv.get("attributes") or {}
    capacity = attrs.get("nominal_power")
    if capacity is not None and (not np.isfinite(capacity) or capacity < 0):
        raise ValueError("Invalid PV nominal_power")
    mode = str(attrs.get("generation_mode") or "per_kw").strip().lower().replace("-", "_")
    if mode in {"absolute", "absolute_kwh", "kwh", "kwh_step", "energy"}:
        return 1.0
    if mode in {"per_kw", "profile", "w_per_kw"} and not pv.get("autosize"):
        return (capacity or 0.0) * 0.25 / 1000
    raise ValueError(
        f"Cannot convert native solar_generation with mode={mode!r} and capacity={capacity}"
    )


def apply_pv_nameplates(raw, schema, site, begin):
    """Normalise native solar readings in-place; column one uses the input's time unit."""
    # Retrospective signals must represent the commissioned PV at each past reading.
    scale = pv_scale(schema["buildings"].get(site, {}).get("pv"))
    end = begin + len(raw)
    swaps = sorted(
        (
            e
            for e in schema.get("topology_events", ())
            if e.get("target_member_id") == site
            and (e.get("target_asset_type") == "pv" or e.get("operation") == "add_member")
            and e["time_step"] < end
        ),
        key=lambda e: e["time_step"],
    )
    applied = []
    previous = begin
    raw[:, 1] = np.abs(raw[:, 1])
    for event in swaps:
        stop = max(begin, event["time_step"])
        raw[previous - begin : stop - begin, 1] *= scale
        applied.append((event["id"], site))
        scale = pv_scale(current_declarations(schema, applied)[site].get("pv"))
        previous = stop
    raw[previous - begin :, 1] *= scale


def admitted_sites(schema):
    models = {site: b for site, b in schema["buildings"].items() if b.get("include", True)}
    for event in schema.get("topology_events", ()):
        if event["operation"] == "add_member":
            site = event["target_member_id"]
            source = event.get("source_member_id") or site
            models[site] = {
                **schema["buildings"].get(site, schema["buildings"].get(source, {})),
                **(event.get("overrides") or {}),
            }
    return models


def last_active_end(schema, start, end):
    """Exclusive end of each site's last active interval in the configured run."""
    active = {s for s, b in schema["buildings"].items() if b.get("include", True)}
    ends = {}
    for event in sorted(schema.get("topology_events", ()), key=lambda change: change["time_step"]):
        slot = event["time_step"]
        if slot >= end:
            break
        site = event["target_member_id"]
        if event["operation"] == "add_member":
            active.add(site)
        elif event["operation"] == "remove_member" and site in active:
            if slot > start:
                ends[site] = slot
            active.remove(site)
    ends.update(dict.fromkeys(active, end))
    return ends


class ForecastBoundary:
    """Preflight every affected site's measured coverage before the first MPC decision."""

    def __init__(self, schema_path, schema, simulator, settings, *, serving_lengths=None):
        self.short = settings.horizon_boundary == "shorten_at_dataset_end"
        self.lengths = {}
        self.continuation = {}
        if serving_lengths is not None:
            if settings.demand_and_solar != "issued" or any(
                type(count) is not int or count < 0 for count in serving_lengths.values()
            ):
                raise ValueError("Invalid MPC serving forecast boundary")
            self.lengths = dict(serving_lengths)
            return
        if settings.demand_and_solar != "perfect" and not self.short:
            return

        root = _dataset_root(Path(schema_path), schema)
        site_models = admitted_sites(schema)
        chosen = simulator.get("building_ids")
        if chosen is not None:
            site_models = {s: site_models[s] for s in chosen}
        end = simulator.get("simulation_end_time_step")
        if end is None:
            raise ValueError("LocalMPC requires an explicit simulation_end_time_step")
        if settings.perfect_continuation_path:
            path = Path(settings.perfect_continuation_path)
            frame = pd.read_parquet(path, columns=["site_id", "timestamp_utc", *MEASUREMENTS])
            time = pd.DatetimeIndex(pd.to_datetime(frame["timestamp_utc"], errors="raise"))
            if time.tz is None or time.hasnans or frame.site_id.isna().any():
                raise ValueError(
                    "Perfect continuation must identify every site and UTC timestamp with timezone"
                )
            offset = time.tz_convert("UTC") - calendar_origin(schema, root)
            if (offset % INTERVAL != pd.Timedelta(0)).any():
                raise ValueError("Perfect continuation is off the 15-minute UTC grid")
            frame["slot"] = offset // INTERVAL
            if frame.duplicated(["site_id", "slot"]).any():
                raise ValueError("Duplicate site and interval in perfect continuation")
            values = frame[list(MEASUREMENTS)].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("Perfect continuation needs finite nonnegative observed kWh")
            self.continuation = {
                site: part.set_index("slot")[list(MEASUREMENTS)]
                for site, part in frame.groupby("site_id")
            }
        active_ends = last_active_end(schema, simulator.get("simulation_start_time_step") or 0, end)
        file_lengths = {}
        for site, model in site_models.items():
            if site not in active_ends:
                continue
            site_end = active_ends[site]
            filename = model["energy_simulation"]
            if filename not in file_lengths:
                file = pq.ParquetFile(root / filename)
                if "non_shiftable_load" not in file.schema_arrow.names:
                    raise ValueError(f"{site}: physical release lacks non_shiftable_load")
                file_lengths[filename] = file.metadata.num_rows
            length = self.lengths[site] = file_lengths[filename]
            if length < site_end:
                raise ValueError(
                    f"{site}: native physical release ends before the last scored decision"
                )
            if self.short:
                continue
            # SoftCPS has transitions on [start, end), with a terminal observation at end.
            needed = pd.RangeIndex(length, site_end + 95)
            extra = self.continuation.get(site)
            if len(needed) and (extra is None or not needed.isin(extra.index).all()):
                raise ValueError(
                    f"{site}: perfect 24-hour MPC needs measured intervals [{length}, {site_end + 95}); "
                    "supply perfect_continuation_path or explicitly shorten both paired MPC horizons"
                )

    @classmethod
    def from_job(cls, simulator, settings):
        from algorithms.runtime.simulator import _apply_simulation_schema_overlays

        path = Path(simulator["dataset_path"])
        schema = _apply_simulation_schema_overlays(json.loads(path.read_text()), simulator)
        return cls(path, schema, simulator, settings)

    def decision_end(self, site, now, steps):
        return min(now + steps, self.lengths[site]) if self.short else now + steps

    def perfect(self, site, source, start, end, scale):
        raw = source.iloc[start:end]
        load = raw["non_shiftable_load"].to_numpy(dtype=float)
        solar = (
            np.abs(raw["solar_generation"].to_numpy(dtype=float)) * scale
            if scale
            else np.zeros(len(raw))
        )
        result = pd.DataFrame({"non_shiftable_load": load, "solar_generation": solar})
        if end > len(source):
            additional = self.continuation[site].loc[range(max(start, len(source)), end)].copy()
            additional.columns = result.columns
            if not scale:
                additional["solar_generation"] = 0.0
            result = pd.concat([result, additional], ignore_index=True)
        if len(result) != end - start or not np.isfinite(result.to_numpy()).all():
            raise ValueError(f"{site}: incomplete perfect load/PV horizon [{start}, {end})")
        return result
