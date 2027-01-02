"""Issue a single LocalMPC horizon from the simulator grid, without a JSONL archive."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from citylearn.forecast import forecast_window

from algorithms.comparators.mpc_data import (
    INTERVAL,
    admitted_sites,
    apply_pv_nameplates,
    calendar_origin,
)
from algorithms.oracles.citylearn_total_energy import _dataset_root
from algorithms.runtime.atomic import file_hash
from algorithms.runtime.day_ahead_tariff import publication_steps
from algorithms.runtime.entity_forecasts import entity_deliveries
from algorithms.runtime.forecast_publication import disturbed

DAY = 96
FORMAT = "algorithms.mpc-window-inputs.v1"


def _measurements(schema, root, site, model, start=0, stop=None):
    columns = ["non_shiftable_load", "solar_generation"]
    frame = pd.read_parquet(root / model["energy_simulation"], columns=columns)
    values = frame.iloc[start:stop].to_numpy(dtype=float, copy=True)
    apply_pv_nameplates(values, schema, site, start)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{site}: invalid physical inputs")
    return values


def _check_grid(schema):
    if disturbed(schema) or schema["seconds_per_time_step"] != 900:
        raise ValueError("MPC windows require undisturbed quarter-hour data")
    settings = schema.get("derived_forecasts") or {}
    if (
        settings.get("price_unpublished_fallback") != "daily_persistence"
        or settings.get("persistence_period_seconds", 86400) != 86400
        or settings.get("load_pv_method", "daily_persistence") != "daily_persistence"
    ):
        raise ValueError("MPC windows require daily persistence")


def prepare_inputs(schema_path, history_schema, calibration_path):
    """Keep only one settled day for initial sites and the frozen site margins."""
    schema = json.loads(schema_path.read_text())
    prior = json.loads(history_schema.read_text())
    _check_grid(schema)
    if disturbed(prior) or prior["seconds_per_time_step"] != 900:
        raise ValueError("Warm-up must contain undisturbed quarter-hour readings")
    origin = calendar_origin(schema, _dataset_root(schema_path, schema))
    root = _dataset_root(history_schema, prior)
    delta = origin - calendar_origin(prior, root)
    if delta < DAY * INTERVAL or delta % INTERVAL:
        raise ValueError("Need a full previous day on the same UTC grid")
    stop = delta // INTERVAL
    margins = json.loads(calibration_path.read_text())
    models = admitted_sites(prior)
    initial = {site for site, b in schema["buildings"].items() if b.get("include", True)}
    history = {}
    tariffs = {}
    for site in sorted(initial):
        values = _measurements(prior, root, site, models[site], stop - DAY, stop)
        if len(values) != DAY:
            raise ValueError(f"{site}: incomplete historical readings")
        history[site] = values.tolist()
        name = models[site]["pricing"]
        if name not in tariffs:
            frame = pd.read_parquet(root / name, columns=["electricity_pricing"])
            tariffs[name] = frame["electricity_pricing"].iloc[stop - DAY : stop].tolist()
    if len(tariffs) != 1:
        raise ValueError("MPC window warm-up requires a shared district tariff")
    return {
        "version": FORMAT,
        "schema_sha256": file_hash(schema_path),
        "start_utc": origin.isoformat(),
        "previous_day_kwh": history,
        "previous_day_price": next(iter(tariffs.values())),
        "calibration": {site: margins[site] for site in admitted_sites(schema)},
    }


class MPCWindows:
    """Hold one copy of each physical input, never a timeline of issued windows."""

    def __init__(self, schema_path, schema, path, *, perfect_boundary=None, observed=False):
        _check_grid(schema)
        root = _dataset_root(schema_path, schema)
        self.origin = calendar_origin(schema, root)
        # When equipment changes, the site solver must project only the PV
        # model it has actually observed. Keep its bounded reader for this case.
        self.actual = perfect_boundary is not None and not schema.get("topology_events")
        data = json.loads(Path(path).read_text())
        if (
            data.get("version") != FORMAT
            or data.get("schema_sha256") != file_hash(schema_path)
            or data.get("start_utc") != self.origin.isoformat()
        ):
            raise ValueError("MPC window inputs do not match this dataset and UTC calendar")
        self.initial = {s for s, b in schema["buildings"].items() if b.get("include", True)}
        history = data["previous_day_kwh"]
        models = admitted_sites(schema)
        if set(history) != self.initial or set(data["calibration"]) != set(models):
            raise ValueError("MPC window inputs have inconsistent site membership")
        self.events = sorted(
            (
                e
                for e in schema.get("topology_events", ())
                if e["operation"] in ("add_member", "remove_member")
            ),
            key=lambda e: e["time_step"],
        )
        before = np.asarray(data["previous_day_price"], dtype=float)
        if (
            before.shape != (DAY,)
            or not np.isfinite(before).all()
            or len({b["pricing"] for b in models.values()}) != 1
        ):
            raise ValueError("MPC windows require the previous day of the shared tariff")
        self.observed = observed
        self.series = {}
        self.startup = {}
        self.prior_prices = before
        self.boundary = perfect_boundary
        tariffs = {}
        for site, model in models.items():
            calibration = data["calibration"][site]
            errors = calibration["calibration_error_kw"]
            cutoff = pd.Timestamp(calibration["calibration_end_utc"])
            if (
                pd.isna(cutoff)
                or cutoff.tz is None
                or cutoff > self.origin
                or np.shape(errors) != (2,)
                or not np.isfinite(errors).all()
                or min(errors) < 0
            ):
                raise ValueError(f"{site}: need two frozen margins from before the scenario")
            prefix = np.asarray(history.get(site, np.zeros((DAY, 2))), dtype=float)
            if prefix.shape != (DAY, 2) or not np.isfinite(prefix).all() or (prefix < 0).any():
                raise ValueError(f"{site}: invalid previous-day observations")
            if observed:
                self.startup[site] = (prefix, errors, (cutoff - self.origin).total_seconds())
                continue
            physical = _measurements(schema, root, site, model)
            name = model["pricing"]
            if name not in tariffs:
                price = pd.read_parquet(root / name, columns=["electricity_pricing"])
                prices = price["electricity_pricing"].to_numpy(dtype=float)
                releases = publication_steps(schema, len(prices), self.origin)
                if releases is None or not np.isfinite(prices).all():
                    raise ValueError("MPC windows require a complete published day-ahead market")
                tariffs[name] = (
                    np.concatenate((before, prices)),
                    np.pad(releases + DAY, (DAY, 0), constant_values=np.nan),
                )
            price, releases = tariffs[name]
            if len(physical) + DAY != len(price):
                raise ValueError(f"{site}: different lengths for physical and tariff inputs")
            if self.actual and site in perfect_boundary.continuation:
                # The boundary has already validated time alignment, units and
                # coverage. Extra physical readings confer no new public tariffs.
                tail = perfect_boundary.continuation[site].reindex(
                    range(len(physical), len(physical) + DAY - 1)
                )
                physical = np.vstack((physical, tail.to_numpy(dtype=float)))
                price = np.pad(price, (0, DAY - 1), constant_values=np.nan)
                releases = np.pad(releases, (0, DAY - 1), constant_values=np.nan)
            self.series[site] = (
                np.vstack((prefix, physical)),
                price,
                releases,
                errors,
                (cutoff - self.origin).total_seconds(),
            )

    def from_observation(self, payload, sites, now):
        """Keep calibration and the pre-episode prefix outside the rolling observation."""
        perfect = self.boundary is not None
        records = entity_deliveries(
            payload, sites, now, 900, method="actual_future" if perfect else "daily_persistence"
        )
        if records.keys() != set(sites) or now % 900:
            raise ValueError("Expected one entity window per active site on the quarter-hour grid")
        issue = int(now // 900)
        starts = self._starts(issue)
        for site, row in records.items():
            previous, errors, cutoff = self.startup[site]
            if any(
                len(row.get(key, ())) != DAY
                for key in ("price_eur_per_kwh", "non_shiftable_kw", "solar_kw")
            ):
                raise ValueError("LocalMPC needs all three 24 h signals")
            row.update(
                mpc_candidate="previous_day",
                mpc_calendar_origin_utc=self.origin.isoformat(),
                calibration_error_kw=errors,
                calibration_end_seconds=cutoff,
            )
            # No previous-day data may cross a departure and re-admission.
            if starts[site]:
                row["meter_history"] = "settled_since_reset"
            prefix = max(0, DAY - issue)
            for slot in range(prefix):
                if not row["published_price"][slot]:
                    row["price_eur_per_kwh"][slot] = self.prior_prices[issue + slot]
            if prefix and not perfect and not starts[site]:
                load, solar = (previous[issue:] * 4).T
                row["non_shiftable_kw"][:prefix] = load.tolist()
                row["solar_kw"][:prefix] = solar.tolist()
            if perfect:
                row["actual_future"] = True
        return records

    def _starts(self, issue):
        starts = dict.fromkeys(self.initial, 0)
        for event in self.events:
            if event["time_step"] > issue:
                break
            site = event["target_member_id"]
            if event["operation"] == "remove_member":
                starts.pop(site, None)
            else:
                starts[site] = DAY + event["time_step"]
        return starts

    def at(self, now):
        if now < 0 or now % 900:
            raise ValueError("Expected an issue on the quarter-hour grid")
        issue = int(now // 900)
        if self.observed:
            raise ValueError("LocalMPC requires the current entity observation")
        starts = self._starts(issue)
        records = {}
        for site, start in starts.items():
            physical, price, releases, errors, cutoff = self.series[site]
            window = forecast_window(
                issue_step=DAY + issue,
                steps=DAY,
                seconds_per_time_step=900,
                non_shiftable_kwh=physical[:, 0],
                solar_kwh=physical[:, 1],
                price_per_kwh=price,
                price_release_steps=releases,
                meter_history_start_step=start,
                method="actual_future" if self.actual else "daily_persistence",
            )
            records[site] = {
                "site": site,
                "issued_at_seconds": now,
                "received_at_seconds": now,
                "valid_from_seconds": now,
                "interval_seconds": 900,
                "price_eur_per_kwh": window.price_per_kwh.tolist(),
                "published_price": window.published_price.tolist(),
                "non_shiftable_kw": [None] * DAY
                if start == DAY + issue
                else window.non_shiftable_kw.tolist(),
                "solar_kw": [None] * DAY if start == DAY + issue else window.solar_kw.tolist(),
                "mpc_candidate": "previous_day",
                "mpc_calendar_origin_utc": self.origin.isoformat(),
                "calibration_error_kw": errors,
                "calibration_end_seconds": cutoff,
            }
            if self.actual:
                records[site]["actual_future"] = True
                # Short paired horizons do not use values beyond the physical release.
                for field in ("non_shiftable_kw", "solar_kw"):
                    if not np.isfinite(records[site][field][-1]):
                        records[site][field] = [
                            v if np.isfinite(v) else None for v in records[site][field]
                        ]
            if start:
                records[site]["meter_history"] = "settled_since_reset"
        return records
