"""Causal operating inputs for the thesis controllers, in physical units."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from struct import Struct
from typing import Mapping

import numpy as np

from algorithms.runtime.entity_forecasts import AlignedDelivery
from algorithms.ti_marl.contracts.models import InterfaceSnapshot
from algorithms.ti_marl.runtime.issued_forecasts import (
    BLOCK_SECONDS,
    CHANNELS,
    HORIZON,
    DeliveryWindow,
    JoinedForecast,
    LiveForecasts,
    project_single,
)
from algorithms.ti_marl.runtime.issued_forecasts import (
    IssuedForecastArchive as IssuedForecastArchive,
)
from algorithms.ti_marl.runtime.net_meter import NetMeterBounds
from algorithms.ti_marl.runtime.passive_export import PassiveExportFeedback
from algorithms.ti_marl.runtime.programme_envelope import ProgrammeMeterEnvelope

# Quality of each forecast value, supplied to both policies.
MISSING, ESTIMATED, PUBLISHED, PERSISTENCE = 0, 1, 2, 3
_NATIVE_POINT = re.compile(r"forecast_(price|pv)_next_(\d+)(m|h)(?:_kw)?$")
_DAY_ROW = Struct(f"={HORIZON}d")


def _daily_rows(values):
    """Freeze native float64 delivery rows without an intermediate list per row."""
    if values.flags.c_contiguous and values.dtype == np.float64 and values.shape[1] == HORIZON:
        return _DAY_ROW.iter_unpack(values)
    return map(tuple, values.tolist())


def causal_native_forecast(signal, config):
    if signal == "price":
        return config.get("price_source") in {"publication_aware_day_ahead_market_input", "daily_persistence"}
    return config.get("load_pv_method") == "daily_persistence"


def load_native_calibration(path, *, include_programme_bounds=False):
    if not path:
        return (None, {}, {}) if include_programme_bounds else (None, {})
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    values = record["margins_kw"]
    if not values or any(len(pair) != 2 or any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in pair
    ) for pair in values.values()):
        raise ValueError("Invalid frozen native demand and PV forecast margins")
    startup = record.get("startup_demand")
    demand = {}
    if startup is not None:
        stop = record.get("start_step")
        if (type(stop) is not int or stop < HORIZON or not isinstance(startup, dict)
                or startup.get("step_window") != [stop - HORIZON, stop]
                or startup.get("unit") != "kW" or startup.get("seconds_per_step") != BLOCK_SECONDS):
            raise ValueError("Invalid startup demand meter window or units")
        demand = startup.get("sites")
        if (not isinstance(demand, dict) or not demand.keys() <= values.keys()
                or any(not isinstance(row, list) or len(row) != HORIZON or any(
                    type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in row
                ) for row in demand.values())):
            raise ValueError("Invalid site or readings in startup demand history")
    curves = {}
    if "programme_meter" in record:
        cfg = record["programme_meter"]
        stop = record.get("start_step")
        if (not isinstance(cfg, dict) or type(stop) is not int or stop < 14 * HORIZON
                or cfg.get("cutoff_step") != stop or cfg.get("unit") != "kW"
                or cfg.get("seconds_per_step") != BLOCK_SECONDS
                or not isinstance(cfg.get("sites"), dict) or not cfg["sites"].keys() <= values.keys()):
            raise ValueError("Invalid native programme meter calibration")
        for site, pair in cfg["sites"].items():
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(not isinstance(row, list) or len(row) != HORIZON
                           or any(type(v) not in (int, float) for v in row) for row in pair)):
                raise ValueError(f"{site}: invalid signed programme meter bounds")
            array = np.asarray(pair, dtype=float)
            if not np.isfinite(array).all() or np.any(array.sum(axis=0) < -1e-8):
                raise ValueError(f"{site}: invalid signed programme meter bounds")
            curves[site] = np.roll(array, -(stop % HORIZON), axis=1)
    result = {site: tuple(pair) for site, pair in values.items()}, demand
    return (*result, curves) if include_programme_bounds else result


def native_calibration(path):
    """Read only the physical forecast margins, including from earlier datasets."""
    return load_native_calibration(path)[0]


@dataclass(frozen=True)
class SiteOutlook:
    site: str
    # Each tuple is ordered by target quarter-hour; a zero with quality
    # MISSING is distinct from a forecast of zero.
    values: tuple[tuple[float, ...], ...]
    quality: tuple[tuple[int, ...], ...]
    issued_at_seconds: float | None = None
    received_at_seconds: float | None = None
    calibration_error_kw: tuple[float, float] | None = None
    # Demand and PV, in that order. A residual is measured minus forecast.
    residual_block_start_seconds: float | None = None
    prediction_as_of_seconds: float | None = None
    residual_kw: tuple[float | None, float | None] = (None, None)
    max_abs_residual_kw: tuple[float, float] = (0.0, 0.0)
    # Indexed by lead minus one. A missing entry keeps the independent channel bound.
    passive_export_error_kw: tuple[float | None, ...] = ()
    historical_export_upper_kw: tuple[float | None, ...] = ()
    programme_meter_bounds: tuple[tuple[float, ...], ...] = ()
    policy_values: tuple[tuple[float, ...], ...] | None = None
    policy_quality: tuple[tuple[int, ...], ...] | None = None
    # Slot IDs are one-based indexes of (issue, receipt, source cadence).
    # Zero denotes a native fallback or an unavailable delivery.
    delivery_timings: tuple[tuple[float, float, float], ...] = ()
    delivery_source_ids: tuple[tuple[int, ...], ...] = ()
    # Independent demand/PV extrema within each delivery quarter (kW).
    physical_min_kw: tuple[tuple[float, ...], ...] = ()
    physical_max_kw: tuple[tuple[float, ...], ...] = ()
    native_net_upper_kw: tuple[tuple[float | None, ...], ...] = ()


@dataclass(frozen=True)
class OperatingSnapshot(InterfaceSnapshot):
    outlooks: tuple[SiteOutlook, ...] = ()
    incentive: tuple[float, ...] = ()
    measured_peak_kw: float | None = None
    clock_seconds: float = 0.0
    reservation_envelopes: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    incentives_by_site: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    # Native decision-time passive power, including already running programmes.
    # None denotes an input without the separate settled and decision clocks.
    decision_background_kw: Mapping[str, Mapping[str, float]] | None = None


def policy_forecast_series(curve):
    """Return the values and quality admitted to policy inputs."""
    values = getattr(curve, "policy_values", None)
    quality = getattr(curve, "policy_quality", None)
    return curve.values if values is None else values, curve.quality if quality is None else quality


def samples_for(snapshot, site):
    """Scalar, valid readings for this site, including its authorised context."""
    return {
        part.observation_id: float(part.values[0])
        for part in snapshot.parts_for(site)
        if part.valid and len(part.values) == 1 and math.isfinite(part.values[0])
    }


ELECTRICAL_BOUNDARIES = ("charging_headroom_kw", "export_headroom_kw", *(
    f"{direction}_phase_{phase}_headroom_kw"
    for phase in ("L1", "L2", "L3") for direction in ("charging", "export")
))



# Fault modes exposed by the Chapter 7 operating protocol. Identical control
# failures and missing meters have the same encoding in fixed and typed actors.
PUBLISHED_FAULTS = ("missing", "unavailable", "outage", "power_outage", "grid_outage", "dropout", "delay", "stuck")


def site_fault_indicators(snapshot, site):
    active = {str(event.fault_mode).lower() for event in getattr(snapshot, "fault_evidence", ())
              if (event.target_type == "district" or event.agent_id == site or event.target_id == site
                  or event.target_id.startswith(site + "/"))}
    return tuple(float(mode in active) for mode in PUBLISHED_FAULTS)


def physical_envelope_features(snapshot, site):
    """Fixed site/phase ordering with an availability bit for every lead."""
    rows = np.zeros((len(ELECTRICAL_BOUNDARIES), HORIZON, 2), dtype=np.float32)
    envelopes = getattr(snapshot, "reservation_envelopes", {})
    for index, key in enumerate(ELECTRICAL_BOUNDARIES):
        future = envelopes.get(f"{site}:{key}", ())[:HORIZON]
        if len(future):
            rows[index, :len(future), 0] = np.arcsinh(future)
            rows[index, :len(future), 1] = 1.0
    return rows.ravel()


@lru_cache(maxsize=512)
def _forecast_signal(name):
    """Classify a static channel name. Ownership and permission remain live."""
    if name == "electricity_pricing":
        return "price"
    if name in {"non_shiftable_load", "pv_power_kw"}:
        return "meter"
    match = _NATIVE_POINT.fullmatch(name)
    return match[1] if match else None


def forecast_source_parts(snapshot, site, *, policy_only):
    for part in snapshot.parts_for(site):
        signal = _forecast_signal(part.observation_id)
        if signal is None:
            continue
        if (part.owner_agent_id != site or part.use in {"trace_only", "excluded"}
                or (policy_only and not part.policy_input)):
            continue
        if part.scope == "community" and part.sensor_type == "community_aggregate_service" and signal == "price":
            yield part
        elif part.scope == "local" and part.sensor_type == "building_meter" and part.source_entity_id == site:
            yield part


def forecast_source_slot(name, now):
    current = ("electricity_pricing", "non_shiftable_load", "pv_power_kw")
    if name in current:
        return current.index(name), -1
    match = _NATIVE_POINT.fullmatch(name)
    if match is not None:
        delay = int(match[2]) * (60 if match[3] == "m" else 3600)
        slot = math.floor((now + delay) / BLOCK_SECONDS) - math.floor(now / BLOCK_SECONDS)
        return (0 if match[1] == "price" else 2), slot


def attach_issued_forecasts(current, configured_path, metadata):
    """A frozen reference also supplies comparator and audit views without their own path."""
    community = metadata.get("community_episode") or {}
    path = (metadata.get("confirmation_forecasts_path")
            or community.get("issued_forecasts_path") or configured_path)
    path = Path(path) if path else None
    if path != getattr(current, "path", None):
        current = IssuedForecastArchive(path) if path else None
    return current, "confirmation_forecasts_path" in metadata and current is not None


def _freeze_views(physical, policy):
    """Freeze each view after masking. Only identical immutable rows may be shared."""
    readings = tuple(map(tuple, physical.tolist()))
    if physical.dtype != policy.dtype or physical.shape != policy.shape:
        return readings, tuple(map(tuple, policy.tolist()))
    # Preserve the sign of zero, unlike numeric equality. No mutable array
    # or unfiltered value crosses the policy boundary.
    if physical is policy or physical.tobytes() == policy.tobytes():
        return readings, readings
    visible = tuple(
        frozen if raw.tobytes() == allowed.tobytes() else tuple(allowed.tolist())
        for raw, allowed, frozen in zip(physical, policy, readings, strict=True)
    )
    return readings, visible


class ForecastInputs:
    """Use issued curves first, then the simulator's causal points and persistence.

    The load channel is strictly non-shiftable. The simulator's aggregate
    forecast_load includes deferrable programmes and is not a substitute.
    """

    def _complete_window(self, window, now, observed, admitted, *, site=None):
        """A specialised reader may supply a fully resolved pair of views."""
        return None

    def __init__(
        self, step_seconds: float, *, metered_export_reserve=False, adaptive_reservation_error=None,
        frozen_calibration=False, initial_demand_kw=None, rolling_service_reserve=False,
        programme_meter_curves=None,
    ):
        from algorithms.ti_marl.runtime.forecast_disturbances import ForecastDisturbances

        if not math.isfinite(step_seconds) or step_seconds <= 0:
            raise ValueError("step_seconds must be positive")
        self.step_seconds = step_seconds
        self.frozen_calibration = frozen_calibration
        self.calibration_cutoff = None
        self.issued_margins = {}
        # Indices are relative to the dataset origin. They expire naturally even
        # when a sub-window starts later. Policy meters have their own history.
        self.history = {}
        if initial_demand_kw:
            if step_seconds != BLOCK_SECONDS:
                raise ValueError("Startup demand history requires quarter-hour decisions")
            self.history = {
                i - HORIZON: {site: (row[i], 1) for site, row in initial_demand_kw.items()}
                for i in range(HORIZON)
            }
        self.startup_sites = frozenset(initial_demand_kw or ())
        self.policy_history = {}
        self.pv_history = {}
        self.policy_pv_history = {}
        self.feedback = defaultdict(PhysicalForecastFeedback)
        self.adaptive_reservation_error = not frozen_calibration and (
            metered_export_reserve if adaptive_reservation_error is None else adaptive_reservation_error
        )
        self.export_feedback = (
            defaultdict(PassiveExportFeedback)
            if metered_export_reserve and step_seconds == BLOCK_SECONDS
            else None
        )
        self.historical_export_feedback = {}
        self.programme_feedback = defaultdict(ProgrammeMeterEnvelope)
        self.net_meters = (
            defaultdict(NetMeterBounds) if rolling_service_reserve and step_seconds == BLOCK_SECONDS else None
        )
        if self.net_meters is not None:
            for site, curves in (programme_meter_curves or {}).items():
                self.net_meters[site].programme_curves = curves
        self.last_timestamp = None
        self.disturbances = ForecastDisturbances()
        self.live = LiveForecasts()

    def _record_reading(self, history, site, now, lag, reading):
        measured_at = now - lag * self.step_seconds
        if reading is not None and measured_at >= 0:
            current_bin = history.setdefault(math.floor(measured_at / BLOCK_SECONDS), {})
            total, count = current_bin.get(site, (0.0, 0))
            current_bin[site] = (total + reading, count + 1)

    def _causal_points(
        self, site, obs, origins, load_history, pv_history, block, now, new_instant,
        load_lag_steps, pv_lag_steps, *, history_slots=None,
    ):
        if history_slots is None:
            history_slots = {}
        size = HORIZON + int(now % BLOCK_SECONDS != 0)
        load = obs.get("non_shiftable_load")
        load_kw = None if load is None else load * 3600 / self.step_seconds
        pv_kw = obs.get("pv_power_kw")
        values = np.zeros((3, size))
        quality = np.zeros((3, size), dtype=np.int8)
        for channel, current in enumerate((obs.get("electricity_pricing"), load_kw, pv_kw)):
            if current is not None:
                values[channel].fill(current)
                quality[channel].fill(PERSISTENCE)
        # Yesterday's same delivery quarter is available from this site's own meter.
        # A settled reading belongs to the previous interval on the decision clock.
        for channel, history, reading, lag in (
            (1, load_history, load_kw, load_lag_steps), (2, pv_history, pv_kw, pv_lag_steps),
        ):
            if history is None or lag is None:
                continue
            if new_instant:
                self._record_reading(history, site, now, lag, reading)
            # Within this snapshot each channel only grows by setdefault
            # above. The first valid reading can arrive from a later site.
            # Keep live buckets, never a site's values, and refresh on growth.
            key = channel, len(history)
            slots = history_slots.get(key)
            if slots is None:
                slots = history_slots[key] = tuple(
                    (slot, bucket)
                    for slot in range(0 if lag else 1, HORIZON)
                    if (bucket := history.get(block + slot - HORIZON)) is not None
                )
            for slot, bucket in slots:
                historical = bucket.get(site)
                if historical:
                    values[channel, slot] = historical[0] / historical[1]
                    quality[channel, slot] = ESTIMATED
        native = {}
        for name, point in obs.items():
            location = forecast_source_slot(name, now)
            if location is not None and 0 <= location[1] < size:
                channel, slot = location
                values[channel, slot] = point
                quality[channel, slot] = ESTIMATED
                native[channel, slot] = origins[name]
        return values, quality, native

    @staticmethod
    def _apply_day_ahead_tariff(board, values, quality, native):
        prices, published = board
        rates = np.asarray(prices, dtype=float)
        available = np.isfinite(rates)
        values[0, :len(rates)] = np.where(available, rates, 0.0)
        quality[0, :len(rates)] = np.where(available, np.where(published, PUBLISHED, ESTIMATED), MISSING)
        for location in tuple(native):
            if location[0] == 0:
                del native[location]

    def snapshot(
        self, base, issued: Mapping, now: float, *, error_kw=None, pv_lag_steps: int | None = 0,
        forecast_disturbances=None,
        load_lag_steps: int = 0,
        native_margins=None, day_ahead_tariff=None, native_policy_price_only=False, entity_windows=None,
        aligned_bounds=None,
    ) -> OperatingSnapshot:
        block = math.floor(now / BLOCK_SECONDS)
        if self.calibration_cutoff is None:
            self.calibration_cutoff = now
        if self.last_timestamp is not None and now < self.last_timestamp:
            raise ValueError("Forecast clock went backwards within an episode")
        new_instant = now != self.last_timestamp
        self.last_timestamp = now
        disturbances = forecast_disturbances or {}
        self.disturbances.begin(disturbances)
        # A sub-quarter-hour decision sees two partial delivery blocks at the
        # edges of its rolling day. Keep both of them for the physical solver.
        for history in (self.history, self.policy_history, self.pv_history, self.policy_pv_history):
            for expired in tuple(b for b in history if b < block - HORIZON):
                del history[expired]
        # Histories, delivery windows and permissions are independent.
        # Discard both indices when the observation clock advances or repeats.
        physical_slots, policy_slots = {}, {}
        outlooks = []
        for site in base.agent_ids:
            sources = forecast_source_parts(base, site, policy_only=False)
            observed, admitted = {}, {}
            fresh_tariff = admitted_tariff = False
            origins, admitted_origins = {}, {}
            for part in sources:
                if part.valid and len(part.values) == 1 and math.isfinite(part.values[0]):
                    name = part.observation_id
                    value = float(part.values[0])
                    observed[name] = value
                    # Current readings seed persistence and histories. Only
                    # native future slots have a delivery origin to replace.
                    if name in {"electricity_pricing", "non_shiftable_load", "pv_power_kw"}:
                        if part.policy_input and (not native_policy_price_only or name == "electricity_pricing"):
                            admitted[name] = value
                        continue
                    tariff = name.startswith("forecast_price_next_")
                    if tariff and part.age_seconds == 0:
                        fresh_tariff = True
                        admitted_tariff |= part.policy_input
                    origin = (
                        "district" if part.scope == "community" else "building",
                        part.source_entity_id, part.source_feature or name,
                    )
                    origins[name] = origin
                    # Only deployed chapter7_v4 actors restrict native curves to tariff.
                    if part.policy_input and (not native_policy_price_only or tariff):
                        admitted[name] = value
                        admitted_origins[name] = origin
            board = (day_ahead_tariff or {}).get(site)
            record = issued.get(site)
            minimum = maximum = None
            issue = receipt = error = prepared_margin = None
            timings, source_ids = (), None
            window = (entity_windows or {}).get(site)
            # A fully covered aligned window replaces every native point.
            # Keep both histories live for the next partial or missing delivery.
            direct = None
            if (
                isinstance(window, AlignedDelivery)
                and record is None and board is None and not disturbances
                and not native_policy_price_only
                and (site not in self.startup_sites or block >= HORIZON)
            ):
                direct = self._complete_window(window, now, observed, admitted, site=site)
            if direct is not None:
                if new_instant:
                    for history, pv, meter in (
                        (self.history, self.pv_history, observed),
                        (self.policy_history, self.policy_pv_history, admitted),
                    ):
                        if load_lag_steps is not None:
                            load = meter["non_shiftable_load"] * 3600 / self.step_seconds
                            self._record_reading(history, site, now, load_lag_steps, load)
                        if pv_lag_steps is not None and "pv_power_kw" in meter:
                            self._record_reading(pv, site, now, pv_lag_steps, meter["pv_power_kw"])
                values, quality = window.values, direct.physical
                issue = receipt = float(now)
                timings = ((float(now), float(now), float(BLOCK_SECONDS)),)
            else:
                values, quality, native = self._causal_points(
                    site, observed, origins, self.history, None if native_policy_price_only else self.pv_history,
                    block, now, new_instant, load_lag_steps, pv_lag_steps,
                    history_slots=physical_slots,
                )
                policy_values, policy_quality, policy_native = self._causal_points(
                    site, admitted, admitted_origins, self.policy_history,
                    None if native_policy_price_only else self.policy_pv_history,
                    block, now, new_instant, load_lag_steps, pv_lag_steps,
                    history_slots=policy_slots,
                )
                if board is not None:
                    if fresh_tariff:
                        self._apply_day_ahead_tariff(board, values, quality, native)
                    if admitted_tariff:
                        self._apply_day_ahead_tariff(board, policy_values, policy_quality, policy_native)
            if direct is None and window is not None and record is None:
                if isinstance(window, AlignedDelivery):
                    overlay = self._apply_delivery
                else:
                    window = project_single(window, now)
                    overlay = self._overlay
                allowed = {forecast_source_slot(name, now)[0] for name in admitted}
                restricted = native.keys() - policy_native.keys()
                timings, source_ids = overlay(
                    window, now, block, (values, quality, native),
                    (policy_values, policy_quality, policy_native),
                    visible=allowed, restricted=restricted,
                    startup=max(0, HORIZON - block) if site in self.startup_sites else 0,
                )
                if isinstance(window, JoinedForecast) and window.minimum is not None:
                    minimum = np.where(np.isfinite(window.minimum), window.minimum, values)
                    maximum = np.where(np.isfinite(window.maximum), window.maximum, values)
            if record is not None:
                if record.get("site", site) != site:
                    raise ValueError(f"Forecast delivery for {site} identifies a different site")
                record = project_single(record, now)
                timings, source_ids = self._overlay(
                    record, now, block, (values, quality, native), (policy_values, policy_quality, policy_native)
                )
                if isinstance(record, JoinedForecast) and record.minimum is not None:
                    minimum = np.where(np.isfinite(record.minimum), record.minimum, values)
                    maximum = np.where(np.isfinite(record.maximum), record.maximum, values)
                if float(record["received_at_seconds"]) <= now:
                    error = self._issued_calibration(record)
                    if self.frozen_calibration:
                        prepared_margin = self._issued_calibration(record, cutoff=self.calibration_cutoff)
                    if isinstance(record, JoinedForecast):
                        # Auxiliary paired-meter certificates require one fresh
                        # original delivery. Joined curves have no such claim.
                        record = record.primary
            if disturbances:
                # The same monotone event applies to both endpoints. Keep
                # their stuck histories even across a source-cadence switch.
                if minimum is None:
                    minimum, maximum = values.copy(), values.copy()
                for label, series in (("minimum", minimum), ("maximum", maximum)):
                    self.disturbances.apply(
                        disturbances, site, now, self.step_seconds, (series, quality.copy()), native, policy=label,
                    )
                self.disturbances.apply(
                    disturbances, site, now, self.step_seconds, (values, quality), native, policy=False,
                )
                self.disturbances.apply(
                    disturbances, site, now, self.step_seconds, (policy_values, policy_quality),
                    policy_native, policy=True,
                )
            if source_ids is not None:
                source_ids[policy_quality == MISSING] = 0
                # A single visible delivery already uses ID 1. Fully masked
                # deliveries still need the same remapping as joined records.
                if len(timings) != 1 or not source_ids.any():
                    visible = np.unique(source_ids)
                    visible = visible[visible != 0]
                    if len(visible) != len(timings):
                        remap = np.zeros(len(timings) + 1, dtype=int)
                        remap[visible] = np.arange(1, len(visible) + 1)
                        source_ids = remap[source_ids]
                        timings = tuple(timings[i - 1] for i in visible)
                if timings:
                    issue, receipt, _ = max(timings)
            if error_kw is not None:
                if self.export_feedback is not None and error is not None:
                    error = tuple(max(error_kw, e) for e in error)
                else:
                    error = (error_kw, error_kw)
            if self.frozen_calibration:
                if prepared_margin is not None:
                    if site in self.issued_margins and self.issued_margins[site] != prepared_margin:
                        raise ValueError(f"{site}: inconsistent frozen calibration for one episode")
                    self.issued_margins[site] = prepared_margin
                error = self.issued_margins.get(site)
                if error_kw is not None:
                    error = tuple(max(error_kw, v) for v in (error or (0.0, 0.0)))
            elif not self.adaptive_reservation_error:
                if error is not None:
                    self.issued_margins.setdefault(site, error)
                error = self.issued_margins.get(site)
            if native_margins is not None:
                if record is not None or self.adaptive_reservation_error:
                    raise ValueError("Frozen native forecast margins require the native forecast stream")
                error = native_margins[site]
            feedback = self.feedback[site]
            # Only a fresh local meter can validate the forecast. The
            # policy can still consume stale estimates with a quality flag.
            measured = {
                p.observation_id: float(p.values[0])
                for p in base.parts_for(site)
                if p.observation_id in {"non_shiftable_load", "pv_power_kw"}
                and p.owner_agent_id == site
                and p.sensor_id == "self"
                and p.use != "trace_only"
                and p.valid
                and not p.estimated
                and p.age_seconds == 0
                and len(p.values) == 1
                and math.isfinite(p.values[0])
                and p.values[0] >= 0
            }
            if new_instant:
                measured_load = measured.get("non_shiftable_load")
                actual = (
                    None if measured_load is None else measured_load * 3600 / self.step_seconds,
                    measured.get("pv_power_kw"),
                )
                if direct is not None:
                    upcoming = float(values[1, 1]), float(values[2, 1])
                else:
                    upcoming = tuple(
                        float(values[c, 1]) if quality[c, 1] in (ESTIMATED, PUBLISHED) else None
                        for c in (1, 2)
                    )
                feedback.observe(
                    now,
                    self.step_seconds,
                    actual,
                    upcoming,
                    error,
                    pv_lag_steps,
                    load_lag_steps=load_lag_steps,
                )
            programme_bounds = ()
            native_net_upper = ()
            if self.net_meters is not None and now == block * BLOCK_SECONDS and record is None:
                meter = self.net_meters[site]
                if meter.programme_curves is not None:
                    programme_bounds = meter.programme_bounds(
                        block, feedback.completed_passive_export_kw, 2 * (error_kw or 0.0)
                    )
                leads = meter.leads
                valid = (quality[1, leads] == ESTIMATED) & (quality[2, leads] == ESTIMATED)
                predicted = np.where(valid, values[1, leads] - values[2, leads], np.nan)
                native_net_upper = meter.update(
                    block, feedback.completed_passive_export_kw, predicted, 2 * (error_kw or 0.0)
                )
            export_errors = ()
            historical_upper = ()
            if not self.frozen_calibration and self.export_feedback is not None and now == block * BLOCK_SECONDS:
                paired = self.export_feedback[site]
                eligible = self._paired_slots(record, now, paired.LEADS)
                eligible &= (quality[1, paired.LEADS] != MISSING) & (quality[2, paired.LEADS] != MISSING)
                if (
                    record is not None
                    and "programme_meter_envelope" in record
                    and error is not None
                    and all(eligible)
                    and all(g.group_type == "deferrable" for g in base.groups_for(site))
                    and measured.keys() >= {"non_shiftable_load", "pv_power_kw"}
                ):
                    programme_bounds = self.programme_feedback[site].forecast(
                        record, block, feedback.completed_passive_export_kw, error_kw or 0.0
                    )
                if new_instant:
                    predicted = np.where(
                        eligible, values[2, paired.LEADS] - values[1, paired.LEADS], np.nan
                    )
                    paired.observe(block, feedback.completed_passive_export_kw, predicted)
                floors = feedback.calibration if error is not None else None
                export_errors = tuple(
                    margin if present else None
                    for margin, present in zip(paired.margins(floors), eligible)
                )
                if site in self.historical_export_feedback or (
                    record is not None and "passive_export_upper_kw" in record
                ):
                    if site not in self.historical_export_feedback:
                        self.historical_export_feedback[site] = PassiveExportFeedback()
                    history = self.historical_export_feedback[site]
                    upper = self._historical_export(record, now, eligible)
                    if new_instant:
                        history.observe(block, feedback.completed_passive_export_kw, upper)
                    # This estimate already includes past same-quarter net-export
                    # misses. Validate it against its own live errors. The separate
                    # load/PV point forecasts' calibration belongs to those models.
                    historical_floor = None if floors is None else (error_kw or 0.0,) * 2
                    historical_upper = tuple(
                        float(value + margin) if np.isfinite(value) and margin is not None else None
                        for value, margin in zip(upper, history.margins(historical_floor))
                    )
            if direct is None:
                readings, admitted_readings = _freeze_views(values, policy_values)
                flags, admitted_flags = _freeze_views(quality, policy_quality)
                frozen_sources = tuple(map(tuple, source_ids.tolist())) if source_ids is not None else ()
            else:
                # The aligned delivery is detached and has no overlays. Freeze its
                # live numerical rows once, even when policy PV is withheld.
                readings = tuple(_daily_rows(values))
                admitted_readings = readings if direct.pv else (*readings[:2], _HIDDEN_PV)
                flags, admitted_flags, frozen_sources = direct.flags, direct.policy, direct.sources
            outlooks.append(
                SiteOutlook(
                    site,
                    readings,
                    flags,
                    issue,
                    receipt,
                    feedback.effective_margin(error) if self.adaptive_reservation_error else error,
                    feedback.residual_block,
                    feedback.residual_as_of,
                    feedback.residual,
                    feedback.max_abs,
                    export_errors,
                    historical_upper,
                    programme_bounds,
                    native_net_upper_kw=native_net_upper,
                    policy_values=admitted_readings,
                    policy_quality=admitted_flags,
                    physical_min_kw=tuple(map(tuple, minimum[1:].tolist())) if minimum is not None else (),
                    physical_max_kw=tuple(map(tuple, maximum[1:].tolist())) if maximum is not None else (),
                    delivery_timings=timings,
                    delivery_source_ids=frozen_sources,
                )
            )
            if direct is not None and aligned_bounds is not None:
                aligned_bounds.add(outlooks[-1], values)
        attrs = {f.name: getattr(base, f.name) for f in fields(InterfaceSnapshot)}
        return OperatingSnapshot(**attrs, outlooks=tuple(outlooks), clock_seconds=now)

    @staticmethod
    def _issued_calibration(record, *, cutoff=None):
        def read(row):
            if "calibration_error_kw" not in row:
                return None
            error = tuple(float(v) for v in row["calibration_error_kw"])
            stop = float(row["calibration_end_seconds"])
            if not (len(error) == 2 and all(math.isfinite(v) and v >= 0 for v in error)
                    and math.isfinite(stop) and stop <= row["issued_at_seconds"]):
                raise ValueError("Invalid or non-causal reservation calibration")
            return error if cutoff is None or stop <= cutoff else None

        if not isinstance(record, JoinedForecast):
            return read(record)
        margins = []
        for channel in (1, 2):
            used = record.calibration_sources[channel]
            sources = [record.contributors[i - 1] for i in used] or [record.primary]
            errors = [read(row) for row in sources]
            if any(error is None for error in errors):
                return None
            margins.append(max(error[channel - 1] for error in errors))
        return tuple(margins)

    @staticmethod
    def _historical_export(record, now, eligible):
        result = np.full(len(eligible), np.nan)
        if not any(eligible) or record is None or "passive_export_upper_kw" not in record:
            return result
        cutoff = record.get("passive_export_history_end_seconds")
        curve = record["passive_export_upper_kw"]
        if (
            not isinstance(cutoff, (float, int))
            or not 0 <= cutoff <= now
            or not isinstance(curve, (list, tuple))
            or len(curve) != len(eligible)
        ):
            return result
        for i, value in enumerate(curve):
            if eligible[i] and isinstance(value, (float, int)) and math.isfinite(value):
                result[i] = value
        return result

    @staticmethod
    def _paired_slots(record, now, leads):
        # Only a fresh, explicitly issued pair can calibrate the joint meter.
        if (
            record is None
            or any(
                record[k] != now
                for k in ("issued_at_seconds", "received_at_seconds", "valid_from_seconds")
            )
            or record["interval_seconds"] != BLOCK_SECONDS
        ):
            return np.zeros(len(leads), dtype=bool)
        demand, solar = (record.get(key, ()) for key in CHANNELS[1:])
        return np.array(
            [
                lead < min(len(demand), len(solar))
                and demand[lead] is not None
                and solar[lead] is not None
                for lead in leads
            ]
        )

    @staticmethod
    def _apply_delivery(window, now, block, physical, policy, *, visible, restricted, startup):
        if window.now != now or block * BLOCK_SECONDS != now:
            raise ValueError("Aligned delivery used at a different observation time")
        covered = window.valid.copy()
        covered[1, :startup] = False
        quality = np.full(covered.shape, ESTIMATED, dtype=np.int8)
        quality[0, window.published] = PUBLISHED
        # Narrow the mask only after the physical view has received its data.
        for is_policy, (data, flags, native) in enumerate((physical, policy)):
            if is_policy:
                for channel in range(len(CHANNELS)):
                    if channel not in visible:
                        covered[channel] = False
                for channel, slot in restricted:
                    covered[channel, slot] = False
            np.copyto(data, window.values, where=covered)
            np.copyto(flags, quality, where=covered)
            for key in tuple(native):
                if covered[key]:
                    del native[key]
        return ((float(now), float(now), float(BLOCK_SECONDS)),), covered.astype(np.int32)

    @staticmethod
    def _overlay(record, now, block, physical, policy, *, visible=None, restricted=(), startup=0):
        """Install the same issued data in both views before applying disturbances."""
        window = DeliveryWindow.from_record(record)
        if window.receipt > now:
            return (), None
        size = physical[0].shape[1]
        source_ids = np.zeros((len(CHANNELS), size), dtype=np.int32)
        joined = isinstance(record, JoinedForecast)
        timings = record.timings if joined else ((window.issue, window.receipt, window.period),)
        if joined and record.partial is not None:
            # Partial coverage cannot supply a whole delivery's energy or
            # certify its electrical peaks, even when persistence is available.
            for values, quality, native in (physical, policy):
                values[record.partial] = 0
                quality[record.partial] = MISSING
                for location in zip(*np.nonzero(record.partial)):
                    native.pop(location, None)
        published = record.get("published_price", ())
        for channel, key in enumerate(CHANNELS):
            series = record.get(key, ())
            for slot in range(size):
                target = max(now, (block + slot) * BLOCK_SECONDS)
                index = math.floor((target - window.start) / window.period)
                if channel == 1 and slot < startup:
                    continue
                if index < 0 or index >= len(series) or series[index] is None:
                    continue
                number = float(series[index])
                if not math.isfinite(number) or (channel and number < 0):
                    raise ValueError(f"Invalid forecast for {key}")
                firm = channel == 0 and index < len(published) and published[index] is True
                admitted = visible is None or (channel in visible and (channel, slot) not in restricted)
                for values, quality, native in ((physical, policy) if admitted else (physical,)):
                    values[channel, slot] = number
                    quality[channel, slot] = PUBLISHED if firm else ESTIMATED
                    native.pop((channel, slot), None)
                if admitted:
                    source_ids[channel, slot] = record.source_ids[channel, index] if joined else 1
        return timings, source_ids


_HIDDEN_PV = (0.0,) * HORIZON


@dataclass(frozen=True, slots=True)
class _WindowMetadata:
    pv: bool
    physical: np.ndarray
    flags: tuple
    policy: tuple
    sources: tuple


@lru_cache(maxsize=128)
def _window_metadata(published: bytes, pv: bool) -> _WindowMetadata:
    """Share only delivery status, keyed by every publication bit and PV visibility."""
    price = tuple(PUBLISHED if flag else ESTIMATED for flag in published)
    estimated = (ESTIMATED,) * HORIZON
    flags = price, estimated, estimated
    policy = flags if pv else (price, estimated, (MISSING,) * HORIZON)
    delivered = (1,) * HORIZON
    sources = delivered, delivered, delivered if pv else (0,) * HORIZON
    # Keep the physical solver's int8 layout backed by immutable bytes.
    physical = np.frombuffer(bytes(price + estimated + estimated), dtype=np.int8).reshape(3, -1)
    return _WindowMetadata(pv, physical, flags, policy, sources)


class AlignedWindowInputs(ForecastInputs):
    """Opt in to the simulator's aligned delivery matrices and keep gap handling intact."""

    aligned_entity_arrays = True

    def _complete_window(self, window, now, observed, admitted, *, site=None):
        # If the actor lacks a channel, it may still have a native forecast
        # or a historical point. Only suppress PV when neither exists.
        if not (
            window.now == now
            and now % BLOCK_SECONDS == 0
            and self.step_seconds == BLOCK_SECONDS
            and window.values.shape == window.valid.shape == (len(CHANNELS), HORIZON)
            and window.published.shape == (HORIZON,)
            and window.values.dtype == np.float64
            and window.valid.dtype == window.published.dtype == np.bool_
            and observed.keys() == admitted.keys()
            and "electricity_pricing" in admitted
            and "non_shiftable_load" in admitted
            and window.valid.all()
        ):
            return None
        pv = "pv_power_kw" in admitted
        if not pv:
            if len(admitted) != 2:
                return None
            if self.policy_pv_history and (
                site is None or any(site in bucket for bucket in self.policy_pv_history.values())
            ):
                return None
        return _window_metadata(window.published.tobytes(), pv)


class PhysicalForecastFeedback:
    """Compare an ex-ante forecast with a complete metered quarter at one site."""

    def __init__(self):
        self.block = None
        self.forecast = self.next_forecast = (None, None)
        self.as_of = self.next_as_of = None
        self.residual_block = self.residual_as_of = None
        self.residual = (None, None)
        self.max_abs = (0.0, 0.0)
        self.completed_passive_export_kw = None
        self.calibration = (0.0, 0.0)

    def _add_meter(self, channel, start, seconds, power):
        if self.block is None or power is None:
            return
        # Only complete, contiguous meter intervals can contribute to one
        # physical quarter. A missing reading or a gap invalidates its mean.
        end = start + seconds
        if end <= (self.block + 1) * BLOCK_SECONDS and math.isclose(
            self.cursor[channel], start, rel_tol=0.0, abs_tol=1e-6
        ):
            self.area[channel] += power * seconds
            self.cursor[channel] = end

    def observe(
        self, now, seconds, actual, upcoming, calibration, pv_lag_steps, *, load_lag_steps=0
    ):
        # Count metered intervals before closing their forecast block.
        if load_lag_steps == 1:
            self._add_meter(0, now - seconds, seconds, actual[0])
        if pv_lag_steps == 1:
            self._add_meter(1, now - seconds, seconds, actual[1])
        block = math.floor(now / BLOCK_SECONDS)
        start = block * BLOCK_SECONDS
        if self.block != block:
            self.completed_passive_export_kw = None
            if self.block is not None:
                end = (self.block + 1) * BLOCK_SECONDS
                load_ok = math.isclose(self.cursor[0], end, rel_tol=0.0, abs_tol=1e-6)
                pv_ok = math.isclose(self.cursor[1], end, rel_tol=0.0, abs_tol=1e-6)
                if block == self.block + 1 and load_ok and pv_ok:
                    self.completed_passive_export_kw = (self.area[1] - self.area[0]) / BLOCK_SECONDS
                self.residual_block = self.block * BLOCK_SECONDS
                self.residual_as_of = self.as_of
                load, pv = self.forecast
                load_error = self.area[0] / BLOCK_SECONDS - load if load_ok and load is not None else None
                pv_error = self.area[1] / BLOCK_SECONDS - pv if pv_ok and pv is not None else None
                self.residual = load_error, pv_error
                load_max, pv_max = self.max_abs
                if load_error is not None:
                    load_max = max(load_max, abs(load_error))
                if pv_error is not None:
                    pv_max = max(pv_max, abs(pv_error))
                self.max_abs = load_max, pv_max
            consecutive = self.block is not None and block == self.block + 1
            self.forecast = self.next_forecast if consecutive else (None, None)
            self.as_of = self.next_as_of if consecutive else None
            self.block = block
            self.area = [0.0, 0.0]
            self.cursor = [start, start]
        if load_lag_steps == 0:
            self._add_meter(0, now, seconds, actual[0])
        if pv_lag_steps == 0:
            self._add_meter(1, now, seconds, actual[1])
        self.next_forecast = upcoming
        self.next_as_of = now
        if calibration is not None:
            self.calibration = tuple(map(max, self.calibration, calibration))

    def effective_margin(self, calibration):
        if calibration is None:
            return None
        return tuple(map(max, self.calibration, self.max_abs))


class AlignedBounds:
    """Keep the original physical matrices only until this decision's limits are ready."""

    def __init__(self):
        self._windows = {}
        self._rows = {}

    def add(self, curve, values):
        # Only the complete, detached, read-only matrices of entity_deliveries
        # qualify. Record outlook identity so a replaced curve cannot reuse it.
        if not values.flags.writeable:
            self._windows[curve.site] = curve, values

    def collect(self, key, curve, margin, export, share, rating):
        entry = self._windows.get(curve.site)
        if (
            entry is None or entry[0] is not curve or type(share) is not float
            or margin is None or type(margin[0]) is not float or type(margin[1]) is not float
            or curve.programme_meter_bounds or curve.native_net_upper_kw
            or (export and curve.passive_export_error_kw)
            or curve.physical_min_kw or curve.physical_max_kw
        ):
            return False
        high, low = (2, 1) if export else (1, 2)
        values = entry[1]
        self._rows[key] = (
            values[high], values[low], margin[high - 1], margin[low - 1], share, float(rating)
        )
        return True

    def fill(self, result):
        self._windows.clear()
        if not self._rows:
            return
        incoming, outgoing, upper, lower, shares, ratings = zip(*self._rows.values())
        a = np.asarray(incoming)
        b = np.asarray(outgoing)
        # Same operations as _calibrated_net_curve. A zero input selects
        # positive zero. Keep multiplication separate from subtraction.
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            high = np.where(a > 0.0, a, 0.0) + np.asarray(upper)[:, None]
            low = np.where(b > 0.0, b, 0.0) - np.asarray(lower)[:, None]
            net = high - np.where(low > 0.0, low, 0.0)
            bounds = np.asarray(ratings)[:, None] - np.asarray(shares)[:, None] * net
        for key, row in zip(self._rows, _daily_rows(bounds), strict=True):
            if result[key] is None:
                result[key] = row
        self._rows.clear()


def _calibrated_net_curve(curve, margin, export):
    """Net consumption or export before distribution across phases.

    Only plain, fully calibrated quarter-hour series share this calculation.
    Keep the general per-constraint logic for gaps, within-quarter extrema,
    joint meter certificates and historical export corrections.
    """
    if (
        margin is None or not isinstance(curve, SiteOutlook)
        or curve.physical_min_kw or curve.physical_max_kw
        or curve.programme_meter_bounds or curve.native_net_upper_kw
        or (export and curve.passive_export_error_kw)
    ):
        return None
    high, low = (2, 1) if export else (1, 2)
    incoming, outgoing = curve.values[high], curve.values[low]
    width = len(incoming)
    if len(outgoing) != width:
        return None
    for flags in (curve.quality[1], curve.quality[2]):
        if len(flags) != width or MISSING in flags or PERSISTENCE in flags:
            return None
    upper_error, lower_error = margin[high - 1], margin[low - 1]
    # Preserve the scalar order of operations and max(0.0, -0.0).
    result = []
    for a, b in zip(incoming, outgoing):
        lower = (b if b > 0.0 else 0.0) - lower_error
        result.append(((a if a > 0.0 else 0.0) + upper_error) - (lower if lower > 0.0 else 0.0))
    return tuple(result)


def reservation_envelopes(snapshot, registry, error_kw, *, frozen_calibration=False, aligned_bounds=None):
    """Bounds conditional on the declared net-load error and equipment ratings.

    A configured scalar bounds each channel separately. A missing solar
    forecast uses the declared or metered installed generation rating for
    export and contributes no guaranteed generation to import. On a
    phase with unknown baseload distribution, assign all demand (or all PV for
    export) to this phase, and credit no offset from the opposite flow.
    """
    from .reservation_inputs import _parts_by_sensor, live_rating_kw

    curves = {curve.site: curve for curve in snapshot.outlooks}
    meters = {}
    installed = {}
    for part in snapshot.observation_parts:
        if (part.sensor_type == "pv_monitor" and part.observation_id == "installed_power_kw"
                and part.valid and part.unit == "kW" and len(part.values) == 1
                and math.isfinite(part.values[0]) and part.values[0] >= 0):
            installed.setdefault(part.owner_agent_id, []).append(part.values[0])
    result = {}
    net_curves = {}
    for constraint in snapshot.constraints:
        site = constraint.owner_agent_id
        spec = registry.for_agent(site).constraints
        curve = curves[site]
        margin = curve.calibration_error_kw
        if error_kw is not None and not frozen_calibration:
            floor = margin or (error_kw, error_kw)
            margin = tuple(max(error_kw, old) for old in floor)
        phase = re.search(r"_phase_(L[123])_", constraint.constraint_id)
        export = constraint.constraint_type.startswith("export")
        if constraint.constraint_type not in {
            "charging_headroom_kw",
            "export_headroom_kw",
            "charging_phase_headroom_kw",
            "export_phase_headroom_kw",
        }:
            continue
        source = getattr(constraint, "rating_source", None)
        if source in {"unpublished_variable_import", "current_available_grid_power"}:
            # A present variable rating does not certify later contracted tiers.
            continue
        if source:
            rating = constraint.nameplate_kw
        else:
            side = "export" if export else "import"
            name = ("phase_" if phase else "grid_") + side
            rating = spec.get(name, {}).get("max")
            if phase:
                rating = rating.get(phase[1]) if isinstance(rating, Mapping) else None
            # A resolved rating already includes its meter evidence. Recover
            # legacy limits only when needed, once per site and snapshot.
            if site not in meters:
                meters[site] = _parts_by_sensor(snapshot, site).get("self", {})
            rating = live_rating_kw(meters[site], rating, export=export, phase=phase[1] if phase else None)
        if rating is None:
            continue
        rated_pv = spec.get("pv_generation", {}).get("max")
        if rated_pv is not None and (not math.isfinite(rated_pv) or rated_pv < 0):
            raise ValueError(f"{site}: invalid installed PV rating")
        observed_pv = installed.get(site)
        if observed_pv:
            rated_pv = max(rated_pv or 0.0, math.fsum(observed_pv))
        rated_load = spec.get("non_controllable_demand", {}).get("max")
        if rated_load is not None and (not math.isfinite(rated_load) or rated_load < 0):
            raise ValueError(f"{site}: invalid non-controllable demand limit")
        share = 1.0
        if phase:
            weights = spec.get("background_phase_weights", {})
            share = weights.get(phase[1]) if isinstance(weights, Mapping) else None
        # These values belong to this frame only. Each site/phase still
        # applies its own published rating and the original phase weight.
        if share is not None:
            if aligned_bounds is not None and aligned_bounds.collect(
                constraint.constraint_id, curve, margin, export, share, rating
            ):
                # Insert here so a subsequent scalar fallback cannot reorder limits.
                result[constraint.constraint_id] = None
                continue
            key = site, export
            if key not in net_curves:
                net_curves[key] = _calibrated_net_curve(curve, margin, export)
            net = net_curves[key]
            if net is not None:
                maximum = float(rating)
                result[constraint.constraint_id] = tuple(maximum - share * v for v in net)
                continue
        bounds = []
        low = getattr(curve, "physical_min_kw", ())
        high = getattr(curve, "physical_max_kw", ())
        for load, pv, lq, pq in zip(
            curve.values[1], curve.values[2], curve.quality[1], curve.quality[2]
        ):
            # A corrupted forecast may be negative. It cannot certify negative
            # passive demand or PV when calculating electrical headroom.
            load, pv = max(0.0, load), max(0.0, pv)
            lead = len(bounds)
            if low:
                load_lower, pv_lower = low
                load_min, pv_min = max(0.0, load_lower[lead]), max(0.0, pv_lower[lead])
            else:
                load_min, pv_min = load, pv
            if high:
                load_upper, pv_upper = high
                load_max, pv_max = max(0.0, load_upper[lead]), max(0.0, pv_upper[lead])
            else:
                load_max, pv_max = load, pv
            # Meter envelopes calibrated on quarter means cannot reduce an
            # observed within-quarter peak.
            constant = load_min == load_max and pv_min == pv_max
            # Flat extrapolations are useful policy inputs but cannot silently
            # become a calibrated lower bound on demand or future solar.
            load_calibrated = margin is not None and lq not in (MISSING, PERSISTENCE)
            pv_calibrated = margin is not None and pq not in (MISSING, PERSISTENCE)
            # These are independently validated meter readings by delivery
            # quarter. They remain available during gaps in load/PV forecasts,
            # including the first day before daily persistence has any history.
            meter_upper = None
            if (curve.programme_meter_bounds and constant and share is not None
                    and 0 < lead <= len(curve.programme_meter_bounds[int(export)])):
                meter_upper = max(0.0, share * curve.programme_meter_bounds[int(export)][lead - 1])
                if export:
                    meter_upper = max(rating, meter_upper)
            if ((not export and not load_calibrated and rated_load is None)
                    or (export and not pv_calibrated and rated_pv is None)):
                if meter_upper is not None:
                    bounds.append(float(rating) - meter_upper)
                    continue
                if lead == 0 and curve.programme_meter_bounds and share is not None:
                    # Slot zero is enforced by the live meter. Retain its index
                    # so a valid future quarter cannot be shifted into the present.
                    bounds.append(0.0)
                    continue
                break
            # Independent physical envelopes cannot cross zero. Split passive
            # demand and PV by their declared electrical connection if available.
            load_lo = max(0.0, load_min - margin[0]) if load_calibrated else 0.0
            pv_lo = max(0.0, pv_min - margin[1]) if pv_calibrated else 0.0
            pv_hi = pv_max + margin[1] if pv_calibrated else rated_pv
            if export:
                background = pv_hi if share is None else share * (pv_hi - load_lo)
                lead = len(bounds)
                if constant and pv_calibrated and load_calibrated and share is not None and 1 <= lead <= len(curve.passive_export_error_kw):
                    paired = curve.passive_export_error_kw[lead - 1]
                    if paired is not None and lq == pq == ESTIMATED and background > rating:
                        # If only the independent extremes imply overload, a measured
                        # joint certificate can admit net-consuming programmes. Give
                        # discretionary export no additional capacity.
                        upper = pv - load + paired
                        if lead <= len(curve.historical_export_upper_kw):
                            historical = curve.historical_export_upper_kw[lead - 1]
                            if historical is not None:
                                upper = min(upper, historical)
                        if share * upper <= rating:
                            background = float(rating)
            else:
                load_hi = load_max + margin[0] if load_calibrated else rated_load
                background = load_hi if share is None else share * (load_hi - pv_lo)
            lead = len(bounds)
            if meter_upper is not None:
                background = min(background, meter_upper)
            if (curve.native_net_upper_kw and constant and load_calibrated and pv_calibrated
                    and share is not None and lq == pq == ESTIMATED
                    and 0 < lead <= len(curve.native_net_upper_kw[int(export)])):
                upper = curve.native_net_upper_kw[int(export)][lead - 1]
                if upper is not None:
                    net_bound = share * upper
                    background = min(background, max(rating, net_bound) if export else net_bound)
            bounds.append(float(rating) - background)
        result[constraint.constraint_id] = tuple(bounds)
    if aligned_bounds is not None:
        aligned_bounds.fill(result)
    return result
