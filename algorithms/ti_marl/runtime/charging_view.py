"""Observed fields shared by the Chapter 7 charging-policy comparison."""

from dataclasses import replace
from math import asinh, isfinite, log1p

from algorithms.ti_marl.contracts.enums import HEALTH_SEVERITY, HealthState, QualityState
from algorithms.ti_marl.contracts.models import ObservationPart
from algorithms.ti_marl.contracts.profile_registry import POLICY_METER_ALIASES
from algorithms.ti_marl.runtime.forecasts import (
    HORIZON,
    forecast_source_parts,
    forecast_source_slot,
    policy_forecast_series,
)

PANEL_OBSERVATION_SCHEMA = "charging-panel-observations-v4"
FAULT_MODES = ("missing", "noise", "bias", "stuck", "clip", "dropout", "delay", "unavailable", "other")
PANEL_METER_SIZE = 4 + len(HealthState) + len(QualityState) + len(FAULT_MODES)
FORECAST_SOURCE_SLOTS = (
    (0, -1), (1, -1), (2, -1),
    *((channel, lead) for channel in (0, 2) for lead in range(HORIZON)),
)
FORECAST_SOURCE_SIZE = 7
PANEL_FORECAST_SIZE = (
    6 * HORIZON + len(FORECAST_SOURCE_SLOTS) * FORECAST_SOURCE_SIZE + 6 + len(FAULT_MODES)
)

SITE_FIELDS = (
    "electricity_pricing",
    "non_shiftable_load",
    "non_shiftable_load_power_kw",
    "pv_power_kw",
    "net_power_kw",
    "community_import_power_kw",
    "community_export_power_kw",
    "community_pv_power_kw",
    "community_net_power_kw",
    "charging_building_headroom_kw",
    "charging_building_export_headroom_kw",
    "charging_phase_L1_headroom_kw",
    "charging_phase_L2_headroom_kw",
    "charging_phase_L3_headroom_kw",
    "charging_phase_L1_export_headroom_kw",
    "charging_phase_L2_export_headroom_kw",
    "charging_phase_L3_export_headroom_kw",
    "site_import_rating_kw",
    "site_export_rating_kw",
    "dr_active",
    "dr_issuer_code",
    "dr_direction",
    "dr_target_power_kw",
    "dr_baseline_power_kw",
    "dr_baseline_valid",
    "dr_time_remaining_hours",
    "dr_activation_price_eur_per_kwh",
    "dr_shortfall_penalty_eur_per_kwh",
    "dr_previous_delivered_power_kw",
    "dr_previous_shortfall_power_kw",
    "community_shared_energy_kwh_step",
    "community_shared_energy_kwh",
)
CHARGER_FIELDS = (
    "last_applied_power_kw",
    "connected_state",
    "hours_until_departure",
    "rated_charge_kw",
    "charge_ev_permitted",
    "phase_L1_share",
    "phase_L2_share",
    "phase_L3_share",
    "max_charging_power_kw",
    "min_charging_power_kw",
    "charger_efficiency_ratio",
)
EV_FIELDS = (
    "connected_ev_soc",
    "connected_ev_required_soc_departure",
    "connected_ev_battery_capacity_kwh",
    "hours_until_departure",
)


def charger_capability_values(group):
    return {
        "rated_charge_kw": group.max_charge_power_kw,
        "charge_ev_permitted": float(group.enabled and any(
            port.mode == "CHARGE_EV" and port.valid for port in group.ports
        )),
        **{f"phase_{phase}_share": share for phase, share in group.phase_weights},
    }


def visible_meter(part):
    """Mask unavailable values while keeping the reported observation metadata."""
    present = part.valid and isfinite(part.values[0])
    return replace(part, values=part.values if present else (0.0,), valid=present)


def _fault_flags(modes):
    observed = {mode.casefold() for mode in modes if mode}
    return tuple(
        float(bool(observed.difference(FAULT_MODES[:-1]))) if mode == "other" else float(mode in observed)
        for mode in FAULT_MODES
    )


def _headroom_reading(snapshot, site, row, name, part):
    phase = name.split("_")[2] if name.startswith("charging_phase_") else None
    meter = row.get(f"charging_phase_{phase}_power_kw" if phase else "net_power_kw")
    export = "_export_" in name
    kind = "export" if export else "charging"
    constraint_id = f"{site}:{kind}_phase_{phase}_headroom_kw" if phase else f"{site}:{kind}_headroom_kw"
    ratings = [
        limit.nameplate_kw for limit in snapshot.constraints
        if limit.constraint_id == constraint_id and limit.active and limit.nameplate_kw is not None
    ]
    valid = part.valid and meter is not None and meter.valid and bool(ratings)
    if meter is None:
        return replace(part, valid=False, health=HealthState.MISSING, quality=QualityState.UNKNOWN, values=(0.0,))
    severity = (QualityState.NOMINAL, QualityState.UNKNOWN, QualityState.IMPAIRED, QualityState.INVALID)
    signed_power = -meter.values[0] if export else meter.values[0]
    return replace(
        part, valid=valid, values=(max(0.0, min(ratings) - signed_power) if valid else 0.0,),
        health=max((part.health, meter.health), key=HEALTH_SEVERITY.__getitem__),
        quality=max((part.quality, meter.quality), key=severity.index),
        estimated=part.estimated or meter.estimated, age_seconds=max(part.age_seconds, meter.age_seconds),
        fault_modes=tuple(sorted(set(part.fault_modes) | set(meter.fault_modes))),
    )


def meter_records(snapshot, site):
    """Retain records even when their values are missing."""
    by_sensor = {}
    for part in snapshot.parts_for(site):
        if part.policy_input and part.use != "trace_only" and len(part.values) == 1:
            owner = "community" if part.scope == "community" else part.sensor_id
            readings = by_sensor.setdefault(owner, {})
            name = POLICY_METER_ALIASES.get(part.observation_id, part.observation_id)
            if name not in readings or name != part.observation_id:
                readings[name] = visible_meter(replace(part, observation_id=name))
    local = by_sensor.get("self", {})
    for name in SITE_FIELDS:
        if name.endswith("_headroom_kw") and name in local:
            local[name] = _headroom_reading(snapshot, site, local, name, local[name])
    return by_sensor


def is_charging_site_field(name):
    return name in SITE_FIELDS or name.startswith("dr_") or (
        "shared_energy" in name and "forecast" not in name
    )


def site_meter_records(by_sensor):
    """Use a local meter first, then the released aggregate or PV reading."""
    shared = {
        name: part
        for sensor in by_sensor.values() for name, part in sensor.items()
        if part.sensor_type == "pv_monitor" and is_charging_site_field(name)
    }
    for sensor in (by_sensor.get("community", {}), by_sensor.get("self", {})):
        shared.update((name, part) for name, part in sensor.items() if is_charging_site_field(name))
    return shared


def meter_vector(meter):
    if isinstance(meter, ObservationPart):
        return (
            asinh(meter.values[0]), float(meter.valid), float(meter.estimated),
            log1p(max(0.0, meter.age_seconds)),
            *(float(meter.health == state) for state in HealthState),
            *(float(meter.quality == state) for state in QualityState),
            *_fault_flags(meter.fault_modes),
        )
    if meter is None or not isfinite(meter):
        return (0.0,) * PANEL_METER_SIZE
    return (
        asinh(meter), 1.0, 0.0, 0.0,
        *(float(HealthState.HEALTHY == state) for state in HealthState),
        *(float(QualityState.NOMINAL == state) for state in QualityState),
        *_fault_flags(()),
    )


def meter_parts(parts):
    """The typed encoder already reads value, validity, age, estimation and health."""
    for part in parts:
        yield visible_meter(part)
        for name, value in (
            *((f"quality_{state.value.lower()}", float(part.quality == state)) for state in QualityState),
            *((f"fault_{mode}", flag) for mode, flag in zip(FAULT_MODES, _fault_flags(part.fault_modes))),
        ):
            if value:
                field = f"{part.observation_id}__{name}"
                yield replace(
                    part, part_id=f"{part.part_id}__{name}", observation_id=field,
                    feature_names=(field,), values=(value,), shape=(1,), valid=True,
                    normalisation="identity",
                )


def _visible_outlook(curve):
    values, quality = policy_forecast_series(curve)
    channels = [
        tuple(
            (value, code) if code > 0 and isfinite(value) else (0.0, 0)
            for value, code in zip(row[:HORIZON], codes[:HORIZON])
        )
        for row, codes in zip(values, quality)
    ]
    padded = [row + ((0.0, 0),) * (HORIZON - len(row)) for row in channels]
    return replace(
        curve,
        values=tuple(tuple(value for value, _ in row) for row in padded),
        quality=tuple(tuple(code for _, code in row) for row in padded),
        policy_values=None,
        policy_quality=None,
        # The matched panels use the same timing fields as PASPO and GNN-DT.
        delivery_timings=(),
        delivery_source_ids=(),
        physical_min_kw=(),
        physical_max_kw=(),
    )


def visible_outlooks(snapshot):
    return tuple(_visible_outlook(curve) for curve in snapshot.outlooks)


def _forecast_metadata(snapshot, site, curve):
    now = getattr(snapshot, "clock_seconds", getattr(snapshot, "timestamp_seconds", 0.0))
    for name in ("issued_at_seconds", "received_at_seconds"):
        timestamp = getattr(curve, name, None)
        known = timestamp is not None and isfinite(timestamp) and timestamp <= now
        yield f"{name}_age", log1p(now - timestamp) if known else 0.0, known
    sources = tuple(forecast_source_parts(snapshot, site, policy_only=True))
    maximum_age = max((part.age_seconds for part in sources), default=0.0)
    yield "native_source_age", log1p(max(0.0, maximum_age)), bool(sources)
    modes = (mode for part in sources for mode in part.fault_modes)
    yield from ((f"fault_{mode}", flag, True) for mode, flag in zip(FAULT_MODES, _fault_flags(modes)))


def _forecast_sources(snapshot, site):
    now = getattr(snapshot, "clock_seconds", getattr(snapshot, "timestamp_seconds", 0.0))
    sources = {}
    for part in forecast_source_parts(snapshot, site, policy_only=True):
        location = forecast_source_slot(part.observation_id, now)
        if location is not None and location[1] < HORIZON and (
            part.valid or location not in sources
        ):
            sources[location] = part
    return sources


def _source_metadata(part):
    # Ordinals represent declared states, with zero reserved for an absent source.
    flags = sum(int(flag) << index for index, flag in enumerate(_fault_flags(part.fault_modes)))
    return (
        ("present", 1.0), ("valid", float(part.valid)), ("estimated", float(part.estimated)),
        ("age", log1p(max(0.0, part.age_seconds))),
        ("health", float(tuple(HealthState).index(part.health) + 1)),
        ("quality", float(tuple(QualityState).index(part.quality) + 1)),
        ("faults", flags / ((1 << len(FAULT_MODES)) - 1)),
    )


def forecast_vector(snapshot, site, curve):
    if curve is None:
        series = (0.0,) * (6 * HORIZON)
    else:
        view = _visible_outlook(curve)
        series = tuple(value for row in view.values for value in map(asinh, row))
        series += tuple(code for row in view.quality for code in row)
    sources = _forecast_sources(snapshot, site)
    source_metadata = []
    for location in FORECAST_SOURCE_SLOTS:
        part = sources.get(location)
        source_metadata.extend(
            (value for _, value in _source_metadata(part)) if part is not None else (0.0,) * FORECAST_SOURCE_SIZE
        )
    ages = []
    for field, value, present in _forecast_metadata(snapshot, site, curve):
        ages.extend((value, float(present)) if field.endswith("_age") else (value,))
    return (*series, *source_metadata, *ages)


def forecast_metadata_parts(snapshot):
    curves = {curve.site: curve for curve in getattr(snapshot, "outlooks", ())}
    for site in snapshot.agent_ids:
        per_source = (
            (f"source_{channel}_{lead}_{name}", value, True)
            for (channel, lead), part in _forecast_sources(snapshot, site).items()
            for name, value in _source_metadata(part)
        )
        for name, value, known in (*_forecast_metadata(snapshot, site, curves.get(site)), *per_source):
            field = f"panel_forecast_{name}"
            yield ObservationPart(
                part_id=f"{site}:self.forecast.{field}", owner_agent_id=site,
                source_entity_id=site, semantic_type="local_load_forecast",
                feature_names=(field,), values=(value,), health=HealthState.HEALTHY,
                valid=known, sensor_id="self", sensor_type="building_meter",
                channel_id="forecast", observation_id=field, normalisation="identity",
            )


def charging_policy_view(snapshot):
    chargers = tuple(group for group in snapshot.action_groups if group.group_type == "ev_session" and not group.retired_pending_service)
    charger_modules = {(group.owner_agent_id, group.module_id) for group in chargers}
    connected = {
        (part.owner_agent_id, part.sensor_id)
        for part in snapshot.observation_parts
        if part.observation_id == "connected_state"
        and part.policy_input
        and part.use != "trace_only"
        and part.valid
        and len(part.values) == 1
        and isfinite(part.values[0])
        and part.values[0] > 0.5
    }

    derived_fields = {"rated_charge_kw", "charge_ev_permitted", "phase_L1_share", "phase_L2_share", "phase_L3_share"}

    def visible(part):
        key = part.owner_agent_id, part.sensor_id
        return key in charger_modules and (
            (part.observation_id in CHARGER_FIELDS and part.observation_id not in derived_fields)
            or (key in connected and part.observation_id in EV_FIELDS)
        )

    sensor_types = {
        (part.owner_agent_id, part.sensor_id): part.sensor_type
        for part in snapshot.observation_parts
    }
    wiring = tuple(
        ObservationPart(
            part_id=f"{group.group_id}:{name}", owner_agent_id=group.owner_agent_id,
            source_entity_id=group.adapter_target_entity_id or group.module_id,
            semantic_type="ev_capability", feature_names=(name,), values=(value,),
            health=HealthState.HEALTHY, sensor_id=group.module_id,
            sensor_type=sensor_types.get((group.owner_agent_id, group.module_id), "bidirectional_ev_charger"),
            channel_id="capability", observation_id=name,
            unit="kW" if name == "rated_charge_kw" else "fraction",
        )
        for group in chargers for name, value in charger_capability_values(group).items()
    )
    readings = []
    for site in snapshot.agent_ids:
        records = meter_records(snapshot, site)
        readings.extend(site_meter_records(records).values())
        readings.extend(part for row in records.values() for part in row.values() if visible(part))
    return replace(
        snapshot,
        action_groups=tuple(
            replace(group, max_discharge_power_kw=0.0, activation_power_kw=0.0)
            for group in chargers
        ),
        agent_metadata=(),
        **({"outlooks": visible_outlooks(snapshot)} if hasattr(snapshot, "outlooks") else {}),
        observation_parts=wiring + tuple(forecast_metadata_parts(snapshot)) + tuple(meter_parts(readings)),
        constraints=tuple(
            replace(
                limit,
                lower_bound=None,
                member_group_coefficients=(),
                upper_bound=limit.upper_bound
                if limit.constraint_type == "group_import_limit_kw"
                else limit.nameplate_kw,
            )
            for limit in snapshot.constraints
            if limit.active
            and limit.constraint_type
            in {
                "charging_headroom_kw",
                "export_headroom_kw",
                "group_import_limit_kw",
            }
            and (
                limit.upper_bound
                if limit.constraint_type == "group_import_limit_kw"
                else limit.nameplate_kw
            )
            is not None
        ),
    )
