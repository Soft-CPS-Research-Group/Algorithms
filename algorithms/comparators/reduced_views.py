"""Public charging observations shared by the reduced Chapter 7 comparisons."""

import numpy as np

from algorithms.comparators.hybrid_layout import OUTLOOK_WIDTH, outlook_vector
from algorithms.comparators.observation_features import (
    EMPTY_READING,
    READING_WIDTH,
    reading_features,
)
from algorithms.ti_marl.contracts.profile_registry import POLICY_METER_ALIASES

# Derived service forecasts or private EV rows can expose clean simulator state during faults.
# Take connected-vehicle data only through the charger and retain the quality on each primitive.
SITE_FIELDS = (
    "dr_active",
    "dr_issuer_code",
    "dr_direction",
    "dr_target_power_kw",
    "dr_baseline_power_kw",
    "dr_time_remaining_hours",
    "dr_activation_price_eur_per_kwh",
    "dr_shortfall_penalty_eur_per_kwh",
    "dr_previous_delivered_power_kw",
    "dr_previous_shortfall_power_kw",
    "electricity_pricing",
    "non_shiftable_load",
    "pv_power_kw",
    "net_power_kw",
    "community_import_power_kw",
    "community_export_power_kw",
    "community_net_power_kw",
    "community_pv_power_kw",
    "community_shared_energy_kwh_step",
    "community_shared_energy_kwh",
    "charging_building_headroom_kw",
    "charging_building_export_headroom_kw",
    *(
        f"charging_phase_{phase}_{suffix}"
        for phase in ("L1", "L2", "L3")
        for suffix in ("headroom_kw", "export_headroom_kw")
    ),
)
CHARGER_FIELDS = (
    "last_applied_power_kw",
    "connected_state",
    "hours_until_departure",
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
EQUIPMENT_FIELDS = tuple(
    dict.fromkeys(
        (
            *CHARGER_FIELDS,
            *EV_FIELDS,
            "electrical_storage_soc",
            "remaining_energy_kwh",
            "can_start",
            "pending",
            "running",
        )
    )
)
FAULT_MODES = (
    "stuck",
    "delay",
    "missing",
    "dropout",
    "unavailable",
    "outage",
    "power_outage",
    "grid_outage",
)
HORIZON = 96


def site_fields(registry):
    """Use identical semantic columns across sites, independent of charger count or identity."""
    extras = {
        field.observation_id
        for model in registry.interfaces.values()
        for sensor in model.sensors
        if sensor.sensor_type in {"community_aggregate_service", "building_meter"}
        for field in sensor.observations
        if field.policy_input
        and (
            field.observation_id.startswith("dr_")
            or ("shared_energy" in field.observation_id and "forecast" not in field.observation_id)
        )
    }
    return tuple(sorted(set(SITE_FIELDS) | extras))


def released_parts(snapshot, site):
    shared, equipment = {}, {}
    for part in snapshot.parts_for(site):
        if not part.policy_input or len(part.values) != 1:
            continue
        name = POLICY_METER_ALIASES.get(part.observation_id, part.observation_id)
        if part.sensor_type in {"community_aggregate_service", "building_meter", "pv_monitor"}:
            # Priority for duplicate fields is local meter, published aggregate, then PV module.
            priority = {"building_meter": 0, "community_aggregate_service": 1, "pv_monitor": 2}
            old = shared.get(name)
            if old is None or priority[part.sensor_type] < priority[old.sensor_type]:
                shared[name] = part
            elif part.sensor_type == old.sensor_type and name != part.observation_id:
                shared[name] = part
        else:
            record = equipment.setdefault(part.sensor_id, {})
            if name not in record or name != part.observation_id:
                record[name] = part
    return shared, equipment


def meter_vector(parts, fields):
    return [
        x
        for name in fields
        for x in (reading_features(parts[name]) if name in parts else EMPTY_READING)
    ]


def fault_flags(snapshot, site, parts):
    sensor_ids = {part.sensor_id for part in parts.values()}
    sources = {part.source_entity_id for part in parts.values()}
    active = {
        item.fault_mode
        for item in snapshot.fault_evidence
        if item.target_type == "district"
        or (
            item.agent_id in (None, site)
            and (
                item.target_id in sources
                or item.target_id == site
                or (item.agent_id == site and item.sensor_id in sensor_ids)
            )
        )
    }
    return [float(mode in active) for mode in FAULT_MODES]


def site_context(snapshot, site, curve, fields, shared, *, incentive=False):
    numeric = meter_vector(shared, fields) + fault_flags(snapshot, site, shared)
    channels = [np.asarray(numeric), outlook_vector(curve, snapshot.clock_seconds)]
    if incentive:
        # The coordinator conditions must be supplied by a published interface signal.
        by_site = getattr(snapshot, "incentives_by_site", {})
        signal = by_site.get(site, getattr(snapshot, "incentive", ()))
        if len(signal) == 0:
            signal = [0.0] * HORIZON
        if len(signal) != HORIZON:
            raise ValueError("The reduced coordinator curve must cover 96 quarter-hours")
        channels.append(np.asarray(signal))
    return np.concatenate(channels).astype(np.float32)


def site_width(fields, *, incentive=False):
    return len(fields) * READING_WIDTH + len(FAULT_MODES) + OUTLOOK_WIDTH + int(incentive) * HORIZON
