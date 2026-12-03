"""The Chapter 7 charging domain shared by PASPO and the TI-MARL ablations."""

from dataclasses import replace

from algorithms.ti_marl.contracts.enums import HealthState
from algorithms.ti_marl.contracts.models import LocalConstraint, ObservationPart
from algorithms.ti_marl.contracts.profile_registry import ACTION_PROFILES
from algorithms.ti_marl.runtime.charging_view import (
    forecast_metadata_parts,
    meter_parts,
    meter_records,
    visible_outlooks,
)
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_inputs import read_site_inputs

SLOT_METERS = (
    "connected_ev_soc",
    "connected_ev_required_soc_departure",
    "connected_ev_battery_capacity_kwh",
    "hours_until_departure",
    "connected_state",
    "applied_power_kw",
    "last_applied_power_kw",
    "electrical_storage_soc",
    "remaining_energy_kwh",
)
SLOT_LIMITS = ("charging_headroom_kw", "charging_phase_headroom_kw", "group_import_limit_kw")
FIXED_MODES = ("IDLE", "START", "CHARGE_EV")


def slot_limit_reading(snapshot, site, key, kind, site_meters):
    observed = []
    missing = []
    for limit in snapshot.constraints:
        if not (limit.active and limit.owner_agent_id == site and limit.constraint_type == kind
                and (not limit.member_group_ids or key in limit.member_group_ids)):
            continue
        if kind == "group_import_limit_kw":
            if limit.upper_bound is not None:
                observed.append((limit.upper_bound, limit.upper_bound))
            continue
        field = (
            "charging_building_headroom_kw" if kind == "charging_headroom_kw"
            else limit.constraint_id.split(":", 1)[-1]
        )
        reading = site_meters.get(field)
        if kind == "charging_headroom_kw":
            reading = site_meters.get("building_import_headroom_kw", reading)
        if reading is None or not reading.valid:
            missing.append(reading)
        else:
            observed.append((reading.values[0], reading))
    if missing:
        return next((part for part in missing if part is not None), None)
    if observed:
        return min(observed, key=lambda entry: entry[0])[1]


def fixed_allocation_domain(snapshot, site, modes, *, tolerance_soc, reserve_programmes, budget):
    groups = {g.group_id: g for g in snapshot.groups_for(site)}
    retired = {key for key, group in groups.items() if getattr(group, "retired_pending_service", False)}
    if groups.keys() - retired != modes.keys():
        raise ValueError("Fixed mode map differs from the declared equipment inventory")
    # Retired sessions retain their unpaid service in the reservation ledger. They
    # have no actuator or policy slot and can supply no power in any interval.
    declared = {**modes, **dict.fromkeys(retired, "IDLE")}
    for key, mode in declared.items():
        group_type = groups[key].group_type
        compatible = any(
            profile["group_type"] == group_type and mode in profile["modes"]
            for profile in ACTION_PROFILES.values()
        )
        if not compatible or mode not in FIXED_MODES:
            raise ValueError(
                f"Fixed mode {mode} is incompatible with {key} ({groups[key].group_type})"
            )
    inputs = read_site_inputs(snapshot, site, 900, tolerance_soc)
    if {u.key for u in inputs.equipment} != declared.keys():
        raise ValueError("Fixed mode map differs from the declared equipment inventory")
    domain = SiteReservation.plan(
        inputs,
        step_seconds=900,
        group_order=tuple(sorted(declared)),
        declared_modes=declared,
        reserve_programmes_in_certified_window=reserve_programmes,
        allow_partial_forecast_horizon=False,
        budget_seconds=budget,
    )
    for key in domain.group_order:
        domain.select_mode(key, domain.declared_modes[key])
        if key in retired:
            domain.select_fraction(key, 0.0)
    return domain


def fixed_allocation_view(snapshot):
    """Keep the policy inputs of the charging comparison separate from solver evidence."""
    physical_groups = tuple(group for group in snapshot.action_groups if not group.retired_pending_service)
    modules = {(group.owner_agent_id, group.module_id) for group in physical_groups}
    sensor_types = {
        (part.owner_agent_id, part.sensor_id): part.sensor_type for part in snapshot.observation_parts
    }
    equipment_facts = tuple(
        ObservationPart(
            part_id=f"{group.group_id}:allocation.{field}", owner_agent_id=group.owner_agent_id,
            source_entity_id=group.adapter_target_entity_id or group.module_id,
            semantic_type="ev_capability", feature_names=(field,), values=(value,),
            health=HealthState.HEALTHY, sensor_id=group.module_id,
            sensor_type=sensor_types.get((group.owner_agent_id, group.module_id), "unknown_sensor"),
            channel_id="capability", observation_id=field,
        )
        for group in physical_groups
        for field, value in (("slot_enabled", float(group.enabled)), ("slot_rated_charge_kw", group.max_charge_power_kw))
    )
    constraints = []
    limit_parts = []
    site_meters = {site: meter_records(snapshot, site).get("self", {}) for site in snapshot.agent_ids}
    for group in physical_groups:
        for kind in SLOT_LIMITS:
            owner = group.owner_agent_id
            reading = slot_limit_reading(snapshot, owner, group.group_id, kind, site_meters[owner])
            upper = reading
            if isinstance(reading, ObservationPart):
                upper = reading.values[0] if reading.valid else None
                limit_parts.append(replace(
                    reading, part_id=f"{group.group_id}:allocation.{kind}",
                    feature_names=(kind,), observation_id=kind, sensor_id=group.module_id,
                    sensor_type=sensor_types.get((owner, group.module_id), "unknown_sensor"),
                ))
            if upper is not None:
                constraints.append(LocalConstraint(
                    f"{group.group_id}:{kind}", group.owner_agent_id, kind,
                    upper_bound=upper, member_group_ids=(group.group_id,),
                ))
    equipment_readings = tuple(
        part
        for part in snapshot.observation_parts
        if (part.owner_agent_id, part.sensor_id) in modules
        and part.observation_id in SLOT_METERS
        and part.policy_input
        and part.use != "trace_only"
        and len(part.values) == 1
    )
    changes = {
        "action_groups": tuple(
            replace(group, max_discharge_power_kw=0.0, activation_power_kw=0.0)
            for group in physical_groups
        ),
        "agent_metadata": (),
        "observation_parts": equipment_facts + tuple(forecast_metadata_parts(snapshot)) + tuple(
            meter_parts((*limit_parts, *equipment_readings))
        ),
        "constraints": tuple(constraints),
    }
    if hasattr(snapshot, "outlooks"):
        changes["outlooks"] = visible_outlooks(snapshot)
    return replace(snapshot, **changes)
