"""Observed fields shared by the Chapter 7 charging-policy comparison."""

from dataclasses import replace
from math import isfinite

from algorithms.ti_marl.contracts.enums import HealthState
from algorithms.ti_marl.contracts.models import ObservationPart

SITE_FIELDS = (
    "electricity_pricing",
    "non_shiftable_load",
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
)
CHARGER_FIELDS = (
    "last_applied_power_kw",
    "connected_state",
    "hours_until_departure",
    "rated_charge_kw",
    "phase_L1_share",
    "phase_L2_share",
    "phase_L3_share",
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
        **{f"phase_{phase}_share": share for phase, share in group.phase_weights},
    }


def visible_meter(part):
    """Keep the scalar value and presence bit used by both comparison policies."""
    present = part.valid and isfinite(part.values[0])
    return replace(
        part,
        values=part.values if present else (0.0,),
        valid=present,
        health=HealthState.HEALTHY,
        estimated=False,
        age_seconds=0.0,
    )


def visible_outlooks(snapshot):
    outlooks = []
    for curve in snapshot.outlooks:
        quality = tuple(
            tuple(int(code > 0 and isfinite(value)) for code, value in zip(codes[:96], row[:96]))
            for codes, row in zip(curve.quality, curve.values)
        )
        values = tuple(
            tuple(value if present else 0.0 for value, present in zip(row, mask))
            for row, mask in zip(curve.values, quality)
        )
        outlooks.append(replace(curve, values=values, quality=quality))
    return tuple(outlooks)


def charging_policy_view(snapshot):
    chargers = tuple(group for group in snapshot.action_groups if group.group_type == "ev_session")
    charger_modules = {(group.owner_agent_id, group.module_id) for group in chargers}
    connected = {
        (part.owner_agent_id, part.sensor_id)
        for part in snapshot.observation_parts
        if part.observation_id == "connected_state"
        and part.policy_input
        and part.valid
        and len(part.values) == 1
        and isfinite(part.values[0])
        and part.values[0] > 0.5
    }

    derived_fields = {"rated_charge_kw", "phase_L1_share", "phase_L2_share", "phase_L3_share"}

    def visible(part):
        if part.sensor_id == "self" or part.scope == "community":
            return part.observation_id in SITE_FIELDS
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
    return replace(
        snapshot,
        action_groups=tuple(
            replace(group, max_discharge_power_kw=0.0, activation_power_kw=0.0)
            for group in chargers
        ),
        agent_metadata=(),
        **({"outlooks": visible_outlooks(snapshot)} if hasattr(snapshot, "outlooks") else {}),
        observation_parts=wiring + tuple(
            visible_meter(part)
            for part in snapshot.observation_parts
            if part.policy_input and len(part.values) == 1 and visible(part)
        ),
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
