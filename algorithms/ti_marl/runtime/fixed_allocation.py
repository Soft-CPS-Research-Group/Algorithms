"""The Chapter 7 charging domain shared by PASPO and the TI-MARL ablations."""

from dataclasses import replace

from algorithms.ti_marl.contracts.models import LocalConstraint
from algorithms.ti_marl.contracts.profile_registry import ACTION_PROFILES
from algorithms.ti_marl.runtime.charging_view import visible_meter, visible_outlooks
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_inputs import read_site_inputs

SLOT_METERS = (
    "connected_ev_soc",
    "connected_ev_required_soc_departure",
    "connected_ev_battery_capacity_kwh",
    "hours_until_departure",
    "connected_state",
    "last_applied_power_kw",
    "electrical_storage_soc",
    "remaining_energy_kwh",
)
SLOT_LIMITS = ("charging_headroom_kw", "charging_phase_headroom_kw", "group_import_limit_kw")
FIXED_MODES = ("IDLE", "START", "CHARGE_EV")


def slot_limit(snapshot, site, key, kind):
    return min(
        (
            limit.upper_bound for limit in snapshot.constraints
            if limit.active and limit.owner_agent_id == site and limit.constraint_type == kind
            and limit.upper_bound is not None
            and (not limit.member_group_ids or key in limit.member_group_ids)
        ),
        default=None,
    )


def fixed_allocation_domain(snapshot, site, modes, *, tolerance_soc, reserve_programmes, budget):
    groups = {g.group_id: g for g in snapshot.groups_for(site)}
    if groups.keys() != modes.keys():
        raise ValueError("Fixed mode map differs from the declared equipment inventory")
    for key, mode in modes.items():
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
    if {u.key for u in inputs.equipment} != modes.keys():
        raise ValueError("Fixed mode map differs from the declared equipment inventory")
    domain = SiteReservation.plan(
        inputs,
        step_seconds=900,
        group_order=tuple(sorted(modes)),
        declared_modes=modes,
        reserve_programmes_in_certified_window=reserve_programmes,
        allow_partial_forecast_horizon=False,
        budget_seconds=budget,
    )
    for key in domain.group_order:
        domain.select_mode(key, domain.declared_modes[key])
    return domain


def fixed_allocation_view(snapshot):
    """Keep the policy inputs of the charging comparison separate from solver evidence."""
    modules = {(group.owner_agent_id, group.module_id) for group in snapshot.action_groups}
    constraints = []
    for group in snapshot.action_groups:
        for kind in SLOT_LIMITS:
            upper = slot_limit(snapshot, group.owner_agent_id, group.group_id, kind)
            if upper is not None:
                constraints.append(LocalConstraint(
                    f"{group.group_id}:{kind}", group.owner_agent_id, kind,
                    upper_bound=upper, member_group_ids=(group.group_id,),
                ))
    changes = {
        "action_groups": tuple(
            replace(group, max_discharge_power_kw=0.0, activation_power_kw=0.0)
            for group in snapshot.action_groups
        ),
        "agent_metadata": (),
        "observation_parts": tuple(
            visible_meter(part)
            for part in snapshot.observation_parts
            if (part.owner_agent_id, part.sensor_id) in modules
            and part.observation_id in SLOT_METERS
            and part.policy_input
            and len(part.values) == 1
        ),
        "constraints": tuple(constraints),
    }
    if hasattr(snapshot, "outlooks"):
        changes["outlooks"] = visible_outlooks(snapshot)
    return replace(snapshot, **changes)
