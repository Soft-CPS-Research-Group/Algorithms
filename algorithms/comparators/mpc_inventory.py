"""Current, site-local equipment declarations and observations used by LocalMPC."""

import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from copy import deepcopy
from typing import Any


class SiteUnavailable(ValueError):
    """This site cannot issue a justified command for the current interval."""


class MissingMeasurement(SiteUnavailable):
    """The published meter contains its missing value or a nonfinite value."""


def current_declarations(
    schema: Mapping[str, Any], applied: Iterable[tuple[str, str]]
) -> dict[str, dict[str, Any]]:
    """Materialise nameplates from acknowledged changes, never their future timing."""
    buildings = deepcopy(schema["buildings"])
    declarations = {event["id"]: event for event in (schema.get("topology_events") or ())}
    unknown_sites = set()
    storage_phases = {}
    for event_id, affected_site in applied:
        event = declarations.get(event_id)
        if event is None or event["target_member_id"] != affected_site:
            unknown_sites.add(affected_site)
            continue
        op, site = event["operation"], event["target_member_id"]
        source = event.get("source_member_id") or site
        if op == "add_member" and site not in buildings:
            buildings[site] = deepcopy(buildings.get(source, {}))
        if op in ("remove_member", "add_member"):
            if op == "add_member":
                buildings[site].update(deepcopy(event.get("overrides", {})))
            continue
        kind = event.get("target_asset_type")
        groups = {"charger": "chargers", "deferrable_appliance": "deferrable_appliances"}
        group = groups.get(kind)
        target = event["target_asset_id"]
        source_id = event.get("source_asset_id") or target
        if kind not in (*groups, "pv", "electrical_storage"):
            continue
        owner = buildings[site]
        dest = owner.setdefault(group, {}) if group else owner
        key = target if group else kind
        if kind == "electrical_storage" and site not in storage_phases:
            # SoftCPS keeps the receiving building's wiring across battery swaps.
            # Remember it before removal, including for zero-capacity placeholders.
            attributes = (owner.get(kind) or {}).get("attributes") or {}
            mode = str((owner.get("electrical_service") or {}).get("mode")).strip().lower()
            storage_phases[site] = attributes.get("phase_connection") or (
                "all_phases" if mode == "three_phase" else "L1"
            )
        if op == "remove_asset":
            dest.pop(key, None)
        elif op == "add_asset":
            origin = buildings.get(source, {})
            source_key = source_id if group else kind
            table = origin.get(group, {}) if group else origin
            initial = schema["buildings"].get(source, {})
            initial_table = (initial.get(group) or {}) if group else initial
            template = table.get(source_key) or initial_table.get(source_key)
            if not template:
                dest.pop(key, None)
                continue
            declaration = deepcopy(template)
            declaration.setdefault("attributes", {}).update(deepcopy(event.get("overrides", {})))
            if kind == "electrical_storage":
                declaration["attributes"]["phase_connection"] = storage_phases[site]
            dest[key] = declaration
    return {site: model for site, model in buildings.items() if site not in unknown_sites}


def site_schema(
    schema: Mapping[str, Any],
    site: str,
    declarations: Mapping[str, dict[str, Any]],
    actions: Sequence[str],
) -> dict[str, Any]:
    """Compile only the devices actually attached to this site's action space."""
    if site not in declarations or not declarations[site].get("energy_simulation"):
        raise SiteUnavailable(f"missing equipment declaration for {site}")
    original = declarations[site]
    building = {**original, "include": True, "inactive_actions": []}
    building.pop("power_outage", None)  # Checked against the present measurement by the caller.
    building.pop("electrical_storage", None)
    building.update(chargers={}, deferrable_appliances={})
    for action in actions:
        if action == "electrical_storage" and original.get(action):
            building[action] = original[action]
            continue
        for prefix, group in (
            ("electric_vehicle_storage_", "chargers"),
            ("deferrable_appliance_", "deferrable_appliances"),
        ):
            if action.startswith(prefix):
                key = action.removeprefix(prefix)
                if key in (original.get(group) or {}):
                    building[group][key] = original[group][key]
                    break
        else:
            raise SiteUnavailable(f"missing physical model for active {site}/{action}")
    return {
        key: schema[key]
        for key in (
            "root_directory",
            "seconds_per_time_step",
            "electric_vehicles_def",
            "random_seed",
        )
        if key in schema
    } | {"buildings": {site: building}}


def ev_connections(tables: Mapping[str, Any], edges: Mapping[str, Any]) -> dict[str, str]:
    """Translate the observed connected edges, ignoring incoming and padding rows."""
    chargers = tables.get("charger", {}).get("ids", ())
    vehicles = tables.get("ev", {}).get("ids", ())
    connections = {}
    for pair, valid in zip(
        edges.get("charger_to_ev_connected", ()),
        edges.get("charger_to_ev_connected_mask", ()),
        strict=True,
    ):
        if valid <= 0.5:
            continue
        ci, vi = map(int, pair)
        if not 0 <= ci < len(chargers) or not 0 <= vi < len(vehicles):
            raise ValueError("Connected EV edge is outside the bound entity layout")
        cid = chargers[ci]
        if cid in connections:
            raise ValueError(f"Multiple connected EVs for {cid}")
        connections[cid] = vehicles[vi]
    return connections


def unavailable_devices(status: Mapping[str, Any]) -> set[str]:
    """Only explicit unavailability isolates a device; a delayed command may still execute."""
    return {
        row["target_id"]
        for row in status.get("asset_availability", ())
        if row.get("target_type") in ("charger", "storage")
        and row.get("availability") == "UNAVAILABLE"
        and "/" in str(row.get("target_id") or "")
    }


def missing_pv_channel(row: Mapping[str, Any]) -> bool:
    if not (
        row.get("fault_mode") == "missing"
        or row.get("availability") == "UNAVAILABLE"
        or row.get("quality") == "INVALID"
    ):
        return False
    fields = {
        "pv": {
            "generation_power_kw",
            "generation_energy_kwh_step",
            "generation_capacity_factor_ratio",
        },
        "building": {
            "solar_generation",
            "pv_power_kw",
            "pv_energy_kwh_step",
            "pv_surplus_power_kw",
            "pv_surplus_energy_kwh_step",
        },
    }
    return row.get("target_feature") in fields.get(row.get("target_type"), ())


def local_fault(
    status: Mapping[str, Any], site: str, connected_evs: set[str], isolated: Collection[str] = ()
) -> str | None:
    for channel in (
        "asset_availability",
        "actuator_channels",
        "communication_links",
        "sensor_channels",
        "value_quality",
    ):
        for record in status.get(channel, ()):
            owner, target = record.get("building_id"), str(record.get("target_id") or "")
            if channel == "asset_availability" and target in isolated:
                continue
            # Community aggregates are outside the site controller's information set.
            if channel in ("sensor_channels", "value_quality"):
                if str(record.get("target_feature") or "").startswith("community_"):
                    continue
                # The site model explicitly bounds generation when its meter is missing.
                if missing_pv_channel(record):
                    continue
            if (
                owner == site
                or target == site
                or target.startswith(f"{site}/")
                or target in connected_evs
                or (
                    not owner
                    and record.get("target_type") in ("district", "grid", "community", "*")
                )
            ):
                return f"{channel}: {target} {record.get('target_feature') or ''} {record.get('fault_mode') or ''}".strip()
    return None


def measurement(value: Any, field: str, missing: float | None) -> float:
    value = float(value)
    if not math.isfinite(value) or value in (-9999.0, missing):
        raise MissingMeasurement(f"missing current measurement {field}")
    return value


def service_limits(
    service: Mapping[str, Any] | None,
    mounted: Mapping[str, Any],
    read: Callable[[str], float | None],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Use the commissioned service model, superseded by the currently mounted ratings."""
    from algorithms.comparators.observed_view import resolve_service_contract
    from algorithms.runtime.simulator import published_service_contracts

    service = deepcopy(service or {})
    commissioned = published_service_contracts(
        [{"name": "site", "electrical_service": service}]
    ).get("site", {})
    variable = mounted.get("variable_import", commissioned.get("variable_import"))
    current = read("available_grid_power") if variable else None
    ratings, sources = resolve_service_contract(commissioned, mounted, current)
    if sources.get("grid_import") == "unpublished_variable_import":
        raise SiteUnavailable(
            "variable import contract has no valid current available_grid_power in kW"
        )
    limits = {"total": {}, "per_phase": {}}
    for direction in ("import", "export"):
        key = direction + "_kw"
        if total := ratings.get("grid_" + direction):
            limits["total"][key] = total["max"]
        for phase, value in ratings.get("phase_" + direction, {}).get("max", {}).items():
            limits["per_phase"].setdefault(phase, {})[key] = value
    service["limits"] = limits
    service.pop("available_grid_power", None)  # Its future timetable is private.
    return service, sources
