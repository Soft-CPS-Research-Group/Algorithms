"""Generate complete per-agent TI-MARL interfaces from an entity dataset.

The output is an editable deployment contract, not a Simulator contract.  The
Simulator is used only as one discovery adapter; technological bindings remain
outside the generated YAMLs.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.runtime.simulator import _resolve_citylearn_schema_input
from algorithms.ti_marl.contracts.interface_definition import (
    TypedAgentInterface,
    canonical_electrical_phase,
)
from algorithms.ti_marl.contracts.profile_registry import (
    SENSOR_ENTITY_TYPES,
    CapabilityProfileRegistry,
    channel_for,
)
from scripts.dump_entity_obs_sample import _build_env
from utils.config_schema import validate_config

SENSOR_TYPES = {
    "building": "building_meter",
    "district": "community_aggregate_service",
    "storage": "stationary_battery",
    "charger": "bidirectional_ev_charger",
    "ev": "ev_session",
    "deferrable_appliance": "deferrable_appliance",
    "pv": "pv_monitor",
}
SINGLE_ASSET_IDS = {
    "pv": "pv",
    "electrical_storage": "electrical_storage",
    "storage": "electrical_storage",
}


def _pairs(raw: Any) -> list[tuple[int, int]]:
    values = np.asarray([] if raw is None else raw, dtype=np.int64)
    if values.size == 0:
        return []
    if values.ndim == 1:
        values = values.reshape(1, -1)
    return [(int(row[0]), int(row[1])) for row in values if len(row) >= 2]


def _owners(specs: Mapping[str, Any], payload: Mapping[str, Any]) -> Mapping[tuple[str, int], str]:
    buildings = [str(item) for item in specs["tables"]["building"].get("ids", [])]
    result = {("building", index): agent_id for index, agent_id in enumerate(buildings)}
    relations = {
        "building_to_storage": "storage",
        "building_to_charger": "charger",
        "building_to_deferrable_appliance": "deferrable_appliance",
        "building_to_pv": "pv",
    }
    edges = payload.get("edges", {})
    for relation, entity_type in relations.items():
        for source, target in _pairs(edges.get(relation)):
            if 0 <= source < len(buildings):
                result[(entity_type, target)] = buildings[source]
    charger_owners = {
        row: owner for (kind, row), owner in result.items() if kind == "charger"
    }
    for relation in ("charger_to_ev_connected", "charger_to_ev_incoming"):
        pairs = _pairs(edges.get(relation))
        mask = np.asarray(edges.get(f"{relation}_mask", []), dtype=np.float64).reshape(-1)
        for index, (charger_row, ev_row) in enumerate(pairs):
            if index < len(mask) and mask[index] <= 0.5:
                continue
            if charger_row in charger_owners:
                result[("ev", ev_row)] = charger_owners[charger_row]
    # Dynamic schemas commonly encode stable ownership in entity IDs even if
    # an asset starts inactive and therefore has no current edge.
    for entity_type, table in specs.get("tables", {}).items():
        for row, entity_id in enumerate(table.get("ids", [])):
            if (str(entity_type), row) in result:
                continue
            matches = [agent_id for agent_id in buildings if str(entity_id).startswith(f"{agent_id}/")]
            if len(matches) == 1:
                result[(str(entity_type), row)] = matches[0]
    return result


def _observation_payload(
    profiles: CapabilityProfileRegistry,
    sensor_type: str,
    scope: str,
    entity_type: str,
    feature: str,
    unit: str | None,
) -> Mapping[str, Any]:
    channel = channel_for(entity_type, feature)
    defaults = profiles.observation_defaults(
        sensor_type=sensor_type,
        channel=channel,
        observation=feature,
        scope=scope,
        unit=unit,
    )
    # Public files stay compact; the resolved registry expands semantic type,
    # use, criticality, required, normalisation and any exclusion reason.
    return {"unit": defaults["unit"]}


def _sensor(
    profiles: CapabilityProfileRegistry,
    specs: Mapping[str, Any],
    entity_type: str,
    sensor_type: str,
    scope: str,
) -> Mapping[str, Any]:
    table = specs["tables"][entity_type]
    units = list(table.get("units", []))
    channels: Dict[str, Any] = {}
    for index, raw_feature in enumerate(table.get("features", [])):
        feature = str(raw_feature)
        channel = channel_for(entity_type, feature)
        unit = str(units[index]) if index < len(units) and units[index] else None
        channels.setdefault(channel, {"observations": {}})["observations"][feature] = (
            _observation_payload(
                profiles,
                sensor_type,
                scope,
                entity_type,
                feature,
                unit,
            )
        )
    return {
        "type": sensor_type,
        "scope": scope,
        "profile": f"{sensor_type}_v1",
        "channels": channels,
    }


def _outcomes(*, degraded: str, stale: str, missing: str, failed: str, unknown: str) -> Mapping[str, str]:
    return {
        "DEGRADED": degraded,
        "STALE": stale,
        "MISSING": missing,
        "FAILED": failed,
        "UNKNOWN": unknown,
    }


def _dependency(sensor_id: str, specs: Mapping[str, Any], entity_type: str, tokens: Sequence[str]) -> str | None:
    features = [str(item) for item in specs["tables"][entity_type].get("features", [])]
    feature = next((item for item in features if all(token in item.lower() for token in tokens)), None)
    if feature is None:
        return None
    return f"{sensor_id}.{channel_for(entity_type, feature)}.{feature}"


def _actuator(
    actuator_id: str,
    actuator_type: str,
    specs: Mapping[str, Any],
    *,
    charge_min_kw: float = 0.0,
    charge_max_kw: float = 0.0,
    discharge_min_kw: float = 0.0,
    discharge_max_kw: float = 0.0,
) -> Mapping[str, Any]:
    if actuator_type in {"bidirectional_ev_charger", "ev_charger"}:
        entity_type = "charger"
        charge_min = max(float(charge_min_kw), 0.0)
        charge_max = max(float(charge_max_kw), 0.0)
        discharge_min = max(float(discharge_min_kw), 0.0)
        discharge_max = max(float(discharge_max_kw), 0.0)
        actions = ("charge", "discharge") if actuator_type == "bidirectional_ev_charger" else ("charge",)
        connected = _dependency(actuator_id, specs, entity_type, ("connected", "state"))
        soc = _dependency(actuator_id, specs, entity_type, ("connected", "soc"))
        departure = _dependency(actuator_id, specs, entity_type, ("departure",))
        charge_bound = _dependency(actuator_id, specs, entity_type, ("available", "charge", "normalized"))
        discharge_bound = _dependency(actuator_id, specs, entity_type, ("available", "discharge", "normalized"))
        result: Dict[str, Any] = {"type": actuator_type, "actions": {}}
        for action in actions:
            dependencies: Dict[str, Any] = {}
            for path in (connected, charge_bound if action == "charge" else discharge_bound):
                if path:
                    dependencies[path] = _outcomes(
                        degraded="invalidate_port",
                        stale="invalidate_port",
                        missing="invalidate_port",
                        failed="invalidate_port",
                        unknown="invalidate_port",
                    )
            for path in (soc, departure):
                if path:
                    dependencies[path] = _outcomes(
                        degraded=("max_safe_charge" if action == "charge" else "no_v2g"),
                        stale=("max_safe_charge" if action == "charge" else "no_v2g"),
                        missing=("max_safe_charge" if action == "charge" else "no_v2g"),
                        failed=("max_safe_charge" if action == "charge" else "no_v2g"),
                        unknown=("max_safe_charge" if action == "charge" else "no_v2g"),
                    )
            result["actions"][action] = {
                "parameter": {
                    "unit": "kW",
                    "bounds": [
                        charge_min if action == "charge" else discharge_min,
                        charge_max if action == "charge" else discharge_max,
                    ],
                },
                "dependencies": dependencies,
            }
        return result
    if actuator_type == "stationary_battery":
        entity_type = "storage"
        soc = _dependency(actuator_id, specs, entity_type, ("soc",))
        result = {"type": actuator_type, "actions": {}}
        for action in ("charge", "discharge"):
            bound = _dependency(actuator_id, specs, entity_type, ("available", action, "normalized"))
            dependencies = {}
            for path in (soc, bound):
                if path:
                    dependencies[path] = _outcomes(
                        degraded="invalidate_port",
                        stale="invalidate_port",
                        missing="invalidate_port",
                        failed="invalidate_port",
                        unknown="invalidate_port",
                    )
            result["actions"][action] = {
                "parameter": {
                    "unit": "kW",
                    "bounds": [
                        0.0,
                        max(
                            float(
                                charge_max_kw
                                if action == "charge"
                                else discharge_max_kw
                            ),
                            0.0,
                        ),
                    ],
                },
                "dependencies": dependencies,
            }
        return result
    if actuator_type == "deferrable_appliance":
        can_start = _dependency(actuator_id, specs, "deferrable_appliance", ("can", "start"))
        dependencies = {}
        if can_start:
            dependencies[can_start] = _outcomes(
                degraded="invalidate_port",
                stale="invalidate_port",
                missing="invalidate_port",
                failed="invalidate_port",
                unknown="invalidate_port",
            )
        return {
            "type": actuator_type,
            "actions": {
                "start": {
                    "parameter": {"unit": "boolean", "bounds": [0.0, 1.0]},
                    "dependencies": dependencies,
                }
            },
        }
    raise ValueError(f"Unsupported actuator type {actuator_type!r}")


def _runtime_capability_kw(
    specs: Mapping[str, Any],
    payload: Mapping[str, Any],
    entity_type: str,
    row: int,
    *,
    direction: str,
) -> float:
    aliases = {
        ("charger", "charge"): ("max_charging_power_kw", "nominal_power_kw"),
        ("charger", "discharge"): ("max_discharging_power_kw", "nominal_power_kw"),
        ("storage", "charge"): ("max_charge_power_kw", "nominal_power_kw"),
        ("storage", "discharge"): ("max_discharge_power_kw", "nominal_power_kw"),
    }.get((entity_type, direction), ())
    features = [str(item) for item in specs["tables"][entity_type].get("features", [])]
    matrix = np.asarray(payload.get("tables", {}).get(entity_type, []), dtype=np.float64)
    if matrix.ndim == 1 and matrix.size:
        matrix = matrix.reshape(1, -1)
    for feature in aliases:
        if feature not in features or matrix.ndim != 2 or row >= matrix.shape[0]:
            continue
        value = float(matrix[row, features.index(feature)])
        if np.isfinite(value) and value > 0.0:
            return value
    return 0.0


def _schema_asset_limits(
    schema: Mapping[str, Any] | None,
    agent_id: str,
    entity_type: str,
    entity_id: str,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> tuple[float, float, float, float]:
    if not schema:
        return 0.0, 0.0, 0.0, 0.0
    building = dict(dict(schema.get("buildings", {}) or {}).get(agent_id, {}) or {})
    if entity_type == "storage":
        attributes = dict(dict(building.get("electrical_storage", {}) or {}).get("attributes", {}) or {})
        rated = float(attributes.get("nominal_power", 0.0) or 0.0)
        return 0.0, rated, 0.0, rated
    if entity_type == "charger":
        asset_id = str(entity_id).split("/", 1)[-1]
        charger = dict(dict(building.get("chargers", {}) or {}).get(asset_id, {}) or {})
        attributes = dict(charger.get("attributes", {}) or {})
        attributes.update(overrides or {})
        nominal = float(attributes.get("nominal_power", 0.0) or 0.0)
        return (
            float(attributes.get("min_charging_power", 0.0) or 0.0),
            float(attributes.get("max_charging_power", nominal) or 0.0),
            float(attributes.get("min_discharging_power", 0.0) or 0.0),
            float(attributes.get("max_discharging_power", nominal) or 0.0),
        )
    return 0.0, 0.0, 0.0, 0.0


def _reservation_profile(schema, site, kind):
    """Describe a constant-efficiency profile from declared equipment only.

    The charger view identifies an EV's capacity and SoC but omits its rating.
    A lower bound valid for every eligible battery is operationally available
    without consulting the future vehicle roster of any charging session.
    """
    if not schema or kind not in {"storage", "charger"}:
        return {}
    if kind == "storage":
        config = schema.get("buildings", {}).get(site, {}).get("electrical_storage", {})
        batteries = [config.get("attributes", {})]
    else:
        fleet = schema.get("electric_vehicles_def", {})
        batteries = [
            ev.get("battery", {}).get("attributes", {})
            for ev in fleet.values()
            if ev.get("include", True)
        ]
    if not batteries:
        return {}
    fields = ("efficiency", "loss_coefficient", "capacity_power_curve", "power_efficiency_curve")
    if any(
        any(k not in battery for k in fields) or battery.get("capacity_loss_coefficient") != 0
        for battery in batteries
    ):
        return {}
    first = batteries[0]
    if any(any(battery[k] != first[k] for k in fields) for battery in batteries):
        return {}
    efficiency = float(first["efficiency"])
    if any(float(y) != efficiency for _, y in first["power_efficiency_curve"]):
        return {}
    profile = {"battery_efficiency": efficiency, "hourly_loss": float(first["loss_coefficient"])}
    curve = first["capacity_power_curve"]
    if kind == "storage":
        return profile if all(float(y) == 1.0 for _, y in curve) else {}
    if (
        len(curve) != 3
        or curve[0] != [0, 1]
        or curve[1][1] != 1
        or curve[2][0] != 1
        or not 0 < curve[1][0] < 1
        or not 0 <= curve[2][1] <= 1
        or any(float(b.get("nominal_power", 0)) <= 0 for b in batteries)
    ):
        return {}
    profile.update(
        ev_battery_rating_kw=min(float(b["nominal_power"]) for b in batteries),
        ev_taper_start_soc=float(curve[1][0]),
        ev_taper_at_full=float(curve[2][1]),
    )
    return profile


def _phase_routing(schema, site, kind="background", entity_id="", *, source_site=None, overrides=None):
    """Physical routing used by SoftCPS building_ops for base and equipment."""
    building = (schema or {}).get("buildings", {}).get(site, {})
    service = building.get("electrical_service", {})
    if not service.get("mode"):
        return {}
    if service["mode"] == "single_phase":
        return {"L1": 1.0}
    if service["mode"] != "three_phase":
        return {}
    source = (schema or {}).get("buildings", {}).get(source_site, building)
    phases = ("L1", "L2", "L3")
    if kind in {"background", "deferrable_appliance"}:
        connection = service.get("default_split", "balanced")
    elif kind == "storage":
        connection = (
            source.get("electrical_storage", {}).get("attributes", {}).get("phase_connection")
        )
    elif kind == "charger":
        cid = entity_id.split("/", 1)[-1]
        connection = (
            source.get("chargers", {}).get(cid, {}).get("attributes", {}).get("phase_connection")
        )
    else:
        return {}
    if kind in {"charger", "storage"} and overrides and "phase_connection" in overrides:
        connection = overrides["phase_connection"]
    # On a three-phase service, the simulator resolves an unassigned charger
    # or storage to all_phases, even when unassigned background runs on L2.
    label = str(connection or "all_phases").lower().replace("-", "_")
    if label in {"balanced", "all_phases", "three_phase"}:
        return dict.fromkeys(phases, 1.0 / 3)
    label = canonical_electrical_phase(label)
    return {phase: float(phase == label) for phase in phases}


def _attach_equipment_physics(actuator, schema, site, kind, entity_id):
    wiring = _phase_routing(schema, site, kind, entity_id)
    if wiring:
        actuator["phase_weights"] = wiring
    profile = _reservation_profile(schema, site, kind)
    if profile:
        actuator["reservation_profile"] = profile


def _building_constraints(
    schema: Mapping[str, Any] | None,
    agent_id: str,
) -> Mapping[str, Any]:
    """Expose only limits stated by the dataset; never invent amperage/limits."""

    if not schema:
        return {}
    building = dict(dict(schema.get("buildings", {}) or {}).get(agent_id, {}) or {})
    limits = dict(dict(building.get("electrical_service", {}) or {}).get("limits", {}) or {})
    total = dict(limits.get("total", {}) or {})
    phase_limits = dict(limits.get("per_phase", {}) or {})
    phases = {canonical_electrical_phase(label): value for label, value in phase_limits.items()}
    if len(phases) != len(phase_limits):
        raise ValueError(f"Duplicate electrical phase limits at {agent_id}")
    result: Dict[str, Any] = {}
    if total.get("import_kw") is not None:
        result["grid_import"] = {"unit": "kW", "max": float(total["import_kw"])}
    if total.get("export_kw") is not None:
        result["grid_export"] = {"unit": "kW", "max": float(total["export_kw"])}
    if agent_id in schema.get("buildings", {}):
        pv = building.get("pv") or {}
        rated = pv.get("attributes", {}).get("nominal_power") if pv and pv.get("include", True) else 0.0
        if rated is not None:
            result["pv_generation"] = {"unit": "kW", "max": float(rated)}
    background = _phase_routing(schema, agent_id)
    if background:
        result["background_phase_weights"] = background
    for direction in ("import", "export"):
        values = {
            str(phase): float(dict(config or {}).get(f"{direction}_kw"))
            for phase, config in phases.items()
            if dict(config or {}).get(f"{direction}_kw") is not None
        }
        if values:
            result[f"phase_{direction}"] = {"unit": "kW", "max": values}
    return result


def _declared_asset_ids(building, agent_id, entity_type):
    """Use the joining site's own SoftCPS asset declarations."""
    if entity_type in {"storage", "pv"}:
        name = "electrical_storage" if entity_type == "storage" else "pv"
        asset = building.get(name) or {}
        names = [name] if asset and asset.get("include", True) else []
    elif entity_type in {"charger", "deferrable_appliance"}:
        key = "chargers" if entity_type == "charger" else "deferrable_appliances"
        names = [name for name, asset in (building.get(key) or {}).items() if asset.get("include", True)]
    else:
        names = []
    return sorted(f"{agent_id}/{name}" for name in names)


def generate(
    specs: Mapping[str, Any],
    payload: Mapping[str, Any],
    schema: Mapping[str, Any] | None = None,
) -> tuple[Mapping[str, Mapping[str, Any]], list[Mapping[str, Any]]]:
    profiles = CapabilityProfileRegistry()
    unsupported_tables = sorted(
        str(entity_type)
        for entity_type, table in specs.get("tables", {}).items()
        if entity_type not in SENSOR_TYPES and table.get("features")
    )
    if unsupported_tables:
        raise ValueError(
            "No TI-MARL sensor profile exists for Simulator entity tables: "
            f"{unsupported_tables}"
        )
    owners = _owners(specs, payload)
    buildings = [str(item) for item in specs["tables"]["building"].get("ids", [])]
    interfaces: Dict[str, Mapping[str, Any]] = {}
    coverage = []
    declared = (schema or {}).get("buildings", {})
    for agent_id in dict.fromkeys((*buildings, *declared)):
        sensors: Dict[str, Any] = {
            "self": _sensor(profiles, specs, "building", "building_meter", "local"),
            "community": _sensor(
                profiles,
                specs,
                "district",
                "community_aggregate_service",
                "community",
            ),
        }
        actuators: Dict[str, Any] = {}
        for entity_type, prefix in (
            ("storage", "battery"), ("charger", "charger"), ("ev", "ev_session"),
            ("deferrable_appliance", "deferrable"), ("pv", "pv"),
        ):
            ids = specs["tables"].get(entity_type, {}).get("ids", [])
            rows = {
                str(ids[row]): row for (kind, row), owner in owners.items()
                if kind == entity_type and owner == agent_id and 0 <= row < len(ids)
            }
            if agent_id not in buildings:
                rows.update(dict.fromkeys(_declared_asset_ids(declared[agent_id], agent_id, entity_type)))
            for i, (entity_id, row) in enumerate(sorted(rows.items()), start=1):
                sensor_id = f"{prefix}_{i}"
                sensor_type = SENSOR_TYPES[entity_type]
                sensors[sensor_id] = _sensor(profiles, specs, entity_type, sensor_type, "local")
                if entity_type not in {"storage", "charger", "deferrable_appliance"}:
                    continue
                lo_charge, hi_charge, lo_discharge, hi_discharge = _schema_asset_limits(
                    schema, agent_id, entity_type, entity_id
                )
                if row is not None:
                    hi_charge = hi_charge or _runtime_capability_kw(
                        specs, payload, entity_type, row, direction="charge"
                    )
                    hi_discharge = hi_discharge or _runtime_capability_kw(
                        specs, payload, entity_type, row, direction="discharge"
                    )
                actuator = _actuator(
                    sensor_id, sensor_type, specs, charge_min_kw=lo_charge,
                    charge_max_kw=hi_charge, discharge_min_kw=lo_discharge,
                    discharge_max_kw=hi_discharge,
                )
                _attach_equipment_physics(actuator, schema, agent_id, entity_type, entity_id)
                actuators[sensor_id] = actuator
        interface = {
            "version": "typed_agent_interface_v1",
            "contract": "ti_marl_v1",
            "description": f"Deployment-neutral typed interface for {agent_id}",
            "agent": {
                "id": agent_id,
                "role": (
                    "prosumer"
                    if any(sensor["type"] == "pv_monitor" for sensor in sensors.values())
                    else "consumer"
                ),
                # The discovery adapter must not invent a real-world building
                # classification that the dataset does not expose.
                "type": "other",
            },
            "sensors": sensors,
            "actuators": actuators,
            "constraints": _building_constraints(schema, agent_id),
            "fallback": {"mode": "ISOLATED_SAFE"},
        }
        interfaces[agent_id] = interface

    for entity_type, table in specs.get("tables", {}).items():
        sensor_type = SENSOR_TYPES.get(str(entity_type))
        if sensor_type is None:
            continue
        scope = "community" if entity_type == "district" else "local"
        units = list(table.get("units", []))
        for index, feature in enumerate(table.get("features", [])):
            unit = str(units[index]) if index < len(units) and units[index] else None
            defaults = profiles.observation_defaults(
                sensor_type=sensor_type,
                channel=channel_for(str(entity_type), str(feature)),
                observation=str(feature),
                scope=scope,
                unit=unit,
            )
            coverage.append(
                {
                    "entity_type": str(entity_type),
                    "feature": str(feature),
                    "classification": defaults["use"],
                    "policy_input": defaults["policy_input"],
                    "reason": defaults.get("reason", ""),
                }
            )
    return interfaces, coverage


def generate_simulator_bindings(
    specs: Mapping[str, Any],
    payload: Mapping[str, Any],
    interfaces: Mapping[str, Mapping[str, Any]],
    future_bindings: Mapping[tuple[str, str], str] | None = None,
    *,
    schema: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    owners = _owners(specs, payload)
    district_ids = [str(item) for item in specs["tables"]["district"].get("ids", [])]
    result: Dict[str, Any] = {
        "version": "ti_marl_simulator_bindings_v1",
        "agents": {},
    }
    declared = (schema or {}).get("buildings", {})
    active = set(specs["tables"]["building"].get("ids", []))
    removed = {
        (str(event.get("target_member_id")), str(SINGLE_ASSET_IDS.get(
            event.get("target_asset_type"), event.get("target_asset_id")
        )))
        for event in (schema or {}).get("topology_events", ())
        if event.get("operation") == "remove_asset"
    }
    for agent_id, interface in interfaces.items():
        sensor_bindings: Dict[str, Any] = {}
        actuator_bindings: Dict[str, Any] = {}
        counters: Dict[str, int] = {}
        for sensor_id, sensor in interface["sensors"].items():
            entity_type = SENSOR_ENTITY_TYPES[str(sensor["type"])]
            if entity_type == "building":
                entity_id = agent_id
            elif entity_type == "district":
                entity_id = district_ids[0] if district_ids else None
            else:
                candidates = [
                    str(specs["tables"][entity_type]["ids"][row])
                    for (kind, row), owner in owners.items()
                    if kind == entity_type
                    and owner == agent_id
                    and row < len(specs["tables"][entity_type].get("ids", []))
                ]
                index = counters.get(entity_type, 0)
                counters[entity_type] = index + 1
                ordered = sorted(candidates) if agent_id in active else _declared_asset_ids(
                    declared.get(agent_id, {}), agent_id, entity_type
                )
                entity_id = ordered[index] if index < len(ordered) else None
            key = agent_id, str(sensor_id)
            entity_id = (future_bindings or {}).get(key, entity_id)
            optional = key in (future_bindings or {}) or (
                entity_id is not None and (agent_id, entity_id.split("/", 1)[-1]) in removed
            )
            sensor_bindings[str(sensor_id)] = {
                "entity_type": entity_type,
                "entity_id": entity_id,
                **({"allow_absent": True} if optional else {}),
                # Identity field names need no verbose per-observation map.
                # Real adapters add entries only when technology names differ.
                "observations": {},
            }
            if sensor_id in interface.get("actuators", {}):
                actuator_bindings[str(sensor_id)] = {
                    "entity_type": entity_type,
                    "entity_id": entity_id,
                    **({"allow_absent": True} if optional else {}),
                }
        result["agents"][agent_id] = {
            "sensors": sensor_bindings,
            "actuators": actuator_bindings,
        }
    return result


def _register_absent_members(interfaces, schema, specs):
    """Build future members from their own declaration, with stable physical ids."""
    buildings = dict(schema.get("buildings", {}))
    for event in schema.get("topology_events", ()) or ():
        if event.get("operation") == "add_member":
            site = event["target_member_id"]
            if site not in buildings and event.get("source_member_id") in buildings:
                buildings[site] = deepcopy(buildings[event["source_member_id"]])
    missing = [site for site in buildings if site not in interfaces]
    if not missing:
        return {}, buildings
    tables = {name: {**table, "ids": []} for name, table in specs["tables"].items()}
    tables["building"]["ids"] = missing
    tables["district"]["ids"] = specs["tables"]["district"]["ids"]
    for site in missing:
        building = buildings[site]
        for kind, field in (("storage", "electrical_storage"), ("pv", "pv")):
            device = building.get(field) or {}
            attributes = device.get("attributes") or {}
            power = attributes.get("nominal_power", 0) or 0
            if device.get("autosize") or (
                power > 0 and (kind == "pv" or (attributes.get("capacity") or 0) > 0)
            ):
                tables[kind]["ids"].append(f"{site}/{field}")
        for kind, field in (
            ("charger", "chargers"),
            ("deferrable_appliance", "deferrable_appliances"),
        ):
            for identifier in sorted(building.get(field) or {}):
                tables[kind]["ids"].append(f"{site}/{identifier}")
    catalog = {**specs, "tables": tables}
    added, _ = generate(catalog, {}, {**schema, "buildings": {site: buildings[site] for site in missing}})
    interfaces.update(added)
    technology = generate_simulator_bindings(catalog, {}, added)
    return {
        (site, sensor): binding["entity_id"]
        for site, record in technology["agents"].items()
        for sensor, binding in record["sensors"].items()
        if binding.get("entity_id") is not None
    }, buildings


def augment_dynamic_assets(
    interfaces: Dict[str, Mapping[str, Any]],
    schema: Mapping[str, Any],
    specs: Mapping[str, Any],
) -> Mapping[tuple[str, str], str]:
    profiles = CapabilityProfileRegistry()
    future_bindings, buildings = _register_absent_members(interfaces, schema, specs)
    bindings = generate_simulator_bindings(specs, {}, interfaces, future_bindings, schema={**schema, "buildings": buildings})
    registered = {
        (site, binding["entity_id"]): key
        for site, record in bindings["agents"].items()
        for key, binding in record["sensors"].items()
        if binding.get("entity_id") is not None
    }
    initial_sites = set(specs["tables"]["building"].get("ids", ()))
    for site, record in bindings["agents"].items():
        if site not in initial_sites:
            for sensor, binding in record["sensors"].items():
                if binding.get("entity_id") is not None:
                    future_bindings[site, sensor] = binding["entity_id"]
    # Keep cloned templates available for a later addition sourced from them.
    buildings = deepcopy(buildings)
    type_map = {
        "charger": ("charger", "bidirectional_ev_charger", "charger"),
        "pv": ("pv", "pv_monitor", "pv"),
        "electrical_storage": ("storage", "stationary_battery", "battery"),
        "storage": ("storage", "stationary_battery", "battery"),
        "deferrable_appliance": (
            "deferrable_appliance",
            "deferrable_appliance",
            "deferrable",
        ),
    }
    for event in schema.get("topology_events", []) or []:
        if str(event.get("operation")) != "add_asset":
            continue
        agent_id = str(event.get("target_member_id"))
        if agent_id not in interfaces:
            continue
        raw_type = str(event.get("target_asset_type"))
        if raw_type not in type_map:
            continue
        entity_type, sensor_type, prefix = type_map[raw_type]
        interface = interfaces[agent_id]
        existing = [
            sensor_id
            for sensor_id, sensor in interface["sensors"].items()
            if str(sensor.get("type")) == sensor_type
        ]
        field = {
            "storage": "electrical_storage",
            "charger": "chargers",
            "deferrable_appliance": "deferrable_appliances",
            "pv": "pv",
        }[entity_type]
        collection = entity_type in {"charger", "deferrable_appliance"}
        if collection and not event.get("target_asset_id"):
            raise ValueError(f"{agent_id}: adding {entity_type} requires a target_asset_id")
        asset_id = str(event["target_asset_id"]) if collection else field
        entity_id = f"{agent_id}/{asset_id}"
        source_id = str(event.get("source_asset_id") or asset_id)
        source_site = str(event.get("source_member_id") or agent_id)
        previous = registered.get((agent_id, entity_id))
        if previous is not None and (source_site, source_id) == (agent_id, asset_id) and not event.get("overrides"):
            # Recommission the same model: discovery may have supplied capability
            # bounds for fields absent from its static declaration.
            future_bindings[agent_id, previous] = entity_id
            continue
        source = buildings[source_site].get(field) or {}
        template = deepcopy(source.get(source_id) if collection else source) or {}
        if not template:
            raise ValueError(
                f"No declared model for {agent_id}/{asset_id} from {source_site}/{source_id}"
            )
        template["attributes"] = {
            **(template.get("attributes") or {}),
            **(event.get("overrides") or {}),
        }
        target = buildings[agent_id]
        if collection:
            target.setdefault(field, {})[asset_id] = template
        else:
            target[field] = template
        commissioned_schema = {**schema, "buildings": buildings}
        sensor_id = previous or f"{prefix}_{len(existing) + 1}"
        if previous is None:
            interface["sensors"][sensor_id] = _sensor(
                profiles, specs, entity_type, sensor_type, "local"
            )
        if entity_type != "pv":
            charge_min, charge_max, discharge_min, discharge_max = _schema_asset_limits(
                commissioned_schema, agent_id, entity_type, asset_id
            )
            actuator = _actuator(
                sensor_id,
                sensor_type,
                specs,
                charge_min_kw=charge_min,
                charge_max_kw=charge_max,
                discharge_min_kw=discharge_min,
                discharge_max_kw=discharge_max,
            )
            _attach_equipment_physics(
                actuator, commissioned_schema, agent_id, entity_type, entity_id
            )
            if previous and interface["actuators"][previous] != actuator:
                raise ValueError(
                    f"{entity_id}: a changed profile reusing an existing port needs a new published interface"
                )
            interface["actuators"][sensor_id] = actuator
        future_bindings[(agent_id, sensor_id)] = entity_id
        registered[agent_id, entity_id] = sensor_id
        if entity_type == "pv":
            interface["agent"]["role"] = "prosumer"
    return future_bindings


def write_generated(
    output: Path,
    interfaces: Mapping[str, Mapping[str, Any]],
    coverage: Sequence[Mapping[str, Any]],
    *,
    source: str,
    simulator_bindings: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> None:
    unclassified = [
        row for row in coverage if not str(row.get("classification", "")).strip()
    ]
    if unclassified:
        raise ValueError(
            f"TI-MARL observation coverage has {len(unclassified)} unclassified fields"
        )
    output.mkdir(parents=True, exist_ok=True)
    existing = tuple(output.glob("*.yaml"))
    if existing and not overwrite:
        raise FileExistsError(
            "TI-MARL generator will not overwrite editable interfaces without "
            "--overwrite"
        )
    if overwrite:
        for old in existing:
            old.unlink()
    for agent_id, payload in interfaces.items():
        path = output / f"{agent_id}.yaml"
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)
        TypedAgentInterface.load(path)
    coverage_path = output / "observation_coverage.csv"
    with coverage_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("entity_type", "feature", "classification", "policy_input", "reason"),
        )
        writer.writeheader()
        writer.writerows(coverage)
    manifest = {
        "version": "typed_interface_manifest_v1",
        "source": source,
        "agent_count": len(interfaces),
        "observation_catalog_count": len(coverage),
        "unclassified_fields": len(unclassified),
        "interfaces": sorted(f"{agent_id}.yaml" for agent_id in interfaces),
    }
    if simulator_bindings is not None:
        bindings_dir = output / "technology_bindings"
        bindings_dir.mkdir(parents=True, exist_ok=True)
        binding_path = bindings_dir / "simulator.yaml"
        with binding_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                dict(simulator_bindings),
                handle,
                sort_keys=False,
                allow_unicode=True,
            )
        manifest["simulator_bindings"] = str(binding_path.relative_to(output))
    (output / "interface_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def generate_for_config(config: Mapping[str, Any]) -> tuple[
    Mapping[str, Mapping[str, Any]], list[Mapping[str, Any]], Mapping[str, Any]
]:
    """Discover one registry from the dataset origin for all of its dynamic episodes."""
    simulator = config["simulator"]
    schema = _resolve_citylearn_schema_input(
        simulator["dataset_path"],
        simulator,
    )
    if not isinstance(schema, Mapping):
        schema = {}
    if schema.get("topology_events"):
        # A late reset has already applied asset commissions and retirements.
        # Register from the origin so augment_dynamic_assets sees each change once.
        start = schema.get("simulation_start_time_step") or 0
        config = {**config, "simulator": {
            **simulator,
            "simulation_start_time_step": start,
            "episode_time_steps": [(start, start + 1)],
        }}
    env = _build_env(config)
    try:
        payload, _ = env.reset()
        specs = env.entity_specs
        interfaces, coverage = generate(specs, payload, schema)
        future_bindings = augment_dynamic_assets(interfaces, schema, specs) if schema else {}
        bindings = generate_simulator_bindings(
            specs, payload, interfaces, future_bindings, schema=schema,
        )
        return interfaces, coverage, bindings
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing generated agent YAMLs in the output directory.",
    )
    args = parser.parse_args()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config = validate_config(raw).to_dict()
    interfaces, coverage, bindings = generate_for_config(config)
    write_generated(
        Path(args.output).expanduser().resolve(),
        interfaces,
        coverage,
        source=str(config["simulator"]["dataset_path"]),
        simulator_bindings=bindings,
        overwrite=args.overwrite,
    )
    print(
        f"generated {len(interfaces)} typed agent interfaces and "
        f"classified {len(coverage)} fields in {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
