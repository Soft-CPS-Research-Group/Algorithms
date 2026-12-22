"""Portable deterministic Chapter 7 controllers on the SoftCPS entity decision boundary."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from algorithms.export.portable import confined_path, decode, encode, read_json
from algorithms.export.support import ENTITY_LEARNED as LEARNED
from algorithms.export.support import ENTITY_POLICIES as SUPPORTED
from algorithms.registry import agent_spec, import_symbol
from algorithms.runtime.atomic import atomic_json
from algorithms.ti_marl.runtime.issued_forecasts import (
    DeliveryWindow,
    JoinedForecast,
    LiveForecasts,
    select_deliveries,
)

FORMAT = "algorithms_entity_policy"
CONTRACT = "algorithms.entity_decision.v1"


def runtime_digest():
    """Fingerprint the compiler, numerical policies and solver adapter in the installed wheel."""
    import hashlib

    digest = hashlib.sha256()
    package = Path(__file__).resolve().parents[1]
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def pack_deliveries(records):
    """Retain the original grids and receive times needed to rebuild a joined decision."""
    packed = {}
    for site, record in records.items():
        primary = record.primary if isinstance(record, JoinedForecast) else record
        revisions = (
            [row for row in record.contributors if row is not primary]
            if isinstance(record, JoinedForecast) else []
        )
        packed[site] = {**primary, "received_revisions": revisions}
    return packed


def restore_deliveries(now, records):
    windows = {}
    for site, record in records.items():
        primary = dict(record)
        revisions = primary.pop("received_revisions", [])
        candidates = []
        for source in (primary, *revisions):
            if source.get("site") != site:
                raise ValueError("Forecast belongs to a different site")
            window = DeliveryWindow.from_record(source)
            if window.issue > now or window.receipt > now:
                raise ValueError("Forecast was unavailable at this decision")
            candidates.append((window, source))
        # The selector resolves equal issue/receipt pairs in reverse insertion order.
        windows[site] = list(reversed(candidates))
    return select_deliveries(now, None, windows)


class ServingDeliveries(LiveForecasts):
    def at(self, now, archive, incoming):
        if any("received_revisions" in row for row in incoming.values()):
            return restore_deliveries(now, incoming)
        return super().at(now, None, incoming)


def capture_frame(unit, payload, info):
    """Include only forecasts that had arrived on the original decision clock."""
    meta = dict(payload["meta"])
    start = (info or {}).get("episode_start_time_step", 0)
    now = (start + meta["time_step"]) * unit.forecasts.step_seconds
    if unit.archive_only:
        meta.pop("algorithms_forecast_disturbances", None)
        meta.pop("algorithms_day_ahead_tariff", None)
    live = {} if unit.archive_only else meta.get("ti_marl_forecasts", {})
    selected = deepcopy(unit.forecasts.live).at(now, unit.archive, live)
    meta["ti_marl_forecasts"] = pack_deliveries(selected)
    frame = {"payload": {**payload, "meta": meta}, "episode_start_time_step": start}
    if unit.agent_name == "PASPO" and unit.settings.coordinator_condition != "neutral":
        frame["issued"] = pack_deliveries(unit.archive.at(now))
    if unit.agent_name == "GNNDT" and meta["time_step"] > 0:
        feedback = getattr(unit, "info", None) or {}
        frame["previous_feedback"] = {
            k: feedback[k]
            for k in ("entity_action_execution", "reward_components", "thesis_reward_terms")
            if k in feedback
        }
    return encode(frame)


def export_interfaces(unit, directory):
    interfaces = directory / "interfaces"
    interfaces.mkdir(exist_ok=True)
    for path in unit.compiler.interface_registry.directory.glob("*.yaml"):
        if not path.name.endswith(".resolved.yaml"):
            (interfaces / path.name).write_bytes(path.read_bytes())
    atomic_json(directory / "bindings.json", unit.compiler.simulator_bindings.payload)
    return [
        "bindings.json",
        *sorted(p.relative_to(directory).as_posix() for p in interfaces.iterdir()),
    ]


def export_weights(unit, directory, native):
    if unit.agent_name not in LEARNED:
        return None
    if unit.agent_name == "GNNDT":
        # Its existing checkpoint contains the network and return-conditioning state.
        return native["artifacts"][0]["path"]
    if unit.agent_name == "MAPPOLagrangian":
        state = unit.actor.state_dict()
    elif unit.agent_name == "PASPO":
        state = {
            "slots": unit.slots, "modes": unit.modes, "site": unit.site,
            "fitted_slots": sorted(unit.fitted_slots), "network": unit.network.state_dict(),
        }
    else:
        state = {
            "family": unit.family,
            "acting_settings": unit.acting_settings(),
            "layout": unit.layout.signature,
            "model": unit.network.state_dict(),
        }
        if getattr(unit, "actors_only", False):
            state["checkpoint_mode"] = "inference"
        if unit.family == "MAT":
            state["actor_architecture"] = "site_encoder_causal_decoder"
    torch.save(state, directory / "serving.pth")
    return "serving.pth"


def restore_weights(unit, name, path):
    if name == "GNNDT":
        unit.load_checkpoint(path)
        return
    state = torch.load(path, weights_only=True, map_location="cpu")
    if name == "MAPPOLagrangian":
        unit.actor.load_state_dict(state)
    elif name == "PASPO":
        if state["slots"] != unit.slots or state["modes"] != unit.modes or state["site"] != unit.site:
            raise ValueError("PASPO actuator layout differs from training")
        unit.fitted_slots = set(state["fitted_slots"])
        unit.network.load_state_dict(state["network"])
    else:
        unit.load_serving_weights(state)


def export(unit, directory, native, seed):
    directory = Path(directory)
    settings = unit.settings.model_dump()
    mpc = unit.agent_name == "LocalMPC"
    for key in ("typed_interfaces_dir", "simulator_bindings_path", "issued_forecasts_path"):
        settings.pop(key, None)
    if unit.agent_name in ("PASPO", "GNNDT"):
        settings["phase"] = "evaluate"
        for key in ("samples_path", "archive_sources_path", "archive_path", "validation_archive_path", "teacher_solver"):
            if key in settings:
                settings[key] = None
    attach = {**unit._attachment, "metadata": dict(unit._attachment["metadata"])}
    metadata = attach["metadata"]
    metadata.pop("confirmation_forecasts_path", None)
    metadata.pop("community_episode", None)
    for key in ("observation_space", "action_space"):
        attach[key] = [
            {"low": getattr(space, "low", []), "high": getattr(space, "high", [])}
            for space in attach[key]
        ]
    if mpc:
        settings.pop("mpc_window_inputs_path", None)
        from algorithms.comparators.mpc_inventory import current_declarations

        equipment = dict(unit.forecast.schema)
        changes = attach["metadata"].pop("applied_topology_changes", ())
        equipment["buildings"] = current_declarations(equipment, changes)
        atomic_json(
            directory / "equipment.json",
            {
                k: v
                for k, v in equipment.items()
                if k
                in {
                    "seconds_per_time_step",
                    "electric_vehicles_def",
                    "random_seed",
                    "buildings",
                    "robustness",
                }
            },
        )
        auxiliary = ["equipment.json"]
    else:
        auxiliary = export_interfaces(unit, directory)

    inventories = {}
    for field in ("fallback", "rb", "rule"):
        policy = getattr(unit, field, None)
        if policy is not None:
            inventories[field] = {
                "data": policy._dataset_info,
                "missing": policy._missing_observation_value,
            }
    checkpoint = export_weights(unit, directory, native)
    initial_meta = unit._export_references[0]["entity_frame"]["payload"]["meta"]
    data = {
        "contract": CONTRACT,
        "runtime_sha256": runtime_digest(),
        "algorithm": unit.agent_name,
        "seed": seed,
        "settings": settings,
        "initial_step": initial_meta["time_step"],
        "initial_topology_version": initial_meta.get("topology_version"),
        "attachment": encode(attach),
        "inventories": encode(inventories),
        "checkpoint": checkpoint,
    }
    if mpc:
        data["calendar_origin"] = unit.calendar_origin
        data["forecast_lengths"] = unit.boundary.lengths
    else:
        data["context_history"] = unit._export_context_history
    if unit.agent_name == "GNNDT":
        data["gnn_history"] = unit._export_gnn_history
    atomic_json(directory / "entity-policy.json", data)
    return {
        "format": FORMAT,
        "artifacts": [
            {
                "agent_index": 0,
                "format": FORMAT,
                "path": "entity-policy.json",
                "config": {
                    "scope": "joint",
                    "input_contract": CONTRACT,
                    "auxiliary_paths": [*auxiliary, *([checkpoint] if checkpoint else [])],
                },
            }
        ],
    }


class EntityPolicy:
    def __init__(self, path):
        data = read_json(path)
        root = Path(path).parent
        name = data["algorithm"]
        if data["contract"] != CONTRACT or name not in SUPPORTED | {"LocalMPC"}:
            raise ValueError("Unsupported entity controller")
        if data["runtime_sha256"] != runtime_digest():
            raise ValueError("Install the Algorithms wheel used to export this comparator")
        self.initial_step = data["initial_step"]
        self.topology_version = data["initial_topology_version"]
        if name == "LocalMPC":
            self._init_mpc(root, data)
            return
        settings = {
            **data["settings"],
            "typed_interfaces_dir": str(root / "interfaces"),
            "simulator_bindings_path": str(confined_path(root, "bindings.json")),
            "issued_forecasts_path": None,
        }
        if name in ("GNNDT", "PASPO") and settings["phase"] != "evaluate":
            raise ValueError("The serving runtime accepts evaluation policies only")
        attach = decode(data["attachment"])
        for key in ("observation_space", "action_space"):
            attach[key] = [SimpleNamespace(**box) for box in attach[key]]
        cfg = {
            "algorithm": {"name": name, "hyperparameters": settings},
            "job": {"profile": "evaluate"},
            "training": {"seed": data["seed"], "episodes": 0},
            "simulator": {"topology_mode": attach["metadata"]["topology_mode"], "building_ids": attach["metadata"]["building_names"]},
        }
        self.unit = import_symbol(agent_spec(name).implementation)(cfg)
        self.unit.agent_name = name
        for field, inventory in decode(data["inventories"]).items():
            if field not in ("fallback", "rb", "rule"):
                raise ValueError("Unknown rule inventory")
            policy = getattr(self.unit, field)
            policy._dataset_info = inventory["data"]
            policy._missing_observation_value = inventory["missing"]
        self.unit.attach_environment(**attach)
        if name in LEARNED:
            restore_weights(self.unit, name, confined_path(root, data["checkpoint"]))
        self.unit.eval()
        self.unit.on_episode_start(episode=0, training=False)
        self.unit.forecasts.live = ServingDeliveries()
        if name == "PASPO" and self.unit.settings.coordinator_condition != "neutral":
            self.unit.archive = FrameForecast()
        self.names = attach["metadata"]["building_names"]
        if "context_history" in data:
            from algorithms.export.entity_history import restore

            restore(self.unit, data["context_history"], self.names)
        elif self.initial_step:
            raise ValueError("Missing causal meter history for a mid-episode export")
        if name == "GNNDT":
            if "gnn_history" in data:
                self.unit.restore_serving_history(data["gnn_history"], self.names)
            elif self.initial_step:
                raise ValueError("Missing GNN-DT history for a mid-episode export")
        self.widths = [len(row) for row in attach["observation_names"]]
        self.last = None

    def _init_mpc(self, root, data):
        from algorithms.comparators.local_mpc import LocalMPC
        from algorithms.configuration.comparators import LocalMPCSettings

        settings = LocalMPCSettings.model_validate(
            {**data["settings"], "issued_forecasts_path": "frame"}
        )
        if settings.demand_and_solar != "issued":
            raise ValueError("Perfect information MPC is offline only")
        schema = confined_path(root, "equipment.json")
        config = {
            "algorithm": {"hyperparameters": settings.model_dump()},
            "simulator": {"dataset_path": str(schema), "simulation_end_time_step": 96},
        }
        forecast = SimpleNamespace(
            schema=read_json(schema), schema_path=schema, timestep_hours=0.25
        )
        self.unit = unit = LocalMPC(config, forecast=forecast, archive=FrameForecast(), serving_lengths=data["forecast_lengths"])
        unit.calendar_origin = data["calendar_origin"]
        unit.agent_name = "LocalMPC"
        attach = decode(data["attachment"])
        for key in ("observation_space", "action_space"):
            attach[key] = [
                SimpleNamespace(**{k: np.asarray(v) for k, v in box.items()}) for box in attach[key]
            ]
        unit.attach_environment(**attach)
        unit.on_episode_start(episode=0, training=False)
        self.names = attach["metadata"]["building_names"]
        self.widths = [len(row) for row in attach["observation_names"]]
        self.last = None

    @torch.no_grad()
    def predict(self, rows, frame):
        if not isinstance(frame, dict):
            raise ValueError("Expected an entity decision frame")
        if list(map(len, rows)) != self.widths:
            raise ValueError("Raw observations differ from the bound inventory")
        payload = frame["payload"]
        if payload["meta"].get("topology_version") != self.topology_version:
            raise ValueError("Topology changed since the site inventory was bound")
        step = payload["meta"]["time_step"]
        start = frame["episode_start_time_step"]
        if type(step) is not int or type(start) is not int or min(step, start) < 0:
            raise ValueError("Invalid decision clock")
        if self.last is None and step != self.initial_step:
            raise ValueError(f"Start from the exported state at interval {self.initial_step}")
        if self.last is not None and (start, step - 1) != self.last:
            raise ValueError("Entity decisions require consecutive physical intervals")
        if self.unit.agent_name == "GNNDT" and self.last is not None:
            self.unit.info = frame["previous_feedback"]
            self.unit.observe_transition(actions=self.unit.requested)
        if isinstance(self.unit.archive, FrameForecast):
            self.unit.archive.set((start + step) * 900, frame["issued"])
        if self.unit.agent_name == "LocalMPC":
            for site in self.unit.order:
                self.unit.sites[site].serving_tables = frame["appliance_tables"][site]
            self.unit.set_episode_context(episode_step=step)
        self.unit.set_entity_observation_context(
            observation_payload=payload, info={"episode_start_time_step": start}
        )
        result = self.unit.predict([np.asarray(row) for row in rows], deterministic=True)
        self.last = (start, step)
        return result


class FrameForecast:
    def set(self, now, issued):
        self.now, self.records = now, restore_deliveries(now, issued)

    def at(self, now):
        if now != self.now:
            raise ValueError("Forecast belongs to a different decision")
        return self.records
