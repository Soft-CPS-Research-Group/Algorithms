"""Prepare and replay the typed, single-house boundary of a standalone V2 policy."""

import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from algorithms.export.portable import confined_path, read_json
from algorithms.ti_marl.runtime.bindings import SimulatorBindingMap
from algorithms.ti_marl.runtime.contracts import TypedRuntimeFrame
from algorithms.ti_marl.runtime.forecasts import CHANNELS
from algorithms.ti_marl.runtime.site_policy import TypedSitePolicy, site_compiler_class
from utils.bundle_validator import validate_bundle_contract
from utils.training_provenance import file_digest

CONTRACT = "algorithms.typed_site.v1"
FRAME = TypeAdapter(TypedRuntimeFrame)


class SiteBindings(BaseModel):
    """Keys on the left refer to the trained interface, values to installation channels."""

    model_config = ConfigDict(extra="forbid", strict=True)
    actuators: dict[str, str]
    observations: dict[str, str] = Field(default_factory=dict)
    observation_sources: dict[str, str] = Field(default_factory=dict)
    forecasts: dict[str, str] = Field(default_factory=lambda: {key: key for key in CHANNELS})
    pv_lag_steps: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_names(self):
        if set(self.forecasts) != set(CHANNELS) or not self.actuators:
            raise ValueError("Declare the three forecast channels and all installation actuators")
        for mapping in (self.actuators, self.observations, self.forecasts):
            if len(set(mapping.values())) != len(mapping) or not all(
                k.strip() and v.strip() for k, v in mapping.items()
            ):
                raise ValueError("Installation channel identifiers must be unique and nonempty")
        if any(
            not key.strip() or not value.strip() for key, value in self.observation_sources.items()
        ):
            raise ValueError("Observation source identifiers must be nonempty")
        return self


def prepare_typed(root, destination, source, building, site_id, device, bindings):
    validate_bundle_contract(source, root)
    artifacts = source["agent"]["artifacts"]
    if (
        len(artifacts) != 1
        or artifacts[0]["format"] != "ti_marl_torch"
        or any(
            n["kind"] != "agent" and (n["kind"] != "pipeline" or len(n["children"]) != 1)
            for n in source["execution"]["nodes"]
        )
    ):
        raise ValueError("Expected a standalone typed actor")
    if not site_id.strip() or source["environment"]["building_names"].count(building) != 1:
        raise ValueError("Choose a unique trained building and destination")
    source_sites = {s["building_id"]: s["site_id"] for s in source["provenance"].get("sites", [])}
    bindings = SiteBindings.model_validate(bindings)
    artifact = artifacts[0]
    directory = Path(artifact["path"]).parent
    contract = artifact["config"]["serving_contract"]

    def member(name):
        return confined_path(root, (directory / name).as_posix())

    actor = member(contract["actor"])
    interfaces = [member(name) for name in contract["site_interfaces"]]
    import yaml

    matches = [p for p in interfaces if yaml.safe_load(p.read_text())["agent"]["id"] == building]
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous typed site description")
    if Path(building).name != building or "\\" in building:
        raise ValueError("Invalid building identifier")
    interface_file = f"interfaces/{building}.yaml"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        package = Path(temp) / "bundle"
        (package / "interfaces").mkdir(parents=True)
        # The research checkpoint can contain registry descriptions for every training site.
        # Ship only the constructor, decision settings and tensors used by the standalone V5 site policy.
        import torch

        source_actor = torch.load(actor, map_location="cpu", weights_only=True)
        settings = source_actor["serving_contract"]
        serving = {
            key: settings[key]
            for key in (
                "version",
                "input",
                "requires_community_coordinator",
                "compatibility_signature",
                "training_step_seconds",
                "actor_constructor",
                "decision_settings",
                "metered_export_reserve",
                "reservation_error_kw",
            )
        }
        for key in ("observed_view", "comparison_settings", "adaptive_reservation_error", "evaluation_order_seed"):
            if key in settings:
                serving[key] = settings[key]
        torch.save(
            {
                **{k: source_actor[k] for k in ("format", "method_variant", "actor")},
                "actor_readout": source_actor.get("actor_readout", "standard"),
                "serving_contract": serving,
            },
            package / "actor.pth",
        )
        shutil.copyfile(matches[0], package / interface_file)
        manifest = {
            "manifest_version": 1,
            "contract": CONTRACT,
            "algorithm": {"name": "TI-MARL V5-Choice-Critic"},
            "metadata": {
                "training_building": building,
                "site_id": site_id,
                "training_site_id": source_sites.get(building),
                "source_manifest_sha256": file_digest(root / "artifact_manifest.json"),
                "delivery_files": {
                    name: file_digest(package / name) for name in ("actor.pth", interface_file)
                },
            },
            "agent": {
                "format": "ti_marl_torch",
                "artifacts": [{"path": "actor.pth", "format": "ti_marl_torch", "agent_index": 0}],
            },
            "execution": {
                **({"observed_view": serving["observed_view"]} if "observed_view" in serving else {}),
                "device": device,
                "contract_version": contract["contract_version"],
                "step_seconds": contract["training_step_seconds"],
            },
            "bindings": bindings.model_dump(),
        }
        # Validate actor, registry and mapping even on a CPU-only export host.
        verified = BoundSitePolicy(package, manifest, preparing=True)
        manifest["execution"]["telemetry"] = verified.telemetry
        (package / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        package.rename(destination)
    return destination / "artifact_manifest.json"


class BoundSitePolicy:
    def __init__(self, root, manifest, *, preparing=False):
        if manifest["contract"] != CONTRACT:
            raise ValueError("Expected a TI-MARL typed delivery")
        meta, execution = manifest["metadata"], manifest["execution"]
        self.site, self.agent = meta["site_id"], meta["training_building"]
        if set(meta["delivery_files"]) != {"actor.pth", f"interfaces/{self.agent}.yaml"}:
            raise ValueError("Invalid typed bundle inventory")
        for name, expected in meta["delivery_files"].items():
            if file_digest(confined_path(root, name)) != expected:
                raise ValueError(f"Typed bundle checksum mismatch: {name}")
        self.bindings = SiteBindings.model_validate(manifest["bindings"])
        compiler = site_compiler_class(execution)(
            contract_version=execution["contract_version"],
            typed_interfaces_dir=Path(root) / "interfaces",
        )
        compiler.seconds_per_time_step = execution["step_seconds"]
        interface = compiler.interface_registry.for_agent(self.agent)
        self.inputs = {}
        paths = set()
        for sensor in interface.sensors:
            for obs in sensor.observations:
                paths.add(obs.path)
                key = self.bindings.observations.get(obs.path, obs.path)
                if key in self.inputs:
                    raise ValueError("Duplicate installation meter")
                self.inputs[key] = obs
        if (self.bindings.observations.keys() | self.bindings.observation_sources.keys()) - paths:
            raise ValueError("Unknown trained observation mapping")
        self.telemetry = {
            "observations": {
                key: {
                    "path": obs.path,
                    "source_feature": obs.source_feature,
                    "unit": obs.unit,
                    "required": obs.required,
                }
                for key, obs in self.inputs.items()
            },
            "forecasts": {name: {"required": False} for name in CHANNELS},
            "actuators": {
                a.actuator_id: {
                    "entity_type": a.source_entity_type,
                    "modes": [action.mode for action in a.actions],
                    "action_upper_kw": {
                        action.mode: action.upper_bound
                        for action in a.actions
                        if action.unit == "kW" and action.upper_bound > 0
                    },
                }
                for a in interface.actuators
            },
        }
        if "telemetry" in execution and execution["telemetry"] != self.telemetry:
            raise ValueError("Telemetry contract differs from the resolved trained interface")
        self.outputs = {a.actuator_id: a.source_entity_type for a in interface.actuators}
        if self.outputs.keys() != self.bindings.actuators.keys():
            raise ValueError("Every typed actuator requires one installation equipment ID")
        compiler.adapter.bindings = SimulatorBindingMap(
            {
                "version": "ti_marl_simulator_bindings_v1",
                "agents": {
                    self.agent: {
                        "actuators": {
                            key: {"entity_id": name}
                            for key, name in self.bindings.actuators.items()
                        }
                    }
                },
            }
        )
        if execution["device"] not in ("cpu", "gpu"):
            raise ValueError("Unknown actor execution device")
        self.policy = TypedSitePolicy(
            confined_path(root, "actor.pth"),
            compiler,
            device="cpu" if preparing or execution["device"] == "cpu" else "cuda",
        )

    def checkpoint_before(self, sequence):
        from algorithms.export.entity_history import capture_runtime

        last = self.policy.last
        if last is None or last[0] + 1 != sequence:
            raise ValueError("Checkpoint does not precede the requested interval")
        return {
            "version": 1,
            "site": self.site,
            "last": list(last),
            "runtime": capture_runtime(self.policy, [self.agent]),
        }

    def restore_before(self, sequence, state):
        from algorithms.export.entity_history import restore_runtime

        last_sequence, timestamp = state["last"]
        if (
            self.policy.last is not None
            or state["version"] != 1
            or state["site"] != self.site
            or last_sequence + 1 != sequence
            or state["runtime"]["last_timestamp"] != timestamp
        ):
            raise ValueError("Checkpoint does not match the fresh site policy and interval")
        restore_runtime(self.policy, state["runtime"], [self.agent])
        self.policy.last = (last_sequence, timestamp)

    def decide(self, message):
        if message["site_id"] != self.site:
            raise ValueError("Decision belongs to a different installation")
        clock = message["timestamp_seconds"]
        samples = []
        for name, reading in message["observations"].items():
            obs = self.inputs[name]
            source = self.bindings.observation_sources.get(obs.path)
            if source and reading.get("source_entity_id") != source:
                raise ValueError(f"Unexpected equipment for installation reading: {name}")
            if reading["unit"] != obs.unit or reading["timestamp_seconds"] > clock:
                raise ValueError(f"Invalid unit or future meter reading: {name}")
            if set(reading) - {
                "value",
                "unit",
                "timestamp_seconds",
                "received_at_seconds",
                "shape",
                "availability",
                "quality",
                "fault_mode",
                "provenance",
                "source_entity_type",
                "source_entity_id",
                "source_feature",
                "estimated",
            }:
                raise ValueError(f"Unexpected field in meter reading: {name}")
            sample = dict(
                reading,
                agent_id=self.agent,
                sensor_id=obs.sensor_id,
                channel_id=obs.channel_id,
                observation_id=obs.observation_id,
                age_seconds=clock - reading["timestamp_seconds"],
            )
            if sample.get("shape") is None:
                sample["shape"] = [len(sample["value"])]
            samples.append(sample)
        raw = dict(
            version="typed_runtime_v1",
            frame_id=message["frame_id"],
            timestamp_seconds=clock,
            sequence=message["sequence"],
            topology_version=message["topology_version"],
            registered_agent_ids=[self.agent],
            active_agent_ids=[self.agent],
            samples=samples,
            health_evidence=message["health_evidence"],
            execution_feedback=message["execution_feedback"],
            entities=message["entities"],
            topology_events=message.get("topology_events", []),
            provenance="site_telemetry",
        )
        frame = FRAME.validate_json(json.dumps(raw, allow_nan=False), strict=True)
        if any(
            any(n < 0 for n in s.shape) or math.prod(s.shape) != len(s.value) for s in frame.samples
        ):
            raise ValueError("Observation shape differs from meter values")
        entities = {item.entity_id: item for item in frame.entities}
        if len(entities) != len(frame.entities) or any(
            e.owner_agent_id not in (None, self.agent) for e in frame.entities
        ):
            raise ValueError("Ambiguous or foreign equipment in site frame")
        for actuator, name in self.bindings.actuators.items():
            if (
                name not in entities
                or entities[name].entity_type != self.outputs[actuator]
                or entities[name].owner_agent_id != self.agent
            ):
                raise ValueError(f"Missing or mismatched equipment identity: {name}")
        addressed = set(self.bindings.actuators.values())
        if any(
            e.active and e.entity_type in self.outputs.values() and e.entity_id not in addressed
            for e in frame.entities
        ):
            raise ValueError("An active actuator has no installation binding")
        if len({f.actuator_id for f in frame.execution_feedback}) != len(frame.execution_feedback):
            raise ValueError("Duplicate actuator feedback in decision frame")
        for feedback in frame.execution_feedback:
            if (
                feedback.agent_id != self.agent
                or feedback.timestamp_seconds > clock
                or self.bindings.actuators.get(feedback.actuator_id) != feedback.target_entity_id
            ):
                raise ValueError("Execution feedback mismatches the installation")
        if any(h.agent_id not in (None, self.agent) for h in frame.health_evidence):
            raise ValueError("Health evidence belongs to another site")
        forecasts = message["forecasts"]
        issued = {}
        if forecasts is not None:
            curves = forecasts["channels"]
            if set(curves) - set(self.bindings.forecasts.values()):
                raise ValueError("Unknown forecast channel")
            record = {k: v for k, v in forecasts.items() if k != "channels"}
            if set(record) - {
                "issued_at_seconds",
                "received_at_seconds",
                "valid_from_seconds",
                "interval_seconds",
                "published_price",
                "calibration_error_kw",
                "calibration_end_seconds",
                "passive_export_upper_kw",
                "passive_export_history_end_seconds",
                "programme_meter_envelope",
            }:
                raise ValueError("Unknown forecast metadata")
            record.update(
                {
                    key: curves[name]
                    for key, name in self.bindings.forecasts.items()
                    if name in curves
                }
            )
            issued[self.agent] = record
        passive = message.get("decision_background_kw")
        commands = self.policy.propose(
            frame, issued_forecasts=issued, pv_lag_steps=self.bindings.pv_lag_steps,
            decision_background_kw={self.agent: passive} if passive is not None else None,
        )
        return [
            dict(asdict(command), equipment_id=self.bindings.actuators[command.actuator_id])
            for command in commands
        ]


def main():
    """One clean state per replay; write only the outcome to the designated file."""
    import sys

    root, output = map(Path, sys.argv[1:])
    policy = BoundSitePolicy(root, read_json(root / "artifact_manifest.json"))
    from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable

    results = []
    for index, message in enumerate(json.load(sys.stdin)):
        try:
            results.append(policy.decide(message))
        except (ValueError, KeyError, TypeError, ReservationUnavailable) as exc:
            output.write_text(json.dumps({"frame": index, "input_error": str(exc)[:500]}))
            return
    output.write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
