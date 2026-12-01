"""Prepared site commands from a frozen local or community comparator."""

import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from algorithms.configuration.common import ActionConversion, converted_action
from algorithms.export.entity_policy import EntityPolicy
from algorithms.export.local_entity import (
    LOCAL,
    bind_frame,
    input_tables,
    project_frame,
    project_policy,
)
from algorithms.export.portable import confined_path, decode, read_json
from algorithms.runtime.atomic import atomic_json
from utils.training_provenance import file_digest

CONTRACT = "algorithms.entity_site.v1"


def prepare_entity(root, destination, source, building, site, device, equipment, conversions):
    from algorithms.export.site_delivery import _actions

    entries = source["agent"]["artifacts"]
    if len(entries) != 1 or device != "cpu":
        raise ValueError("An entity delivery requires one standalone CPU controller")
    index = source["environment"]["building_names"].index(building)
    actions = _actions(source["environment"], index)
    if (
        not actions
        or set(equipment or {}) != set(actions)
        or not all(isinstance(value, str) and value.strip() for value in equipment.values())
        or len(set(equipment.values())) != len(actions)
    ):
        raise ValueError("Bind each output to a distinct installation device")
    if set(conversions or {}) - set(actions):
        raise ValueError("Unknown output conversion")
    conversions = {
        key: ActionConversion.model_validate(value).model_dump(exclude_none=True)
        for key, value in (conversions or {}).items()
    }
    item = entries[0]
    directory = Path(item["path"]).parent
    bounds = source["environment"]["action_bounds"][index]
    bounds = decode(bounds[0] if isinstance(bounds, list) else bounds)
    if not all(math.isfinite(v) for key in ("high", "low") for v in bounds[key]):
        raise ValueError("Equipment commands require finite physical bounds")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        package = Path(temp) / "delivery"
        package.mkdir()
        local = source["algorithm"]["name"] in LOCAL
        local_interface = f"interfaces/{building}.yaml"
        if local and Path(building).name != building:
            raise ValueError("Invalid training building identity")

        for path in [item["path"], *item["config"]["auxiliary_paths"]]:
            name = Path(path).relative_to(directory).as_posix()
            if local and name.startswith("interfaces/") and name != local_interface:
                continue
            target = package / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(confined_path(root, path), target)

        data = read_json(package / "entity-policy.json")
        node = next(n for n in source["execution"]["nodes"] if n["id"] == item["node_id"])
        samples = read_json(confined_path(root, node["references"]))["samples"]
        if not samples:
            raise ValueError("An entity delivery needs final-evaluation references")
        reference = decode(samples[0]["entity_frame"])
        if local:
            attach, original_specs, raw_indices = project_policy(
                package, data, building, index, reference
            )
        else:
            attach = decode(data["attachment"])
        files = {
            path.relative_to(package).as_posix(): file_digest(path)
            for path in package.rglob("*")
            if path.is_file()
        }
        manifest = {
            "manifest_version": 1,
            "contract": CONTRACT,
            "algorithm": {"name": data["algorithm"]},
            "agent": {
                "format": "algorithms_entity_policy",
                "artifacts": [
                    {
                        "agent_index": 0,
                        "format": "algorithms_entity_policy",
                        "path": "entity-policy.json",
                    }
                ],
            },
            "metadata": {
                "source_manifest_sha256": file_digest(root / "artifact_manifest.json"),
                "training_building": building,
                "site_id": site,
                "training_site_id": next(
                    (
                        row.get("site_id")
                        for row in source["provenance"].get("sites", [])
                        if row["building_id"] == building
                    ),
                    None,
                ),
                "equipment_by_action": equipment,
                "delivery_files": files,
            },
            "execution": {
                "device": device,
                "step_seconds": attach["metadata"]["seconds_per_time_step"],
                "initial_step": data["initial_step"],
                "topology_version": data["initial_topology_version"],
                "entity_frame_fields": ["episode_start_time_step", "payload"]
                + (["issued", "appliance_tables"] if data["algorithm"] == "LocalMPC" else []),
                "after_first_frame": ["previous_feedback"] if data["algorithm"] == "GNNDT" else [],
                "buildings": attach["metadata"]["building_names"],
                "raw_observation_names": attach["observation_names"],
                "action_names": actions,
                "action_bounds": bounds,
                "action_conversions": conversions,
                "action_policy": source.get("action_policy", "clip"),
            },
        }
        specs = attach["metadata"]["entity_specs"]
        payload = reference["payload"]
        execution = manifest["execution"]
        execution["entity_relations"] = list(payload["edges"])
        if specs.get("runtime_status_contract", {}).get("emits_health_state") is True:
            execution["requires_runtime_status"] = True
        if data["algorithm"] == "LocalMPC":
            execution["forecast_candidate"] = data["settings"]["forecast_candidate"]
        execution["episode_start_time_step"] = reference["episode_start_time_step"]
        execution["spec_version"] = payload["meta"].get("spec_version", specs.get("version"))
        execution["entity_tables"] = (
            input_tables(specs)
            if local
            else {
                kind: {k: table[k] for k in ("ids", "features")}
                for kind, table in specs["tables"].items()
            }
        )
        if local:
            execution["entity_scope"] = "local"
            execution["ev_row_ids"] = "payload.meta.local_ev_ids"
        atomic_json(package / "artifact_manifest.json", manifest)
        if local:
            from algorithms.export.verification import _compare

            delivery = EntityDelivery(package)
            tolerances = source["deployment"]["verification_tolerances"]
            report = {"maximum_absolute_error": 0.0, "samples": len(samples)}
            for sample in samples:
                raw = np.asarray(decode(sample["observations"])[index])
                frame = project_frame(decode(sample["entity_frame"]), original_specs, building)
                actual = delivery.predict(
                    {
                        "site_id": site,
                        "sequence": frame["payload"]["meta"]["time_step"],
                        "observations": {
                            building: dict(
                                zip(attach["observation_names"][0], raw[raw_indices], strict=True)
                            )
                        },
                        "entity_frame": frame,
                    }
                )
                expected = np.clip(
                    np.asarray(
                        decode(sample.get("submitted_actions", sample["output"]))[index],
                        dtype=float,
                    ),
                    bounds["low"],
                    bounds["high"],
                )
                for i, action in enumerate(actions):
                    if conversion := conversions.get(action):
                        expected[i] = converted_action(expected[i], conversion)
                _compare(
                    [c["value"] for c in actual],
                    expected,
                    report,
                    tolerances["atol"],
                    tolerances["rtol"],
                )
            manifest["execution"]["site_verification"] = report
            atomic_json(package / "artifact_manifest.json", manifest)
        package.rename(destination)
    return destination / "artifact_manifest.json"


class EntityDelivery:
    def __init__(self, root):
        root = Path(root)
        manifest = read_json(confined_path(root, "artifact_manifest.json"))
        if manifest["contract"] != CONTRACT:
            raise ValueError("Expected an entity site delivery")
        meta, settings = manifest["metadata"], manifest["execution"]
        members = set()
        for path in root.rglob("*"):
            if path.is_symlink():
                raise ValueError("Symlink in entity delivery")
            if path.is_file() and path != root / "artifact_manifest.json":
                members.add(path.relative_to(root).as_posix())
        if members != set(meta["delivery_files"]):
            raise ValueError("Entity delivery has unsealed or missing files")
        for path, digest in meta["delivery_files"].items():
            if file_digest(confined_path(root, path)) != digest:
                raise ValueError("Comparator files changed")
        policy = EntityPolicy(confined_path(root, "entity-policy.json"))
        if settings["buildings"] != policy.names:
            raise ValueError("Wrong comparator inventory")
        index = policy.names.index(meta["training_building"])
        self.policy, self.meta, self.settings, self.index = policy, meta, settings, index

    def predict(self, frame):
        policy, meta, settings, index = self.policy, self.meta, self.settings, self.index
        if frame["site_id"] != meta["site_id"]:
            raise ValueError("Frame belongs to a different installation")
        obs = frame["observations"]
        if set(obs) != set(policy.names):
            raise ValueError("The complete trained observation layout is required")
        rows = []
        for building, names in zip(policy.names, settings["raw_observation_names"], strict=True):
            if set(obs[building]) != set(names) or len(names) != len(set(names)):
                raise ValueError("Observation channels differ from the bound layout")
            rows.append([obs[building][name] for name in names])
        decision = decode(frame["entity_frame"])
        if decision["payload"]["meta"]["time_step"] != frame["sequence"]:
            raise ValueError("Entity time step differs from the submitted interval")
        if settings.get("entity_scope") == "local":
            decision = bind_frame(policy, decision)
        row = np.asarray(policy.predict(rows, decision)[index], dtype=float)
        limits = settings["action_bounds"]
        if row.shape != (len(settings["action_names"]),) or not np.isfinite(row).all():
            raise ValueError("Malformed equipment commands")
        clipped = np.clip(row, limits["low"], limits["high"])
        if settings["action_policy"] == "reject" and not np.array_equal(row, clipped):
            raise ValueError("Comparator exceeded the declared action bounds")
        commands = []
        for action, value in zip(settings["action_names"], clipped, strict=True):
            conversion = settings["action_conversions"].get(action)
            if conversion:
                value = converted_action(value, conversion)
            if not math.isfinite(value):
                raise ValueError("Equipment command conversion exceeded numerical range")
            commands.append(
                {
                    "equipment_id": meta["equipment_by_action"][action],
                    "action": action,
                    "value": float(value),
                    "unit": conversion["target_unit"] if conversion else "model_unit",
                }
            )
        return commands


def replay(root, frames):
    delivery = EntityDelivery(root)
    return [delivery.predict(frame) for frame in frames]


if __name__ == "__main__":
    atomic_json(Path(sys.argv[2]), replay(Path(sys.argv[1]), json.load(sys.stdin)))
