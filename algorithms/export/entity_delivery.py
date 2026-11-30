"""Site-selected commands from a frozen comparator using the full bound decision inventory."""

import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from algorithms.configuration.common import ActionConversion
from algorithms.export.entity_policy import EntityPolicy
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
        key: ActionConversion.model_validate(value).model_dump()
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
        files = {}
        for path in [item["path"], *item["config"]["auxiliary_paths"]]:
            name = Path(path).relative_to(directory).as_posix()
            target = package / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(confined_path(root, path), target)
            files[name] = file_digest(target)
        data = read_json(package / "entity-policy.json")
        attach = decode(data["attachment"])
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
        atomic_json(package / "artifact_manifest.json", manifest)
        package.rename(destination)
    return destination / "artifact_manifest.json"


def replay(root, frames):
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
    result = []
    for frame in frames:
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
                value *= conversion["positive_scale" if value >= 0 else "negative_scale"]
            commands.append(
                {
                    "equipment_id": meta["equipment_by_action"][action],
                    "action": action,
                    "value": float(value),
                }
            )
        result.append(commands)
    return result


if __name__ == "__main__":
    atomic_json(Path(sys.argv[2]), replay(Path(sys.argv[1]), json.load(sys.stdin)))
