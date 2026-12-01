"""Prepare one named site's Inference delivery from a sealed Algorithms export."""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from algorithms.export.portable import confined_path, decode, read_json
from utils.training_provenance import file_digest


def _actions(env, index):
    by_site = env.get("action_names_by_agent")
    if isinstance(by_site, dict):
        return by_site[str(index)]
    return by_site[index] if by_site else env["action_names"]


def _rows(env, kind):
    # These are model-boundary coordinates. An encoded channel must already
    # contain the value produced by the corresponding training preprocessor.
    names = env.get(f"{kind}_observation_names") or env["observation_names"]
    return [
        [f"{kind}/{quote(site, safe='')}/{quote(name, safe='')}" for name in row]
        for site, row in zip(env["building_names"], names, strict=True)
    ]


LOCAL_RULES = {
    "NormalPolicy",
    "NormalTargetPolicy",
    "NormalNoBatteryPolicy",
    "RBCBasicPolicy",
    "Smart",
    "RBCSmartLocalPolicy",
}


def local_rule_node(source):
    nodes = source["execution"]["nodes"]
    if (
        len(nodes) == 1
        and nodes[0]["kind"] == "agent"
        and nodes[0]["format"] == "algorithms_policy"
        and nodes[0]["algorithm"] in LOCAL_RULES
    ):
        return nodes[0]
    return None


def site_layout(source, index):
    env = source["environment"]
    leaves = [n for n in source["execution"]["nodes"] if n["kind"] == "agent"]
    from algorithms.export.support import COORDINATORS

    views = sorted(
        {n["input"] for n in leaves}
        | ({"raw"} if any(n["algorithm"] in COORDINATORS for n in leaves) else set())
    )
    if not set(views) <= {"raw", "encoded"}:
        raise ValueError("A vector delivery needs declared raw or encoded policy inputs")
    layout = {kind: _rows(env, kind) for kind in views}
    if local_rule_node(source):
        layout = {kind: [rows[index]] for kind, rows in layout.items()}
    names = [name for rows in layout.values() for row in rows for name in row]
    if not names or len(names) != len(set(names)):
        raise ValueError("Training observation names must identify unique coordinates")
    actions = _actions(env, index)
    if not actions or len(actions) != len(set(actions)):
        raise ValueError("Training action names must identify unique outputs")
    return layout, names, actions


def produces_actions(source):
    nodes = {node["id"]: node for node in source["execution"]["nodes"]}
    node = nodes[source["execution"]["root"]]
    while node["kind"] == "pipeline":
        node = nodes[node["children"][-1]]
    if node["kind"] == "ensemble":
        return all(nodes[k].get("output_signal") == "actions" for k in node["children"])
    return node.get("output_signal") == "actions"


def _native_artifact(source, index):
    nodes = {n["id"]: n for n in source["execution"]["nodes"]}
    node = nodes[source["execution"]["root"]]
    while node["kind"] == "pipeline" and len(node["children"]) == 1:
        node = nodes[node["children"][0]]
    position = index
    if node["kind"] == "ensemble":
        if index >= len(node["children"]):
            return None
        node = nodes[node["children"][index]]
        position = 0
    if node["kind"] != "agent" or node.get("input_signal") != "none":
        return None
    entries = [a for a in source["agent"]["artifacts"] if a["node_id"] == node["id"]]
    if node["algorithm"] in {"BCAgent", "IQLAgent"} and node["format"] == "algorithms_policy":
        if len(entries) != 1:
            return None
        wrapper = entries[0]
        config = wrapper.get("config") or {}
        target = (Path(wrapper["path"]).parent / "target.onnx").as_posix()
        if config.get("target_actor_index") == position and target in config.get(
            "auxiliary_paths", ()
        ):
            return node, {**wrapper, "format": "onnx", "path": target, "agent_index": position}
        return None
    if node["format"] != "onnx":
        return None
    if len(entries) <= position:
        return None
    artifact = entries[position]
    cfg = artifact.get("config") or {}
    if (
        cfg.get("scope") == "joint"
        or cfg.get("input_adapter")
        or artifact["agent_index"] != position
    ):
        return None
    return node, artifact


def _sample_rows(sample, kind):
    value = sample.get(f"{kind}_observations")
    return decode(sample["observations"] if value is None else value)


def _verify_widths(root, source, layout, index):
    nodes = {n["id"]: n for n in source["execution"]["nodes"]}
    samples = read_json(confined_path(root, nodes[source["execution"]["root"]]["references"]))[
        "samples"
    ]
    for sample in samples:
        if sample.get("context") is not None:
            raise ValueError("External policy context needs a declared installation binding")
        for kind, groups in layout.items():
            rows = _sample_rows(sample, kind)
            if local_rule_node(source):
                rows = [rows[index]]
            if list(map(len, rows)) != list(map(len, groups)):
                raise ValueError(f"{kind} input names differ from recorded policy widths")
    return samples


def prepare(
    root,
    destination,
    building,
    site_id,
    *,
    device="cpu",
    action_conversions=None,
    typed_bindings=None,
    equipment_by_action=None,
    recorded_reference=False,
):
    from algorithms.export.consumer import verify_bundle
    from algorithms.export.verification import onnx_session

    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists() or root in destination.parents:
        raise ValueError("Use a new destination outside the sealed source bundle")
    source_path = confined_path(root, "artifact_manifest.json")
    source = read_json(source_path)
    if recorded_reference:
        from algorithms.export.recorded import project

        if (
            not site_id.strip()
            or device != "cpu"
            or (
                typed_bindings is not None
                or equipment_by_action is not None
                or bool(action_conversions)
            )
        ):
            raise ValueError(
                "A historical reference has a site, source units and an offline CPU reader"
            )
        if any(
            s["building_id"] == building and s.get("site_id") not in (None, site_id)
            for s in source["provenance"].get("sites", [])
        ):
            raise ValueError("Destination differs from the recorded platform site")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temp:
            package = Path(temp) / "delivery"
            package.mkdir()
            project(root, package, source, building, site_id)
            package.rename(destination)
        return destination / "artifact_manifest.json"
    if typed_bindings is not None:
        from algorithms.ti_marl.runtime.site_delivery import prepare_typed

        if action_conversions or equipment_by_action is not None:
            raise ValueError("Typed commands already carry physical units")
        return prepare_typed(root, destination, source, building, site_id, device, typed_bindings)
    if source.get("contract") != "algorithms.bundle.v2" or not source["deployment"]["eligible"]:
        raise ValueError(
            f"Requires a verified Algorithms bundle: {source.get('deployment', {}).get('reasons')}"
        )
    if not produces_actions(source):
        raise ValueError("A coordinator signal needs a downstream equipment controller")
    verify_bundle(root)
    env = source["environment"]
    sites = env["building_names"]
    if not site_id or sites.count(building) != 1:
        raise ValueError("Choose a unique exported building and an installation site ID")
    index = sites.index(building)
    # Never retarget a frozen, mapped training site silently.
    for mapping in source.get("provenance", {}).get("sites", []):
        if mapping.get("building_id") == building and mapping.get("site_id") not in (None, site_id):
            raise ValueError("Destination differs from the recorded platform site")
    if any(item["format"] == "algorithms_entity_policy" for item in source["agent"]["artifacts"]):
        from algorithms.export.entity_delivery import prepare_entity

        return prepare_entity(
            root,
            destination,
            source,
            building,
            site_id,
            device,
            equipment_by_action,
            action_conversions,
        )
    layout, names, actions = site_layout(source, index)
    samples = _verify_widths(root, source, layout, index)
    bound = env["action_bounds"][index]
    bound = decode(bound[0] if isinstance(bound, list) else bound)
    if any(len(bound[k]) != len(actions) for k in ("low", "high")) or not all(
        math.isfinite(lo) and math.isfinite(hi) and lo <= hi
        for lo, hi in zip(bound["low"], bound["high"])
    ):
        raise ValueError("Inference needs declared finite action bounds")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        package = Path(temp) / "delivery"
        package.mkdir()
        native = _native_artifact(source, index)
        encoders = None
        if native:
            node, item = native
            path = confined_path(root, item["path"])
            import numpy as np
            import onnx

            model = onnx.load(path, load_external_data=True)
            onnx.external_data_helper.convert_model_from_external_data(model)
            onnx.save(model, package / "model.onnx")
            session, _ = onnx_session(package / "model.onnx")
            names = layout[node["input"]][index]
            raw_names = (env.get("raw_observation_names") or env["observation_names"])[index]
            declared = env["encoders"][index]
            raw_boundary = node["input"] == "raw"
            use_encoders = (
                not raw_boundary
                and env["observation_names"][index] == raw_names
                and len(raw_names) == len(declared)
                and (
                    all(s.get("raw_observations") is not None for s in samples)
                    or all(e["type"] == "NoNormalization" for e in declared)
                )
            )
            if raw_boundary or use_encoders:
                names = raw_names
                encoders = None if raw_boundary else declared
            references = []
            for sample in samples:
                vector = np.asarray(_sample_rows(sample, node["input"])[index], dtype=np.float32)
                actual = session.run(None, {session.get_inputs()[0].name: vector[None]})
                if len(actual) != 1 or actual[0].shape != (1, len(actions)):
                    raise ValueError("Native site backend needs a single action row")
                expected = decode(sample.get("submitted_actions", sample["output"]))[index]
                clipped = np.clip(actual[0][0], bound["low"], bound["high"])
                if not np.allclose(clipped, expected, rtol=1e-4, atol=1e-5):
                    raise ValueError("Site projection differs from exported actions")
                exposed = _sample_rows(sample, "raw")[index] if use_encoders else vector
                references.append(
                    {"inputs": list(map(float, exposed)), "actions": list(map(float, expected))}
                )
            (package / "parity.json").write_text(json.dumps(references, allow_nan=False))
            runtime, filename = "onnx", "model.onnx"
            cfg = {
                "execution_device": device,
                "action_policy": source.get("action_policy", "clip"),
                "parity_path": "parity.json",
            }
        else:
            if device != "cpu":
                raise ValueError("The composition and executable-rule backend uses CPU")
            runtime, filename = "algorithms_bundle", "source/artifact_manifest.json"
            for name in [*source["files"], "artifact_manifest.json"]:
                target = package / "source" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(confined_path(root, name), target)
            names = ["episode_step", *names]
            cfg = {"building": building}
        from algorithms.configuration.common import ActionConversion, converted_action

        conversions = {
            name: ActionConversion.model_validate(value).model_dump(exclude_none=True)
            for name, value in (action_conversions or {}).items()
        }
        if set(conversions) - set(actions):
            raise ValueError("An output conversion refers to an unknown trained action")
        if equipment_by_action is not None and (
            not isinstance(equipment_by_action, dict)
            or set(equipment_by_action) != set(actions)
            or not all(isinstance(v, str) and v.strip() for v in equipment_by_action.values())
            or len(set(equipment_by_action.values())) != len(actions)
        ):
            raise ValueError("Each action needs one distinct destination equipment ID")
        physical_bounds = {
            key: [
                converted_action(v, conversions[name]) if name in conversions else float(v)
                for name, v in zip(actions, bound[key], strict=True)
            ]
            for key in ("low", "high")
        }
        manifest = {
            "manifest_version": 1,
            "metadata": {
                "site_id": site_id,
                "training_building": building,
                "action_conversions": conversions,
                **(
                    {"equipment_by_action": equipment_by_action}
                    if equipment_by_action is not None
                    else {}
                ),
                "model_action_bounds": bound,
                "source_manifest_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            },
            "algorithm": {"name": source["algorithm"]["name"]},
            "simulator": {},
            "training": {},
            "topology": {"num_agents": 1},
            "environment": {
                "interface": "flat",
                "topology_mode": "fixed",
                "building_names": [building],
                "observation_names": [names],
                "encoders": [
                    encoders or [{"type": "NoNormalization", "params": {}} for _ in names]
                ],
                "action_names_by_agent": {"0": actions},
                "action_bounds": [physical_bounds],
                "reward_function": {"name": None, "params": {}},
            },
            "agent": {
                "format": runtime,
                "artifacts": [
                    {"agent_index": 0, "format": runtime, "path": filename, "config": cfg}
                ],
            },
        }
        if env.get("seconds_per_time_step") is not None:
            manifest["environment"]["seconds_per_time_step"] = env["seconds_per_time_step"]
        manifest["metadata"]["delivery_files"] = {}
        for p in sorted(package.rglob("*")):
            if p.is_file():
                manifest["metadata"]["delivery_files"][p.relative_to(package).as_posix()] = (
                    file_digest(p)
                )
        (package / "artifact_manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        package.rename(destination)
    return destination / "artifact_manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--building", required=True)
    parser.add_argument("--site-id", required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--action-conversions",
        type=Path,
        help="JSON mapping from action names to units and signed scale factors",
    )
    parser.add_argument("--typed-bindings", type=Path, help="TI-MARL installation channel mappings")
    parser.add_argument(
        "--equipment-by-action", type=Path, help="Flat action to installation asset IDs"
    )
    parser.add_argument("--recorded-reference", action="store_true")
    args = parser.parse_args()
    print(
        prepare(
            args.bundle,
            args.destination,
            args.building,
            args.site_id,
            device=args.device,
            recorded_reference=args.recorded_reference,
            equipment_by_action=read_json(args.equipment_by_action)
            if args.equipment_by_action
            else None,
            typed_bindings=read_json(args.typed_bindings) if args.typed_bindings else None,
            action_conversions=read_json(args.action_conversions)
            if args.action_conversions
            else None,
        )
    )
