"""Bind reduced-comparison archives to published Stage 1 datasets and civil dates."""

import argparse
import hashlib
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import yaml

from algorithms.configuration.assets import configuration_asset
from algorithms.configuration.forecasts import simulator_forecasts
from algorithms.export.bundle import build_identity
from algorithms.runtime.atomic import file_hash
from algorithms.runtime.inputs import dataset_digest
from algorithms.runtime.randomness import training_job_seed


def read_sources(path):
    payload = json.loads(configuration_asset(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "chapter7-stage1-sources-v1":
        raise ValueError("Expected the Chapter 7 Stage 1 preparation source manifest")
    sites = payload["stage1_sites"]
    if not sites or len(sites) != len(set(sites)):
        raise ValueError("The Stage 1 manifest requires distinct member identities")
    for sha, entry in payload["datasets"].items():
        if len(sha) != 64 or not all(c in "0123456789abcdef" for c in sha):
            raise ValueError("Invalid source dataset SHA-256")
        date.fromisoformat(entry["calendar_origin"])
    return payload


def operating_assets_digest(inputs, *, config=None, report_path=None):
    """Bind the first stage's interfaces and its actual forecast source."""
    required = {"typed_interfaces_dir", "simulator_bindings_path"}
    assets = required | {"issued_forecasts_path", "native_forecast_calibration_path"}
    policy_assets = sorted(
        (ref, item["sha256"])
        for item in inputs["files"]
        for ref in item["references"]
        if ref.startswith("pipeline[0].") and ref.rsplit(".", 1)[-1] in assets
    )
    present = {ref.rsplit(".", 1)[-1] for ref, _ in policy_assets}
    if not required <= present:
        raise ValueError("Missing hashes for Stage 1 interfaces or bindings")
    if "issued_forecasts_path" not in present:
        # Native series come from the already hashed simulator dataset. The
        # subscription is in the resolved job configuration, not inputs.json.
        if config is None and report_path is not None:
            path = report_path.with_name("config.resolved.yaml")
            if not path.is_file():
                raise ValueError("Native forecasts require config.resolved.yaml beside inputs.json")
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if (
            not config
            or not inputs.get("identity_sha256")
            or (config.get("runtime", {}).get("input_identity") != inputs["identity_sha256"])
        ):
            raise ValueError("Native forecast configuration does not match the input report")
        stage = config["pipeline"][0]
        hp = stage["hyperparameters"]
        if hp.get("issued_forecasts_path") or (
            bool(hp.get("native_forecast_calibration_path"))
            != ("native_forecast_calibration_path" in present)
        ):
            raise ValueError("Missing or inconsistent Stage 1 forecast assets")
        request = simulator_forecasts([stage], config["simulator"]["interface"])
        if not request or request["method"] != "daily_persistence":
            raise ValueError("Stage 1 preparation requires causal forecast observations")
        policy_assets.append(("pipeline[0].forecast_observations", request))
    return hashlib.sha256(json.dumps(policy_assets, separators=(",", ":")).encode()).hexdigest()


def verify_operating_assets(origin, fit, manifest):
    source = origin["dataset_sha256"]
    expected = manifest["datasets"][source].get("operating_inputs_sha256")
    if source == fit["dataset_sha256"]:
        if expected is not None and expected != fit["operating_inputs_sha256"]:
            raise ValueError(
                "Operating inputs in the fit job differ from the frozen source manifest"
            )
        expected = fit["operating_inputs_sha256"]
    if not expected or origin.get("operating_inputs_sha256") != expected:
        raise ValueError("GNN-DT teacher archive uses different or unregistered operating inputs")


def collect_source(config, manifest, *, teacher):
    runtime = config["runtime"]
    inputs = json.loads((Path(runtime["job_dir"]) / "inputs.json").read_text(encoding="utf-8"))
    digest = dataset_digest(inputs)
    if digest not in manifest["datasets"]:
        raise ValueError(f"Dataset {digest} is absent from the Stage 1 preparation manifest")
    actual_origin = inputs["resolved_schema"].get("start_date")
    approved_origin = manifest["datasets"][digest]["calendar_origin"]
    if actual_origin is None or date.fromisoformat(actual_origin[:10]) != date.fromisoformat(
        approved_origin
    ):
        raise ValueError("Simulator calendar start differs from the approved preparation dataset")
    source = {
        "operating_inputs_sha256": operating_assets_digest(inputs, config=config),
        "build": build_identity(),
        "dataset_sha256": digest,
        "calendar_origin": manifest["datasets"][digest]["calendar_origin"],
        "members": list(config["simulator"].get("building_ids") or inputs["building_order"]),
        "producer": runtime["job_id"],
        "training_seed": training_job_seed(config),
        "simulator_seed": config["simulator"]["random_seed"],
        "stage1_manifest_sha256": manifest["stage1_manifest_sha256"],
        "input_identity": inputs["identity_sha256"],
        "teacher": teacher,
    }
    # Keep the actual teacher configuration, without mount-specific asset paths.
    hp = config["pipeline"][0]["hyperparameters"]
    source["teacher_parameters"] = {
        "local_rbc": hp.get("local_rule", {}),
        "ideal_optimisation": hp.get("teacher_solver", {}),
        "bau": {"storage_min_soc": 0.1, "storage_max_soc": 1.0},
    }.get(teacher, {})
    return source


def check_source(source, manifest, *, teacher, site=None):
    entry = manifest["datasets"].get(source["dataset_sha256"])
    if (
        entry is None
        or source["calendar_origin"] != entry["calendar_origin"]
        or source["teacher"] != teacher
        or not source["producer"]
        or not source["input_identity"]
        or source["stage1_manifest_sha256"] != manifest["stage1_manifest_sha256"]
    ):
        raise ValueError("The archived teacher or dataset differs from the Stage 1 source manifest")
    settings = source["teacher_parameters"]
    if teacher == "bau" and settings != {"storage_min_soc": 0.1, "storage_max_soc": 1.0}:
        raise ValueError("BAU preparation requires the standard user-target rule")
    if teacher == "local_rbc" and source.get("teacher_dispatch") != {
        "protect_running_programmes": True,
        "prioritise_service_deadlines": True,
    }:
        raise ValueError("Smart RBC trajectories must use the reference dispatch priorities")
    if teacher == "ideal_optimisation" and (
        settings.get("forecast") != "perfect_week" or settings.get("continuation_hours") != 24
    ):
        raise ValueError(
            "Ideal teacher preparation requires the 24-hour perfect-information continuation"
        )
    expected = manifest["stage1_sites"]
    if site:
        if site not in expected:
            raise ValueError("The reduced site is outside the Stage 1 community")
        expected = [site]
    if sorted(source["members"]) != sorted(expected) or sorted(entry["members"]) != sorted(
        expected
    ):
        raise ValueError("The archived site inventory differs from the Stage 1 community")


def civil_interval(source, index, split, *, continuation=False):
    if not isinstance(index, int) or index < 0:
        raise ValueError("Source interval must be a nonnegative integer")
    origin = datetime.combine(date.fromisoformat(source["calendar_origin"]), time())
    stamp = origin + timedelta(minutes=15 * index)
    if stamp.year not in (2023, 2024):
        raise ValueError(f"Preparation cannot use {stamp.date()}: outside 2023–2024")
    seasonal = stamp.month in (2, 5, 8, 11)
    validation = seasonal and stamp.day <= 14
    guard = seasonal and stamp.day == 15
    if split == "train":
        permitted = not (validation or guard)
    elif split == "validation":
        permitted = validation or (guard and continuation)
    else:
        raise ValueError(f"Unknown archive split {split}")
    if not permitted:
        raise ValueError(f"{stamp.date()} is outside the {split} data block")
    return stamp


def build_source_manifest(stage1_path, schemas, reduced_sites, operating_reports=()):
    """Freeze source file hashes directly from schema dependencies without starting CityLearn."""
    from algorithms.runtime.inputs import references
    from algorithms.runtime.simulator import _resolve_citylearn_schema_input

    stage1 = json.loads(stage1_path.read_text(encoding="utf-8"))
    if stage1.get("name") != "stage1_normal":
        raise ValueError("Use the generator's Stage 1 normal community manifest")
    payload = {
        "schema": "chapter7-stage1-sources-v1",
        "stage1_manifest_sha256": file_hash(stage1_path),
        "stage1_sites": stage1["sites"],
        "datasets": {},
    }
    if set(reduced_sites) - set(stage1["sites"]):
        raise ValueError("A requested reduced site is outside the Stage 1 community")
    selections = [stage1["sites"], *([site] for site in sorted(set(reduced_sites)))]
    hashes = {}
    for path in schemas:
        schema = _resolve_citylearn_schema_input(str(path))
        origin = date.fromisoformat(schema["start_date"][:10])
        if schema["seconds_per_time_step"] != 900 or origin.year not in (2023, 2024):
            raise ValueError("Use a quarter-hour training release beginning in 2023 or 2024")
        if not set(stage1["sites"]) <= set(schema["buildings"]):
            raise ValueError("The training release is missing Stage 1 members")
        root = Path(schema["root_directory"])
        for members in selections:
            selected = {
                **schema,
                "buildings": {site: schema["buildings"][site] for site in members},
            }
            files = [{"references": ["simulator.dataset_path"], "sha256": file_hash(path)}]
            for label, _, filename in references(selected):
                asset = (root / filename).resolve()
                if asset not in hashes:
                    hashes[asset] = file_hash(asset)
                files.append({"references": [label], "sha256": hashes[asset]})
            digest = dataset_digest({"files": files})
            payload["datasets"][digest] = {
                "calendar_origin": origin.isoformat(),
                "members": members,
            }
    for report_path in operating_reports:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        source = dataset_digest(report)
        if source not in payload["datasets"]:
            raise ValueError(f"{report_path}: operating inputs belong to an unregistered dataset")
        assets = operating_assets_digest(report, report_path=report_path)
        if payload["datasets"][source].setdefault("operating_inputs_sha256", assets) != assets:
            raise ValueError(f"{report_path}: conflicting operating inputs for one dataset")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the Stage 1 preparation source manifest")
    parser.add_argument(
        "--stage1", required=True, type=Path, help="Generator stage1_normal/manifest.json"
    )
    parser.add_argument(
        "--dataset", required=True, type=Path, action="append", help="Training dataset schema"
    )
    parser.add_argument(
        "--reduced-site", default=[], action="append", help="PASPO fixed site (repeatable)"
    )
    parser.add_argument(
        "--operating-inputs-report",
        type=Path,
        action="append",
        default=[],
        help="Approved inputs.json for one release (repeatable). Keep config.resolved.yaml beside it for native forecasts.",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    from algorithms.runtime.atomic import atomic_json

    atomic_json(
        args.output,
        build_source_manifest(
            args.stage1, args.dataset, args.reduced_site, args.operating_inputs_report
        ),
    )
