"""Operating inputs used to identify reduced-comparison trajectories."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from algorithms.comparators.archive_source import (
    collect_source,
    operating_assets_digest,
    verify_operating_assets,
)
from algorithms.configuration.project import validate_config
from algorithms.runtime.inputs import dataset_digest


def asset(name, digit):
    return {"references": ["pipeline[0].hyperparameters." + name], "sha256": digit * 64}


def native_job(tmp_path, recipe="gnn-dt-collect"):
    path = Path(__file__).parents[1] / "configs/templates/comparators" / f"{recipe}.yaml"
    config = validate_config(yaml.safe_load(path.read_text())).to_dict()
    inputs = {
        "files": [
            {"references": ["simulator.dataset_path"], "sha256": "a" * 64},
            asset("typed_interfaces_dir", "b"),
            asset("simulator_bindings_path", "c"),
        ],
        "resolved_schema": {"start_date": "2023-01-01"},
        "identity_sha256": "d" * 64,
        "building_order": ["site"],
    }
    config["runtime"] = {
        "job_dir": str(tmp_path),
        "job_id": "teacher",
        "input_identity": inputs["identity_sha256"],
    }
    manifest = {
        "stage1_manifest_sha256": "e" * 64,
        "datasets": {dataset_digest(inputs): {"calendar_origin": "2023-01-01"}},
    }
    (tmp_path / "inputs.json").write_text(json.dumps(inputs))
    return config, inputs, manifest


@pytest.mark.parametrize("recipe", ["gnn-dt-collect", "gnn-dt", "paspo-gather"])
def test_native_teacher_and_fit_use_the_same_operating_inputs(tmp_path, recipe):
    config, inputs, manifest = native_job(tmp_path, recipe)
    source = collect_source(config, manifest, teacher="bau")
    fit, _, _ = native_job(tmp_path, "gnn-dt")
    verify_operating_assets(source, collect_source(fit, manifest, teacher="bau"), manifest)
    assert source["operating_inputs_sha256"] != dataset_digest(inputs)


def test_native_manifest_uses_only_the_matching_resolved_config(tmp_path):
    config, inputs, _ = native_job(tmp_path)
    report = tmp_path / "inputs.json"
    with pytest.raises(ValueError, match="config.resolved.yaml"):
        operating_assets_digest(inputs, report_path=report)
    path = tmp_path / "config.resolved.yaml"
    path.write_text(yaml.safe_dump(config))
    assert operating_assets_digest(inputs, report_path=report) == operating_assets_digest(
        inputs, config=config
    )
    config["runtime"]["input_identity"] = "0" * 64
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="does not match"):
        operating_assets_digest(inputs, report_path=report)


def test_native_digest_tracks_request_and_calibration_not_mount(tmp_path):
    config, inputs, _ = native_job(tmp_path)
    stage = config["pipeline"][0]
    request = stage["forecast_observations"]
    original = operating_assets_digest(inputs, config=config)
    request["signals"].reverse()
    assert operating_assets_digest(inputs, config=config) == original
    request["hours"] = 12.0
    assert operating_assets_digest(inputs, config=config) != original
    request["hours"] = 24.0
    request["signals"].pop()
    assert operating_assets_digest(inputs, config=config) != original
    stage["hyperparameters"]["native_forecast_calibration_path"] = "/one/margins.json"
    with pytest.raises(ValueError, match="forecast assets"):
        operating_assets_digest(inputs, config=config)
    inputs["files"].append(asset("native_forecast_calibration_path", "f"))
    calibrated = operating_assets_digest(inputs, config=config)
    stage["hyperparameters"]["native_forecast_calibration_path"] = "/two/margins.json"
    assert operating_assets_digest(inputs, config=config) == calibrated
    inputs["files"][-1]["sha256"] = "1" * 64
    assert operating_assets_digest(inputs, config=config) != calibrated


def test_native_forecasts_require_causal_subscription_and_hashed_interfaces(tmp_path):
    config, inputs, _ = native_job(tmp_path)
    stage = config["pipeline"][0]
    stage["hyperparameters"]["issued_forecasts_path"] = "/missing/forecasts.jsonl"
    with pytest.raises(ValueError, match="forecast assets"):
        operating_assets_digest(inputs, config=config)
    stage["hyperparameters"]["issued_forecasts_path"] = None
    stage["forecast_observations"]["method"] = "actual_future"
    with pytest.raises(ValueError, match="causal"):
        operating_assets_digest(inputs, config=config)
    stage.pop("forecast_observations")
    with pytest.raises(ValueError, match="causal"):
        operating_assets_digest(inputs, config=config)
    inputs["files"].pop()
    with pytest.raises(ValueError, match="bindings"):
        operating_assets_digest(inputs, config=config)


def test_existing_issued_archive_digest_is_preserved(tmp_path):
    _, inputs, _ = native_job(tmp_path)
    inputs["files"].append(asset("issued_forecasts_path", "f"))
    assets = sorted((i["references"][0], i["sha256"]) for i in inputs["files"][1:])
    expected = hashlib.sha256(json.dumps(assets, separators=(",", ":")).encode()).hexdigest()
    assert operating_assets_digest(inputs, report_path=tmp_path / "inputs.json") == expected


def test_smart_teacher_uses_the_same_dispatch_as_the_standalone_rule(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from algorithms.comparators.archive_source import check_source
    from algorithms.comparators.gnn_dt import GNNDT
    from algorithms.comparators.interface import ComparatorView
    from algorithms.comparators.rule_inputs import ThesisRBC

    def init_view(self, settings):
        self.settings = settings
        self.compiler = SimpleNamespace(interface_registry=SimpleNamespace(interfaces={}))

    monkeypatch.setattr(ComparatorView, "__init__", init_view)
    config, _, manifest = native_job(tmp_path)
    config["simulator"]["building_ids"] = ["site"]
    manifest["stage1_sites"] = ["site"]
    for entry in manifest["datasets"].values():
        entry["members"] = ["site"]
    hp = config["pipeline"][0]["hyperparameters"]
    hp["archive_teacher"] = "local_rbc"
    hp["local_rule"]["thesis_thresholds"]["local_import"] = 0.6
    config["algorithm"] = {"name": "GNNDTCollect", "hyperparameters": hp}
    collector = GNNDT(config)
    collector.source_manifest = manifest
    reference = ThesisRBC(
        {
            **config,
            "algorithm": {
                "name": "ThesisLocalRBC",
                "hyperparameters": {
                    k: hp[k]
                    for k in ("typed_interfaces_dir", "simulator_bindings_path", "local_rule")
                },
            },
        }
    ).rule
    assert type(collector.teacher) is type(reference)
    assert collector.teacher.thesis_thresholds == reference.thesis_thresholds
    assert collector.teacher.protect_running_programmes == reference.protect_running_programmes
    assert collector.teacher.prioritise_service_deadlines == reference.prioritise_service_deadlines
    assert collector.rb.defer_ev_on_reduction is False

    collector.prepare_training(tmp_path, context={"config": config})
    recorded = collector.provenance
    assert recorded["teacher_parameters"]["thesis_thresholds"]["local_import"] == 0.6
    check_source(recorded, manifest, teacher="local_rbc")
    for dispatch in (None, {**recorded["teacher_dispatch"], "prioritise_service_deadlines": False}):
        with pytest.raises(ValueError, match="dispatch priorities"):
            check_source({**recorded, "teacher_dispatch": dispatch}, manifest, teacher="local_rbc")
