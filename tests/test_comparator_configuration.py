"""Configuration and packaging contracts. These checks do not construct a controller."""

from pathlib import Path

import pytest
import yaml

from algorithms.catalogue import AGENT_SPECS
from algorithms.configuration.project import validate_config
from algorithms.export.validation import FORMATS

RECIPES = Path(__file__).resolve().parents[1] / "configs/templates/comparators"


def recipe(name):
    return yaml.safe_load((RECIPES / f"{name}.yaml").read_text())


@pytest.mark.parametrize("name", ["local-rbc", "community-rbc"])
def test_rbc_electrical_default_and_full_override_survive_round_trip(name):
    config = recipe(name)
    assert config["tracking"].pop("action_audit_scope") == "electrical"
    default = validate_config(config)
    assert default.tracking.action_audit_scope == "electrical"
    tracking = default.to_dict()["tracking"]
    assert tracking["action_audit_scope"] == "electrical"
    assert tracking["action_audit_step_export"] == "summary"
    assert "action_audit_decision_timing" not in tracking
    assert "action_audit_scope" not in config["tracking"]
    for scope in ("full", "electrical"):
        config["tracking"]["action_audit_scope"] = scope
        config["tracking"]["action_audit_step_export"] = "corrections"
        resolved = validate_config(config).to_dict()
        assert resolved["tracking"]["action_audit_scope"] == scope
        assert resolved["tracking"]["action_audit_step_export"] == "corrections"
        assert validate_config(resolved).to_dict() == resolved
    del config["tracking"]["action_audit"]
    with pytest.raises(ValueError, match="requires action_audit"):
        validate_config(config)
    del config["tracking"]["action_audit_scope"]
    disabled = validate_config(config)
    assert disabled.tracking.action_audit is None
    assert "action_audit_scope" not in disabled.to_dict()["tracking"]


def test_electrical_audit_stays_exclusive_to_the_two_thesis_rbcs():
    other = recipe("bau")
    assert validate_config(other).tracking.action_audit_scope == "full"
    assert "action_audit_scope" not in validate_config(other).to_dict()["tracking"]
    other["tracking"]["action_audit_scope"] = "electrical"
    with pytest.raises(ValueError, match="thesis RBC"):
        validate_config(other)


@pytest.mark.parametrize("path", sorted(RECIPES.glob("*.yaml")), ids=lambda path: path.stem)
def test_recipe_round_trip_and_output_contract(path):
    config = validate_config(recipe(path.stem))
    assert validate_config(config.to_dict()).to_dict() == config.to_dict()
    assert config.bundle.require_deployable == (
        path.stem
        not in {
            "annual-site-service",
            "weekly-oracle",
            "local-mpc-perfect-forecast",
            "gnn-dt-collect",
            "paspo-gather",
        }
    )
    (stage,) = config.pipeline
    # The shared finalizer converts the internal rule_based description to a bundle artifact.
    formats = AGENT_SPECS[stage.algorithm].capabilities.export_formats
    assert all(fmt in FORMATS or fmt == "rule_based" for fmt in formats)


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("mappo", "replay_capacity", 10000),
        ("maddpg", "target_std", 0.2),
        ("mat", "hidden_size", 9),
        ("matd3", "replay_capacity", 1),
        ("paspo", "samples_path", None),
    ],
)
def test_invalid_stage_setting_is_rejected(name, field, value):
    config = recipe(name)
    config["pipeline"][0]["hyperparameters"][field] = value
    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize(
    "name",
    [
        "annual-site-service",
        "local-mpc-perfect-forecast",
        "weekly-oracle",
        "gnn-dt-collect",
        "paspo-gather",
    ],
)
def test_research_adapter_requires_its_runtime(name):
    config = recipe(name)
    config["bundle"]["require_deployable"] = True
    with pytest.raises(ValueError, match="deployable|adapter"):
        validate_config(config)


@pytest.mark.parametrize("name", ["gnn-dt", "paspo"])
def test_evaluation_cannot_run_preparation(name):
    config = recipe(name)
    config["job"]["profile"] = "evaluate"
    config["training"]["episodes"] = 0
    config["checkpointing"] = {"resume_training": True, "checkpoint_local_path": "weights.pth"}
    with pytest.raises(ValueError, match="phase=evaluate"):
        validate_config(config)
    config["pipeline"][0]["hyperparameters"]["phase"] = "evaluate"
    validate_config(config)


@pytest.mark.parametrize("name", ["maddpg", "matd3"])
def test_changed_inventory_panel_requires_a_fixed_trained_policy(name):
    config = recipe(name)
    config["simulator"]["topology_mode"] = "dynamic"
    with pytest.raises(ValueError, match="trained fixed-layout"):
        validate_config(config)
    config["job"]["profile"] = "evaluate"
    config["training"]["episodes"] = 0
    config["checkpointing"] = {"resume_training": True, "checkpoint_local_path": "weights.pth"}
    validate_config(config)


def test_ideal_teacher_and_weekly_oracle_share_solve_and_continuation_defaults():
    config = recipe("gnn-dt-collect")
    hp = config["pipeline"][0]["hyperparameters"]
    hp.update(archive_teacher="ideal_optimisation", teacher_solver={})
    with pytest.raises(ValueError, match="24-hour continuation"):
        validate_config(config)
    config["simulator"].update(simulation_end_time_step=768, episode_time_steps=769)
    hp["eligible_end_exclusive"] = 768
    teacher = validate_config(config).pipeline[0].hyperparameters.teacher_solver
    oracle = validate_config(recipe("weekly-oracle")).pipeline[0].hyperparameters
    assert teacher.model_dump() == oracle.model_dump()


def test_comparator_inputs_cover_phase_specific_mounts_before_simulator_startup(tmp_path):
    from algorithms.runtime.inputs import validated_agent_assets

    interfaces = tmp_path / "interfaces"
    interfaces.mkdir()
    bindings = interfaces / "simulator.yaml"
    bindings.touch()
    shared = {
        "typed_interfaces_dir": str(interfaces),
        "simulator_bindings_path": str(bindings),
        "issued_forecasts_path": str(tmp_path / "forecast.jsonl"),
    }
    settings = {
        **shared,
        "phase": "fit",
        "archive_path": str(tmp_path / "train.jsonl"),
        "archive_sources_path": str(tmp_path / "stage1-sources.json"),
        "validation_archive_path": str(tmp_path / "validation.jsonl"),
    }
    job = {
        "tracking": {"action_audit": shared},
        "pipeline": [{"algorithm": "GNNDT", "hyperparameters": settings}],
    }
    with pytest.raises(FileNotFoundError) as failure:
        validated_agent_assets(job)
    assert str(failure.value).count("forecast.jsonl") == 1
    assert "stage1-sources.json" in str(failure.value)
    assert "train.jsonl" in str(failure.value) and "validation.jsonl" in str(failure.value)
    (tmp_path / "forecast.jsonl").touch()
    settings["phase"] = "evaluate"
    validated_agent_assets(job)


def test_thesis_maddpg_requires_its_typed_single_simulator_adapter():
    job = recipe("maddpg")
    job["training"]["simulators"] = 3
    with pytest.raises(ValueError, match="configured stage: ThesisMADDPG"):
        validate_config(job)


def test_registered_methods_have_an_inference_route():
    from algorithms.export.support import inference_delivery

    routes = {name: inference_delivery(spec) for name, spec in AGENT_SPECS.items()}
    assert routes["ThesisLocalRBC"]["site_formats"] == ["algorithms_entity_policy"]
    assert routes["GNNDT"]["site_formats"] == ["algorithms_entity_policy"]
    assert routes["RBCBasicPolicy"]["site_formats"] == ["algorithms_bundle"]
    assert routes["GNNDTCollect"]["controller"] == "GNNDT"
    assert routes["LocalMPC"]["demand_and_solar"]["issued"] == "algorithms_entity_policy"
    assert routes["TotalOracleReplayPolicy"]["role"] == "historical_reference"
    assert routes["CCLevel2"]["role"] == "pipeline_signal"


@pytest.mark.parametrize("name", ["maddpg", "matd3", "mappo"])
def test_default_actor_cuda_preserves_recipe_identity_and_explicit_cpu(name):
    config = recipe(name)
    original = validate_config(config).to_dict()
    assert "actor_cuda" not in original["pipeline"][0]["hyperparameters"]
    params = config["pipeline"][0]["hyperparameters"]
    assert validate_config(original).pipeline[0].hyperparameters.actor_cuda is True
    params["actor_cuda"] = True
    assert validate_config(config).to_dict() == original
    params["actor_cuda"] = False
    disabled = validate_config(config).to_dict()
    assert disabled["pipeline"][0]["hyperparameters"]["actor_cuda"] is False
    assert validate_config(disabled).pipeline[0].hyperparameters.actor_cuda is False
    assert validate_config(disabled).to_dict() == disabled
