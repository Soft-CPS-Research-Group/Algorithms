"""Delivery regressions use the immutable tiny bundle fixtures, without a simulator."""

import json
from pathlib import Path

import pytest

from algorithms.export.site_delivery import prepare

FIXTURES = Path(__file__).resolve().parents[1] / "contracts/bundle/v2/fixtures"


@pytest.mark.parametrize(
    ("fixture", "backend"), [("valid_onnx", "onnx"), ("valid_policy", "algorithms_bundle")]
)
def test_prepare_selected_site(tmp_path, fixture, backend):
    path = prepare(
        FIXTURES / fixture,
        tmp_path / "delivery",
        "SyntheticBuilding",
        "house",
        action_conversions={
            "action": {
                "source_unit": "fraction",
                "target_unit": "kW",
                "positive_scale": 3,
                "negative_scale": 2,
            }
        },
    )
    manifest = json.loads(path.read_text())
    assert manifest["agent"]["format"] == backend
    assert manifest["environment"]["action_bounds"] == [{"low": [-2], "high": [3]}]
    assert manifest["metadata"]["site_id"] == "house"
    assert manifest["agent"]["artifacts"][0]["path"] in manifest["metadata"]["delivery_files"]


def test_unknown_site_leaves_no_delivery(tmp_path):
    destination = tmp_path / "delivery"
    with pytest.raises(ValueError, match="exported building"):
        prepare(FIXTURES / "valid_onnx", destination, "missing", "house")
    assert not destination.exists()


def test_typed_v2_actor_restores_without_a_simulator(tmp_path):
    import torch

    from algorithms.ti_marl.agent import TIMARL
    from algorithms.ti_marl.runtime.site_policy import TypedSitePolicy
    from tests.test_ti_marl_policy_runtime import agent_config, attach_agent

    config = agent_config(tmp_path)
    config["algorithm"]["hyperparameters"]["method_variant"] = "v2"
    trained = TIMARL(config)
    attach_agent(trained, ("Building_1", "Building_2"))
    metadata = trained.export_artifacts(tmp_path / "bundle")
    restored = TypedSitePolicy(
        tmp_path / "bundle" / metadata["deployment_bundle_path"], trained.compiler
    )
    assert all(
        torch.equal(tensor.cpu(), restored.actor.state_dict()[name])
        for name, tensor in trained.actor.state_dict().items()
    )
    assert metadata["deployable"] is False
