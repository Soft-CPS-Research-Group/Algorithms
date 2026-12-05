"""Delivery regressions use the immutable tiny bundle fixtures, without a simulator."""

import json
import shutil
from dataclasses import replace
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
        equipment_by_action={"action": "battery-id"},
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
    assert manifest["metadata"]["equipment_by_action"] == {"action": "battery-id"}
    assert manifest["agent"]["format"] == backend
    assert manifest["environment"]["action_bounds"] == [{"low": [-2], "high": [3]}]
    assert manifest["metadata"]["site_id"] == "house"
    assert manifest["agent"]["artifacts"][0]["path"] in manifest["metadata"]["delivery_files"]


def test_vector_delivery_preserves_physical_interval(tmp_path):
    root = tmp_path / "source"
    shutil.copytree(FIXTURES / "valid_policy", root)
    path = root / "artifact_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["environment"]["seconds_per_time_step"] = 900
    path.write_text(json.dumps(manifest))
    target = prepare(
        root,
        tmp_path / "delivery",
        "SyntheticBuilding",
        "house",
        equipment_by_action={"action": "battery-id"},
    )
    assert json.loads(target.read_text())["environment"]["seconds_per_time_step"] == 900


def test_unknown_site_leaves_no_delivery(tmp_path):
    destination = tmp_path / "delivery"
    with pytest.raises(ValueError, match="exported building"):
        prepare(FIXTURES / "valid_onnx", destination, "missing", "house")
    assert not destination.exists()


def test_typed_v5_actor_restores_and_abstains_without_physical_telemetry(tmp_path):
    import torch

    from algorithms.ti_marl.runtime.site_policy import TypedSitePolicy
    from tests.test_ti_marl_policy_runtime import attach_agent, entity_payload
    from tests.test_ti_marl_prefix import storage_site

    trained, snapshot = storage_site(tmp_path)
    with torch.no_grad():
        head = trained.actor.mode_heads["stationary_storage"]
        head.weight.zero_()
        head.bias.copy_(head.bias.new_tensor((-30.0, 30.0, -30.0)))
    attach_agent(trained, ("Building_1", "Building_2"))
    metadata = trained.export_artifacts(tmp_path / "bundle")
    restored = TypedSitePolicy(
        tmp_path / "bundle" / metadata["deployment_bundle_path"], trained.compiler
    )
    assert all(
        torch.equal(tensor.cpu(), restored.actor.state_dict()[name])
        for name, tensor in trained.actor.state_dict().items()
    )
    trained.actor.eval()
    with torch.inference_mode():
        expected = trained.command_builder.build(
            snapshot, trained.actor(snapshot, deterministic=True).executed
        )
        actual = restored.commands.build(
            snapshot, restored.actor(snapshot, deterministic=True).executed
        )
    assert len(actual) == len(expected) == 2
    assert any(command.value > 0 for command in actual)
    for observed, reference in zip(actual, expected):
        assert replace(observed, value=reference.value) == reference
        assert observed.value == pytest.approx(reference.value, abs=1e-5)
    incomplete = trained.compiler.adapter.to_frame(entity_payload())
    commands = restored.propose(incomplete, issued_forecasts={}, pv_lag_steps=None)
    assert not commands
    assert set(restored.last_reservations) == set(incomplete.active_agent_ids)
    assert all(row["no_action"] and not row["verified"] for row in restored.last_reservations.values())
    assert all("unavailable upper bound" in row["reason"] for row in restored.last_reservations.values())
    assert metadata["deployable"] is False


def test_metered_charger_projection_preserves_its_minimum_power():
    from algorithms.configuration.common import ActionConversion, converted_action

    spec = ActionConversion(
        source_unit="fraction",
        target_unit="kW",
        positive_scale=7,
        negative_scale=3,
        positive_minimum=1.4,
        negative_minimum=0.6,
    ).model_dump()
    assert [converted_action(v, spec) for v in (0, 0.1, -0.1, 0.5, -0.5)] == [0, 0, 0, 3.5, -1.5]
    assert converted_action(0.19999999, spec) == 1.4


def test_native_solver_diagnostics_cannot_enter_worker_protocol():
    import subprocess
    import sys

    child = subprocess.run(
        [
            sys.executable,
            "-c",
            """import os
from algorithms.export.worker_protocol import replies
with replies() as send:
    send({"ready": True})
    os.write(1, b"native optimizer diagnostics\\n")
    send({"commands": []})
""",
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    assert [json.loads(line) for line in child.stdout.splitlines()] == [
        {"ready": True},
        {"commands": []},
    ]
    assert "native optimizer diagnostics" in child.stderr
