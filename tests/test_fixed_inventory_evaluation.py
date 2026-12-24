"""Frozen inventory comparison with synthetic observations and no simulator jobs."""

from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import yaml

from algorithms.comparators.hybrid import HybridComparator
from algorithms.comparators.hybrid_layout import InventoryLayout
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.configuration.project import validate_config
from algorithms.export.entity_policy import export_weights, restore_weights
from algorithms.registry import build_execution_unit
from algorithms.runtime.evaluation import policy_digest
from algorithms.ti_marl.runtime.forecasts import OperatingSnapshot
from tests.ti_marl_fixtures import (
    entity_payload,
    entity_specs,
    typed_interface_payload,
    write_typed_interfaces,
)


@pytest.mark.parametrize("export", ["summary", "corrections", "full"])
def test_secondary_action_log_respects_compact_export(tmp_path, export):
    model = HybridComparator.__new__(HybridComparator)
    torch.nn.Module.__init__(model)
    context = {"config": {"tracking": {"action_audit_step_export": export}}}
    model.prepare_training(tmp_path / "output", context=context)
    if export == "full":
        assert model.action_log == tmp_path / "output/chapter7-actions.jsonl"
    else:
        assert model.action_log is None
        assert not (tmp_path / "output").exists()


def fixed_config(tmp_path, recipe):
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / f"configs/templates/comparators/{recipe}.yaml").read_text())
    interfaces = write_typed_interfaces(tmp_path / "interfaces")
    bindings = tmp_path / "bindings.yaml"
    bindings.write_text("version: ti_marl_simulator_bindings_v1\nagents: {}\n")
    config["pipeline"][0]["hyperparameters"].update(
        typed_interfaces_dir=str(interfaces),
        simulator_bindings_path=str(bindings),
        reference_sites=2,
        hidden_size=8,
    )
    return config, interfaces


def fixed_snapshot(interfaces, *sites):
    compiler = ComparatorCompiler(contract_version="ti_marl_v1", typed_interfaces_dir=interfaces)
    compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900.0)
    raw = compiler.compile(entity_payload(sites))
    return OperatingSnapshot(**{f.name: getattr(raw, f.name) for f in fields(raw)})


@pytest.mark.parametrize("recipe", ["mappo", "maddpg", "matd3", "padded-mappo"])
def test_reused_charger_keeps_pending_service_out_of_policy_slots(tmp_path, recipe):
    config, interfaces = fixed_config(tmp_path, recipe)
    model = build_execution_unit(validate_config(config).to_dict())
    site = "Building_1"
    initial = fixed_snapshot(interfaces, site, "Building_2")
    port = next(g for g in initial.groups_for(site) if g.group_type == "ev_session")
    model.snapshot = initial
    model._initialise()
    model.forecasts = NS(step_seconds=900)
    expected = model._decision_inputs(initial)

    # A new vehicle arrives before the previous driver's reported deadline.
    def visit(step, vehicle):
        connector = NS(
            active=True,
            entity_type="charger",
            entity_id=port.adapter_target_entity_id,
            connected_ev_id=vehicle,
            connected_ev_session_id=vehicle + "-visit",
        )
        frame = NS(
            timestamp_seconds=step * 900, entities=(connector,), active_agent_ids=initial.agent_ids
        )
        measured = {
            (site, port.module_id): {
                "connected_state": 1,
                "connected_ev_soc": 0.4,
                "connected_ev_required_soc_departure": 0.8,
                "connected_ev_battery_capacity_kwh": 40,
                "hours_until_departure": 1,
            }
        }
        return model.compiler._keep_pending_chargers(frame, initial.action_groups, measured)

    visit(254, "old")
    snapshot = replace(initial, time_step=256, action_groups=visit(256, "new"))
    (pending,) = (g for g in snapshot.action_groups if g.retired_pending_service)
    assert pending.pending_service_kwh == pytest.approx(16)
    actual = model._decision_inputs(snapshot)
    assert InventoryLayout(snapshot).signature == InventoryLayout(initial).signature
    assert actual[:3] == expected[:3]
    for before, after in zip(expected[3], actual[3], strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    # Reconciliation must still see the debt, with no executable command for it.
    model.snapshot = snapshot
    names = [
        [
            model.codec._flat_action_name(g.group_type, g.adapter_target_entity_id or g.module_id)
            for g in initial.groups_for(s)
        ]
        for s in initial.agent_ids
    ]
    model.codec.attach(
        building_names=initial.agent_ids,
        action_names=names,
        action_space=[NS(low=[-1.0] * len(row), high=[1.0] * len(row)) for row in names],
    )
    model.reconcile_site = lambda bundle: bundle
    rows = model.predict([], deterministic=True)
    assert not model.frame["uncovered"]
    assert [len(row) for row in rows] == [len(row) for row in names]
    bundle = next(b for b in model.frame["bundles"] if b.agent_id == site)
    decisions = {d.group_id: d for d in bundle.decisions}
    assert decisions.keys() == {g.group_id for g in snapshot.groups_for(site)}
    assert (decisions[pending.group_id].mode, decisions[pending.group_id].fraction) == ("IDLE", 0)
    assert port.group_id in decisions
    missing = replace(snapshot, action_groups=tuple(g for g in snapshot.action_groups if g != port))
    with pytest.raises(ValueError, match="trained inventory"):
        InventoryLayout(initial).active_slots(missing)


@pytest.mark.parametrize("recipe", ["mappo", "maddpg", "matd3"])
def test_fixed_inference_checkpoint_is_small_strict_and_reproduces_actions(tmp_path, recipe):
    config, interfaces = fixed_config(tmp_path, recipe)
    config.pop("bundle")
    config["outputs"] = {"model_artifacts": "checkpoint"}
    config["checkpointing"].update(checkpoint_mode="inference", checkpoint_on_episode_end=False)
    config["evaluation"]["episodes"] = 0
    resolved = validate_config(config).to_dict()
    assert resolved["checkpointing"]["save_final"]
    snapshot = fixed_snapshot(interfaces, "Building_1", "Building_2")
    original = build_execution_unit(resolved)
    original.snapshot = snapshot
    original._initialise()
    # Training still owns all critics and optimisers. Only the saved state changes.
    assert hasattr(original.network, "critics" if original.off_policy else "value")
    path = Path(original.save_checkpoint(tmp_path, 6048))
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["checkpoint_mode"] == "inference"
    assert not any("optimizer" in key for key in state)
    assert state["model"] and all(
        name.startswith("actors." if original.off_policy else "heads.") for name in state["model"]
    )
    with pytest.raises(ValueError, match="cannot resume training"):
        original.load_checkpoint(path)

    config["job"]["profile"] = "evaluate"
    config["training"].update(episodes=0, seed=3)
    config["evaluation"]["episodes"] = 1
    config["pipeline"][0]["frozen"] = True
    config["checkpointing"] = {"resume_training": True, "checkpoint_local_path": str(path)}
    config["outputs"]["model_artifacts"] = "none"
    resolved = validate_config(config).to_dict()
    restored = build_execution_unit(resolved)
    restored.load_checkpoint(path)
    assert restored.network is None and restored.checkpoint_training_seed == 22
    expected = policy_digest(original)
    assert expected and policy_digest(restored) == expected
    restored.snapshot = snapshot
    restored._initialise()
    assert not hasattr(restored.network, "critics" if restored.off_policy else "value")
    assert not any(p.requires_grad for p in restored.network.parameters())
    assert restored.validation_training_inventory and policy_digest(restored) == expected
    restored.load_checkpoint(path)
    with pytest.raises(ValueError, match="cannot resume training"):
        restored.on_episode_start(episode=1, training=True)
    serving = build_execution_unit(resolved)
    weights = export_weights(restored, tmp_path, {})
    restore_weights(serving, original.family, tmp_path / weights)
    serving.snapshot = snapshot
    serving._initialise()
    assert policy_digest(serving) == expected

    original.forecasts = NS(step_seconds=900)
    _, _, _, inputs = original._decision_inputs(snapshot)

    def proposals(model):
        if model.off_policy:
            return model.learner.propose(*inputs, True, model.warmup)
        return model.network.policy(*inputs, True)

    for model in (restored, serving):
        for before, after in zip(proposals(original), proposals(model), strict=True):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
    state["model"].pop(next(iter(state["model"])))
    broken = tmp_path / "incomplete.pth"
    torch.save(state, broken)
    with pytest.raises(RuntimeError, match="Missing key"):
        restored.load_checkpoint(broken)


@pytest.mark.parametrize("mode", ["full", "inference"])
def test_mappo_evaluation_keeps_trained_slots_after_member_and_device_changes(tmp_path, mode):
    config, interfaces = fixed_config(tmp_path, "mappo")
    config["checkpointing"]["checkpoint_mode"] = mode

    def snapshot(*sites):
        return fixed_snapshot(interfaces, *sites)

    original = build_execution_unit(validate_config(config).to_dict())
    original.snapshot = snapshot("Building_1", "Building_2")
    original._initialise()
    path = original.save_checkpoint(tmp_path, 3)
    config["simulator"]["topology_mode"] = "dynamic"
    config["job"]["profile"] = "evaluate"
    config["training"]["episodes"] = 0
    config["pipeline"][0]["frozen"] = True
    config["checkpointing"] = {"resume_training": True, "checkpoint_local_path": str(path)}
    (interfaces / "Building_2.yaml").write_text(
        yaml.safe_dump(typed_interface_payload("Building_2", charger_and_programme=True))
    )
    model = build_execution_unit(validate_config(config).to_dict())
    assert model.changed_inventory and model.fallback is not None
    model.snapshot = snapshot("Building_2", "Building_3")
    with pytest.raises(ValueError, match="original fixed-layout checkpoint"):
        model._initialise()
    model.load_checkpoint(path)
    model._initialise()
    sites, rows, slots, outside = model._view(model.snapshot)
    assert model.layout.signature == original.layout.signature
    assert sites == ("Building_1", "Building_2")
    assert rows.shape == (2, original.layout.input_size)
    assert outside == ("Building_3",)
    assert all(slot is None for slot in slots["Building_1"])
    surviving = {s.group_id for s in slots["Building_2"] if s is not None}
    assert surviving == {s.group_id for s in original.layout.slots["Building_2"]}
    assert surviving < {g.group_id for g in model.snapshot.groups_for("Building_2")}
    assert not model.validation_training_inventory
    model.forecasts = NS(step_seconds=900)
    active = model.snapshot.agent_ids
    groups = [model.snapshot.groups_for(site) for site in active]
    names = [
        [
            model.codec._flat_action_name(g.group_type, g.adapter_target_entity_id or g.module_id)
            for g in row
        ]
        for row in groups
    ]
    model.codec.attach(
        building_names=active,
        action_names=names,
        action_space=[NS(low=[-1.0] * len(row), high=[1.0] * len(row)) for row in names],
    )
    # Supply distinct fallback values without invoking a simulator or solver.
    controls = [[0.0 if g.group_type == "deferrable" else 0.25 for g in row] for row in groups]
    model.fallback.predict = lambda *args, **kwargs: controls
    model.reconcile_site = lambda bundle, **kwargs: bundle
    commands = model.predict([], deterministic=True)
    assert model.frame["outside"] == outside
    assert set(model.frame["uncovered"]) == {g.group_id for row in groups for g in row} - surviving
    for i, row in enumerate(groups):
        for j, g in enumerate(row):
            if g.group_id not in surviving:
                assert commands[i][j] == controls[i][j]
    for name, value in model.network.state_dict().items():
        torch.testing.assert_close(value, original.network.state_dict()[name], rtol=0, atol=0)
