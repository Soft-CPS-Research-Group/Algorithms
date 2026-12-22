"""Frozen inventory comparison with synthetic observations and no simulator jobs."""

from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import yaml

from algorithms.comparators.hybrid import HybridComparator
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.configuration.project import validate_config
from algorithms.registry import build_execution_unit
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


def test_mappo_evaluation_keeps_trained_slots_after_member_and_device_changes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/templates/comparators/mappo.yaml").read_text())
    interfaces = write_typed_interfaces(tmp_path / "interfaces")
    bindings = tmp_path / "bindings.yaml"
    bindings.write_text("version: ti_marl_simulator_bindings_v1\nagents: {}\n")
    config["pipeline"][0]["hyperparameters"].update(
        typed_interfaces_dir=str(interfaces),
        simulator_bindings_path=str(bindings),
        reference_sites=2,
        hidden_size=8,
    )

    def snapshot(*sites):
        compiler = ComparatorCompiler(
            contract_version="ti_marl_v1", typed_interfaces_dir=interfaces
        )
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900.0)
        raw = compiler.compile(entity_payload(sites))
        return OperatingSnapshot(**{f.name: getattr(raw, f.name) for f in fields(raw)})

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
