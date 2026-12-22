"""First receipt of a policy command in a changing inventory."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml

from algorithms.configuration.project import validate_config
from algorithms.runtime import action_audit as audit


def test_only_controllers_with_known_command_sources_can_enable_coverage():
    root = Path(__file__).resolve().parents[1] / "configs/templates/comparators"
    for policy in ("local-rbc", "community-rbc", "bau"):
        recipe = yaml.safe_load((root / f"{policy}.yaml").read_text())
        recipe["tracking"]["action_audit_first_commands"] = True
        if policy == "bau":
            with pytest.raises(ValueError, match="known BAU bindings"):
                validate_config(recipe)
        else:
            assert validate_config(recipe).tracking.action_audit_first_commands
            del recipe["tracking"]["action_audit"]
            with pytest.raises(ValueError, match="tracking.action_audit"):
                validate_config(recipe)


@pytest.mark.parametrize("algorithm", ["ThesisLocalRBC", "ThesisCommunityRBC", "ThesisMAPPO"])
def test_summary_distinguishes_policy_idle_fallback_and_unknown(tmp_path, monkeypatch, algorithm):
    site = NS(name="S", power_outage=False, _charger_lookup={})
    slot = "electric_vehicle_storage_EV"
    group = NS(
        group_id="g", group_type="ev_session", adapter_target_entity_id=None, module_id="S/EV"
    )
    view = NS(
        codec=NS(building_names=["S"], action_names=[[slot]]),
        snapshot=NS(groups_for=lambda site: (group,)),
        on_episode_start=lambda **kw: None,
        set_entity_observation_context=lambda **kw: None,
    )
    controller = NS(
        config={
            "pipeline": [{"algorithm": algorithm}],
            "tracking": {
                "action_audit_first_commands": True,
                "action_audit_step_export": "summary",
            },
        },
        env=NS(seconds_per_time_step=900, buildings=[site]),
        model=NS(),
        _entity_topology_version=4,
        _entity_current_payload={},
        _entity_current_info={},
        _timed_entity_info=lambda item: item,
        _attach_model_environment_metadata=lambda **kw: None,
    )
    recorder = audit.RequestedActionAudit(controller, view, 0, True, folder=tmp_path)
    monkeypatch.setattr(audit, "capture_applied_meter", lambda b: (b, 0, {}, ()))
    monkeypatch.setattr(audit, "read_applied_meter", lambda *args: {"exceedance_kwh": 0.0})
    monkeypatch.setattr(audit, "_corrections", lambda *args: "unchanged")
    monkeypatch.setattr(
        recorder,
        "_site",
        lambda *args: {
            "devices": {slot: {"owner": "S/EV", "feature": "electric_vehicle_storage"}},
            "continuation": "admissible",
            "requested_exceedance_kwh": 0.0,
        },
    )
    for step in range(10, 17):
        controller.model.frame = {
            "outside": ["S"] if step == 10 else [],
            "uncovered": ["g"] if step == 11 else [],
        }
        value = 0.0 if step < 13 else 0.5
        controller._last_proposed_actions = [[value]]
        record = recorder.before(controller, [[value]], step)
        entry = {
            "agent_id": "S",
            "owner_module_id": "S/EV",
            "action_name": "electric_vehicle_storage",
            "requested_value": value,
        }
        if step == 14:
            entry["requested_value"] = 0.0
        ledger = {"time_step": step, "entries": [entry, entry] if step == 15 else [entry]}
        recorder.after(record, {"entity_action_execution": ledger} if step < 16 else {})
    recorder.finish()
    assert not recorder.path.exists()
    result = json.loads(recorder.path.with_suffix(".summary.json").read_text())["periods"][
        "episode"
    ]
    (row,) = result["first_commands"]
    fixed = algorithm == "ThesisMAPPO"
    assert row["first_policy_step"] == (12 if fixed else 10)
    assert row["first_nonzero_policy_step"] == 13
    assert row["first_bau_step"] == (10 if fixed else None)
    assert row["policy_intervals"] == (2 if fixed else 4)
    assert row["bau_fallback_intervals"] == (2 if fixed else 0)
    assert row["first_unverified_step"] == 14
    assert row["unverified_intervals"] == 3
