"""Audit the request accepted by devices separately from intent and the settled meter."""

import json
from types import SimpleNamespace as NS

import pytest
import yaml
from citylearn.internal.electrical_limits import allocate_electrical_service

from algorithms.configuration.project import validate_config
from algorithms.runtime import action_audit as audit


def test_audit_is_opt_in_and_requires_action_audit():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "configs/templates/comparators/local-rbc.yaml"
    config = yaml.safe_load(path.read_text())
    default = validate_config(config)
    assert not default.tracking.action_audit_post_device
    config["tracking"]["action_audit_post_device"] = True
    enabled = validate_config(config)
    assert enabled.pipeline == default.pipeline
    del config["tracking"]["action_audit"]
    with pytest.raises(ValueError, match="requires tracking.action_audit"):
        validate_config(config)


def test_device_caps_start_and_phase_tolerance_match_allocator():
    # 6 kW base + 1 kW programme start on L1. Only 1 kW of the 7 kW
    # charging request and 0.5 kW of the 2 kW storage request are feasible.
    charger = object()
    ops = NS(
        _estimate_non_controllable_base_power=lambda: (6.0, {"L1": 6.0, "L2": 0.0}),
        _split_unassigned_power=lambda total: {"L1": total, "L2": 0.0},
        _split_power_by_connection=lambda power, phase: {phase: power},
        _feasible_charger_power_kw=lambda ch, action, power: (
            min(power, action) if ch is charger else 0
        ),
        _feasible_storage_power_kw=lambda power: min(power, 0.5),
    )
    site = NS(_ops_service=ops, _charger_lookup={"EV": charger}, power_outage=False)
    devices = {
        "car": {
            "feature": "electric_vehicle_storage",
            "owner": "S/EV",
            "phase": "L1",
            "electrical_request_kw": 7.0,
        },
        "battery": {"feature": "electrical_storage", "phase": "L2", "electrical_request_kw": 2.0},
        "programme": {"feature": "start", "electrical_request_kw": 1.0},
    }
    limits = {
        "total": {"import_kw": 8.0},
        "per_phase": {"L1": {"import_kw": 7.0}, "L2": {"import_kw": 0.499995}},
    }
    preview = audit._post_device_request(site, devices, {"car": 1.0}, limits, 900)
    allocation = allocate_electrical_service(
        7.0,
        {"L1": 7.0, "L2": 0.0},
        {
            "EV": {"request_total_kw": 1.0, "request_phase_kw": {"L1": 1.0}},
            "battery": {"request_total_kw": 0.5, "request_phase_kw": {"L2": 0.5}},
        },
        limits["total"],
        limits["per_phase"],
        ("L1", "L2"),
    )
    assert allocation.requested_violation_kw == pytest.approx(1.000005)
    site._electrical_service_allocation = (23, allocation.requested_violation_kw)
    # Suppress the tiny L2 excess and count only the larger scope.
    assert audit._verified_post_device_kwh(site, 23, preview) == pytest.approx(0.25)
    assert audit._verified_post_device_kwh(site, 24, preview) is None
    site._electrical_service_allocation = (24, 2.0)
    assert audit._verified_post_device_kwh(site, 24, preview) is None


@pytest.mark.parametrize(
    "measured,expected", [(0.8, 0.2), (1e-5, 0.0), (0.9, None), (float("nan"), None)]
)
def test_summary_never_substitutes_intent_or_applied_excess(
    tmp_path, monkeypatch, measured, expected
):
    monkeypatch.setattr(audit, "read_applied_meter", lambda *args: {"exceedance_kwh": 0.3})
    monkeypatch.setattr(audit, "_corrections", lambda *args: "corrected")
    controller = NS(
        config={
            "pipeline": [{"algorithm": "ThesisCommunityRBC"}],
            "tracking": {"action_audit_post_device": True, "action_audit_step_export": "summary"},
        },
        env=NS(seconds_per_time_step=900),
    )
    recorder = audit.RequestedActionAudit(
        controller, NS(on_episode_start=lambda **kw: None), 0, True, folder=tmp_path
    )
    for step, value in enumerate((0.0, measured)):
        recorder.live["S"] = (NS(_electrical_service_allocation=(step, value)), step, {}, ())
        check = {
            "continuation": "admissible",
            "requested_exceedance_kwh": 0.7,
            "post_device_request": {"raw_kw": 0.8, "filtered_kwh": 0.2},
            "changed_by_controller": False,
            "reconciliation": "not_applicable",
            "clipped_by_wrapper": False,
            "requested": {"ev": 0.9},
        }
        recorder.after(
            {"step": step, "period": "episode", "sites": {"S": check}},
            {"entity_action_execution": {"time_step": step, "entries": []}},
        )
    recorder.finish()
    assert not recorder.path.exists()
    result = json.loads(recorder.path.with_suffix(".summary.json").read_text())["periods"][
        "episode"
    ]
    assert result["post_device_pre_site_excess_kwh"] == expected
    assert result["requested_exceedance_kwh"] == 1.4
    assert result["applied_exceedance_kwh"] == 0.6
    assert result["counts"].get("unknown_post_device", 0) == int(expected is None)


def test_first_import_limit_change_uses_only_the_current_controller_snapshot():
    rows = {}
    snapshot = NS(
        time_step=5,
        electrical_declarations={
            "A": {"grid_import": {"max": 8.0}},
            "B": {"grid_import": {"max": 8.0}},
        },
    )
    for site, step in (("A", 5), ("B", 6)):
        for t, limit in ((0, 10.0), (step, 8.0), (step + 1, 8.0), (step + 2, 6.0)):
            audit._record_import_limit(rows, site, t, {"total": {"import_kw": limit}}, snapshot)
    assert rows["A"]["first_change"] == {"step": 5, "actual_kw": 8.0, "controller_kw": 8.0}
    assert rows["A"]["changes"] == 2
    assert rows["B"]["first_change"]["controller_kw"] is None


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_native_allocation_before_site_projection_in_both_directions(direction):
    from citylearn.internal.building_ops import BuildingOpsService

    charger = NS(
        max_charging_power=7.0,
        max_discharging_power=7.0,
        get_requested_power_kw=lambda a: 7.0 * a,
        preview_power_kw=lambda a: 2.0 * a,
    )
    limits = {"total": {"import_kw": 10.0, "export_kw": 10.0}, "per_phase": {}}
    site = NS(
        time_step=8,
        seconds_per_time_step=900,
        power_outage=False,
        _electrical_service_limits=limits,
        _charger_lookup={"EV": charger},
        _charger_phase_map={"EV": "L1"},
        _record_charging_constraint_state=lambda **kw: None,
    )
    ops = site._ops_service = BuildingOpsService(site)
    ops._estimate_non_controllable_base_power = lambda *a: (
        9.0 * direction,
        {"L1": 9.0 * direction},
    )
    controls = {
        "car": {
            "feature": "electric_vehicle_storage",
            "owner": "S/EV",
            "phase": "L1",
            "electrical_request_kw": 7.0 * direction,
        }
    }
    preview = audit._post_device_request(site, controls, {"car": direction}, limits, 900)
    assert not hasattr(site, "_electrical_service_allocation")
    adjusted, _ = ops._apply_electrical_service_constraints({"EV": direction}, None, None, None)
    assert adjusted["EV"] == pytest.approx(direction / 7.0)
    assert audit._verified_post_device_kwh(site, 8, preview) == pytest.approx(0.25)


@pytest.mark.parametrize("kind", ["ev_session", "stationary_storage"])
@pytest.mark.parametrize("fraction", [0.61, -0.61])
def test_preview_matches_decoded_entity_command_without_changing_intent(kind, fraction):
    from citylearn.internal.building_ops import BuildingOpsService
    from citylearn.internal.entity_interface import CityLearnEntityInterfaceService

    ev = kind == "ev_session"
    limit = {"import_kw": 2.0, "export_kw": 2.0}
    limits = {"total": limit, "per_phase": {}}
    site = NS(
        name="S",
        time_step=4,
        seconds_per_time_step=900,
        power_outage=False,
        deferrable_appliances=[],
        electrical_storage=NS(nominal_power=7.0),
        electrical_storage_phase_connection="L1",
        _electrical_service_limits=limits,
        _charger_lookup={"EV": NS(max_charging_power=7.0, max_discharging_power=7.0)},
        _charger_phase_map={"EV": "L1"},
        _record_charging_constraint_state=lambda **kw: None,
    )
    ops = site._ops_service = BuildingOpsService(site)
    ops._estimate_non_controllable_base_power = lambda *a: (0.0, {"L1": 0.0})
    groups = [NS(group_id="g", group_type=kind, adapter_target_entity_id="S/EV", enabled=True)]
    slot = "electric_vehicle_storage_EV" if ev else "electrical_storage"
    commands = {slot: fraction}
    _, devices = audit._requested_controls(site, groups, commands, 0.25)
    raw = audit._post_device_request(site, devices, commands, limits, 900)
    preview = audit._entity_post_device_request(site, groups, devices, commands, limits, 900)
    assert not hasattr(site, "_electrical_service_allocation")
    assert commands == {slot: fraction}
    assert devices[slot]["intent_kw"] == devices[slot]["electrical_request_kw"] == fraction * 7

    table = CityLearnEntityInterfaceService._to_2d_array([[fraction]], rows=1, cols=1)
    decoded = float(table[0, 0])
    ops._apply_electrical_service_constraints(
        {"EV": decoded} if ev else None, None if ev else decoded, None, None
    )
    assert audit._verified_post_device_kwh(site, 4, raw) is None
    expected = (abs(decoded) * 7 - 2) / 4
    assert audit._verified_post_device_kwh(site, 4, preview) == pytest.approx(expected, abs=1e-12)
    site._electrical_service_allocation = (4, expected * 4 + 1e-7)
    assert audit._verified_post_device_kwh(site, 4, preview) is None
