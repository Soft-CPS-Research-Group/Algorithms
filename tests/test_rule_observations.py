"""Equivalence and isolation of the Chapter 7 rule observation path."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from algorithms.agents.rbc_agent import RulePolicyBase
from algorithms.comparators.hybrid import HybridComparator
from algorithms.comparators.interface import ComparatorView
from algorithms.comparators.observed_view import _derived
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.comparators.rule_compiler import DirectComparatorCompiler, RuleCompiler
from algorithms.comparators.rule_inputs import RuleAuditView, ThesisRBC
from algorithms.configuration.common import ActionAuditConfig
from algorithms.configuration.forecasts import ForecastRequest
from algorithms.runtime.action_audit import RequestedActionAudit
from algorithms.ti_marl.runtime.adapters import SimulatorAdapter
from tests.ti_marl_fixtures import (
    SIGNALS,
    entity_payload,
    entity_specs,
    stuck_sensor_status,
    with_series,
    write_typed_interfaces,
)


def test_local_checks_preserve_complete_frame_and_site_order(tmp_path):
    sites = ["Building_3", "Building_1", "Building_2"]
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    compilers = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
        for cls in (ComparatorCompiler, RuleCompiler)
    ]
    for compiler in compilers:
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    for step in range(3):
        status = stuck_sensor_status(duration=2, age=step) if step else None
        payload = entity_payload(sites, time_step=step, runtime_status=status)
        payload["tables"]["building"][0, 0] += step
        reference, local = (compiler.compile(payload) for compiler in compilers)
        assert local == reference
        assert local.action_groups and local.constraints


def test_direct_readings_keep_signed_zero_and_do_not_mutate_previous_frames(tmp_path):
    sites = ["Building_1", "Building_2"]
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    compiler = DirectComparatorCompiler(
        contract_version="ti_marl_v1", typed_interfaces_dir=directory
    )
    compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    frames = []
    for step, value in enumerate((0.0, -0.0, 0.75, 0.75, -0.0, 0.0)):
        payload = entity_payload(sites, time_step=step)
        payload["tables"]["building"][0, 0] = value
        frames.append(compiler.compile(payload))
    readings = [
        next(p for p in frame.parts_for(sites[0]) if p.observation_id == "non_shiftable_load")
        for frame in frames
    ]
    assert [p.values[0] for p in readings] == [0, 0, 0.75, 0.75, 0, 0]
    assert [math.copysign(1, p.values[0]) for p in readings] == [1, -1, 1, 1, -1, 1]
    assert readings[1] == replace(readings[0], values=(-0.0,))
    assert readings[1] is not readings[0]
    assert readings[2] is readings[3]


def test_direct_compiler_revalidates_inputs_after_restore_and_reset(tmp_path):
    sites = ["Building_1", "Building_2"]
    compiler = DirectComparatorCompiler(
        contract_version="ti_marl_v1",
        typed_interfaces_dir=write_typed_interfaces(tmp_path / "interfaces", sites),
    )
    compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    for step in range(3):
        compiler.compile(entity_payload(sites, time_step=step))
        assert compiler.adapter.plan is not None
        if step == 0:
            compiler.restore_state(compiler.snapshot_state())
        elif step == 1:
            compiler.load_checkpoint_state(compiler.checkpoint_state())
        else:
            compiler.reset_runtime_state()
        assert compiler.adapter.plan is None


def test_direct_comparator_audit_is_independent_and_keeps_reservations(tmp_path):
    binding = tmp_path / "bindings.json"
    binding.write_text("{}")
    settings = ActionAuditConfig(
        typed_interfaces_dir=str(write_typed_interfaces(tmp_path / "interfaces")),
        simulator_bindings_path=str(binding),
    )
    actor = HybridComparator.__new__(HybridComparator)
    ComparatorView.__init__(actor, settings)
    audit = ComparatorView.for_audit(settings, actor)
    assert type(actor.compiler) is type(audit.compiler) is DirectComparatorCompiler
    assert actor.compiler is not audit.compiler
    assert actor.compiler.health_deriver is not audit.compiler.health_deriver
    assert actor.compiler.adapter is not audit.compiler.adapter
    assert not hasattr(audit, "can_share") and not hasattr(audit, "set_audit_scope")
    for name in ("NormalTargetPolicy", "LocalMPC", "MILP", "TIMARL"):
        view = ComparatorView.for_audit(settings, SimpleNamespace(agent_name=name))
        assert type(view.compiler) is (
            ComparatorCompiler if name == "TIMARL" else DirectComparatorCompiler
        )


def test_electrical_mode_preserves_readings_and_safety_during_faults(tmp_path):
    sites = ["Building_1", "Building_2"]
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    full, electrical = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
        for cls in (ComparatorCompiler, RuleCompiler)
    ]
    electrical.reservation_constraints = False
    for compiler in full, electrical:
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    for step in range(6):
        status = stuck_sensor_status(duration=2, age=step - 2) if 2 <= step < 4 else None
        payload = entity_payload(sites, time_step=step, runtime_status=status)
        payload["tables"]["storage"][0, 0] = step / 10
        expected = full.compile(payload)
        assert expected.constraints
        assert electrical.compile(payload) == replace(expected, constraints=())


def test_full_checks_can_resume_on_the_same_rule_view(tmp_path, monkeypatch):
    sites = ["Building_1", "Building_2"]
    binding = tmp_path / "bindings.json"
    binding.write_text("{}")
    view = RuleAuditView(
        ActionAuditConfig(
            typed_interfaces_dir=str(write_typed_interfaces(tmp_path / "interfaces", sites)),
            simulator_bindings_path=str(binding),
        )
    )
    view.compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    monkeypatch.setattr(view, "_prepare_outlook", lambda snapshot, *_: snapshot)
    controller = SimpleNamespace(
        config={"pipeline": [{"algorithm": "ThesisLocalRBC"}], "tracking": {}},
        model=object(),
        _entity_current_payload={},
        env=SimpleNamespace(seconds_per_time_step=900),
    )
    for episode, scope in enumerate(("full", "electrical", "full")):
        controller.config["tracking"]["action_audit_scope"] = scope
        RequestedActionAudit(controller, view, episode, True, folder=tmp_path)
        snapshot = view._compile_outlook(entity_payload(sites), {})
        assert bool(snapshot.constraints) == (scope == "full")


@pytest.mark.parametrize("algorithm", ["ThesisLocalRBC", "ThesisCommunityRBC"])
def test_electrical_audit_skips_solver_but_counts_requested_and_applied(tmp_path, monkeypatch, algorithm):
    from algorithms.runtime import action_audit

    controller = SimpleNamespace(
        config={
            "pipeline": [{"algorithm": algorithm}],
            "tracking": {"action_audit": {}, "action_audit_step_export": "summary"},
        },
        env=SimpleNamespace(seconds_per_time_step=900),
    )
    view = SimpleNamespace(
        on_episode_start=lambda **kwargs: None,
        set_audit_scope=lambda scope: None,
        snapshot=SimpleNamespace(groups_for=lambda site: ()),
        reservation=lambda *a, **k: pytest.fail("unexpected continuation check"),
    )
    audit = RequestedActionAudit(controller, view, 0, True, folder=tmp_path)
    monkeypatch.setattr(action_audit, "_requested_controls", lambda *a: ({}, {}))
    monkeypatch.setattr(action_audit, "_requested_measurement", lambda *a: {"exceedance_kwh": 0.5})
    monkeypatch.setattr(action_audit, "read_applied_meter", lambda *a: {"exceedance_kwh": 0.1})
    monkeypatch.setattr(action_audit, "_corrections", lambda *a: "corrected")
    check = audit._site("site", None, {}, {})
    check.update(
        changed_by_controller=False, reconciliation="not_applicable", clipped_by_wrapper=False
    )
    audit.live["site"] = (None, 0, {}, ())
    audit.after(
        {"step": 0, "period": "episode", "sites": {"site": check}},
        {"entity_action_execution": {"time_step": 0, "entries": []}},
    )
    audit.finish()
    assert not audit.path.exists()
    summary = json.loads(audit.path.with_suffix(".summary.json").read_text())
    assert summary["action_audit_scope"] == "electrical"
    period = summary["periods"]["episode"]
    assert period["site_decisions"] == period["counts"]["not_checked"] == 1
    assert "unknown" not in period["counts"]
    assert period["correction_numerator"] == period["correction_denominator"] == 1
    assert period["requested_exceedance_kwh"] == 0.5
    assert period["applied_exceedance_kwh"] == 0.1


def test_direct_tables_follow_live_readings_and_fall_back_on_changes(tmp_path, monkeypatch):
    sites = ("Building_1", "Building_2")
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    reference, rules = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
        for cls in (ComparatorCompiler, RuleCompiler)
    ]
    for compiler in (reference, rules):
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    reads = []
    sample = SimulatorAdapter._samples

    def count(adapter, payload, *args):
        if adapter is rules.adapter:
            reads.append(payload["meta"]["time_step"])
        return sample(adapter, payload, *args)

    monkeypatch.setattr(SimulatorAdapter, "_samples", count)
    for step in range(10):
        payload = entity_payload(sites, time_step=step, topology_version=int(step >= 6))
        payload["tables"]["building"][0, 0] += step
        payload["tables"]["storage"][1, 0] = step / 10
        if step == 2:
            payload["tables"]["building"][0, 0] = float("nan")
        if step == 4:
            status = stuck_sensor_status(duration=1, age=0)
            status["active_events"][0]["fault_mode"] = "missing"
            status["sensor_channels"][0].update(fault_mode="missing", availability="UNAVAILABLE")
            payload["meta"]["runtime_status"] = status
        if step >= 8:
            payload["edges"]["charger_to_ev_connected_mask"][:] = 0
            payload["meta"]["runtime_status"]["asset_connections"][0]["connection"] = "DISCONNECTED"
        assert rules.compile(payload) == reference.compile(payload)
        assert rules.adapter.tables is None and rules.adapter.full_samples is None
    assert reads == [0, 2, 3, 4, 5, 6, 8]
    # External consumers of the adapter still get a self-contained frame.
    assert rules.adapter.to_frame(payload).samples == reference.adapter.to_frame(payload).samples


@pytest.mark.parametrize("compiler_type", [DirectComparatorCompiler, RuleCompiler])
def test_connection_refresh_keeps_other_sites_live(tmp_path, monkeypatch, compiler_type):
    sites = ("Building_1", "Building_3", "Building_2")
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    reference, direct = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
        for cls in (ComparatorCompiler, compiler_type)
    ]
    for compiler in (reference, direct):
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)

    visits = {}
    sample = SimulatorAdapter._samples

    def track(adapter, payload, rows, owners, agents, *rest):
        if adapter is direct.adapter:
            visits.setdefault(payload["meta"]["time_step"], []).extend(agents)
        return sample(adapter, payload, rows, owners, agents, *rest)

    monkeypatch.setattr(SimulatorAdapter, "_samples", track)
    for step in range(10):
        payload = entity_payload(sites, time_step=step)
        connections = payload["meta"]["runtime_status"]["asset_connections"]
        event = connections[0]
        event.update(target_type="charger", target_id=event["source_id"])
        if step in (2, 3):
            payload["edges"]["charger_to_ev_connected_mask"][:] = 0
            payload["tables"]["charger"][0, 0] = 0
            event.update(connection="DISCONNECTED", availability="UNAVAILABLE")
        if step == 6:
            connections.clear()
        if step == 8:
            event["target_id"] = "*"
        payload["tables"]["building"][1, 0] = step / 2
        payload["tables"]["storage"][2, 0] = step / 10
        assert direct.compile(payload) == reference.compile(payload)
        assert direct.checkpoint_state() == reference.checkpoint_state()

    assert visits[0] == visits[8] == visits[9] == list(sites)
    assert 1 not in visits
    for step in (2, 4, 6, 7):
        assert visits[step] == [sites[0]]
    assert all(agents == [sites[0]] for step, agents in visits.items() if 1 <= step < 8)


def test_ev_move_refreshes_both_sites_only(tmp_path, monkeypatch):
    sites = ("Building_1", "Building_2", "Building_3")
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    reference, direct = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
        for cls in (ComparatorCompiler, RuleCompiler)
    ]
    specs = entity_specs(sites)
    for key in ("tables", "actions"):
        specs[key]["charger"]["ids"] = ["Building_1/charger_1", "Building_2/charger_1"]
    for compiler in (reference, direct):
        compiler.attach_entity_specs(specs, seconds_per_time_step=900)
    visits = []
    sample = SimulatorAdapter._samples

    def track(adapter, payload, rows, owners, agents, *rest):
        if adapter is direct.adapter:
            visits.append(tuple(agents))
        return sample(adapter, payload, rows, owners, agents, *rest)

    monkeypatch.setattr(SimulatorAdapter, "_samples", track)
    for step, charger in enumerate((0, 1, 0)):
        payload = entity_payload(sites, time_step=step)
        payload["tables"]["charger"] = payload["tables"]["charger"].repeat(2, axis=0)
        payload["tables"]["charger"][1 - charger, 0] = 0
        edges = payload["edges"]
        edges["building_to_charger"] = [[0, 0], [1, 1]]
        edges["charger_to_ev_connected"] = [[charger, 0]]
        payload["meta"]["runtime_status"]["asset_connections"].clear()
        assert direct.compile(payload) == reference.compile(payload)
    assert visits == [sites, sites[:2], sites[:2]]


def test_inventory_reuse_does_not_cache_measurements_or_external_flags(tmp_path):
    sites = ("Building_1", "Building_2")
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    reference, direct = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
        for cls in (ComparatorCompiler, RuleCompiler)
    ]
    for compiler in (reference, direct):
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    first, second = (entity_payload(sites, time_step=step) for step in (0, 1))
    second["tables"]["building"][0, 0] += 2
    second["edges"]["charger_to_ev_connected_mask"][:] = 0
    original = direct.compile(first)
    assert original == reference.compile(first)
    current = direct.compile(second)
    assert current == reference.compile(second)
    assert current.entities is original.entities
    assert current.modules is original.modules
    assert current.dependencies is original.dependencies
    assert current.observation_parts != original.observation_parts
    assert all(
        not e.values and not e.feature_names and e.entity_type != "ev" for e in current.entities
    )
    assert all(m.module_type != "ev" for m in current.modules)

    # A caller-supplied frame has no table layout guarantee.
    frame = direct.adapter.to_frame(entity_payload(sites, time_step=2))
    frame = replace(
        frame,
        entities=tuple(
            replace(e, active=False) if e.entity_type == "building" else e for e in frame.entities
        ),
    )
    external = direct.compile_frame(frame)
    assert external == reference.compile_frame(frame)
    assert external.modules != current.modules
    changed = entity_payload(sites, time_step=3)
    changed["tables"]["pv"] = changed["tables"]["building"][:1, :1]
    specs = entity_specs(sites)
    specs["tables"]["pv"]["ids"] = ["new_panel"]
    changed["edges"]["building_to_pv"] = [[1, 0]]
    for compiler in (reference, direct):
        compiler.attach_entity_specs(specs, seconds_per_time_step=900)
    attached = direct.compile(changed)
    assert attached == reference.compile(changed)
    assert any(
        e.entity_id == "new_panel" and e.owner_agent_id == sites[1] for e in attached.entities
    )


def test_cached_scale_keeps_live_range_checks_and_recovery(tmp_path):
    sites = ("Building_1", "Building_2")
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    reference, direct = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
        for cls in (ComparatorCompiler, RuleCompiler)
    ]
    for compiler in (reference, direct):
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    readings = []
    for step, value in enumerate((0.5, 0.5, 0.5, 1.25, 1.25, -0.0, 0.5)):
        payload = entity_payload(sites, time_step=step)
        payload["tables"]["storage"][1, 0] = value
        frame = direct.compile(payload)
        assert frame == reference.compile(payload)
        readings.append(next(p for p in frame.parts_for(sites[1]) if p.observation_id == "soc"))
    assert readings[1] is readings[2]
    assert all(p.normalisation == "identity" for p in readings)
    assert not readings[3].valid and readings[3].values == (0.0,)
    assert readings[3] is readings[4]
    assert readings[5].valid and math.copysign(1, readings[5].values[0]) == -1
    assert readings[6] == readings[0]

    base = readings[5]
    same = _derived(base, (base,), lambda value: value, update=direct.update_reading)
    assert same is base
    flipped = _derived(base, (base,), abs, update=direct.update_reading)
    assert math.copysign(1, flipped.values[0]) == 1
    older = replace(base, age_seconds=0.25, estimated=True)
    revised = _derived(base, (older,), lambda value: value, update=direct.update_reading)
    assert revised == older
    assert revised is not base


def test_reattachment_rebinds_columns_without_changing_site_indices(tmp_path):
    sites = ("Building_1", "Building_2")
    compiler = RuleCompiler(
        contract_version="ti_marl_v1",
        typed_interfaces_dir=write_typed_interfaces(tmp_path / "interfaces", sites),
    )
    specs = entity_specs(sites)
    compiler.attach_entity_specs(specs, seconds_per_time_step=900)
    first = compiler.compile(entity_payload(sites))
    payload = entity_payload(sites)
    fields = specs["tables"]["building"]["features"]
    fields[0], fields[1] = fields[1], fields[0]
    table = payload["tables"]["building"]
    table[:, [0, 1]] = table[:, [1, 0]]
    compiler.attach_entity_specs(specs, seconds_per_time_step=900)
    assert compiler.compile(payload) == first
    assert compiler.compile(payload) == first


def test_deferrable_names_follow_mutated_layout_and_do_not_leak_changes():
    prefixes = RulePolicyBase._deferrable_observation_prefixes
    names = {"deferrable_appliance::washer::running": 0, "hour": 1}
    prefixes(names).clear()
    assert prefixes(names) == ["deferrable_appliance::washer"]
    del names["deferrable_appliance::washer::running"]
    names["deferrable_appliance_dryer_pending"] = 0
    assert prefixes(names) == ["deferrable_appliance_dryer"]


@pytest.mark.parametrize("algorithm", ["ThesisLocalRBC", "ThesisCommunityRBC"])
def test_only_matching_causal_observations_are_shared(tmp_path, algorithm, monkeypatch):
    sites = ["Building_2", "Building_3"]
    binding = tmp_path / "bindings.json"
    binding.write_text("{}")
    settings = ActionAuditConfig(
        typed_interfaces_dir=str(write_typed_interfaces(tmp_path / "interfaces", sites)),
        simulator_bindings_path=str(binding),
    )
    schema = tmp_path / "schema.json"
    schema.write_text('{"buildings": {}}')
    config = {
        "algorithm": {
            "name": algorithm,
            "hyperparameters": {**settings.model_dump(), "local_rule": {}},
        },
        "training": {"seed": 22, "episodes": 0},
        "simulator": {"topology_mode": "static", "dataset_path": str(schema)},
        "pipeline": [{"algorithm": algorithm}],
    }
    model = ThesisRBC(config)
    view = ComparatorView.for_audit(settings, model)
    request = ForecastRequest(signals=SIGNALS)
    payload = with_series(entity_payload(sites), sites)
    controller = SimpleNamespace(
        model=model,
        config=config,
        env=SimpleNamespace(seconds_per_time_step=900),
        _forecast_requests={(0, 0): request},
        _entity_current_payload=payload,
        _entity_current_info={},
        _entity_topology_version=0,
        _timed_entity_info=lambda info: info,
    )
    assert view.can_share(controller)
    assert type(ComparatorView.for_audit(settings, object())) is ComparatorView
    assert not RequestedActionAudit(controller, view, 0, False, folder=tmp_path).shared_observation
    for update in ({"hours": 6}, {"signals": ["solar_kw"]}, {"method": "actual_future"}):
        controller._forecast_requests[0, 0] = request.model_copy(update=update)
        assert not view.can_share(controller)
    controller._forecast_requests[0, 0] = request
    payload["meta"]["forecast_observations"]["method"] = "actual_future"
    assert not view.can_share(controller)
    payload["meta"]["forecast_observations"]["method"] = "daily_persistence"
    model.settings.reservation_error_kw = 1.0
    assert not view.can_share(controller)
    model.settings.reservation_error_kw = None
    config["simulator"]["topology_mode"] = "dynamic"
    assert not view.can_share(controller)
    config["simulator"]["topology_mode"] = "static"

    audit = RequestedActionAudit(controller, view, 0, True, folder=tmp_path)
    audit.layout = 0
    assert audit.shared_observation
    snapshot = SimpleNamespace(time_step=0, topology_version=0, agent_ids=sites)
    monkeypatch.setattr(view, "_compile_outlook", lambda *args: snapshot)
    monkeypatch.setattr(model, "_compile_outlook", lambda *args: pytest.fail("duplicate frame"))
    audit.prepare_decision(controller)
    model.set_entity_observation_context(observation_payload=payload)
    assert model.snapshot is view.snapshot is snapshot
    monkeypatch.setattr(model, "predict", lambda *args, **kwargs: [[0], [1]])
    monkeypatch.setattr(
        "algorithms.runtime.evaluation.model_modules", lambda *_: pytest.fail("module scan")
    )
    assert model.decide([], deterministic=True) == [[0], [1]]


def test_rule_ev_context_is_only_reused_for_an_unchanged_input(monkeypatch):
    from algorithms.agents.baseline_policies import RBCSmartLocalPolicy

    rule = RBCSmartLocalPolicy.__new__(RBCSmartLocalPolicy)
    rule._decision_ev_readings = {}
    calls = []

    def read(*args):
        calls.append(args)
        return {"soc": len(calls)}

    monkeypatch.setattr(rule, "_read_ev_context", read)
    row, cols, binding = object(), {}, object()
    read_context = rule._connected_ev_context
    read_context(0, row, cols, binding, "ev")["soc"] = 999
    assert read_context(0, row, cols, binding, "ev") == {"soc": 1}
    assert read_context(0, row, cols, object(), "ev") == {"soc": 2}
    assert read_context(0, object(), cols, binding, "ev") == {"soc": 3}
    rule._decision_ev_readings = None
    assert read_context(0, row, cols, binding, "ev") == {"soc": 4}


def test_local_safety_matches_reference_during_outage_and_actuator_recovery(tmp_path):
    sites = ["Building_1", "Building_2"]
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    original, direct = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
        for cls in (ComparatorCompiler, DirectComparatorCompiler)
    ]
    for compiler in (original, direct):
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    for step in range(6):
        frame = entity_payload(sites, time_step=step)
        state = frame["meta"]["runtime_status"]
        if step == 1:
            state["actuator_channels"] = [
                dict(
                    event_id="storage-dropout",
                    target_type="storage",
                    target_id="Building_1/electrical_storage",
                    target_feature="electrical_storage",
                    availability="UNAVAILABLE",
                    quality="INVALID",
                    fault_mode="dropout",
                )
            ]
        if step == 3:
            state["asset_availability"] = [
                dict(
                    event_id="outage",
                    target_type="district",
                    target_id="*",
                    target_feature="both",
                    availability="UNAVAILABLE",
                    quality="INVALID",
                    fault_mode="grid_outage",
                )
            ]
        expected = original.compile(frame)
        assert direct.compile(frame) == expected
        assert direct.checkpoint_state() == original.checkpoint_state()
        if step in {1, 3}:
            assert expected.closure_log


def test_full_auditor_matches_unpartitioned_safety_and_limits(tmp_path):
    from algorithms.ti_marl.compiler.compiler import TypedInterfaceCompiler

    class Reference(ComparatorCompiler):
        _apply_safety = TypedInterfaceCompiler._apply_safety
        _sample_validation = staticmethod(TypedInterfaceCompiler._sample_validation)

        _base_limits = TypedInterfaceCompiler._constraints

    sites = ["Building_1", "Building_3", "Building_2"]
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    reference, candidate = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
        for cls in (Reference, ComparatorCompiler)
    ]
    for compiler in (reference, candidate):
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    for step in range(4):
        payload = entity_payload(sites, time_step=step)
        payload["tables"]["building"][1, 0] += step
        if step == 1:
            payload["meta"]["runtime_status"]["asset_availability"] = [
                dict(
                    event_id="loss",
                    target_type="district",
                    target_id="*",
                    target_feature="both",
                    availability="UNAVAILABLE",
                    quality="INVALID",
                    fault_mode="grid_outage",
                )
            ]
        expected = reference.compile(payload)
        actual = candidate.compile(payload)
        assert actual == expected
        assert candidate.checkpoint_state() == reference.checkpoint_state()
        assert actual.constraints
        if step == 1:
            assert actual.closure_log
