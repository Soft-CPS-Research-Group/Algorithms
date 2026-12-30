"""Equivalence and isolation of the Chapter 7 rule observation path."""

from types import SimpleNamespace

import pytest

from algorithms.agents.rbc_agent import RulePolicyBase
from algorithms.comparators.interface import ComparatorView
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.comparators.rule_compiler import RuleCompiler
from algorithms.comparators.rule_inputs import ThesisRBC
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
