"""Full, independent observation and reservation audit for the V5 timing pair."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from algorithms.comparators.interface import ComparatorView
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.runtime import action_audit
from algorithms.runtime.step_evidence import EpisodeEvidence, audit_view_for
from algorithms.ti_marl.experiments.audit_preparation import AuditCompiler
from algorithms.ti_marl.experiments.forecast_grid import AlignedForecastInputs
from algorithms.ti_marl.experiments.observation_fields import DirectFieldCompiler
from algorithms.ti_marl.runtime.forecasts import ForecastInputs
from tests.test_ti_marl_community_episodes import SyntheticCommunity, _recipe
from tests.test_ti_marl_neural_replay import _model
from tests.test_ti_marl_policy_runtime import attach_agent
from tests.ti_marl_fixtures import with_series


def _settings(interfaces):
    return NS(
        typed_interfaces_dir=str(interfaces),
        simulator_bindings_path=None,
        reservation_error_kw=0.1,
        metered_export_reserve=True,
        issued_forecasts_path=None,
        ev_service_tolerance_ratio=0.05,
        reserve_programmes_in_certified_window=True,
        reservation_budget_seconds=5,
    )


@pytest.mark.parametrize("seed", [72203, 72204])
def test_named_audit_only(tmp_path, seed):
    for arm in ("integratedref", "integrated"):
        name = f"tm312-lab-gpu-{arm}-{seed}"
        agent = _model(tmp_path / arm, name, seed)
        sites = ("Building_2", "Building_1")
        attach_agent(agent, sites)
        settings = _settings(agent.config["algorithm"]["hyperparameters"]["typed_interfaces_dir"])
        view = audit_view_for(agent.config, ComparatorView, settings)
        view.on_episode_start(episode=0, training=True)
        attach_agent(view, sites)
        assert type(agent.compiler) is (
            DirectFieldCompiler if arm == "integrated" else ComparatorCompiler
        )
        assert type(agent.forecasts) is (
            AlignedForecastInputs if arm == "integrated" else ForecastInputs
        )
        assert agent.compiler is not view.compiler and agent.forecasts is not view.forecasts
        assert type(view.compiler) is (AuditCompiler if arm == "integrated" else ComparatorCompiler)
        assert type(view.forecasts) is (
            AlignedForecastInputs if arm == "integrated" else ForecastInputs
        )
        file = agent.save_checkpoint(tmp_path / arm, 1631)
        payload = torch.load(file, map_location="cpu", weights_only=False)
        assert payload["lab"] == dict(arm=arm, seed=seed, run_name=name, version=1)
        with pytest.raises(ValueError, match="integrated"):
            _model(tmp_path, name, 1)
        with pytest.raises(ValueError, match="integrated"):
            _model(tmp_path, name, seed, "evaluate")
    for other in (name + "-e3", name + "x", name.replace("gpu", "cpu"), name[:-1] + "1"):
        assert (
            type(audit_view_for({"metadata": {"run_name": other}}, ComparatorView, settings))
            is ComparatorView
        )


def _observer(path, arm, sites, interfaces):
    env = SyntheticCommunity(
        dict(buildings=sites, mixed_equipment=False),
        interface="entity",
        topology_mode="dynamic",
        central_agent=False,
        simulation_start_time_step=0,
        simulation_end_time_step=30,
    )
    for b in env.buildings:
        b.time_step = 0
        b._ops_service = NS(
            _storage_requested_power_kw=lambda value: value * 5.0,
            _estimate_non_controllable_base_power=lambda: (2.0, {"L1": 2.0}),
            _split_power_by_connection=lambda power, phase: {phase: power},
            _current_phase_names=lambda: ["L1"],
        )
        b.electrical_storage = NS(nominal_power=5.0)
        b.electrical_storage_phase_connection = "L1"
        b.electrical_service_enabled = True
        b.deferrable_appliances = []
        b._charger_lookup = {}
        b.power_outage = False
        b.net_electricity_consumption = [0.5] * 32

    def attach(*, model):
        model.attach_environment(
            metadata=dict(
                interface="entity",
                entity_specs=env.entity_specs,
                building_names=sites,
                seconds_per_time_step=900,
            ),
            action_names=env.action_names,
            action_space=env.flat_action_space,
        )

    controller = NS(
        config=dict(
            pipeline=[dict(algorithm="TIMARL")],
            tracking={"action_audit_step_export": "summary"},
            metadata={"run_name": f"tm312-lab-gpu-{arm}-72203"},
        ),
        model=NS(method_variant="V5-Choice-Critic"),
        env=env,
        _entity_topology_version=0,
        _attach_model_environment_metadata=attach,
        _timed_entity_info=lambda x: x,
        _entity_current_info={},
    )
    view = audit_view_for(controller.config, ComparatorView, _settings(interfaces))
    return controller, action_audit.RequestedActionAudit(controller, view, 0, False, folder=path)


def _ratings(building):
    return {"total": {"import_kw": 13.8, "export_kw": 13.8}}


def _prepare(controller, step):
    env = controller.env
    env.time_step = step
    payload = with_series(env._frame(), env.building_names, step=step)
    payload["tables"]["building"][:, 0] = 0.75
    payload["tables"]["storage"][:, 0] = (5 + step % 3) / 10
    payload["forecasts"]["valid"]["solar_kw"][0, step + 1] = 0
    payload["forecasts"]["price_per_kwh"][-1, 0] = -0.0
    controller._entity_current_payload = payload
    for b in env.buildings:
        b.time_step = step
    controller._last_proposed_actions = [[(step % 3 - 1) * 0.2] for _ in env.buildings]
    return controller._last_proposed_actions


@pytest.mark.parametrize("arm", ["integrated", "assemblycuda"])
def test_audit_record_evidence_and_invalidation(tmp_path, monkeypatch, arm):
    _recipe(tmp_path)
    sites = ["Site_B", "Site_D"]
    monkeypatch.setattr(action_audit, "_service_limits_at", _ratings)
    cases = [
        (*_observer(tmp_path / k, k, sites, tmp_path / "interfaces"), EpisodeEvidence())
        for k in ("integratedref", arm)
    ]
    ref, fast = [audit.view for _, audit, _ in cases]
    for step in range(8):
        records = []
        for controller, audit, digest in cases:
            actions = _prepare(controller, step)
            payload = controller._entity_current_payload
            if step == 2:
                payload["tables"]["storage"][0, 0] = np.nan
            if step == 4:
                payload["meta"]["forecast_observations"]["method"] = "actual_future"
            if step == 5:
                controller._entity_topology_version = 1
            payload["meta"]["topology_version"] = controller._entity_topology_version
            info = {"entity_action_execution": {"time_step": step, "entries": []}}
            record = audit.before(controller, actions, step)
            audit.after(record, info)
            digest.observe(actions, [0.0], record, info)
            record.pop("check_seconds")
            records.append(record)
            if step == 0:
                for site in sites:
                    assert record["sites"][site]["checked_continuation"] == "admissible", record
                    assert record["sites"][site]["requested_exceedance_kwh"] == 0
        assert records[0] == records[1]
        assert cases[0][2].metrics() == cases[1][2].metrics()
        assert ref.snapshot == fast.snapshot
        assert ref.snapshot.snapshot_hash == fast.snapshot.snapshot_hash
        assert ref.forecasts.history == fast.forecasts.history
        assert ref.forecasts.policy_history == fast.forecasts.policy_history
        assert ref.compiler.checkpoint_state() == fast.compiler.checkpoint_state()
        if step in (1, 6):
            assert fast.compiler.adapter.plan is not None
            for view in (ref, fast):
                if step == 1:
                    view.restore_topology_state(view.snapshot_topology_state())
                else:
                    view.compiler.load_checkpoint_state(view.compiler.checkpoint_state())
            assert fast.compiler.adapter.plan is None
    for view in (ref, fast):
        metrics = view.audit_timer.metrics()
        assert metrics["Runtime/audit_observe_calls"] == 8
        assert metrics["Runtime/audit_reservation_calls"] == 16
        assert 0 < metrics["Runtime/audit_check_request_calls"] <= 16
        view.on_episode_start(episode=1, training=True)
        assert not any(view.audit_timer.metrics().values())
    assert fast.compiler.adapter.plan is None
    assert type(fast.forecasts) is AlignedForecastInputs


@pytest.mark.parametrize("arm", ["integratedref", "integrated", "assemblycuda"])
def test_meter_only_misses_contract_disagreement(arm, tmp_path, monkeypatch):
    from algorithms.ti_marl.learning.operating_reward import (
        OPTIONAL_TERMS,
        TERM_WEIGHTS,
        MissingRewardEvidence,
        operating_reward,
    )

    _recipe(tmp_path)
    sites = ["Site_B"]
    ctrl, audit = _observer(tmp_path / arm, arm, sites, tmp_path / "interfaces")
    actions = _prepare(ctrl, 0)
    # The independent contract promises 13.8 kW. The applied limit differs.
    monkeypatch.setattr(
        action_audit,
        "_service_limits_at",
        lambda b: {"total": {"import_kw": 8.0, "export_kw": 13.8}},
    )
    record = audit.before(ctrl, actions, 0)
    check = record["sites"]["Site_B"]
    assert check["requested_exceedance_kwh"] is None
    assert "differs" in check["contract_rating_issue"]
    measured = action_audit.measure_requested_exceedance(
        ctrl.env,
        audit.view.snapshot,
        audit.view.codec.building_names,
        audit.view.codec.action_names,
        actions,
    )
    assert measured == 0.0
    info = {"thesis_reward_terms": dict.fromkeys((*TERM_WEIGHTS, *OPTIONAL_TERMS), 0.0)}
    assert operating_reward(info, reference_sites=1).value == 0
    info["contract_rating_issues"] = {"Site_B": check["contract_rating_issue"]}
    with pytest.raises(MissingRewardEvidence, match="proposal_exceedance_kwh"):
        operating_reward(info, reference_sites=1)
