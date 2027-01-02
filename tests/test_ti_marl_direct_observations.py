"""Check the TI-MARL table reader against the original V5 observation pathway."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from algorithms.comparators.interface import ComparatorView
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.runtime.step_evidence import audit_view_for
from algorithms.ti_marl.experiments.direct_observations import DirectObservations
from algorithms.ti_marl.runtime.adapters import SimulatorAdapter
from tests.test_ti_marl_policy_runtime import attach_agent
from tests.test_ti_marl_step_cost import controller
from tests.ti_marl_fixtures import entity_payload, stuck_sensor_status, with_series


def test_separate_compiler_and_audit(tmp_path):
    for arm in ("tablesref", "tables", "tableaudit"):
        agent = controller(tmp_path / arm, arm)
        settings = SimpleNamespace(
            typed_interfaces_dir=agent.config["algorithm"]["hyperparameters"]["typed_interfaces_dir"],
            simulator_bindings_path=None, reservation_error_kw=0.1, metered_export_reserve=True,
        )
        audit = audit_view_for(agent.config, ComparatorView, settings)
        assert type(agent.compiler) is (DirectObservations if arm == "tables" else ComparatorCompiler)
        assert type(audit.compiler) is (DirectObservations if arm == "tableaudit" else ComparatorCompiler)
        assert agent.compiler is not audit.compiler


def test_v5_direct_state_and_forecasts(tmp_path):
    sites = ("Building_1", "Building_2", "Building_3")
    agents = [controller(tmp_path / k, k) for k in ("tablesref", "tables")]
    for model in agents:
        attach_agent(model, sites)
        model.on_episode_start(episode=0, training=True)
    for i in range(10):
        payload = with_series(entity_payload(sites, time_step=i, topology_version=int(i >= 6)),
                              sites, step=i)
        payload["tables"]["building"][0,0] += i
        payload["tables"]["storage"][1,0] = i / 10
        if i == 2:
            payload["tables"]["building"][0,0] = np.nan
        if i == 4:
            status = stuck_sensor_status(duration=1, age=0)
            status["active_events"][0]["fault_mode"] = "missing"
            status["sensor_channels"][0].update(fault_mode="missing", availability="UNAVAILABLE")
            payload["meta"]["runtime_status"] = status
        if i >= 8:
            payload["edges"]["charger_to_ev_connected_mask"][:] = 0
            payload["meta"]["runtime_status"]["asset_connections"][0]["connection"] = "DISCONNECTED"
        for model in agents:
            model.set_entity_observation_context(observation_payload=payload, info={})
        original, direct = agents
        a, b = [m._current_snapshot for m in agents]
        assert a == b
        assert a.snapshot_hash == b.snapshot_hash
        assert original.compiler.checkpoint_state() == direct.compiler.checkpoint_state()
        with torch.no_grad():
            first = original.predict([], deterministic=True)
            second = direct.predict([], deterministic=True)
        assert first == second
        if i == 1:
            assert direct.compiler.adapter.plan is not None
    for model in agents:
        state = model.compiler.checkpoint_state()
        model.compiler.load_checkpoint_state(state)
        if model is direct:
            assert model.compiler.adapter.plan is None
        model.on_episode_start(episode=1, training=True)
    assert direct.compiler.adapter.plan is None

def test_following_snapshot_rechecks_live_forecasts_and_reset(tmp_path):
    sites = ("Building_1", "Building_2")
    agents = [controller(tmp_path / k, k) for k in ("tablesref", "tables")]
    original, fast = agents
    for model in agents:
        attach_agent(model, sites)
        model.on_episode_start(episode=0, training=True)
    full_calls = []
    read = SimulatorAdapter._samples

    def counted(adapter, payload, *args):
        if adapter is fast.compiler.adapter:
            full_calls.append(payload["meta"]["time_step"])
        return read(adapter, payload, *args)

    with patch.object(SimulatorAdapter, "_samples", counted):
        previous = None
        for i in range(6):
            payload = with_series(entity_payload(sites, time_step=i), sites, step=i)
            payload["forecasts"]["valid"]["solar_kw"][0, i % 4] = 0
            payload["forecasts"]["published_price"][1, 3] = i % 2
            payload["tables"]["storage"][0, 0] = 0.1 * (i + 1)
            for model in agents:
                if i == 0:
                    model.set_entity_observation_context(observation_payload=payload, info={})
                else:
                    model.set_entity_transition_context(
                        observation_payload=previous, next_observation_payload=payload, info={}
                    )
            if i:
                assert original._next_snapshot.snapshot_hash == fast._next_snapshot.snapshot_hash
                assert original._next_snapshot == fast._next_snapshot
            assert original.compiler.checkpoint_state() == fast.compiler.checkpoint_state()
            if i == 1:
                for model in agents:
                    model.compiler.restore_state(model.compiler.snapshot_state())
            if i == 3:
                for model in agents:
                    model.compiler.load_checkpoint_state(model.compiler.checkpoint_state())
            previous = payload
        assert fast.compiler.adapter.plan is not None
        fast.compiler.reset_runtime_state()
        assert fast.compiler.adapter.plan is None
        assert full_calls == [0, 2, 4]
