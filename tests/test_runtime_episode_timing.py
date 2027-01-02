"""Timing of the simulated interval, adapter, checks and controller must be disjoint."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from algorithms.runtime import action_audit, loop, simulator
from tests.test_wrapper_entity_mode import _DummyEntityEnv, _entity_config, _EpisodeModeModel
from utils.wrapper_citylearn import Wrapper_CityLearn


class Clock:
    elapsed = 0.0

    def perf_counter(self):
        return self.elapsed

    time = monotonic = perf_counter


@pytest.mark.parametrize("enabled", [True, False])
def test_adapter_does_not_change_physical_duration_or_info(monkeypatch, enabled):
    clock = Clock()
    monkeypatch.setattr(simulator, "time", clock)
    actions = [0.0]
    info = {"duration_seconds": 900.0}

    def step(given):
        assert given is actions
        clock.elapsed += 0.25
        return [[0.0]], [1.0], False, False, info

    env = SimpleNamespace(step=Mock(side_effect=step))
    adapter = simulator.SimulatorAdapter(env)
    adapter.profile_env_step = enabled
    transition = adapter.step(actions)
    env.step.assert_called_once_with(actions)
    assert transition.as_tuple() == ([[0.0]], [1.0], False, False, info)
    assert transition.duration_seconds == 900.0
    assert info == {"duration_seconds": 900.0}
    assert adapter.last_env_step_seconds == (0.25 if enabled else None)


@pytest.mark.parametrize("enabled", [True, False])
def test_episode_totals_include_unsampled_steps_and_keep_flush_separate(monkeypatch, enabled):
    clock = Clock()
    monkeypatch.setattr(loop, "time", clock)
    monkeypatch.setattr(simulator, "time", clock)
    monkeypatch.setattr(loop, "metrics_active", lambda _: False)
    env = _DummyEntityEnv()
    config = _entity_config()
    config["tracking"].update(
        runtime_profiling_enabled=enabled,
        runtime_profiling_interval=2,
        progress_updates_enabled=False,
        action_audit={"typed_interfaces_dir": "unused", "simulator_bindings_path": "unused"},
    )
    config["metadata"] = {"run_name": "tm312-lab-gpu-base-72203"}
    controller = Wrapper_CityLearn(env=env, config=config, job_id="episode-timing")
    controller.local_metrics_logger = Mock()
    model = _EpisodeModeModel()
    controller.set_model(model)

    def cost(obj, method, seconds):
        original = getattr(obj, method)

        def measured(*args, **kwargs):
            clock.elapsed += seconds
            return original(*args, **kwargs)

        monkeypatch.setattr(obj, method, measured)

    timer = Mock()
    timer.metrics.return_value = {"Runtime/audit_observe_calls": 2}
    audit = Mock(
        shared_observation=False, decision_ns=None, view=SimpleNamespace(audit_timer=timer)
    )
    audit.before.return_value = {"sites": {}}
    monkeypatch.setattr(action_audit, "RequestedActionAudit", lambda *args: audit)
    evidence = Mock()
    evidence.metrics.return_value = {"evidence": 1.0}
    monkeypatch.setitem(
        sys.modules,
        "algorithms.runtime.step_evidence",
        SimpleNamespace(audit_view_for=lambda *args: object(), EpisodeEvidence=lambda: evidence),
    )
    cost(env, "step", 1)
    cost(controller.simulator, "_with_decision_evidence", 2)
    cost(model, "predict", 3)
    cost(audit, "before", 4)
    cost(audit, "after", 5)
    cost(controller, "_shape_rewards", 6)
    cost(model, "update", 7)
    cost(model, "on_episode_end", 8)

    controller.learn(episodes=1, deterministic=False)
    assert env._step_count == 2
    assert model.update_calls == 1  # the dummy switches topology at its last step
    assert evidence.observe.call_count == (2 if enabled else 0)
    rows = [c.args[0] for c in controller.local_metrics_logger.log.call_args_list]
    (summary,) = [row for row in rows if "Episode_Duration" in row]
    if not enabled:
        assert not any(key.startswith("Runtime/") for row in rows for key in row)
        timer.metrics.assert_not_called()
        assert "evidence" not in summary
        return
    (sample,) = [row for row in rows if "Runtime/simulator_seconds" in row]
    assert sample["Runtime/simulator_seconds"] == 1
    assert sample["Runtime/adapter_seconds"] == 2
    assert sample["Runtime/env_step_seconds"] == 3
    assert sample["Runtime/audit_before_seconds"] == 4
    assert sample["Runtime/audit_after_seconds"] == 5
    timer.metrics.assert_called_once_with()
    assert summary["Runtime/audit_observe_calls"] == 2
    assert summary["evidence"] == 1.0
    assert summary["Runtime/episode_steps"] == 2
    for phase, seconds in {
        "simulator": 2,
        "adapter": 4,
        "predict": 6,
        "audit_before": 8,
        "audit_after": 10,
        "other": 12,
        "update": 7,
        "step": 49,
        "model_end": 8,
    }.items():
        assert summary[f"Runtime/episode_{phase}_seconds"] == seconds
