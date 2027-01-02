"""Compact evaluation timing for a community, independent of site count."""

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import yaml

from algorithms.configuration.project import validate_config
from algorithms.runtime import loop
from algorithms.runtime.action_audit import RequestedActionAudit


def test_timing_requires_audit_and_preserves_policy():
    path = Path("configs/templates/comparators/local-rbc.yaml")
    recipe = yaml.safe_load(path.read_text())
    default = validate_config(recipe)
    assert not default.tracking.action_audit_decision_timing
    recipe["tracking"]["action_audit_decision_timing"] = True
    timed = validate_config(recipe)
    assert timed.tracking.action_audit_decision_timing
    assert timed.pipeline == default.pipeline
    del recipe["tracking"]["action_audit"]
    with pytest.raises(ValueError, match="requires tracking.action_audit"):
        validate_config(recipe)


def recorder(folder, *, enabled=True, deterministic=True):
    controller = NS(
        config={
            "pipeline": [{"algorithm": "ThesisLocalRBC"}],
            "tracking": {
                "action_audit_step_export": "summary",
                "action_audit_decision_timing": enabled,
            },
        },
        env=NS(seconds_per_time_step=900),
    )
    return RequestedActionAudit(
        controller, NS(on_episode_start=lambda **kw: None), 0, deterministic, folder=folder
    )


def test_deadline_is_inclusive_and_followup_is_separate(tmp_path):
    audit = recorder(tmp_path)
    audit.decision_ns["scored_week"].extend([9_999_999_999, 10_000_000_000, 10_000_000_001])
    audit.decision_ns["service_followup"].append(1_500_000)
    for step in range(4):
        period = "scored_week" if step < 3 else "service_followup"
        audit.after({"period": period, "step": step, "sites": {}}, {})
    audit.finish()
    assert not audit.path.exists()
    periods = json.loads(audit.path.with_suffix(".summary.json").read_text())["periods"]
    scored = periods["scored_week"]["decision_timing"]
    assert scored["decisions"] == 3 and scored["late_decisions"] == 1
    assert scored["on_time_fraction"] == pytest.approx(2 / 3)
    assert scored["median_ms"] == 10_000
    assert 10_000 < scored["p95_ms"] < scored["p99_ms"] < scored["max_ms"]
    followup = periods["service_followup"]["decision_timing"]
    assert followup["decisions"] == 1 and followup["on_time_fraction"] == 1
    assert followup["p99_ms"] == 1.5


@pytest.mark.parametrize("durations", [[], [-1], [1, 2]])
def test_incomplete_or_invalid_clock_cannot_claim_a_score(tmp_path, durations):
    audit = recorder(tmp_path)
    audit.decision_ns["episode"].extend(durations)
    audit.after({"period": "episode", "step": 0, "sites": {}}, {})
    with pytest.raises(ValueError, match="per audited interval"):
        audit.finish()
    assert not audit.path.with_suffix(".summary.json").exists()


@pytest.mark.parametrize("settings", [{"enabled": False}, {"deterministic": False}])
def test_untimed_episodes_leave_summary_unchanged(tmp_path, settings):
    audit = recorder(tmp_path, **settings)
    assert audit.decision_ns is None
    audit.after({"period": "episode", "step": 0, "sites": {}}, {})
    audit.finish()
    periods = json.loads(audit.path.with_suffix(".summary.json").read_text())["periods"]
    assert "decision_timing" not in periods["episode"]
    assert "process_peak_rss_bytes" not in json.loads(
        audit.path.with_suffix(".summary.json").read_text()
    )


@pytest.mark.parametrize("peak,expected", [(1200, 1228800), (0, None)])
def test_process_peak_is_recorded_once_in_bytes(tmp_path, monkeypatch, peak, expected):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr("sys.platform", "linux")
    usage = Mock(return_value=NS(ru_maxrss=peak))
    monkeypatch.setattr(resource, "getrusage", usage)
    audit = recorder(tmp_path)
    audit.decision_ns["episode"].append(5)
    audit.after({"period": "episode", "step": 0, "sites": {}}, {})
    audit.finish()
    usage.assert_called_once_with(resource.RUSAGE_SELF)
    assert (
        json.loads(audit.path.with_suffix(".summary.json").read_text())["process_peak_rss_bytes"]
        == expected
    )


def test_unsupported_system_has_no_memory_estimate(monkeypatch):
    from algorithms.runtime.action_audit import _process_peak_rss_bytes

    monkeypatch.setattr("sys.platform", "win32")
    assert _process_peak_rss_bytes() is None


def test_loop_times_delivery_through_command_preparation_only(tmp_path, monkeypatch):
    class ReachedAudit(Exception):
        pass

    events = []
    clock = Mock(wraps=loop.time)
    ticks = iter([100, 145])
    clock.perf_counter_ns.side_effect = lambda: events.append("clock") or next(ticks)
    monkeypatch.setattr(loop, "time", clock)
    monkeypatch.setattr("algorithms.comparators.interface.ComparatorView", Mock())
    monkeypatch.setattr("algorithms.runtime.evaluation.policy_digest", lambda model: "test")
    audit = recorder(tmp_path)
    monkeypatch.setattr("algorithms.runtime.action_audit.RequestedActionAudit", lambda *a: audit)

    def check_request(*args, **kwargs):
        events.append("audit")
        raise ReachedAudit

    audit.before = check_request
    controller = Mock(
        config={
            "tracking": {
                "action_audit": {"typed_interfaces_dir": ".", "simulator_bindings_path": "test"},
                "action_audit_decision_timing": True,
            },
            "outputs": {"model_artifacts": "none"},
        },
        model=NS(),
        global_step=0,
        _resume_episode=0,
        community_episode_source=None,
        community_episode=None,
        runtime_profiling_enabled=False,
        _entity_interface_mode=False,
    )
    controller.simulator.reset.return_value = ([[0]], {})
    controller._resolve_progress_totals.return_value = (1, 1)
    controller.predict.side_effect = lambda *a, **kw: events.append("predict") or [[0.5]]
    controller._clip_actions.side_effect = lambda a: events.append("clip") or a
    controller._to_env_actions.side_effect = lambda a: events.append("commands") or a
    with pytest.raises(ReachedAudit):
        loop.run_episodes(controller, episodes=1, deterministic=True)
    assert events == ["clock", "predict", "clip", "commands", "clock", "audit"]
    assert audit.decision_ns["episode"] == [45]
    controller.simulator.step.assert_not_called()
