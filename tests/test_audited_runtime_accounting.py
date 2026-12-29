"""Regression cases for evaluation artifacts without a simulator or a trained model."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from algorithms.agents.fixed_price_signal_agent import FixedPriceSignalAgent
from algorithms.pipeline import Pipeline
from algorithms.runtime.action_audit import _requested_measurement
from algorithms.runtime.community_episodes import CommunityEpisodeSource
from algorithms.runtime.evaluation import policy_digest
from algorithms.runtime.inputs import dataset_digest
from algorithms.runtime.kpis import write_scorecard
from algorithms.runtime.loop import RewardStatistics
from algorithms.runtime.validation_return import _validation_identity


def test_requested_power_precedes_charger_minimum():
    ops = NS(
        _estimate_non_controllable_base_power=lambda: (9.5, {"L1": 9.5}),
        _split_power_by_connection=lambda power, phase: {phase: power},
    )
    devices = {"EV": {"intent_kw": 1.0, "electrical_request_kw": 0.0, "phase": "L1"}}
    limits = {"total": {"import_kw": 10.0}, "per_phase": {"L1": {"import_kw": 10.0}}}
    measured = _requested_measurement(NS(_ops_service=ops), devices, limits, 900)
    assert measured["exceedance_kwh"] == pytest.approx(0.125)


@pytest.mark.parametrize(
    "published,physical,phase,settled,expected_request,expected_applied",
    [
        (None, 6, 8, 0.125, 0.25, 0.125),
        (None, 6, 8, None, 0.25, None),
        (None, None, 8, 0.125, None, None),
        (None, 6, 5, 0.125, None, None),
        (3, 6, 8, 0.125, None, None),
        (6, 6, 8, 0.125, 0.25, 0.125),
    ],
)
def test_audit_separates_unpublished_import_from_physical_measurements(
    tmp_path, monkeypatch, published, physical, phase, settled, expected_request, expected_applied
):
    from algorithms.runtime import action_audit

    declaration = {"grid_import": {"max": published}, "phase_import": {"max": {"L1": 8}}}
    limits = {"total": {"import_kw": physical}, "per_phase": {"L1": {"import_kw": phase}}}
    site = NS(name="site", power_outage=False, _charger_lookup={})
    view = NS(
        on_episode_start=lambda **kw: None,
        set_entity_observation_context=lambda **kw: None,
        codec=NS(building_names=["site"], action_names=[[]]),
        snapshot=NS(electrical_declarations={"site": declaration}, groups_for=lambda name: ()),
    )
    controller = NS(
        config={
            "runtime": {"job_dir": str(tmp_path)},
            "pipeline": [{"algorithm": "ThesisLocalRBC"}],
            "tracking": {"action_audit_step_export": "summary"},
        },
        env=NS(seconds_per_time_step=900, buildings=[site]),
        _entity_topology_version=0,
        _entity_current_payload={},
        _entity_current_info={},
        _attach_model_environment_metadata=lambda **kw: None,
        _timed_entity_info=lambda x: x,
        model=NS(),
        _last_proposed_actions=[[]],
    )
    audit = action_audit.RequestedActionAudit(controller, view, 0, True)
    monkeypatch.setattr(action_audit, "capture_applied_meter", lambda b: (b, 0, limits, ("L1",)))
    monkeypatch.setattr(
        action_audit, "read_applied_meter", lambda *args: {"exceedance_kwh": settled}
    )
    monkeypatch.setattr(
        audit,
        "_site",
        lambda *args: {
            "continuation": "admissible",
            "requested_exceedance_kwh": 0.25,
        },
    )
    record = audit.before(controller, [[]], 0)
    audit.after(record, {})
    audit.finish()
    summary = json.loads(audit.path.with_suffix(".summary.json").read_text())["periods"]["episode"]
    assert summary["requested_exceedance_kwh"] == expected_request
    assert summary["applied_exceedance_kwh"] == expected_applied
    assert summary["counts"].get("unpublished_import_limit", 0) == int(published is None)
    if published is None:
        assert summary["counts"]["unknown"] == 1
        assert declaration["grid_import"]["max"] is None
    assert not audit.path.exists()


def test_compact_action_exports_preserve_counts_and_recovery_evidence(tmp_path, monkeypatch):
    from algorithms.runtime import action_audit
    from scripts.score_chapter7_disturbance_service import correction_trace

    monkeypatch.setattr(action_audit, "read_applied_meter", lambda *args: {"exceedance_kwh": 0.0})
    monkeypatch.setattr(action_audit, "_corrections", lambda *args: "corrected")
    summaries = {}
    for mode in ("full", "corrections", "summary"):
        job = tmp_path / mode
        results = job / "results"
        trace = results / "action-audit/evaluation-0.jsonl"
        if mode == "summary":
            trace.parent.mkdir(parents=True)
            trace.write_text("stale\n")
        controller = NS(config={"runtime": {"job_dir": str(job)}, "pipeline": [{"algorithm": "LocalMPC"}],
                                "tracking": {"action_audit_step_export": mode}}, env=NS(seconds_per_time_step=900))
        audit = action_audit.RequestedActionAudit(controller, NS(on_episode_start=lambda **kwargs: None), 0, True)
        for step in (0, 1):
            audit.live["site"] = (None, step, {}, ())
            record = {"step": step, "period": "episode", "sites": {"site": {
                "continuation": "admissible", "requested_exceedance_kwh": 0.125, "changed_by_controller": False,
                "reconciliation": "not_applicable", "clipped_by_wrapper": False, "requested": {"ev": 0.5},
            }}}
            audit.after(record, {"entity_action_execution": {"time_step": step, "entries": []}} if step == 0 else {})
        audit.finish()
        summaries[mode] = json.loads(trace.with_suffix(".summary.json").read_text())
        if mode == "summary":
            assert not trace.exists()
        else:
            np.testing.assert_array_equal(correction_trace(results, 2)["site"], [2, -1])
            row = json.loads(trace.read_text().splitlines()[0])
            if mode == "corrections":
                assert row == {"step": 0, "execution_available": True, "sites": {"site": {"correction": "corrected"}}}
            else:
                assert row["sites"]["site"]["requested"] == {"ev": 0.5}
    assert summaries["full"] == summaries["corrections"] == summaries["summary"]


def test_policy_identity_preserves_configuration_and_stage_order():
    def signal(multiplier):
        return FixedPriceSignalAgent({"algorithm": {"hyperparameters": {"multiplier": multiplier}}})

    a, b = signal(0.9), signal(1.1)
    assert policy_digest(a) != policy_digest(b)
    assert policy_digest(a) == policy_digest(signal(0.9))
    assert policy_digest(Pipeline([a, b])) != policy_digest(Pipeline([b, a]))


def test_online_reward_summary_handles_inventory_changes():
    stats = RewardStatistics()
    assert stats.summary()["sum"].size == 0
    for row in ([1.0, np.nan], [3.0], [2.0, np.nan, -2.0], [0.0, np.nan, 0.0]):
        stats.observe(row)
    summary = stats.summary()
    for key, expected in {
        "sum": [6.0, 0.0, -2.0],
        "mean": [1.5, 0.0, -1.0],
        "min": [0.0, 0.0, -2.0],
        "max": [3.0, 0.0, 0.0],
    }.items():
        np.testing.assert_array_equal(summary[key], expected)


def test_calendar_uses_frozen_episode_inputs(tmp_path):
    runtime = {"job_dir": str(tmp_path)}
    source = CommunityEpisodeSource(
        {"runtime": runtime, "training": {"community_episodes": []}}, None
    )
    for index in (0, 1):
        inputs = {
            "identity_sha256": str(index),
            "building_order": ["b1"],
            "files": [{"sha256": str(index), "references": ["simulator.dataset_path"]}],
            "resolved_schema": {"start_date": "2023-01-01", "timezone": "UTC"},
        }
        directory = tmp_path / "community-inputs" / str(index + 1)
        directory.mkdir(parents=True)
        (directory / "inputs.json").write_text(json.dumps(inputs))
        meta = {"calendar_episode": index, "input_identity": str(index)}
        source._record_inputs(index, meta)
    ctrl = NS(
        config={"runtime": runtime, "simulator": {}},
        evaluated_policy={"window": [0, 1]},
        community_episode=NS(index=index, metadata=meta),
        _episode_execution_history=[{"tracker_episode": 0}],
    )
    result = _validation_identity(ctrl, 1, 900)
    assert result["dataset_sha256"] == dataset_digest(inputs)
    assert result["civil_end_exclusive"] == "2023-01-01T00:15:00+00:00"


def test_weekly_scorecard_excludes_prefix_and_follow_up(tmp_path):
    paths = {k: tmp_path / k for k in ("results_dir", "simulation_data_dir")}
    for path in paths.values():
        path.mkdir()
    paths["job_dir"] = tmp_path
    (paths["simulation_data_dir"] / "exported_kpis.csv").write_text(
        "KPI,District\ndistrict_cost_eur,99999\n"
    )
    report = {
        "schema": "comparison-week-v2",
        "controller": "MILP",
        "start_time_step": 96,
        "scored_steps": 672,
        "continuation_steps": 96,
        "billed_eur": 25.0,
        "adjusted_eur": 27.0,
        "equal_service_billed_eur": None,
        "equal_service_adjusted_eur": None,
    }
    (paths["results_dir"] / "comparison-week.json").write_text(json.dumps(report))
    context = NS(
        paths=paths,
        config={
            "simulator": {"export": {"include_business_as_usual": False}},
            "evaluation": {"comparison_week": {"start_time_step": 96}},
            "pipeline": [{"algorithm": "MILP"}],
        },
    )
    data = write_scorecard(context, NS(evaluated_policy={"window": [96, 864]}))
    assert data["eligible_for_scorecard"]
    assert data["scoring_window"] == {"start_step": 96, "end_step_exclusive": 768}
    assert [row["value"] for row in data["metrics"]] == [25.0, 27.0, None, None]
    assert data["sources"][0]["path"].endswith("comparison-week.json")
    from scripts.collect_remote_results import _community_cost_value, _runtime_kpi_matrix

    assert _community_cost_value(_runtime_kpi_matrix(data)) == 25.0


def test_kpi_only_scorecard_measures_peak_over_completed_intervals(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    native = results / "exported_kpis.csv"
    native.write_text("KPI,District\ndistrict_cost_eur,1.5\n")
    native.with_suffix(".manifest.json").write_text(json.dumps({
        "completed_intervals": 3,
        "seconds_per_time_step": 900,
    }))
    config = {"simulator": {"export": {
        "mode": "none",
        "include_business_as_usual": False,
        "include_district_import_peak": True,
    }}}
    context = NS(paths={"results_dir": results, "simulation_data_dir": results, "job_dir": tmp_path},
                 config=config)
    env = NS(net_electricity_consumption=[-4.0, 0.5, 1.25, 30.0], seconds_per_time_step=900)
    wrapper = NS(env=NS(unwrapped=env), evaluated_policy={"window": [0, 3]})

    report = write_scorecard(context, wrapper)

    assert {row["name"]: row["value"] for row in report["metrics"]} == {
        "district_cost_eur": 1.5,
        "district_metered_import_peak_kw": 5.0,
    }
    assert report["sources"][-1]["path"] == "results/exported_kpis.manifest.json"
