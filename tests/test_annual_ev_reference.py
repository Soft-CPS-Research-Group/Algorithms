import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.configuration.milp import AnnualServiceHyperparameters
from algorithms.oracles.annual_site_service import (
    _annual_conditions,
    _annual_inputs,
    _solve_site_service,
)
from algorithms.oracles.perfect_foresight_milp import SolveOptions
from algorithms.oracles.total_energy_milp import (
    DeferrableCycle,
    ElectricalService,
    EVSession,
    StorageAsset,
    TotalEnergyProblem,
)
from algorithms.runtime.annual_service_replay import AnnualServiceReplay
from scripts.score_chapter7_limit_profiles import annual_bounds


def test_annual_reference_requires_bau_and_counts_unrestricted_sites(tmp_path):
    kwargs = dict(forecast="annual_site_service", annual_objective="ev_deficit")
    with pytest.raises(ValueError, match="BAU handover"):
        AnnualServiceHyperparameters(**kwargs)
    settings = AnnualServiceHyperparameters(
        **kwargs, bau_handover_path="handover.json", bau_handover_sha256="0" * 64
    )
    sites = [f"site{i}" for i in range(30)]
    manifest = {
        "name": "annual",
        "initial_state": "bau",
        "steps_15min": 35040,
        "sites": sites,
        "period": ["2025-01-01 00:00:00+00:00", "2025-12-31 23:45:00+00:00"],
        "conditions": {"restricted_limits": {"sites": 18}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    registry = tmp_path / settings.restricted_sites_file
    registry.parent.mkdir()
    registry.write_text("site_id\n" + "\n".join(sites[:18]))
    policy = SimpleNamespace(
        settings=settings,
        start=0,
        end=35040,
        horizon_steps=35040,
        _owners=dict.fromkeys(sites),
        annual_origin={},
        forecast=SimpleNamespace(
            schema_path=tmp_path / "schema.json", schema={"buildings": {}}, schema_sha256="test"
        ),
    )
    with pytest.raises(ValueError, match="verified BAU"):
        _annual_inputs(policy)
    policy.annual_origin["bau_origin_verified"] = True
    assert _annual_inputs(policy)[1] == sites
    policy.settings = AnnualServiceHyperparameters(forecast="annual_site_service")
    assert _annual_inputs(policy)[1] == sites[:18]


def site_problem():
    return TotalEnergyProblem(
        problem_id="ev-only",
        timestep_hours=1,
        building_ids=("A",),
        price_eur_per_kwh=np.ones(2),
        base_net_load_kwh=np.zeros((1, 2)),
        electrical_services=(ElectricalService("A", total_import_kw=2),),
        ev_sessions=(
            EVSession("ev", "A", "plug", 0, 1, 8, 0, 6, 0, 2, 0, allow_departure_shortfall=True),
        ),
        deferrable_cycles=(
            DeferrableCycle("cycle", "A", "washer", 0, 0, (0.5, 0.5), allow_service_shortfall=True),
        ),
        stationary_storage=(
            StorageAsset("A", "battery", 2, 1, 0, 1, 1, reserve_is_discharge_only=True),
        ),
        metadata={"ev_identity_by_session": {"ev": "vehicle"}, "softcps_programme_admission": True},
    )


def solve(problem, objective="ev_deficit"):
    record = {}
    plan = _solve_site_service(
        _annual_conditions(problem, objective), SolveOptions(threads=1), record
    )
    return plan, record


def test_ev_minimum_supplies_programmes_and_restores_measured_battery():
    problem = site_problem()
    schedule, result = solve(problem)
    assert schedule.metadata["annual_programme_starts"] == {"cycle": 0}
    assert result["minimum_service_shortfall_kwh"] == pytest.approx(3)
    assert solve(problem, "combined_shortfall")[1][
        "minimum_service_shortfall_kwh"
    ] == pytest.approx(2)
    passive = replace(problem, ev_sessions=(), deferrable_cycles=(), stationary_storage=())
    assert solve(passive)[1]["minimum_service_shortfall_kwh"] == 0


def test_start_check_uses_first_step_and_keeps_operating_limits_and_running_load():
    problem = site_problem()
    cycle = replace(problem.deferrable_cycles[0], load_profile_kwh=(0.25, 2.5))
    problem = replace(problem, ev_sessions=(), deferrable_cycles=(cycle,))
    # Pre-charge at step 0, then supply the rest of the profile at step 1.
    assert solve(problem)[1]["minimum_service_shortfall_kwh"] == 0
    assert solve(replace(problem, stationary_storage=()))[1]["service_phase_status"] == "infeasible"
    first = replace(cycle, load_profile_kwh=(2.5, 0.25))
    assert solve(replace(problem, deferrable_cycles=(first,)))[0] is None
    running = replace(cycle, load_profile_kwh=(0.25, 1.5))
    second = DeferrableCycle("second", "A", "dryer", 1, 1, (0.75,))
    assert solve(replace(problem, deferrable_cycles=(running, second)))[0] is None


def test_replay_checks_terminal_energy_even_when_ev_deficit_matches():
    problem = replace(site_problem(), ev_sessions=(), deferrable_cycles=())
    replay = AnnualServiceReplay(problem, set(), set(), set(), {})
    replay.intervals = replay.metered = replay.ratings["matching_intervals"] = 2
    record = {
        "bau_origin_verified": True,
        "replay_policy": "service_incumbent",
        "service_shortfall_incumbent_kwh": 0.0,
        "minimum_service_shortfall_kwh": 0.0,
        "annual_objective": "ev_deficit",
        "observed_storage_kwh": {"battery": 1.0},
    }
    ledger = {
        "buildings": {
            "A": {
                "physical_balance_residual_kwh": 0,
                "service_balance_residual_kwh": 0,
                "duplicate_offered_count": 0,
            }
        },
        "records": [],
    }
    env = SimpleNamespace(time_step=2, _kpi_service=SimpleNamespace(_safe_sequence_value=None))
    device = SimpleNamespace(capacity=2, energy_init=1.0)
    building = SimpleNamespace(name="A", electrical_storage=device)
    replay.finish(record, building, env, ledger)
    assert record["replay_status"] == "verified"
    device.energy_init = 0.99
    replay.finish(record, building, env, ledger)
    assert record["replay_status"] == "mismatch"
    assert record["replay_evidence"]["mismatches"] == ["terminal_storage"]
    record.pop("observed_storage_kwh")
    replay.finish(record, building, env, ledger)
    assert record["replay_status"] == "indeterminate"


def test_programme_deadline_and_missed_start_are_independent_of_ev_deficit():
    problem = site_problem()
    cycle = replace(problem.deferrable_cycles[0], cycle_id="A::washer::1")
    problem = replace(problem, ev_sessions=(), deferrable_cycles=(cycle,), stationary_storage=())
    replay = AnnualServiceReplay(problem, set(), set(), set(), {})
    replay.intervals = replay.metered = replay.ratings["matching_intervals"] = 2
    record = {
        "bau_origin_verified": True,
        "replay_policy": "service_incumbent",
        "service_shortfall_incumbent_kwh": 0.0,
        "minimum_service_shortfall_kwh": 0.0,
        "annual_objective": "ev_deficit",
        "observed_storage_kwh": {},
    }
    row = {
        "member_id": "A",
        "appliance_id": "washer",
        "cycle_id": "1",
        "included": True,
        "state": "completed",
        "earliest_start_time_step": 0,
        "latest_start_time_step": 0,
        "start_time_step": 0,
        "deadline_time_step": 1,
        "last_executed_time_step": 1,
        "requested_energy_kwh": 1,
        "served_energy_kwh": 1,
        "final_unserved_energy_kwh": 0,
        "outstanding_energy_kwh": 0,
    }
    ledger = {
        "buildings": {
            "A": {
                "physical_balance_residual_kwh": 0,
                "service_balance_residual_kwh": 0,
                "duplicate_offered_count": 0,
            }
        },
        "records": [row],
    }
    env = SimpleNamespace(time_step=2, _kpi_service=SimpleNamespace(_safe_sequence_value=None))
    building = SimpleNamespace(name="A")
    replay.finish(record, building, env, ledger)
    assert record["replay_status"] == "verified"
    row["deadline_time_step"] = 0
    replay.finish(record, building, env, ledger)
    assert record["replay_evidence"]["mismatches"] == ["programme_window"]
    row.pop("deadline_time_step")
    replay.finish(record, building, env, ledger)
    assert record["replay_status"] == "indeterminate"
    row.update(
        state="missed", start_time_step=None, served_energy_kwh=0, final_unserved_energy_kwh=1
    )
    replay.finish(record, building, env, ledger)
    assert record["replay_status"] == "mismatch"
    assert record["replay_evidence"]["mismatches"] == ["mandatory_programmes"]
    assert record["replay_evidence"]["ev_deficit_kwh"] == 0


def test_community_bounds_never_certify_partial_results():
    sites = {"A", "B"}
    a = dict(
        site="A",
        annual_objective="ev_deficit",
        model_minimum_certified=True,
        minimum_service_shortfall_kwh=1,
        service_lower_bound_kwh=1,
        service_shortfall_incumbent_kwh=1,
        replay_status="verified",
    )
    b = dict(a, site="B")
    assert annual_bounds([a, b], sites)["verified_minimum_sum_kwh"] == 2
    for bad in (
        [a],
        [a, a],
        [a, dict(b, annual_objective="combined_shortfall")],
        [a, dict(b, service_lower_bound_kwh=2)],
        [a, dict(b, minimum_service_shortfall_kwh=0)],
    ):
        with pytest.raises(ValueError):
            annual_bounds(bad, sites)
    b["replay_status"] = "mismatch"
    result = annual_bounds([a, b], sites)
    assert result["certified_model_minimum_kwh"] == 2
    assert result["verified_minimum_sum_kwh"] is None
    b.update(
        model_minimum_certified=False,
        minimum_service_shortfall_kwh=None,
        service_phase_status="limit_reached",
        service_shortfall_incumbent_kwh=3,
    )
    result = annual_bounds([a, b], sites)
    assert result["certified_model_minimum_kwh"] is None
    assert (result["model_lower_bound_kwh"], result["model_feasible_deficit_kwh"]) == (2, 4)
    b.update(service_phase_status="infeasible", service_shortfall_incumbent_kwh=None)
    result = annual_bounds([a, b], sites)
    assert result["infeasible_sites"] == ["B"]
    assert result["model_lower_bound_kwh"] is result["model_feasible_deficit_kwh"] is None
