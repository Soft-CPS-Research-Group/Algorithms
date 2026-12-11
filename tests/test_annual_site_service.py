from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.oracles import annual_site_service
from algorithms.oracles.annual_site_service import (
    _cached_site_plan,
    _independent_service_blocks,
    _solve_site_service,
)
from algorithms.oracles.perfect_foresight_milp import SolveOptions
from algorithms.oracles.total_energy_milp import (
    DeferrableCycle,
    ElectricalService,
    EVSession,
    StorageAsset,
    TotalEnergyProblem,
    solve_minimum_service_schedule,
)
from algorithms.runtime import action_audit
from algorithms.runtime.annual_service_replay import AnnualServiceReplay


def test_annual_service_blocks_keep_sessions_programmes_and_time_varying_limits():
    problem = TotalEnergyProblem(
        problem_id="annual-service-fixture",
        timestep_hours=1.0,
        building_ids=("A",),
        price_eur_per_kwh=np.ones(14),
        base_net_load_kwh=np.zeros((1, 14)),
        ev_sessions=(
            EVSession("ev", "A", "charger", 2, 6, 8, 0, 6, 0, 2, 0, allow_departure_shortfall=True),
        ),
        deferrable_cycles=(
            DeferrableCycle("cycle", "A", "washer", 7, 8, (0.7, 0.7), allow_service_shortfall=True),
        ),
        electrical_services=(
            ElectricalService("A", available_grid_power_kw=(3, 3, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3)),
        ),
    )
    options = SolveOptions(threads=1)
    record = {}
    schedule = _solve_site_service(problem, options, record, block_steps=4)
    direct = solve_minimum_service_schedule(problem, options)

    assert record["independent_service_blocks"] == [(0, 7), (7, 10), (10, 12), (12, 14)]
    assert record["model_minimum_certified"]
    assert record["minimum_service_shortfall_kwh"] == pytest.approx(1.0)
    assert record["minimum_service_shortfall_kwh"] == pytest.approx(direct.minimum_service_shortfall_kwh)
    assert schedule.horizon == 14
    charge, starts = (series.values for series in schedule.series)
    assert charge[2:7] == pytest.approx([1.0] * 5)
    assert sum(starts[7:9]) == pytest.approx(1.0)
    assert schedule.metadata["action_power_limits_kw"]["A"]["charger"]["max_charging_power_kw"] == 2.0
    assert _independent_service_blocks(
        replace(problem, stationary_storage=(StorageAsset("A", "battery", 1, 0, 0, 1, 1),)),
        block_steps=4,
    ) == [(0, 14)]


def test_annual_replay_measures_the_applied_interval_without_an_action_trace(monkeypatch):
    limits = {
        "total": {"import_kw": 2.5},
        "per_phase": {"L1": {"import_kw": 5.0}},
    }
    monkeypatch.setattr(action_audit, "_service_limits_at", lambda building: limits)
    building = SimpleNamespace(
        electrical_service_enabled=True,
        time_step=0,
        net_electricity_consumption=(0.75, 0.0),
        _ops_service=SimpleNamespace(_current_phase_names=lambda: ("L1",)),
    )
    problem = TotalEnergyProblem(
        problem_id="changing-site-rating",
        timestep_hours=0.25,
        building_ids=("A",),
        price_eur_per_kwh=np.ones(2),
        base_net_load_kwh=np.zeros((1, 2)),
        electrical_services=(
            ElectricalService("A", phase_import_kw={"L1": 5.0}, available_grid_power_kw=(2.5, 5.0)),
        ),
        metadata={"ev_identity_by_session": {}},
    )
    replay = AnnualServiceReplay(problem, set(), set(), set(), {})

    captured = action_audit.capture_applied_meter(building)
    building.time_step = 1
    limits["total"]["import_kw"] = 5.0
    applied = action_audit.read_applied_meter(captured, 900)
    replay.observe(0, building.time_step, {"applied_electrical": applied})

    assert replay.metered == 1
    assert replay.ratings["matching_intervals"] == 1
    assert replay.violated == 1


def test_annual_plan_cache_preserves_the_incumbent_and_qualifies_reuse(tmp_path, monkeypatch):
    problem = TotalEnergyProblem(
        problem_id="annual-replay-cache-fixture",
        timestep_hours=0.25,
        building_ids=("A",),
        price_eur_per_kwh=np.ones(4),
        base_net_load_kwh=np.zeros((1, 4)),
        ev_sessions=(EVSession("ev", "A", "charger", 0, 3, 5, 0, 1.5, 0, 2, 0,
                               allow_departure_shortfall=True),),
        electrical_services=(ElectricalService("A", available_grid_power_kw=(2, 2, 2, 2)),),
    )
    calls = []

    def solve(problem, options, record):
        calls.append(options)
        return _solve_site_service(problem, options, record)

    monkeypatch.setattr(annual_site_service, "_solve_site_service", solve)
    options = SolveOptions(threads=1, time_limit_seconds=10)
    runtime = {"algorithms": "test-runtime", "highspy": "test-solver"}
    record = {"problem_sha256": "test-problem"}
    fresh, restarted, different = (dict(record) for _ in range(3))
    schedule = _cached_site_plan(problem, options, fresh, tmp_path, runtime)
    reused = _cached_site_plan(problem, options, restarted, tmp_path, runtime)

    assert schedule == reused
    assert calls == [options]
    assert fresh["plan_source"] == "solver"
    assert restarted["plan_source"] == "cache"
    assert fresh["plan_cache_sha256"] == restarted["plan_cache_sha256"]
    assert fresh["minimum_service_shortfall_kwh"] == restarted["minimum_service_shortfall_kwh"]

    (cache,) = tmp_path.glob("*.json")
    cache.write_text('{"key":"incomplete"}')
    repaired = dict(record)
    assert _cached_site_plan(problem, options, repaired, tmp_path, runtime) == schedule
    assert repaired["replaced_invalid_plan_cache"]
    assert repaired["plan_source"] == "solver"

    changed = replace(options, time_limit_seconds=9.75)
    _cached_site_plan(problem, changed, different, tmp_path, runtime)
    assert different["plan_source"] == "solver"
    assert calls == [options, options, changed]
