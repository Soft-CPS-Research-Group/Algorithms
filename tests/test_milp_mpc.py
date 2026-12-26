from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from algorithms.configuration.milp import MILPStageConfig
from algorithms.oracles.rolling_energy import (
    BoundedDatasetForecast,
    update_measured_problem,
)
from algorithms.oracles.total_energy_milp import (
    DeferrableCycle,
    EVSession,
    StorageAsset,
    TotalEnergyProblem,
    solve_total_energy_schedule,
)

SCHEMA = (
    Path(__file__).parents[1]
    / "datasets/citylearn_three_phase_electrical_service_demo_15min_parquet/schema.json"
)


def problem():
    return TotalEnergyProblem(
        problem_id="measured",
        timestep_hours=0.25,
        building_ids=("home",),
        price_eur_per_kwh=np.array([0.1, 0.2, 0.3, 0.4]),
        base_net_load_kwh=np.zeros((1, 4)),
        settlement="community",
        stationary_storage=(StorageAsset("home", "electrical_storage", 10, 5, 5, 5, 5),),
        ev_sessions=(EVSession("ev", "home", "charger", 0, 3, 40, 20, 24, 0, 20, 0),),
    )


def test_mpc_is_registered_with_strict_bounded_settings():
    from algorithms.registry import agent_spec

    assert agent_spec("MILP").capabilities.observations == "raw"
    assert MILPStageConfig(algorithm="MILP").hyperparameters.horizon_hours == 24
    assert MILPStageConfig(algorithm="MILP").hyperparameters.physics == "simulator_linear"
    for hyper in ({"horizon_hours": 168}, {"horizon_hours": 0}, {"schedule_path": "weekly.json"}):
        with pytest.raises(ValidationError):
            MILPStageConfig(algorithm="MILP", hyperparameters=hyper)


def test_forecast_cannot_see_changed_values_after_its_window():
    forecast = BoundedDatasetForecast(SCHEMA, ["Building_1"])
    before = forecast.problem(10, 50)
    for path, frame in forecast._cache.items():
        if "electricity_pricing" in frame:
            frame.loc[50:, "electricity_pricing"] = -999.0
        if "non_shiftable_load" in frame:
            frame.loc[50:, "non_shiftable_load"] = 1e9
        if "electric_vehicle_charger_state" in frame:
            frame.loc[50:, "electric_vehicle_charger_state"] = 0
            frame.loc[50:, "electric_vehicle_required_soc_departure"] = np.nan
        if "earliest_start_time_step" in frame:
            future = frame.earliest_start_time_step >= 50
            frame.loc[future, "profile_id"] = "invalid_future_profile"
    after = forecast.problem(10, 50)
    assert before.to_dict() == after.to_dict()
    assert after.horizon == 40
    assert after.metadata["source_start_time_step"] == 10
    with pytest.raises(ValueError, match="24 hours"):
        forecast.problem(10, 107)


def test_weekly_episode_only_counts_real_departures_at_the_last_interval():
    forecast = BoundedDatasetForecast(SCHEMA, ["Building_1"], weekly=True, continuation_hours=24)
    cut = forecast.problem(10, 20, episode_end=21).ev_sessions[0]
    terminal = forecast.problem(10, 20, episode_end=20).ev_sessions[0]
    rolling = BoundedDatasetForecast(SCHEMA, ["Building_1"]).problem(10, 20).ev_sessions[0]

    assert terminal.end_time_step == cut.end_time_step == 9
    assert cut.required_final_energy_kwh > cut.minimum_energy_kwh
    assert cut.allow_departure_shortfall
    assert rolling.required_final_energy_kwh > rolling.minimum_energy_kwh
    assert terminal.required_final_energy_kwh == terminal.minimum_energy_kwh
    assert not terminal.allow_departure_shortfall

    charger = next(frame for frame in forecast._cache.values() if "electric_vehicle_id" in frame)
    charger.loc[19, "electric_vehicle_departure_time"] = 1
    departing = forecast.problem(10, 20, episode_end=20).ev_sessions[0]
    assert departing.end_time_step == 9
    assert departing.required_final_energy_kwh == cut.required_final_energy_kwh
    assert departing.allow_departure_shortfall


def test_new_measurements_replace_static_initial_energy_and_keep_fixed_reserve():
    updated, running = update_measured_problem(
        problem(),
        storage_energy={("home", "electrical_storage"): (7, 10)},
        ev_energy={("home", "charger"): (23, 40)},
        started_cycles={},
        now=0,
        terminal_storage_soc=0.5,
    )
    assert updated.stationary_storage[0].initial_energy_kwh == 7
    assert updated.stationary_storage[0].final_energy_min_kwh == 5
    assert updated.ev_sessions[0].initial_energy_kwh == 23
    assert not running
    next_problem, _ = update_measured_problem(
        problem(),
        storage_energy={("home", "electrical_storage"): (6, 10)},
        ev_energy={("home", "charger"): (24, 40)},
        started_cycles={},
        now=1,
        terminal_storage_soc=0.5,
    )
    assert next_problem.stationary_storage[0].initial_energy_kwh == 6
    assert next_problem.ev_sessions[0].initial_energy_kwh == 24


def test_committed_cycle_preserves_phase_zero_power_occupancy_and_completed_ids():
    first = DeferrableCycle("first", "home", "washer", 0, 1, (1, 0, 2), phase_connection="L1")
    second = DeferrableCycle("second", "home", "washer", 0, 3, (1,), phase_connection="L1")
    source = replace(
        problem(), stationary_storage=(), ev_sessions=(), deferrable_cycles=(first, second)
    )
    updated, running = update_measured_problem(
        source,
        storage_energy={},
        ev_energy={},
        started_cycles={"first": (10, first)},
        now=11,
        terminal_storage_soc=0.5,
    )
    tail = next(c for c in updated.deferrable_cycles if c.cycle_id == "first")
    assert tail.load_profile_kwh == (0, 2)
    assert tail.phase_connection == "L1"
    assert running == {"first"}
    result = solve_total_energy_schedule(updated)
    assert result.selected_deferrable_starts["second"] == 2
    completed, running = update_measured_problem(
        source,
        storage_energy={},
        ev_energy={},
        started_cycles={"first": (10, first)},
        now=13,
        terminal_storage_soc=0.5,
    )
    assert [c.cycle_id for c in completed.deferrable_cycles] == ["second"]
    assert not running


def test_changed_connected_ev_capacity_fails_instead_of_using_wrong_asset_state():
    with pytest.raises(ValueError, match="capacity differs"):
        update_measured_problem(
            problem(),
            storage_energy={("home", "electrical_storage"): (5, 10)},
            ev_energy={("home", "charger"): (23, 50)},
            started_cycles={},
            now=0,
            terminal_storage_soc=0.5,
        )


def test_explicit_solver_threads_can_change_without_corrupting_native_scheduler():
    from algorithms.oracles.perfect_foresight_milp import SolveOptions

    costs = []
    for threads in (None, 1, 2, 1, None):
        result = solve_total_energy_schedule(problem(), options=SolveOptions(threads=threads))
        assert result.solver.optimal
        costs.append(result.cost_eur)
    assert costs == pytest.approx([costs[0]] * len(costs))
    with pytest.raises(ValueError, match="positive integer"):
        SolveOptions(threads=0)


@pytest.mark.parametrize("asset_kind", ["storage", "ev"])
def test_measured_energy_below_reserve_is_restored_by_real_charge(asset_kind):
    source = problem()
    if asset_kind == "storage":
        source = replace(
            source,
            stationary_storage=(replace(source.stationary_storage[0], minimum_energy_kwh=1),),
            ev_sessions=(),
        )
    else:
        source = replace(
            source,
            stationary_storage=(),
            ev_sessions=(
                replace(source.ev_sessions[0], minimum_energy_kwh=1, required_final_energy_kwh=4),
            ),
        )
    updated, _ = update_measured_problem(
        source,
        storage_energy={("home", "electrical_storage"): (0.8, 10)},
        ev_energy={("home", "charger"): (0.8, 40)},
        started_cycles={},
        now=0,
        terminal_storage_soc=0.5,
    )
    asset = (updated.stationary_storage or updated.ev_sessions)[0]
    assert asset.initial_energy_kwh == 0.8
    assert asset.minimum_energy_kwh == 1
    result = solve_total_energy_schedule(updated)
    assert result.schedule is not None
    action = next(s for s in result.schedule.series if s.action_name == asset.action_name)
    assert action.values[0] * updated.timestep_hours >= 0.2 - 1e-6


def test_entity_soc_uses_explicit_ratio_units_at_full_charge():
    from algorithms.agents.milp_policy import MILPPolicy

    assert MILPPolicy._soc(1.00000001) == 1
    assert MILPPolicy._soc(0.01) == 0.01
    with pytest.raises(ValueError, match="outside"):
        MILPPolicy._soc(50)


@pytest.mark.parametrize("applied", [True, False])
def test_weekly_programme_uses_applied_start_instead_of_causal_can_start(applied):
    from algorithms.agents.milp_policy import MILPPolicy

    oracle = object.__new__(MILPPolicy)
    oracle.weekly = True
    oracle.start = 96
    oracle._step = 2
    oracle._pending_programme_starts = None
    oracle._started = {}
    cycle = DeferrableCycle("home::washer::cycle", "home", "deferrable_appliance_washer", 2, 2, (1,))
    oracle._planned_starts = {2: [cycle]}
    oracle.converter = SimpleNamespace(
        predict_at_step=lambda observations, schedule_step: [[1.0]]
    )
    oracle._owners = {"home": 0}
    oracle._indices = [{"deferrable_appliance::home/washer::can_start": 0}]

    assert oracle._execute([[0.0]], 2) == [[1.0]]
    assert oracle._started == {}
    execution = {
        "time_step": 2,
        "entries": [
            {
                "agent_id": "home",
                "owner_module_id": "home/washer",
                "action_name": "start",
                "applied_value": float(applied),
                "limitation_reasons": [] if applied else ["deferrable_window"],
            }
        ],
    }
    oracle.set_entity_transition_context(
        observation_payload=None,
        next_observation_payload=None,
        info={"entity_action_execution": execution},
    )
    if applied:
        oracle.observe_transition()
        assert oracle._started == {cycle.cycle_id: (98, cycle)}
        assert oracle._pending_programme_starts is None
    else:
        with pytest.raises(ValueError, match="step 98: deferrable_window"):
            oracle.observe_transition()
        assert oracle._started == {}


def test_open_week_keeps_a_full_appliance_commitment_and_charges_only_executed_steps():
    cycle = DeferrableCycle("washer", "home", "washer", 3, 3, (1, 0, 2))
    with pytest.raises(ValueError, match="exceeds the horizon"):
        replace(problem(), deferrable_cycles=(cycle,))
    source = replace(
        problem(),
        stationary_storage=(),
        ev_sessions=(),
        deferrable_cycles=(cycle,),
        metadata={"open_appliance_boundary": True},
    )
    solved = solve_total_energy_schedule(source)
    assert solved.selected_deferrable_starts == {"washer": 3}
    assert solved.building_net_load_kwh[0] == pytest.approx((0, 0, 0, 1))
    following, running = update_measured_problem(
        replace(source, deferrable_cycles=(), metadata={}),
        storage_energy={},
        ev_energy={},
        started_cycles={"washer": (3, cycle)},
        now=4,
        terminal_storage_soc=0.5,
    )
    assert running == {"washer"}
    assert solve_total_energy_schedule(following).building_net_load_kwh[0] == pytest.approx(
        (0, 2, 0, 0)
    )


def test_paired_week_uses_declared_deadlines_not_latest_start_or_episode_end():
    forecast = BoundedDatasetForecast(SCHEMA, ["Building_1"], weekly=True, continuation_hours=24)
    # First programme starts by relative step 5 but is due at 8. The connected
    # vehicle departs at 41. Only departures and deadlines in [0, scored) count.
    early = forecast.problem(10, 106, episode_end=106, scored_week_steps=8)
    later = forecast.problem(10, 106, episode_end=106, scored_week_steps=42)
    assert early.deferrable_cycles[0].latest_start_time_step == 5
    assert not early.deferrable_cycles[0].allow_service_shortfall
    assert later.deferrable_cycles[0].allow_service_shortfall
    assert not early.ev_sessions[0].allow_departure_shortfall
    assert later.ev_sessions[0].allow_departure_shortfall
    assert early.ev_sessions[0].required_final_energy_kwh == later.ev_sessions[0].required_final_energy_kwh


def test_paired_policy_plans_from_bau_inventory_with_the_reporting_tariff(monkeypatch):
    from algorithms.agents import milp_policy
    from algorithms.runtime import comparison_week

    monkeypatch.setattr(comparison_week, "training_tariff", lambda path: {"training": 0.125}[path])
    policy = milp_policy.MILPPolicy({
        "algorithm": {"hyperparameters": {"forecast": "perfect_week", "continuation_hours": 24}},
        "simulator": {
            "dataset_path": str(SCHEMA), "building_ids": ["Building_1"],
            "simulation_start_time_step": 0, "simulation_end_time_step": 864,
        },
        "evaluation": {"comparison_week": {"start_time_step": 96, "training_tariffs_path": "training"}},
    })
    policy._attachment = {}
    policy.set_episode_context(episode_step=96)
    policy.accept_bau_boundary({"home": 4.0}, [], {})
    source = replace(problem(), ev_sessions=(), deferrable_cycles=())
    monkeypatch.setattr(policy.forecast, "problem", lambda start, end, **kwargs: source)
    monkeypatch.setattr(policy, "_measured", lambda *_: ({("home", "electrical_storage"): (4, 10)}, {}))

    class Prepared(Exception):
        pass

    def capture(prepared, options):
        assert prepared.metadata["scored_week_steps"] == 672
        assert prepared.metadata["weekly_reference_eur_per_kwh"] == 0.125
        assert prepared.stationary_storage[0].initial_energy_kwh == 4.0
        assert prepared.stationary_storage[0].final_energy_min_kwh == 4.0
        assert options.throughput_tiebreaker_eur_per_kwh == 0
        raise Prepared

    monkeypatch.setattr(milp_policy, "solve_weekly_total_energy_schedule", capture)
    with pytest.raises(Prepared):
        policy.predict([])
