import numpy as np
import pytest

from algorithms.oracles.perfect_foresight_milp import SolveOptions
from algorithms.oracles.total_energy_milp import (
    DeferrableCycle,
    ElectricalService,
    EVSession,
    StorageAsset,
    TotalEnergyProblem,
    solve_total_energy_schedule,
    solve_weekly_total_energy_schedule,
)


def test_weekly_service_floors_keep_native_programme_phase_and_community_settlement():
    problem = TotalEnergyProblem(
        problem_id="weekly-native-programme",
        timestep_hours=1.0,
        building_ids=("A", "B"),
        price_eur_per_kwh=np.ones(2),
        base_net_load_kwh=np.array([[0.0, 0.0], [-1.0, 0.0]]),
        settlement="community",
        deferrable_cycles=(
            DeferrableCycle("cycle", "A", "washer", 0, 0, (1.0,),
                            phase_connection="L1", allow_service_shortfall=True),
        ),
        ev_sessions=(
            EVSession("ev", "B", "charger", 1, 1, 3.0, 0.0, 2.0, 0.0, 1.0, 0.0,
                      allow_departure_shortfall=True),
        ),
        electrical_services=(
            ElectricalService("A", total_import_kw=2, default_split="L2",
                              phase_import_kw={"L1": 0.0, "L2": 2.0}),
        ),
        metadata={"softcps_programme_admission": True},
    )
    options = SolveOptions(threads=1, lexicographic_shortfall_tolerance_kwh=0.0)
    joint = solve_total_energy_schedule(problem, options)
    decomposed = solve_weekly_total_energy_schedule(problem, options)

    assert decomposed.service_phase_optimal
    assert decomposed.minimum_service_shortfall_kwh == pytest.approx(1.0)
    assert decomposed.minimum_service_shortfall_kwh == pytest.approx(joint.minimum_service_shortfall_kwh)
    assert decomposed.lexicographic_shortfall_cap_by_building_kwh == {"A": 0.0, "B": 1.0}
    assert decomposed.selected_deferrable_starts == {"cycle": 0}
    assert decomposed.cost_eur == pytest.approx(1.0)


def test_weekly_community_import_limit_excludes_service_follow_up():
    problem = TotalEnergyProblem(
        problem_id="weekly-import-limit",
        timestep_hours=0.25,
        building_ids=("A",),
        price_eur_per_kwh=np.array([1.0, 0.1]),
        base_net_load_kwh=np.array([[0.75, 2.0]]),
        settlement="community",
        stationary_storage=(StorageAsset("A", "battery", 1.0, 0.25, 0.0, 1.0, 1.0),),
        metadata={"scored_week_steps": 1, "community_import_limit_kw": 2.0},
    )

    solved = solve_weekly_total_energy_schedule(problem, SolveOptions(threads=1))

    assert solved.solver.has_solution
    assert solved.grid_import_kwh[0] == pytest.approx([0.5, 2.0])


@pytest.mark.parametrize(
    "initial, demand, tariff, expected_grid, expected_cost",
    [
        (1.0, 1.0, 0.5, (0.0, 1.0), 0.1),
        (0.0, 0.0, 0.04, (1.0, 0.0), -0.06),
    ],
)
def test_weekly_cost_values_boundary_inventory_and_excludes_continuation(
    initial, demand, tariff, expected_grid, expected_cost,
):
    problem = TotalEnergyProblem(
        problem_id="paired-week",
        timestep_hours=1.0,
        building_ids=("A",),
        price_eur_per_kwh=np.array([tariff, 5.0]),
        base_net_load_kwh=np.array([[demand, 0.0]]),
        settlement="community",
        stationary_storage=(StorageAsset("A", "battery", 1.0, initial, initial, 1.0, 1.0),),
        metadata={"scored_week_steps": 1, "weekly_reference_eur_per_kwh": 0.1},
    )
    solved = solve_weekly_total_energy_schedule(
        problem, SolveOptions(threads=1, throughput_tiebreaker_eur_per_kwh=0)
    )

    assert solved.solver.optimal
    assert solved.grid_import_kwh[0] == pytest.approx(expected_grid)
    assert solved.cost_eur == pytest.approx(expected_cost)
    assert solved.solver.solver_objective_eur == pytest.approx(expected_cost)
    assert solved.solver.dual_bound_eur == pytest.approx(expected_cost)


def test_follow_up_must_cover_outstanding_demand_and_cannot_use_new_arrivals():
    from algorithms.oracles.rolling_energy import _paired_week_requests

    problem = TotalEnergyProblem(
        problem_id="continuation",
        timestep_hours=1.0,
        building_ids=("A",),
        price_eur_per_kwh=np.ones(2),
        base_net_load_kwh=np.zeros((1, 2)),
        settlement="community",
        ev_sessions=(
            EVSession("open", "A", "plug", 0, 1, 3.0, 0.0, 2.5, 0.0, 1.0, 0.0,
                      allow_departure_shortfall=True),
            EVSession("new", "A", "other", 1, 1, 3.0, 3.0, 0.0, 0.0, 1.0, 3.0),
        ),
        deferrable_cycles=(
            DeferrableCycle("late", "A", "washer", 1, 1, (1.0,)),
        ),
    )
    scoped = _paired_week_requests(problem, 1, {"late": 1})
    assert not scoped.deferrable_cycles
    assert [s.session_id for s in scoped.ev_sessions] == ["open"]
    solved = solve_weekly_total_energy_schedule(scoped, SolveOptions(threads=1))
    assert not solved.solver.has_solution
    assert solved.solver.status == "infeasible"


def test_paired_week_uses_stored_energy_after_standby_at_both_handover_steps():
    problem = TotalEnergyProblem(
        problem_id="standby",
        timestep_hours=1.0,
        building_ids=("A",),
        price_eur_per_kwh=np.array([0.5, 5.0]),
        base_net_load_kwh=np.zeros((1, 2)),
        settlement="community",
        stationary_storage=(
            StorageAsset("A", "battery", 1.0, 0.81, 0.81, 0.09, 0.09, loss_coefficient=0.1),
        ),
        metadata={"scored_week_steps": 1, "weekly_reference_eur_per_kwh": 0.1},
    )
    solved = solve_weekly_total_energy_schedule(problem, SolveOptions(threads=1))
    # Each step must leave 0.9 kWh before standby to hand over 0.81 kWh.
    assert solved.grid_import_kwh[0] == pytest.approx((0.09, 0.09))
    assert solved.cost_eur == pytest.approx(0.045)
    assert solved.solver.dual_bound_eur == pytest.approx(0.045)
