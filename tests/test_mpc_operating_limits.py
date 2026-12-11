import numpy as np
import pytest

from algorithms.oracles.total_energy_milp import (
    DeferrableCycle,
    ElectricalService,
    EVSession,
    SolveOptions,
    TotalEnergyProblem,
    solve_total_energy_schedule,
)


def solve(*, target, soft=True, protect_first_reserve=False):
    session = EVSession(
        session_id="departure",
        building_id="site",
        action_name="electric_vehicle_storage_port",
        start_time_step=0,
        end_time_step=1,
        capacity_kwh=12.0,
        initial_energy_kwh=0.0,
        required_final_energy_kwh=target,
        minimum_energy_kwh=0.0,
        max_charge_kw=6.0,
        max_discharge_kw=0.0,
        charge_efficiency=1.0,
        allow_departure_shortfall=True,
        phase_connection="L1",
    )
    problem = TotalEnergyProblem(
        problem_id="mpc-operating-limits",
        timestep_hours=1.0,
        building_ids=("site",),
        price_eur_per_kwh=np.array([0.1, 0.3]),
        base_net_load_kwh=np.array([[1.0, 1.0]]),
        ev_sessions=(session,),
        electrical_services=(ElectricalService(
            building_id="site",
            total_import_kw=5.0,
            phase_import_kw={"L1": 4.0},
            default_split="L1",
        ),),
        import_reserve_kw=(2.0, 2.0),
        export_reserve_kw=(0.0, 0.0),
        reserve_slack_eur_per_kwh=0.12 if soft else 0.0,
        protect_first_reserve=protect_first_reserve,
        import_budget_kw=(1.0, 1.0),
        import_excess_eur_per_kwh=0.85,
        import_excess_bands_kw=(0.0, 1.0),
    )
    return solve_total_energy_schedule(TotalEnergyProblem.from_json(problem.to_json()))


def test_peak_bands_spread_charging_and_keep_service_ahead_of_penalties():
    result = solve(target=2.0)
    assert result.ev_final_energy_kwh["departure"] == pytest.approx(2, abs=1.1e-3)
    assert result.grid_import_kwh[0] == pytest.approx((2.0, 2.0), abs=1.1e-3)
    assert result.cost_eur == pytest.approx(0.8, abs=1.1e-3)
    assert result.solver.solver_objective_eur > result.cost_eur


def test_slack_recovers_service_within_hard_phase_and_first_interval_limits():
    hard = solve(target=6.0, soft=False)
    soft = solve(target=6.0)
    protected = solve(target=6.0, protect_first_reserve=True)
    assert hard.ev_final_energy_kwh["departure"] == pytest.approx(2.0, abs=1.1e-3)
    assert soft.ev_final_energy_kwh["departure"] == pytest.approx(6.0, abs=1.1e-3)
    assert soft.grid_import_kwh[0] == pytest.approx((4.0, 4.0), abs=1.1e-3)
    assert protected.grid_import_kwh[0] == pytest.approx((2.0, 4.0), abs=1.1e-3)


@pytest.mark.parametrize(("passive", "starts"), [(0.1, True), (1.9, False)])
def test_programme_retry_releases_forecast_reserve_but_keeps_physical_admission(passive, starts):
    cycle = DeferrableCycle(
        "request", "site", "deferrable_appliance_washer", 0, 1, (0.25,),
        allow_service_shortfall=True,
    )
    problem = TotalEnergyProblem(
        problem_id="programme-admission",
        timestep_hours=1.0,
        building_ids=("site",),
        price_eur_per_kwh=np.array([0.1, 0.3]),
        base_net_load_kwh=np.array([[passive, passive]]),
        deferrable_cycles=(cycle,),
        electrical_services=(ElectricalService("site", total_import_kw=2.0, total_export_kw=0.0),),
        import_reserve_kw=(0.0, 0.0),
        export_reserve_kw=(1.0, 1.0),
        reserve_slack_eur_per_kwh=0.12,
        metadata={"softcps_programme_admission": True},
    )
    result = solve_total_energy_schedule(problem)
    assert result.solver.has_solution
    assert (result.selected_deferrable_starts["request"] is not None) == starts
    assert result.realized_programme_shortfall_kwh == pytest.approx(0.0 if starts else 0.25)


def test_competing_evs_get_the_accepted_minimum_before_extra_charge():
    sessions = tuple(
        EVSession(
            session_id=name, building_id="site", action_name=f"electric_vehicle_storage_{name}",
            start_time_step=0, end_time_step=end, capacity_kwh=12.0, initial_energy_kwh=0.0,
            required_final_energy_kwh=target, minimum_energy_kwh=0.0, max_charge_kw=2.0,
            max_discharge_kw=0.0, allow_departure_shortfall=True,
        )
        for name, end, target in (("early", 0, 2.0), ("later", 1, 3.0))
    )
    problem = TotalEnergyProblem(
        problem_id="overlapping-ev-minima", timestep_hours=1.0, building_ids=("site",),
        price_eur_per_kwh=np.array([0.1, 0.3]), base_net_load_kwh=np.zeros((1, 2)),
        ev_sessions=sessions,
        electrical_services=(ElectricalService("site", total_import_kw=2.0),),
        metadata={"ev_service_floor_kwh": {"early": 1.5, "later": 2.0}},
    )
    result = solve_total_energy_schedule(problem, options=SolveOptions(lexicographic_shortfall_tolerance_kwh=0.0))
    assert result.solver.has_solution
    assert result.ev_final_energy_kwh["early"] >= 1.5 - 1e-6
    assert result.ev_final_energy_kwh["later"] >= 2.0 - 1e-6
    assert result.realized_total_ev_shortfall_kwh == pytest.approx(1.0)
    assert result.minimum_service_shortfall_kwh is None
