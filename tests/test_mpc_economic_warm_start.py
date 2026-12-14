import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from algorithms.oracles import total_energy_milp as milp
from algorithms.oracles.perfect_foresight_milp import SolveOptions


@pytest.mark.parametrize("reject_start", [False, True])
def test_economic_mip_reuses_certified_service_solution_and_can_retry_cold(monkeypatch, reject_start):
    problem = milp.TotalEnergyProblem(
        "two-period-local-mpc", 1.0, ("site",), np.array([0.60, 0.10]), np.zeros((1, 2)),
        ev_sessions=(
            milp.EVSession(
                "vehicle", "site", "charger", 0, 1, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0,
                allow_departure_shortfall=True,
            ),
        ),
    )
    solve = milp._milp_primal_only
    calls = []

    def observe(**kwargs):
        calls.append((kwargs["x0"], kwargs["options"]["time_limit"]))
        if reject_start and kwargs["x0"] is not None:
            return OptimizeResult(status=4, message="Rejected incumbent", x=None)
        return solve(**kwargs)

    monkeypatch.setattr(milp, "_milp_primal_only", observe)
    result = milp.solve_total_energy_schedule(
        problem, SolveOptions(threads=1, time_limit_seconds=5, warm_start_economic=True)
    )

    assert [start is not None for start, _ in calls] == (
        [False, True, False] if reject_start else [False, True]
    )
    assert all(first >= second for (_, first), (_, second) in zip(calls, calls[1:]))
    assert result.minimum_service_shortfall_kwh == pytest.approx(0.0)
    assert result.realized_total_ev_shortfall_kwh == pytest.approx(0.0)
    assert result.cost_eur == pytest.approx(0.10)
