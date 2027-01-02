"""Fresh site models, sparse coverage and independent verification snapshots."""

import numpy as np
import pytest

from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_inputs import Equipment
from algorithms.ti_marl.runtime.reservation_solver import (
    LinearModel,
    ReservationInfeasible,
    ReservationUnavailable,
)
from tests.test_ti_marl_reservation import IDLE, START, example


def test_verification_does_not_keep_stale_bounds_rows_or_columns():
    model = LinearModel(5)
    x = model.var(0, 1)
    first = model.verification_problem()
    y = model.var(binary=True)
    model.row({x: 1, y: 1}, hi=1)
    witness = np.array([0.75, 0.0])
    assert model.verify(witness)
    assert first.rows.shape == (0, 1) and first.verify(witness[:1])
    before = model.verification_problem()
    model.bound(x, 0.1, 0.5)
    assert not model.verify(witness) and before.verify(witness)
    assert model.verify(np.array([0.25, 0.0]))
    model.bound(x, 0.0, 1.0)
    assert model.verify(witness)
    model.row({x: 1.0}, hi=0.25)
    assert not model.verify(witness)
    # A rejected proof can remove its provisional rows before the first solve.
    model.rows.pop()
    model.limits.pop()
    model.matrix = None
    assert model.verify(witness)
    detached = model.verification_problem()
    detached.row_bounds[0, 1] = -1
    detached.bounds[0, 1] = 0.0
    assert model.verify(witness)
    solution = model.solve({x: -1})
    assert model.verify(solution) and solution[x] == pytest.approx(1.0)
    model.bound(x, 0.0, 0.25)
    assert not model.verify(solution)
    model.row({x: 1.0}, lo=0.75)
    with pytest.raises(ReservationInfeasible):
        model.solve()


def test_sparse_equations_are_detached_and_finite():
    model = LinearModel(5)
    col = model.var()
    terms = {col: 2.0}
    model.row(terms, hi=1.0)
    terms[col] = 0.0
    assert not model.verify(np.array([1.0]))
    with pytest.raises(ReservationUnavailable):
        model.row({col: np.nan})
    with pytest.raises(ReservationUnavailable):
        model.row({col: -np.inf})
    assert len(model.rows) == 1


@pytest.mark.parametrize("running", [False, True])
def test_programme_uses_only_intersecting_intervals(running):
    from collections import defaultdict

    reservation = SiteReservation.__new__(SiteReservation)
    reservation.edges = [0, 15, 450, 900, 1350, 1800, 2700, 3600]
    reservation.n = len(reservation.edges) - 1
    reservation.programmes = defaultdict(dict)
    unit = Equipment("W", (IDLE, START), programme_kw=(3, 1), running=running)
    bit = None if running else 7
    start = 0 if running else 450
    reservation._add_programme(unit, start, bit)
    expected = (
        {1: (3, 3), 2: (3, 3), 3: (1, 1), 4: (1, 1)}
        if running
        else {2: (3, 3), 3: (3, 3), 4: (1, 1), 5: (1, 0)}
    )
    assert dict(reservation.programmes) == {
        (direction, "W", t): {bit: values[i]}
        for t, values in expected.items()
        for i, direction in enumerate(("import", "export"))
    }


def test_action_selection_keeps_original_fallback_and_audit_separate():
    actor = SiteReservation(example())
    audit = SiteReservation(example())
    initial = actor.verified_fallback("house")
    actor.select_mode("A", "CHARGE_EV")
    actor.select_mode("B", "CHARGE_EV")
    actor.select_mode("W", "START")
    actor.select_fraction("A", 6.4 / 7.0)
    actor.select_fraction("B", 1.5 / 7.0)
    actor.select_fraction("W", 1.0)
    assert actor.verified_fallback("house") == initial
    assert actor.model.matrix is not audit.model.matrix
    assert actor.diagnostics["verified"]
    audit.check_request({"A": ("CHARGE_EV", 6.4), "B": ("CHARGE_EV", 1.5), "W": ("START", 2)})
    assert audit.diagnostics["verified"]
    with pytest.raises(ReservationInfeasible):
        SiteReservation(example()).check_request(dict.fromkeys("ABW", ("IDLE", 0.0)))
