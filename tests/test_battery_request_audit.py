"""Independent storage audit compared with the original two solves."""

from dataclasses import replace

import numpy as np
import pytest

from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_inputs import (
    Battery,
    Equipment,
    PowerLimit,
    PowerMode,
    SiteInputs,
)
from algorithms.ti_marl.runtime.reservation_solver import (
    ReservationInfeasible,
    ReservationUnavailable,
)
from tests.test_ti_marl_reservation import IDLE, example

CHARGE = PowerMode("CHARGE_STATIONARY", 1, 0.1, 4.0, 4.0)
DISCHARGE = PowerMode("DISCHARGE_STATIONARY", -1, 0.1, 4.0, 4.0)
OFF = ("IDLE", 0.0)


def storage():
    battery = Battery(10.0, 5.0, 0.93, 0.84, 0.02, 4.0)
    units = tuple(Equipment(k, (IDLE, CHARGE, DISCHARGE), battery) for k in "AB")
    limits = tuple(
        PowerLimit(d, {"A": 1.0, "B": 1.0}, d, 3.0, constant=True)
        for d in ("import", "export")
    )
    return SiteInputs(units, limits)


@pytest.mark.parametrize("command", [OFF, (CHARGE.name, 2.8), (DISCHARGE.name, -2.0)])
def test_verified_storage_request_is_a_witness_of_the_original_problem(command):
    commands = {"A": command, "B": (CHARGE.name, 0.2)}
    reference = SiteReservation(storage())
    reference.check_request(commands)
    site = SiteReservation(storage(), audit_commands=commands)
    site.check_request(commands)
    assert site.model.solves == 0 and site.model.solver is None
    assert reference.model.solves == 2
    assert reference.model.verification_problem().verify(site.witness, strict=True)
    assert site.model.rows == reference.model.rows
    assert site.model.limits == reference.model.limits
    assert site.service_status == reference.service_status == {}
    assert site.protected == reference.protected == {}
    np.testing.assert_allclose(site.witness, reference.witness, rtol=0, atol=1e-12)
    commands["B"] = OFF
    with pytest.raises(ReservationUnavailable, match="changed"):
        site.check_request(commands)


@pytest.mark.parametrize("commands", [
    {"A": (CHARGE.name, 2.0), "B": (CHARGE.name, 2.0)},
    {"A": (DISCHARGE.name, -2.0), "B": (DISCHARGE.name, -2.0)},
    {"A": (DISCHARGE.name, -3.8), "B": (CHARGE.name, 1.0)},
    {"A": (CHARGE.name, 0.01), "B": OFF},
    {"A": (CHARGE.name, float("nan")), "B": OFF},
    {"A": ("CHARGE_EV", 1.0), "B": OFF},
    {"A": OFF},
])
def test_bad_candidate_does_not_change_feasibility_or_diagnostics(commands):
    reference = SiteReservation(storage())
    site = SiteReservation(storage(), audit_commands=commands)
    assert site.model.solves == reference.model.solves == 1
    assert site.model.rows == reference.model.rows
    assert site.model.limits == reference.model.limits
    assert site.model.verify(site.witness)
    with pytest.raises(ReservationUnavailable) as original:
        reference.check_request(commands)
    with pytest.raises(type(original.value)) as current:
        site.check_request(commands)
    assert str(original.value) == str(current.value)


def test_service_and_forced_modes_keep_their_original_constraints():
    commands = {"A": OFF, "B": OFF, "W": OFF}
    reference = SiteReservation(example())
    site = SiteReservation(example(), audit_commands=commands)
    assert site.model.solves == reference.model.solves > 0
    assert site.protected == reference.protected
    assert site.calendar == reference.calendar
    with pytest.raises(ReservationInfeasible):
        site.check_request(commands)
    inputs = storage()
    a, b = inputs.equipment
    forced = replace(a, modes=(replace(IDLE, available_now=False), CHARGE))
    site = SiteReservation(replace(inputs, equipment=(forced, b)), audit_commands={"A": OFF, "B": OFF})
    assert site.model.solves == 1
    with pytest.raises(ReservationInfeasible):
        site.check_request({"A": OFF, "B": OFF})


def test_storage_proof_is_independent_after_changes_to_the_live_model():
    commands = {"A": (CHARGE.name, 1.1), "B": OFF}
    site = SiteReservation(storage(), audit_commands=commands)
    assert site.model.solves == 0 and site.model.matrix is None
    original = site._original_problem
    reference = site.model.verification_problem()
    initial = site.verified_fallback("house")
    for x in (site.witness, -site.witness, np.zeros_like(site.witness)):
        np.testing.assert_array_equal(original.rows @ x, reference.rows @ x)
        assert original.verify(x, strict=True) == reference.verify(x, strict=True)
    site.model.bound(0, 0.5, 1.0)
    site.model.row({}, 1.0, 1.0)
    assert not site.model.verify(site.witness)
    assert site.verified_fallback("house") == initial
    assert original.verify(site.witness, strict=True)


def test_small_request_proof_retains_empty_rows_order_and_strict_thresholds():
    from algorithms.ti_marl.runtime.reservation_solver import LinearModel

    model = LinearModel(5, defer_solver=True)
    a, b, c = (model.var(-2.0, 2.0) for _ in range(3))
    model.row({})
    model.row({a: 1e17, c: 1.0, b: -1e17}, 0.0, 0.0)
    model.row({c: 1.0}, hi=1.0)
    proof = model.storage_request_problem()
    reference = model.verification_problem()
    for delta in (0, 1e-10, 2e-10, 1e-7, 2e-6):
        x = np.array([1.0, 1.0, 1.0 + delta])
        assert (proof.rows @ x).tobytes() == (reference.rows @ x).tobytes()
        for strict in (True, False):
            assert proof.verify(x, strict=strict) == reference.verify(x, strict=strict)
