"""V5 mode proofs must preserve each trajectory through the physical model."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from algorithms.runtime.randomness import capture_rng, seeded
from algorithms.ti_marl.experiments.actor_reservation import (
    ActorLinearModel,
    CalendarLinearModel,
    CalendarReservation,
    DecisionReservation,
)
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_inputs import Battery, Equipment, PowerLimit, SiteInputs
from tests import test_ti_marl_actor_inputs
from tests.test_battery_request_audit import CHARGE, DISCHARGE
from tests.test_ti_marl_audit_preparation import _prepare
from tests.test_ti_marl_community_episodes import SyntheticCommunity, _recipe
from tests.test_ti_marl_forty_ppo import profile_many
from tests.test_ti_marl_integrated_profile import _bits
from tests.test_ti_marl_integrated_profile import _model as community_model
from tests.test_ti_marl_neural_replay import _model
from tests.test_ti_marl_reservation import IDLE, example

device = test_ti_marl_actor_inputs.device


@pytest.mark.parametrize("seed", [72203, 72204])
@pytest.mark.parametrize("arm", ["solvercuda", "typedcuda"])
def test_solver_checkpoint_identity(tmp_path, seed, arm):
    name = f"tm312-lab-gpu-{arm}-{seed}"
    ref = _model(tmp_path / "ref", name.replace(arm, "assemblycuda"), seed)
    assert ref.actor.assemble_actions and not ref.actor.direct_mode_proofs
    model = _model(tmp_path / "trial", name, seed)
    assert model.actor.direct_mode_proofs and model.actor.assemble_actions
    saved = model.save_checkpoint(tmp_path, 1631)
    payload = torch.load(saved, weights_only=False, map_location="cpu")
    assert payload["lab"] == dict(arm=arm, run_name=name, seed=seed, version=1)
    assert model.actor.calendar_checks == model.learner.typed_prefixes == (arm == "typedcuda")
    if arm == "typedcuda":
        model.learner.typed_prefixes = False
    else:
        model.actor.direct_mode_proofs = False
    with pytest.raises(ValueError, match="identity"):
        model.save_checkpoint(tmp_path, 1631)


def _single(energy, limit, minimum=0.0, reserve=0.0):
    battery = Battery(10.0, energy, 0.93, 0.84, 0.02, reserve)
    modes = (IDLE, replace(CHARGE, min_kw=minimum), replace(DISCHARGE, min_kw=minimum))
    limits = tuple(
        PowerLimit(kind, {"A": 1.0}, kind, limit, constant=True) for kind in ("import", "export")
    )
    return SiteInputs((Equipment("A", modes, battery),), limits)


def _decide(cls, inputs, mode, sample):
    site = cls(inputs)
    initial = site.witness.copy()
    options = site.admissible_modes("A")
    probes = site.model.solves
    assert site.admissible_modes("A") == options and site.model.solves == probes
    assert site._original_problem.verify(initial)
    if mode not in options:
        return _bits((initial, options)), probes
    site.select_mode("A", mode)
    low, high = site.fraction_bounds("A")
    site.select_fraction("A", low + sample * (high - low))
    diagnostics = site.diagnostics
    diagnostics.pop("solves")
    assert diagnostics["verified"]
    fallback = site.verified_fallback("A")
    return _bits((initial, options, low, high, site.witness, diagnostics, fallback)), probes


@pytest.mark.parametrize("mode", ["IDLE", CHARGE.name, DISCHARGE.name])
@pytest.mark.parametrize("energy,limit", [(0.0, 0.0), (1.0, 0.015), (5.0, 3.1), (10.0, 9.0)])
def test_mode_power_and_final_witness_match_bit_for_bit(energy, limit, mode):
    inputs = _single(energy, limit)
    for sample in (0.0, 0.375, 1.0):
        expected, calls = _decide(SiteReservation, inputs, mode, sample)
        actual, reduced = _decide(DecisionReservation, inputs, mode, sample)
        assert actual == expected
        assert reduced <= calls


def test_random_limits_and_zero_headroom_preserve_selected_witnesses():
    rng = np.random.default_rng(42)
    for i in range(24):
        energy = (0.0, 10.0, float(rng.uniform(0, 10)))[i % 3]
        limit = (0.0, 1e-4, float(rng.uniform(0, 8)))[(i // 3) % 3]
        inputs = _single(energy, limit)
        battery = Battery(
            10.0, energy, float(rng.uniform(0.7, 1)), float(rng.uniform(0.7, 1)), i % 2 * 0.02
        )
        inputs = replace(inputs, equipment=(replace(inputs.equipment[0], battery=battery),))
        for mode in ("IDLE", CHARGE.name, DISCHARGE.name):
            sample = float(rng.random())
            expected, _ = _decide(SiteReservation, inputs, mode, sample)
            actual, _ = _decide(DecisionReservation, inputs, mode, sample)
            assert actual == expected


def test_strict_proof_saves_solves_and_failure_restores_all_probes():
    inputs = _single(10.0, 13.8)
    modes = DecisionReservation(inputs)
    assert modes.admissible_modes("A") == ("IDLE", CHARGE.name, DISCHARGE.name)
    assert modes.model.solves == 1
    for inputs in (
        _single(5.0, 3.1, minimum=0.2),
        _single(5.0, 3.1, minimum=1e-12),
        _single(1.0, 3.1, reserve=4.0),
    ):
        for mode in ("IDLE", CHARGE.name, DISCHARGE.name):
            assert _decide(DecisionReservation, inputs, mode, 0.45) == _decide(
                SiteReservation, inputs, mode, 0.45
            )


@pytest.mark.parametrize(
    "slots,storage", [(4, False), (15, False), (48, False), (15, True), (48, True)]
)
def test_full_service_and_calendar_retain_reference_solver_sequence(slots, storage):
    inputs = example()
    a, b, washer = inputs.equipment
    inputs = replace(
        inputs,
        equipment=(
            a,
            replace(b, deadline_seconds=slots * 900.0),
            replace(washer, deadline_seconds=max(8, slots + 1) * 900.0),
        ),
    )
    modes = [("A", "CHARGE_EV"), ("B", "CHARGE_EV"), ("W", "START")]
    powers = [("A", 6.4 / 7.0), ("B", 1.5 / 7.0), ("W", 1.0)]
    if storage:
        # A coupled battery enables the warm LP relaxation alongside the MIP.
        key = "another-store"
        store = Equipment(key, (IDLE, CHARGE, DISCHARGE), Battery(10.0, 5.0))
        total, chargers = inputs.limits
        total = replace(total, coefficients={**total.coefficients, key: 1.0})
        inputs = replace(inputs, equipment=(store, *inputs.equipment), limits=(total, chargers))
        modes.append((key, "IDLE"))
        powers.append((key, 0.0))

    def run(cls):
        site = cls(inputs, group_order=tuple(k for k, _ in modes))
        masks, ranges = [], []
        history = [site.witness.copy()]
        for k, mode in modes:
            masks.append(site.admissible_modes(k))
            site.select_mode(k, mode)
            history.append(site.witness.copy())
        for k, power in powers:
            ranges.append(site.fraction_bounds(k))
            site.select_fraction(k, power)
            history.append(site.witness.copy())
        return _bits(
            (
                masks, ranges, history, site.mode_witnesses, site.diagnostics,
                site.model.verification_problem().bounds, site.verified_fallback("new-house"),
            )
        )

    assert run(CalendarReservation) == run(DecisionReservation) == run(SiteReservation)


def test_relaxed_calendar_keeps_switch_order_thresholds_and_signed_zeros():
    from algorithms.ti_marl.runtime.reservation_solver import LinearModel

    model = CalendarLinearModel(5.0)
    bits = []
    for i in range(96):
        bit = model.var(binary=True)
        bits.append(bit)
        if i % 2:
            model.mode_powers[bit] = model.var(0.0, 7.0)
    witness = model.solve()
    before = model.verification_problem()
    trial = witness.copy()
    trial[bits[::2]] = np.resize([-0.0, -1e-10, 0.5, 0.5000000001], 48)
    trial[list(model.mode_powers.values())] = np.resize(
        [0.0, 1e-8, np.nextafter(1e-8, 1.0)], 48
    )
    for batch in ((), bits[1::3], bits[::2], bits):
        if batch:
            model.fix_calendar(dict.fromkeys(reversed(batch)), witness)
        expected, actual = trial.copy(), trial.copy()
        assert model._round_relaxation(actual) == LinearModel._round_relaxation(model, expected)
        assert _bits(actual) == _bits(expected)
        assert _bits(model.verification_problem().bounds) == _bits(np.asarray(model.bounds))
    assert before.bounds[bits, 1].tolist() == [1.0] * len(bits)
    assert model.verify(model.solve())


def test_calendar_proof_rechecks_bounds_changed_vectors_and_new_equations():
    model = CalendarLinearModel(5.0, defer_solver=True)
    bit = model.var(binary=True)
    for _ in range(25):
        model.var()
    model.row({1: 1.0}, hi=0.25)
    x = np.zeros(26)
    assert model.verify(x)
    problem = model._current_problem()
    frozen = model.verification_problem()
    model.bound(bit, 1, 1)
    assert model._current_problem() is problem
    assert not model.verify(x) and frozen.verify(x)
    model.bound(bit, 0, 0)
    assert model.verify(x)
    for value in (0.25, 0.25 + 1e-6, np.nextafter(0.25 + 1e-6, 1.0), np.nan):
        x[1] = value
        assert model.verify(x) == model.verification_problem().verify(x)
    x[1] = 0.0
    assert model.verify(x)
    model.row({1: 1.0}, lo=0.5)
    assert not model.verify(x)


def test_small_verifier_uses_current_rows_bounds_and_integer_tolerances():
    model = ActorLinearModel(5.0, defer_solver=True)
    col = model.var(-1.0, 2.0)
    bit = model.var(binary=True)
    model.row({col: 1.0, bit: -1.0}, lo=-1.0, hi=0.0)
    x = np.array([0.0, 0.0])
    for threshold in (0.0, 1e-6, -1e-6, 1.0 - 1e-6, 1.0 + 1e-6, np.inf, np.nan):
        for value in (threshold, np.nextafter(threshold, 0.0), np.nextafter(threshold, 2.0)):
            x[:] = value, value
            assert model.verify(x) == model.verification_problem().verify(x)
    x[:] = 0.0, 1.0
    assert model.verify(x)
    model.bound(bit, 0.0, 0.0)
    assert not model.verify(x)
    model.bound(bit, 0.0, 1.0)
    assert model.verify(x)
    model.row({col: 1.0}, lo=0.5)
    assert not model.verify(x)


def test_mixed_typed_decision_preserves_command_trace_and_witness(tmp_path, device):
    _recipe(tmp_path)

    def run(arm):
        env = SyntheticCommunity(
            dict(buildings=["Site_A", "Site_B"], mixed_equipment=True),
            interface="entity",
            topology_mode="dynamic",
            central_agent=False,
            simulation_start_time_step=0,
            simulation_end_time_step=30,
        )
        ctrl = SimpleNamespace(
            config={"metadata": {"run_name": f"tm312-lab-gpu-{arm}-72203"}}, env=env
        )
        with seeded(72203):
            model = community_model(tmp_path / arm, tmp_path / "interfaces", ctrl, 32, 1)
            assert model.device.type == device
            _prepare(ctrl, 0)
            model.set_entity_observation_context(
                observation_payload=ctrl._entity_current_payload, info={}
            )
            actions = model.predict([], deterministic=False)
            pending = model._pending
            trace = pending["prefix_traces"]["Site_A"]
            assert not trace.unresolved and not trace.supervised
            assert {c.group_type for c in trace.choices} == {
                "stationary_storage", "ev_session", "deferrable"
            }
            for record in pending["reservations"].values():
                assert record["verified"] and not record["site_budget_reached"]
                record.pop("construction_seconds")
            assert pending.pop("decision_seconds") < 10.0
            return _bits((actions, pending, capture_rng()))

    assert run("solvercuda") == run("typedcuda")


def test_solver_coupled_collection_and_ppo_match(device):
    arms = ("assemblycuda", "solvercuda", "typedcuda")
    reports = profile_many(
        sites=12,
        frames=4,
        size=5,
        width=32,
        layers=1,
        device=device,
        arms=arms,
        wrapper_arms=arms,
        varied=True,
    )
    assert reports["solvercuda"]["critic_adam"] == 4
    assert reports["typedcuda"]["critic_adam"] == 4
