"""V5 mode proofs must preserve each trajectory through the physical model."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from algorithms.ti_marl.experiments.actor_reservation import ActorLinearModel, DecisionReservation
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_inputs import Battery, Equipment, PowerLimit, SiteInputs
from tests import test_ti_marl_actor_inputs
from tests.test_battery_request_audit import CHARGE, DISCHARGE
from tests.test_ti_marl_forty_ppo import profile_many
from tests.test_ti_marl_integrated_profile import _bits
from tests.test_ti_marl_neural_replay import _model
from tests.test_ti_marl_reservation import IDLE, example

device = test_ti_marl_actor_inputs.device


@pytest.mark.parametrize("seed", [72203, 72204])
def test_solver_checkpoint_identity(tmp_path, seed):
    name = f"tm312-lab-gpu-solvercuda-{seed}"
    ref = _model(tmp_path / "ref", name.replace("solvercuda", "assemblycuda"), seed)
    assert ref.actor.assemble_actions and not ref.actor.direct_mode_proofs
    model = _model(tmp_path / "trial", name, seed)
    assert model.actor.direct_mode_proofs and model.actor.assemble_actions
    saved = model.save_checkpoint(tmp_path, 1631)
    payload = torch.load(saved, weights_only=False, map_location="cpu")
    assert payload["lab"] == dict(arm="solvercuda", run_name=name, seed=seed, version=1)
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


def test_full_service_and_calendar_retain_reference_solver_sequence():
    def run(cls):
        site = cls(example())
        masks, ranges = [], []
        for k, mode in (("A", "CHARGE_EV"), ("B", "CHARGE_EV"), ("W", "START")):
            masks.append(site.admissible_modes(k))
            site.select_mode(k, mode)
        for k, power in (("A", 6.4 / 7.0), ("B", 1.5 / 7.0), ("W", 1.0)):
            ranges.append(site.fraction_bounds(k))
            site.select_fraction(k, power)
        return _bits((masks, ranges, site.witness, site.diagnostics))

    assert run(DecisionReservation) == run(SiteReservation)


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


def test_solver_coupled_collection_and_ppo_match(device):
    arms = ("assemblycuda", "solvercuda")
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
