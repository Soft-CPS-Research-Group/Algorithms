"""Re-check the candidate in the auditor's own model, including rejected requests."""

from dataclasses import replace

import numpy as np
import pytest

from algorithms.runtime import action_audit
from algorithms.runtime.step_evidence import EpisodeEvidence
from algorithms.ti_marl.experiments.audit_proof import ProofReservation, _request
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_inputs import PowerLimit, SiteInputs
from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable
from tests.test_ti_marl_audit_preparation import _observer, _prepare, _ratings
from tests.test_ti_marl_community_episodes import _recipe
from tests.test_ti_marl_reservation import example


def _proof(inputs, commands, candidate):
    token = _request.set((commands, candidate))
    try:
        return ProofReservation(inputs)
    finally:
        _request.reset(token)


def _outcome(domain, commands):
    try:
        domain.check_request(commands)
    except ReservationUnavailable as exc:
        return type(exc), str(exc)
    return domain.protected, domain.service_status, domain.edges


def test_full_service_with_programme_and_two_chargers():
    inputs = example()
    commands = {"A": ("CHARGE_EV", 6.4), "B": ("CHARGE_EV", 1.5), "W": ("START", 0.0)}
    original = SiteReservation(inputs)
    expected = _outcome(original, commands)
    assert original.protected == {"A": 1.0, "B": 1.0, "W": 1.0}
    assert original.model.solves >= 2
    valid = original.witness.copy()
    domain = _proof(inputs, commands, valid)
    assert domain.certified == commands and domain.model.solves == 0
    assert domain.model.solver is None
    assert _outcome(domain, commands) == expected
    assert domain.model.solves == 0 and domain.model.verify(domain.witness)
    assert domain.model is not original.model
    changed = {**commands, "B": ("CHARGE_EV", 6.0)}
    with pytest.raises(ReservationUnavailable, match="changed"):
        domain.check_request(changed)
    # Equality rows for the real command must reject the old solution even
    # when all published ratings and the rest of the physical model agree.
    for changed in (
        {**commands, "B": ("CHARGE_EV", 1.4)},
        changed,
        {**commands, "A": ("invalid", 0.0)},
        {"A": commands["A"]},
    ):
        ref = SiteReservation(inputs)
        trial = _proof(inputs, changed, valid)
        assert trial.certified is None
        assert _outcome(ref, changed) == _outcome(trial, changed)
        assert trial.model.rows == ref.model.rows and trial.model.limits == ref.model.limits
    bad = valid.copy()
    bad[original.controls["A", 0, "CHARGE_EV"]] += 1e-8
    fractional = valid.copy()
    fractional[original.binary["W", 0, "START"]] -= 1e-12
    for rejected in (
        bad,
        fractional,
        valid[:-1],
        valid[:, None],
        valid.astype(np.float32),
        valid * np.nan,
    ):
        trial = _proof(inputs, commands, rejected)
        assert trial.certified is None
        assert _outcome(trial, commands) == expected
        assert trial.model.solves == original.model.solves


def test_partial_service_requires_original_optimisation():
    a, b, _ = example().equipment
    b = replace(b, deadline_seconds=900.0, target_kwh=21.5)
    inputs = SiteInputs(
        (a, b), (PowerLimit("site", {"A": 1.0, "B": 1.0}, "import", 6.0, constant=True),)
    )
    commands = {key: ("CHARGE_EV", 3.0) for key in ("A", "B")}
    ref = SiteReservation(inputs)
    expected = _outcome(ref, commands)
    fast = _proof(inputs, commands, ref.witness.copy())
    assert fast.certified is None and fast.protected == ref.protected
    assert _outcome(fast, commands) == expected
    assert fast.model.solves == ref.model.solves


@pytest.mark.parametrize("arm", ["auditproof", "assemblycuda"])
def test_training_only_independent_meter_contract_and_forecast_isolation(tmp_path, monkeypatch, arm):
    _recipe(tmp_path)
    sites = ["Site_B"]
    cases = [
        (*_observer(tmp_path / k, k, sites, tmp_path / "interfaces"), EpisodeEvidence())
        for k in ("actorcuda", arm)
    ]
    for step in range(5):
        candidate = np.empty(0)
        monkeypatch.setattr(action_audit, "_service_limits_at", _ratings)
        if step == 2:
            monkeypatch.setattr(
                action_audit,
                "_service_limits_at",
                lambda _: {"total": {"import_kw": 8.0, "export_kw": 13.8}},
            )
        rows = []
        for i, (ctrl, audit, digest) in enumerate(cases):
            actions = _prepare(ctrl, step)
            if step == 3:
                ctrl._entity_current_payload["meta"]["forecast_observations"]["method"] = (
                    "actual_future"
                )
            if i:
                ctrl.model._integrated_arm = arm
                ctrl.model._pending = {"audit_witnesses": {"Site_B": candidate}}
            record = audit.before(ctrl, actions, step)
            if not i and step != 3:
                domain = audit.view.reservation("Site_B", allow_partial_forecast_horizon=False)
                commands, _ = action_audit._requested_controls(
                    ctrl.env.buildings[0],
                    audit.view.snapshot.groups_for("Site_B"),
                    record["sites"]["Site_B"]["requested"],
                    0.25,
                )
                domain.check_request(commands)
                candidate = domain.witness.copy()
                if step == 1:
                    candidate.fill(np.nan)
            if i:
                assert "audit_witnesses" not in ctrl.model._pending
                assert _request.get() is None
            info = {"entity_action_execution": {"time_step": step, "entries": []}}
            audit.after(record, info)
            digest.observe(actions, [0.0], record, info)
            record.pop("check_seconds")
            rows.append(record)
            if step == 2:
                assert record["sites"]["Site_B"]["requested_exceedance_kwh"] is None
        assert rows[0] == rows[1] and cases[0][2].metrics() == cases[1][2].metrics()
    ctrl, audit, _ = cases[1]
    assert audit.view.audit_timer.proofs == {"proof_attempts": 4, "proofs_verified": 3}
    audit.view.on_episode_start(episode=1, training=False)
    ctrl.model._pending = {"audit_witnesses": {"Site_B": candidate}}
    assert not audit.view.take_audit_witnesses(ctrl.model)
