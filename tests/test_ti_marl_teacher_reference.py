"""Synthetic V5 evaluation only. No training, network or real checkpoints."""

from dataclasses import replace

import pytest
import torch

from algorithms.ti_marl.experiments.teacher_pretrain import teacher_targets, weights_sha256
from algorithms.ti_marl.experiments.teacher_reference import install_reference
from tests.test_ti_marl_charging_panels import charging_site  # noqa: F401
from tests.test_ti_marl_teacher_pretrain import example  # noqa: F401

SITE = "Building_1"
BAT = "stationary_storage"


def reference(a, tmp_path, step=1631):
    path = a.save_checkpoint(str(tmp_path / "synthetic"), step)
    ref = install_reference(a)
    a.load_checkpoint(path)
    a.on_episode_start(episode=0, training=False)
    return ref


def test_rule_decisions_and_physical_witness_on_visited_prefix(example, tmp_path):  # noqa: F811
    a, s, _ = example
    with torch.no_grad():
        a.actor.mode_heads[BAT].bias.copy_(torch.tensor([5.0, 1.0, 0.0]))
        control = a.actor(s, deterministic=True)
    assert all(d.mode == "IDLE" for d in control.executed[0].decisions)
    original = weights_sha256(a.actor.state_dict())
    ref = reference(a, tmp_path)
    assert (
        a.evaluation_policy_state()[0]["teacher_reference"] == "local_price_service_v1_control_1631"
    )
    rng = torch.get_rng_state()
    result = a.actor(s, deterministic=True)
    assert torch.equal(rng, torch.get_rng_state())
    assert result.diagnostics[SITE]["verified"]
    assert result.bundles == result.executed
    assert ref.actor_sha256 == original == weights_sha256(a.actor.state_dict())
    assert ref.counts["teacher_stationary_storage_mode"] == 2
    assert result.traces[SITE].choices[1].witness[0] == 1
    assert all(d.mode == "CHARGE_STATIONARY" for d in result.executed[0].decisions)
    assert sum(d.fraction * 5 for d in result.executed[0].decisions) == pytest.approx(3.0, abs=1e-6)
    labels, *_ = teacher_targets(a.actor, s, result.traces)
    for c in result.traces[SITE].choices:
        if c.sampled:
            assert labels[SITE, c.group_id, c.stage] == (
                c.mode if c.stage == "mode" else c.fraction
            )
    assert all(p.grad is None for p in a.actor.parameters())
    assert not len(a.learner.rollout)
    assert (
        a.get_diagnostic_metrics()["TI_MARL/teacher_reference_teacher_stationary_storage_mode"] == 2
    )
    a.on_episode_start(episode=1, training=False)
    assert not ref.counts


def test_abstention_uses_exact_frozen_control(example, tmp_path):  # noqa: F811
    a, s, _ = example
    s = replace(s, outlooks=())
    control = type(a)(a.config)
    ref = reference(a, tmp_path)
    control.load_checkpoint(str(tmp_path / "synthetic"))
    control.on_episode_start(episode=0, training=False)
    assert weights_sha256(control.actor.state_dict()) == ref.actor_sha256
    with torch.no_grad():
        baseline = control.actor.eval()(s, deterministic=True)
    actual = a.actor(s, deterministic=True)
    assert actual.traces == baseline.traces
    assert actual.executed == baseline.executed
    assert ref.counts["control_stationary_storage_mode"] == 2
    assert not ref.counts["teacher_stationary_storage_mode"]
    assert a.actor(s, deterministic=True, decision_deadline=0.0).traces[SITE].unresolved
    assert ref.counts["reservation_fallback_or_unresolved"] == 1


def test_requires_native_control_and_rejects_training(example, tmp_path):  # noqa: F811
    a, s, _ = example
    path = a.save_checkpoint(str(tmp_path / "synthetic"), 1630)
    ref = install_reference(a)
    with pytest.raises(RuntimeError, match="1631"):
        a.actor(s, deterministic=True)
    with pytest.raises(ValueError, match="1631"):
        a.load_checkpoint(path)
    a.checkpoint_training_step = 1631
    with pytest.raises(ValueError, match="control"):
        ref.load({"teacher_pretrain": {}}, restore_optimizers=False, restore_rollout=False)
    with pytest.raises(RuntimeError, match="evaluation only"):
        a.on_episode_start(episode=0, training=True)
    with pytest.raises(RuntimeError, match="evaluation only"):
        a.update()
    with pytest.raises(ValueError, match="once"):
        install_reference(a)


def test_ev_charge_reference_respects_shared_limits(example, tmp_path, charging_site):  # noqa: F811
    a, s, _ = example
    site = replace(
        charging_site,
        outlooks=s.outlooks,
        observation_parts=tuple(
            replace(p, values=(1.5,)) if p.observation_id == "hours_until_departure" else p
            for p in charging_site.observation_parts
        ),
    )
    ref = reference(a, tmp_path)
    with pytest.raises(RuntimeError, match="deterministic"):
        a.actor(site, deterministic=False)
    result = a.actor(site, deterministic=True)
    assert ref.counts["teacher_ev_session_mode"] > 0
    assert result.diagnostics[SITE]["verified"]
    assert (
        sum(
            c.fraction * c.scale_kw
            for c in result.traces[SITE].choices
            if c.stage == "power" and c.group_type == "ev_session"
        )
        <= 4.500001
    )


def test_tagged_reference_requires_matching_control_seed(example, tmp_path):  # noqa: F811
    from tests.test_ti_marl_choice_lab import controller

    _, s, _ = example
    baseline = controller(tmp_path / "source", "base")
    path = baseline.save_checkpoint(str(tmp_path / "saved"), 1631)
    wrong = controller(tmp_path / "wrong", "reference", evaluate=True, seed=72204)
    with pytest.raises(ValueError, match="parent"):
        wrong.load_checkpoint(path)
    ref = controller(tmp_path / "ref", "reference", evaluate=True)
    ref.load_checkpoint(path)
    ref.on_episode_start(episode=0, training=False)
    assert ref.teacher_reference.actor_sha256 == weights_sha256(baseline.actor.state_dict())
    assert ref.actor(s, deterministic=True).diagnostics[SITE]["verified"]
    assert ref.teacher_reference.counts["teacher_stationary_storage_mode"] > 0
    ref.on_episode_start(episode=1, training=False)
    assert not any("teacher_reference" in k for k in ref.get_diagnostic_metrics())
