"""A timing-only arm must not load weights from a different experiment."""

import pytest
import torch

from algorithms.ti_marl.agent import TIMARL
from tests.test_ti_marl_policy_runtime import agent_config


def controller(path, arm, *, evaluate=False):
    cfg = agent_config(path)
    cfg["job"] = {"profile": "evaluate" if evaluate else "train"}
    cfg["training"]["seed"] = 72203
    cfg["metadata"] = {"run_name": f"tm312-lab-gpu-{arm}-72203" + ("-e4" if evaluate else "")}
    cfg["algorithm"]["hyperparameters"].update(
        method_variant="V5-Choice-Critic",
        hierarchy={
            "signal": "neutral" if evaluate else "learned_per_site",
            "training_phase": "local",
        },
    )
    return TIMARL(cfg)


@pytest.mark.parametrize(
    "arm",
    (
        "timing",
        "reuse",
        "boundary",
        "audit",
        "neural",
        "integratedref",
        "integrated",
        "actorcuda",
        "auditproof",
        "rolloutcuda",
        "registrycuda",
        "actioncuda",
        "criticcuda",
        "prefixcuda",
        "actorfitcuda",
    ),
)
def test_timing_checkpoint_identity(tmp_path, arm):
    actor = controller(tmp_path / "source", arm)
    assert actor._boundary_bootstrap == (
        arm
        in (
            "boundary",
            "integrated",
            "actorcuda",
            "auditproof",
            "rolloutcuda",
            "registrycuda",
            "actioncuda",
            "criticcuda",
            "prefixcuda",
            "actorfitcuda",
        )
    )
    assert actor._reuse_signal_snapshot == (
        arm
        in (
            "reuse",
            "integrated",
            "actorcuda",
            "auditproof",
            "rolloutcuda",
            "registrycuda",
            "actioncuda",
            "criticcuda",
            "prefixcuda",
            "actorfitcuda",
        )
    )
    file = actor.save_checkpoint(tmp_path / "weights", 1631)
    target = controller(tmp_path / "target", arm, evaluate=True)
    target.load_checkpoint(file)
    assert not target.actor.pack_action_draws and not target.learner.actor_read_graphs
    assert not target.learner.rollout_cuda
    assert not target.actor.action_cuda and not target.learner.action_cuda
    assert not target.learner.critic_cuda
    assert not target.learner.prefix_cuda and not target.actor.prefix_cuda
    assert not target.learner.actor_fit_cuda
    for k, v in actor.actor.state_dict().items():
        assert torch.equal(target.actor.state_dict()[k], v)
    other = {
        "boundary": "reuse",
        "integratedref": "integrated",
        "integrated": "integratedref",
        "actorcuda": "auditproof",
        "auditproof": "actorcuda",
        "rolloutcuda": "auditproof",
        "registrycuda": "rolloutcuda",
        "actioncuda": "registrycuda",
        "criticcuda": "actioncuda",
        "prefixcuda": "criticcuda",
        "actorfitcuda": "prefixcuda",
    }.get(arm, "boundary")
    with pytest.raises(ValueError, match="Mismatched timing"):
        controller(tmp_path / "other", other, evaluate=True).load_checkpoint(file)


def test_incomplete_combination_is_not_an_integrated_checkpoint(tmp_path):
    actor = controller(tmp_path / "trial", "integrated")
    actor.learner.pack_critic_inputs = False
    with pytest.raises(ValueError, match="integrated timing identity"):
        actor.save_checkpoint(tmp_path / "weights", 1631)


def test_partial_prefix_acceleration_is_not_a_valid_checkpoint(tmp_path):
    model = controller(tmp_path / "trial", "prefixcuda")
    model.learner.prefix_cuda = False
    with pytest.raises(ValueError, match="integrated timing identity"):
        model.save_checkpoint(tmp_path / "weights", 1631)


def test_missing_actor_fit_path_rejects_checkpoint(tmp_path):
    model = controller(tmp_path / "trial", "actorfitcuda")
    model.learner.actor_fit_cuda = False
    with pytest.raises(ValueError, match="integrated timing identity"):
        model.save_checkpoint(tmp_path / "weights", 1631)
