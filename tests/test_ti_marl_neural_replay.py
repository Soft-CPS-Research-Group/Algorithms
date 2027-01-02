"""Exactly replay V5 choices, including forced prefixes and empty suffixes."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.learning.prefix_ppo import PrefixStep
from algorithms.ti_marl.policy.joint import Choice, SiteTrace
from tests.test_ti_marl_policy_runtime import agent_config
from tests.test_ti_marl_prefix import storage_site


def _model(tmp_path, name, seed=72203, profile="train"):
    cfg = agent_config(tmp_path)
    cfg.update(job={"profile": profile}, metadata={"run_name": name})
    cfg["training"]["seed"] = seed
    cfg["algorithm"]["hyperparameters"].update(
        method_variant="V5-Choice-Critic",
        ppo_epochs=2,
        minibatch_steps=3,
        hierarchy={"signal": "learned_per_site", "training_phase": "local"},
    )
    return TIMARL(cfg)


@pytest.mark.parametrize("seed", [72203, 72204])
def test_neural_replay_is_selected_by_exact_training_arm(tmp_path, seed):
    name = f"tm312-lab-gpu-neural-{seed}"
    assert _model(tmp_path, name, seed).actor.skip_unused_replay_prefixes
    for other in (name + "-e3", name + "x", name.replace("gpu", "cpu"), name[:-1] + "1"):
        assert not _model(tmp_path, other, seed).actor.skip_unused_replay_prefixes
    with pytest.raises(ValueError, match="neural replay"):
        _model(tmp_path, name, 1)
    with pytest.raises(ValueError, match="neural replay"):
        _model(tmp_path, name, seed, "evaluate")


def _trace(groups, last):
    first, second = groups
    kind = "stationary_storage"
    return SiteTrace(
        groups,
        (
            Choice(first, kind, "mode", 1, (1,)),
            Choice(second, kind, "mode", 0, (0, 1, 2) if last >= 1 else (0,)),
            Choice(
                first,
                kind,
                "power",
                1,
                lower=0.0 if last == 2 else 0.5,
                upper=1.0 if last == 2 else 0.5,
                scale_kw=5.0,
                fraction=0.5,
                unit_sample=0.5,
            ),
            Choice(second, kind, "inapplicable", 0),
        ),
    )


def _exercise(tmp_path, arm, snapshot):
    model = _model(tmp_path, f"tm312-lab-gpu-{arm}-72203")
    actor = model.actor
    (site,) = snapshot.agent_ids
    groups = tuple(g.group_id for g in snapshot.groups_for(site))
    scores = []
    torch.manual_seed(72203)
    with (
        patch.object(actor.memory, "start", wraps=actor.memory.start) as start,
        patch.object(actor.memory, "extend", wraps=actor.memory.extend) as extend,
    ):
        for index, last in enumerate((-1, 1, 2)):
            frame = replace(snapshot, time_step=index)
            traces = {site: _trace(groups, last)}
            scores.append(actor.replay(frame, traces, include_kl=True)[site])
            model.learner.rollout.add(
                PrefixStep(frame, traces, index - 0.75, {}, {}, True, False, 900.0)
            )
        assert start.call_count == (2 if arm == "neural" else 3)
        assert extend.call_count == (3 if arm == "neural" else 12)
    model.learner.target_kl = None
    metrics = model.learner.update()
    assert metrics["sampled_choices"] == 3
    assert actor.memory.token.weight.grad is not None
    with torch.no_grad():
        following = actor(snapshot)
    return (
        scores,
        metrics,
        following.traces,
        following.executed,
        actor.state_dict(),
        model.critic.state_dict(),
        model.learner.actor_optimizer.state_dict(),
        model.learner.critic_optimizer.state_dict(),
        [p.grad for p in (*actor.parameters(), *model.critic.parameters())],
        torch.get_rng_state(),
    )


def test_replay_preserves_scores_ppo_optimizer_and_next_sample(tmp_path):
    _, snapshot = storage_site(tmp_path / "source")
    base = _exercise(tmp_path / "base", "base", snapshot)
    fast = _exercise(tmp_path / "neural", "neural", snapshot)
    assert base[2:4] == fast[2:4]
    torch.testing.assert_close(base[:2] + base[4:], fast[:2] + fast[4:], rtol=0, atol=0)
