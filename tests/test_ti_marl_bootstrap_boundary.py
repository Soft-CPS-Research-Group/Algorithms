"""Restrict a V5 CPU parity test to tiny synthetic transitions."""

from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from algorithms.ti_marl.agent import TIMARL, TypedController, _boundary_bootstrap_trial
from algorithms.ti_marl.learning.prefix_ppo import PrefixPPO, PrefixStep, return_targets
from algorithms.ti_marl.runtime.forecasts import OperatingSnapshot
from tests.test_ti_marl_policy_runtime import agent_config
from tests.test_ti_marl_prefix import storage_site


def _configure(config, arm):
    config.update(job={"profile": "train"}, metadata={"run_name": f"tm312-lab-gpu-{arm}-72203"})
    config["training"].update(seed=72203, steps_between_training_updates=1)
    hyper = config["algorithm"]["hyperparameters"]
    hyper.update(
        method_variant="V5-Choice-Critic",
        rollout_steps=3,
        minibatch_steps=2,
        ppo_epochs=2,
        hierarchy=dict(
            signal="learned_per_site",
            training_phase="local",
            curve_knots=96,
            max_adjustment_eur_kwh=0.019877512358404847,
        ),
    )
    return hyper


def test_isolated_trial(tmp_path):
    cfg = agent_config(tmp_path)
    hyper = _configure(cfg, "boundary")
    assert _boundary_bootstrap_trial(cfg, hyper)
    name = cfg["metadata"]["run_name"]
    for other in (name + "-e3", name + "-extra", name.replace("gpu", "cpu"), name[:-1] + "1"):
        assert not _boundary_bootstrap_trial(dict(cfg, metadata=dict(run_name=other)), hyper)
    cfg["training"]["steps_between_training_updates"] = 2
    with pytest.raises(ValueError):
        _boundary_bootstrap_trial(cfg, hyper)


def test_lab_schedule_and_incomplete_tail():
    learner = SimpleNamespace(rollout_steps=256, rollout=[])
    calls = []

    def sites(step):
        return ("A", "B") if step % 11 < 6 else ("B",)

    dense = []
    for length in (577, 574, 480):
        for i in range(1, length + 1):
            step = PrefixStep(
                SimpleNamespace(agent_ids=sites(i)),
                {},
                -0.02 * i,
                {k: -0.01 for k in sites(i)},
                {k: 0.1 * i for k in sites(i + 1)},
                False,
                i == length,
                900,
                -float(i),
            )
            dense.append(step)
            if PrefixPPO.needs_bootstrap(
                learner, terminated=False, truncated=i == length, update_step=True
            ):
                calls.append(i)
                learner.rollout.append(step)
                assert return_targets(dense, 0.99, 3600, include_community=True) == return_targets(
                    learner.rollout, 0.99, 3600, include_community=True
                )
                learner.rollout.clear()
                dense.clear()
            else:
                learner.rollout.append(replace(step, next_values=None, next_community_value=None))
    assert calls == [256, 512, 577, 256, 512, 574, 256, 480]
    with pytest.raises(ValueError):
        PrefixPPO.needs_bootstrap(learner, terminated=False, truncated=False, update_step=False)
    partial = PrefixStep(SimpleNamespace(agent_ids=("A",)), {}, 1, {}, None, False, False, 900)
    with pytest.raises(RuntimeError, match="Missing bootstrap"):
        return_targets([partial], 0.99, 3600)


def test_departing_site_and_community_credit():
    both = SimpleNamespace(agent_ids=("A", "B"))
    only_b = SimpleNamespace(agent_ids=("B",))
    first = PrefixStep(both, {}, 1.0, {"A": -1.0, "B": 0.0}, {"B": 20.0}, False, False, 900, 17.0)
    tail = PrefixStep(only_b, {}, 2.0, {"B": 0.0}, {"B": 3.0}, False, True, 900, 5.0)
    sparse = replace(first, next_values=None, next_community_value=None)
    assert first.fits_community and sparse.fits_community
    assert not replace(sparse, local_adjustments={}).fits_community
    for start in (first, sparse):
        assert return_targets([start, tail], 1, 3600, include_community=True) == (
            [{"A": 7.0, "B": 6.0}, {"B": 5.0}],
            [8.0, 7.0],
        )


def _run(config, arm, base, truncated):
    _configure(config, arm)
    model = TIMARL(config)
    assert model._boundary_bootstrap == (arm == "boundary")
    model.reference_sites = 1
    model._real_reward = lambda _, rewards: rewards[0]
    model._transition_info = dict(
        reward_components=dict(per_agent=[dict(community_grid_import_energy=1)])
    )
    model.on_episode_start(episode=0, training=True)
    (site,) = base.agent_ids
    frames = [
        replace(base, time_step=i, clock_seconds=900 * i, incentives_by_site={site: (0.01,) * 96})
        for i in range(6)
    ]
    outputs = []
    with patch.object(model.critic, "prefix_values", wraps=model.critic.prefix_values) as calls:
        for i, current in enumerate(frames[:-1]):
            with torch.no_grad():
                decision = model.actor(current, deterministic=False)
            model._pending = dict(
                snapshot=current,
                prefix_traces=decision.traces,
                reservations=decision.diagnostics,
                raw_bundles=decision.bundles,
                final_bundles=decision.executed,
                commands=[],
                typed_commands=[],
            )
            model._next_snapshot = frames[i + 1]
            TypedController.update(
                model,
                [],
                [],
                [i - 1.5],
                [],
                i == 4 and not truncated,
                i == 4 and truncated,
                update_target_step=False,
                global_learning_step=i + 1,
                update_step=True,
                initial_exploration_done=True,
            )
            outputs.append((decision.traces, dict(model._latest_training_metrics)))
        TypedController.on_episode_end(model, episode=0, training=True)
        assert not model.learner.rollout.steps
        assert model._latest_training_metrics["TI_MARL/train_rollout_steps"] == 2
        # The critic also runs for fitting and prefix credits. Count only bootstrap calls.
        forwards = [call.args[0].time_step for call in calls.call_args_list if len(call.args) == 1]
    assert forwards == ([1, 2, 3, 4, 5] if arm == "base" else [3, 5] if truncated else [3])
    params = [*model.actor.parameters(), *model.critic.parameters()]
    assert model.learner.actor_optimizer.state and model.learner.critic_optimizer.state
    assert model.critic.community_reward_value.weight.grad is not None
    return outputs, (
        model.actor.state_dict(),
        model.critic.state_dict(),
        model.learner.actor_optimizer.state_dict(),
        model.learner.critic_optimizer.state_dict(),
        [p.grad for p in params],
        model._latest_training_metrics,
        torch.get_rng_state(),
    )


@pytest.mark.parametrize("truncated", [True, False])
def test_v5_exact_bootstrap_parity(tmp_path, truncated):
    _, snapshot = storage_site(tmp_path / "source")
    base = OperatingSnapshot(**{f.name: getattr(snapshot, f.name) for f in fields(snapshot)})
    first, eager = _run(agent_config(tmp_path / "control"), "base", base, truncated)
    second, sparse = _run(agent_config(tmp_path / "trial"), "boundary", base, truncated)
    assert first == second
    torch.testing.assert_close(eager, sparse, rtol=0, atol=0)


def test_marker_is_bound_to_matching_evaluation(tmp_path):
    cfg = agent_config(tmp_path)
    hyper = _configure(cfg, "boundary")
    agent = TIMARL(cfg)
    cp = agent.save_checkpoint(str(tmp_path / "weights"), 1631)
    cfg["job"]["profile"] = "evaluate"
    cfg["metadata"]["run_name"] += "-e4"
    hyper["hierarchy"]["signal"] = "neutral"
    cfg["checkpointing"] = {"restore_optimizers": False, "resume_mode": "weights"}
    evaluator = TIMARL(cfg)
    evaluator.load_checkpoint(cp)
    assert not evaluator._boundary_bootstrap
    torch.testing.assert_close(
        agent.actor.state_dict(), evaluator.actor.state_dict(), rtol=0, atol=0
    )
    cfg["metadata"]["run_name"] = "tm312-lab-gpu-boundary-72204-e4"
    with pytest.raises(ValueError, match="Mismatched timing checkpoint"):
        TIMARL(cfg).load_checkpoint(cp)
