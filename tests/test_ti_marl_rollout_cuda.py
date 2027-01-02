"""A disposable PPO call on fixed synthetic transitions. No environment or runner."""

import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch

from algorithms.runtime.randomness import capture_rng, seeded
from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.learning.prefix_ppo import PrefixStep, return_targets
from algorithms.ti_marl.runtime.forecasts import ForecastInputs
from tests.test_ti_marl_integrated_profile import _bits
from tests.test_ti_marl_neural_replay import _model, _trace
from tests.test_ti_marl_policy_runtime import agent_config
from tests.test_ti_marl_prefix import storage_site


def _trial(path, arm, base, size, width, layers, batch, device, pause=None):
    cfg = agent_config(path / arm)
    cfg.update(job={"profile": "train"}, metadata={"run_name": f"tm312-lab-gpu-{arm}-72203"})
    cfg["training"].update(seed=72203, steps_between_training_updates=1)
    cfg["algorithm"]["hyperparameters"].update(
        method_variant="V5-Choice-Critic",
        actor=dict(d_model=width, attention_heads=4, relation_layers=layers),
        hierarchy=dict(signal="learned_per_site", training_phase="local"),
        rollout_steps=256,
        minibatch_steps=batch,
        ppo_epochs=4,
        target_kl=0.03,
        gamma=0.99,
        discount_timebase_seconds=3600,
        clip_eps=0.2,
        max_grad_norm=0.5,
        entropy_coeff=0.01,
        learning_rate=0.0003,
    )
    model = TIMARL(cfg)
    assert model.device.type == device
    model.on_episode_start(episode=0, training=True)
    (site,) = base.agent_ids
    ppo = model.learner
    # Eight exogenous frames with fixed battery inventories and different
    # local signals. Reuse matching recorded choices, never a learned tensor.
    frames = []
    for i in range(size):
        readings = base.observation_parts
        if i % 2:
            readings = readings[1::2] + readings[::2]
        parts = tuple(
            replace(p, values=(0.4 + (i % 8) / 50,)) if p.observation_id == "soc" else p
            for p in readings
        )
        frames.append(
            replace(
                base,
                time_step=i,
                clock_seconds=900 * i,
                observation_parts=parts,
                incentives_by_site={site: (0.001 * ((i % 8) - 4),) * 96},
            )
        )
    with torch.no_grad():
        records = [model.actor(frame).traces for frame in frames[:8]]
    assert all(t[site].has_policy_decision for t in records)
    for i, frame in enumerate(frames):
        boundary = i == size - 1
        trace = records[i % len(records)][site]
        traces = {site: replace(trace, choices=tuple(replace(c) for c in trace.choices))}
        ppo.rollout.add(
            PrefixStep(
                frame,
                traces,
                (i % 8 - 3.5) / 5,
                {site: i % 3 / 20},
                {site: 0.1} if boundary else None,
                False,
                boundary and size < 256,
                900.0,
                0.2 if boundary else None,
            )
        )
    assert ppo.ready() == (size >= 256)
    targets = return_targets(
        ppo.rollout.steps, ppo.gamma_reference, ppo.timebase, include_community=True
    )
    gradients = []
    timer = ppo.phase_timer
    clock = timer.now
    paused = 0.0
    batches = []
    original = ppo._minibatches

    def minibatches(count):
        order = original(count)
        batches.append(tuple(row.clone() for row in order))
        return order

    def capture(optimizer, args, kwargs):
        nonlocal paused
        gradients.append(
            (
                "actor" if optimizer is ppo.actor_optimizer else "critic",
                [
                    p.grad.detach().to("cpu", copy=True, non_blocking=True)
                    if p.grad is not None
                    else None
                    for group in optimizer.param_groups
                    for p in group["params"]
                ],
            )
        )
        if pause is not None and pause(False):
            start = clock()
            pause(True)
            paused += clock() - start

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    with (
        patch.object(timer, "now", lambda: clock() - paused),
        patch.object(ppo, "_minibatches", minibatches),
        ppo.actor_optimizer.register_step_pre_hook(capture),
        ppo.critic_optimizer.register_step_pre_hook(capture),
    ):
        stats = ppo.update()
    (record,) = timer.rollouts
    assert not ppo.rollout.steps and stats["rollout_steps"] == size
    assert all(sum(map(len, order)) == size for order in batches)
    assert sum(name == "critic" for name, _ in gradients) == 4 * len(batches[0])
    assert ppo.critic._site_inputs is None
    for network in (ppo.critic, ppo.actor):
        assert network.forecasts._replay_inputs is None
        assert getattr(network.encoder, "_rollout_graphs", None) is None
        assert getattr(network.connections, "_rollout_graphs", None) is None
        assert not network.encoder._replay_preparation_cache
    report = {
        **{
            k.removesuffix("_seconds") if k != "seconds" else "total": 1000 * v
            for k, v in record.items()
            if k.endswith("seconds")
        },
        **{k: v for k, v in record.items() if k.startswith("replay_")},
        "adam": len(gradients),
        "kl_stopped": stats["kl_stopped"],
        "critic_adam": sum(name == "critic" for name, _ in gradients),
        "actor_adam": sum(name == "actor" for name, _ in gradients),
        "steps": size,
        "choices": sum(
            c.sampled for i in range(size) for c in records[i % len(records)][site].choices
        ),
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
    }
    proof = dict(
        records=records,
        targets=targets,
        batches=batches,
        gradients=gradients,
        stats=stats,
        actor=model.actor.state_dict(),
        critic=model.critic.state_dict(),
        learner=ppo.state_dict(),
        rng=capture_rng(),
        manager=model.manager.rng.bit_generator.state,
    )
    return report, {k: _bits(v) for k, v in proof.items()}


def profile_rollout(
    *,
    device="cuda",
    size=256,
    width=128,
    layers=2,
    batch=32,
    reverse=False,
    before_arm=None,
    pause=None,
    arms=("auditproof", "rolloutcuda"),
):
    """Compare the same full or partial rollout, reporting all times in ms."""
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with (
            TemporaryDirectory() as folder,
            patch(
                "algorithms.ti_marl.agent._select_torch_device", return_value=torch.device(device)
            ),
            torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=False,
                deterministic=True,
                allow_tf32=torch.backends.cudnn.allow_tf32,
            ),
        ):
            path = Path(folder)
            _, snapshot = storage_site(path / "site")
            base = ForecastInputs(900).snapshot(snapshot, {}, 0)
            reports, first = {}, None
            for arm in reversed(arms) if reverse else arms:
                if before_arm:
                    before_arm()
                with seeded(72203):
                    reports[arm], actual = _trial(
                        path, arm, base, size, width, layers, batch, device, pause
                    )
                if first is None:
                    first = actual
                else:
                    for key in first:
                        if first[key] != actual[key]:
                            raise AssertionError(f"V5 PPO parity failed for {key}")
            return reports
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_critic_rollout_and_partial_minibatch(device):
    if device == "cuda" and (
        not torch.cuda.is_available()
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}
    ):
        pytest.skip("Strict CUDA workspace required")
    reports = profile_rollout(
        device=device,
        size=7,
        width=32,
        layers=1,
        batch=3,
        arms=("auditproof", "rolloutcuda", "actioncuda", "prefixcuda", "actorfitcuda"),
    )
    trial = reports["actioncuda"]
    assert trial["replay_sites_steps"] == trial["replay_forecasts"] == 7
    if device == "cuda":
        assert trial["replay_critic_hits"] > 0
        assert trial["replay_constraint_hits"] > 0
        assert trial["replay_actor_head_hits"] > 0
        assert trial["replay_critic_order_hits"] > 0
    assert trial["adam"] == reports["auditproof"]["adam"]


@pytest.mark.parametrize("phase", ["critic", "actor"])
def test_rollout_interruption_releases_plans_and_preparation(tmp_path, phase):
    _, snap = storage_site(tmp_path / "source")
    frame = ForecastInputs(900).snapshot(snap, {}, 0)
    model = _model(tmp_path / "model", "tm312-lab-gpu-actioncuda-72203")
    (site,) = frame.agent_ids
    traces = {site: _trace(tuple(g.group_id for g in frame.groups_for(site)), 2)}
    ppo = model.learner
    ppo.rollout.add(PrefixStep(frame, traces, 0.1, {site: 0.1}, {}, True, False, 900.0))
    owner = ppo.critic if phase == "critic" else ppo.actor

    def interrupt(*args, **kwargs):
        assert owner.forecasts._replay_inputs
        raise RuntimeError("interrupted")

    with (
        patch.object(owner.connections, "forward", side_effect=interrupt),
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        ppo.update()
    assert len(ppo.rollout.steps) == 1
    assert ppo._actor_inputs is ppo.critic._site_inputs is None
    assert ppo.critic._sequence_graphs is ppo.actor._read_graphs is None
    assert ppo.actor._routes is ppo.actor._head_graphs is ppo.critic._site_graphs is None
    for network in (ppo.actor, ppo.critic):
        assert network.memory._order_graphs is None
        assert network.forecasts._replay_inputs is None
        assert not network.encoder._replay_preparation_cache
        assert getattr(network.encoder, "_rollout_graphs", None) is None
        assert getattr(network.connections, "_rollout_graphs", None) is None
