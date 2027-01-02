"""Check the per-transition V5 actor objective and all downstream states."""

import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from algorithms.runtime.randomness import capture_rng
from algorithms.ti_marl.experiments.actor_inputs import ActorInputCache
from algorithms.ti_marl.learning.prefix_ppo import PrefixStep
from algorithms.ti_marl.policy.joint import SiteTrace
from algorithms.ti_marl.runtime.forecasts import ForecastInputs
from tests.test_ti_marl_neural_replay import _model, _trace
from tests.test_ti_marl_policy_runtime import compile_snapshot
from tests.test_ti_marl_prefix import storage_site


@pytest.fixture(params=["cpu", "cuda"])
def device(request, monkeypatch):
    if request.param == "cpu":
        monkeypatch.setattr(
            "algorithms.ti_marl.agent._select_torch_device", lambda **_: torch.device("cpu")
        )
    elif not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    elif os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
        pytest.skip("Start with CUBLAS_WORKSPACE_CONFIG=:4096:8 for strict CUDA parity")
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=False,
            deterministic=True,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        ):
            yield request.param
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.parametrize("seed", [72203, 72204])
def test_actor_inputs_arm_identity(tmp_path, seed):
    for arm in (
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
    ):
        name = f"tm312-lab-gpu-{arm}-{seed}"
        model = _model(tmp_path, name, seed)
        fast = arm != "integratedref"
        assert model.learner.pack_actor_inputs == fast
        assert model._boundary_bootstrap == model._reuse_signal_snapshot == fast
        assert model.actor.skip_unused_replay_prefixes == fast
        assert (
            model.actor.pack_action_draws
            == model.learner.actor_read_graphs
            == (
                arm
                in (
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
        )
        assert model.learner.rollout_cuda == (
            arm
            in (
                "rolloutcuda",
                "registrycuda",
                "actioncuda",
                "criticcuda",
                "prefixcuda",
                "actorfitcuda",
            )
        )
        assert getattr(model.compiler, "reuse_declarations", False) == (
            arm in ("registrycuda", "actioncuda", "criticcuda", "prefixcuda", "actorfitcuda")
        )
        assert (
            model.actor.action_cuda
            == model.learner.action_cuda
            == (arm in ("actioncuda", "criticcuda", "prefixcuda", "actorfitcuda"))
        )
        assert model.learner.critic_cuda == (arm in ("criticcuda", "prefixcuda", "actorfitcuda"))
        assert (
            model.actor.prefix_cuda
            == model.learner.prefix_cuda
            == (arm in ("prefixcuda", "actorfitcuda"))
        )
        assert model.learner.actor_fit_cuda == (arm == "actorfitcuda")
        file = model.save_checkpoint(tmp_path / arm, 1631)
        payload = torch.load(file, map_location="cpu", weights_only=False)
        assert payload["lab"] == dict(arm=arm, seed=seed, run_name=name, version=1)
        assert payload["lab_runtime"]["device"] == model.device.type
        with pytest.raises(ValueError, match="integrated"):
            _model(tmp_path, name, 1)
        with pytest.raises(ValueError, match="integrated"):
            _model(tmp_path, name, seed, "evaluate")
    for other in (name + "-e3", name + "x", name.replace("gpu", "cpu"), name[:-1] + "1"):
        assert not _model(tmp_path, other, seed).learner.pack_actor_inputs


def _recorded(groups, width):
    trace = _trace(groups, 2)
    first, mode, power, last = trace.choices
    return replace(
        trace,
        choices=(
            first,
            replace(
                mode, allowed=tuple(range(width)), behavior_parameters=(-4.0, -1.0, -2.0)[:width]
            ),
            replace(power, behavior_parameters=(1.75, 2.25)),
            last,
        ),
    )


def _exercise(path, arm, frame, device, stop):
    model = _model(path, f"tm312-lab-gpu-{arm}-72203")
    assert model.device.type == device
    model.on_episode_start(episode=0, training=True)
    model.learner.target_kl = 0.0 if stop else None
    (site,) = frame.agent_ids
    groups = tuple(g.group_id for g in frame.groups_for(site))
    decisions, scores = [], []
    for i, trace in enumerate(
        (_recorded(groups, 2), _recorded(groups, 3), _trace(groups, -1), _trace(groups, 2))
    ):
        current = model._signal_snapshot(replace(frame, time_step=i, clock_seconds=900 * i), True)
        with torch.no_grad():
            native = model.actor(current)
        assert native.diagnostics[site]["verified"]
        decisions.append((current.snapshot_hash, native.traces, native.executed))
        traces = {site: trace}
        step = PrefixStep(
            current, traces, i - 1.5, {site: -i / 9}, {site: 0.1}, False, i == 3, 900.0, 0.2
        )
        cache = ActorInputCache.for_actor(model.actor) if model.learner.pack_actor_inputs else None
        for kl in (True, False):
            scores.append(
                model.actor.replay(
                    current, traces, include_kl=kl, prepared=cache.get(step) if cache else None
                )
            )
        model.learner.rollout.add(step)
    # A final minibatch of forced choices can clear every actor gradient.
    # Compare each set actually handed to Adam, including that of the critic.
    gradients = []

    def before_step(optimizer, args, kwargs):
        gradients.append(
            [
                None if p.grad is None else p.grad.detach().clone()
                for group in optimizer.param_groups
                for p in group["params"]
            ]
        )

    with (
        model.learner.actor_optimizer.register_step_pre_hook(before_step),
        model.learner.critic_optimizer.register_step_pre_hook(before_step),
        patch.object(
            ActorInputCache, "_pack", autospec=True, side_effect=ActorInputCache._pack
        ) as built,
    ):
        metrics = model.learner.update()
    model.on_episode_end(episode=0, training=True)
    phases = model.consume_latest_training_metrics()
    assert model.learner.phase_timer is None
    assert phases["Runtime/ppo_calls"] == 1 and phases["Runtime/ppo_0_steps"] == 4
    times = [phases[f"Runtime/ppo_0_{x}_seconds"] for x in ("returns", "critic", "credit", "actor")]
    assert min(times) > 0 and sum(times) == pytest.approx(phases["Runtime/ppo_0_seconds"])
    assert model.learner._actor_inputs is None
    if arm != "integratedref":
        assert built.call_count == (3 if stop else 4)
        assert len({id(call.args[1]) for call in built.call_args_list}) == built.call_count
    else:
        assert not built.called
    for enc in (model.actor.encoder, model.critic.encoder):
        assert not enc._replay_preparation_cache_enabled
        assert not enc._replay_preparation_cache
    assert metrics["kl_stopped"] == float(stop)
    assert not model.learner.rollout.steps
    if not stop:
        assert metrics["sampled_choices"] == 6 and metrics["incentivised_updates"] > 0
        assert model.actor.memory.token.weight in model.learner.actor_optimizer.state
    assert model.learner.critic_optimizer.state
    with torch.no_grad():
        following = model.actor(current)
    rng = capture_rng()
    engine, state, *rest = rng.pop("numpy")
    return (
        decisions,
        following.traces,
        following.executed,
        model.manager.rng.bit_generator.state,
        rng.pop("python"),
        engine,
        state.tobytes(),
        rest,
    ), (
        scores,
        gradients,
        metrics,
        model.actor.state_dict(),
        model.critic.state_dict(),
        model.learner.actor_optimizer.state_dict(),
        model.learner.critic_optimizer.state_dict(),
        [p.grad for p in (*model.actor.parameters(), *model.critic.parameters())],
        rng,
    )


@pytest.mark.parametrize("stop", [False, True])
def test_actor_inputs_ppo_and_next_sample(tmp_path, device, stop):
    _, base = storage_site(tmp_path / "source")
    _, full = compile_snapshot(tmp_path / "meters", buildings=base.agent_ids)
    community = tuple(p for p in full.observation_parts if p.scope == "community")
    frame = ForecastInputs(900).snapshot(
        replace(base, observation_parts=base.observation_parts + community), {}, 0
    )
    actions, ref = _exercise(tmp_path / "base", "integratedref", frame, device, stop)
    for arm in (
        "integrated",
        "actorcuda",
        "rolloutcuda",
        "actioncuda",
        "criticcuda",
        "prefixcuda",
        "actorfitcuda",
    ):
        actual, trial = _exercise(tmp_path / arm, arm, frame, device, stop)
        assert actions == actual
        _assert_same_bits(ref, trial)


def _assert_same_bits(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0)

    def as_bytes(x):
        if isinstance(x, torch.Tensor):
            return x.detach().contiguous().reshape(-1).view(torch.uint8)
        return x

    from torch.utils._pytree import tree_map

    torch.testing.assert_close(tree_map(as_bytes, left), tree_map(as_bytes, right), rtol=0, atol=0)


def test_actor_inputs_share_only_constants_and_reset_positions_per_site(tmp_path, device):
    actor = _model(tmp_path, "tm312-lab-gpu-integrated-72203").actor
    cache = ActorInputCache.for_actor(actor)
    assert cache.device.type == device
    first, mode, power, skip = _recorded(("a", "b"), 3).choices
    mode = replace(mode, allowed=(2, 1, 0), margins_kw=(-0.0, None))
    power = replace(power, unit_sample=0.371, witness=(0.7, 0.1, 0.2))
    empty = SiteTrace((), ())
    step = SimpleNamespace(
        snapshot=SimpleNamespace(agent_ids=("x", "empty", "y")),
        traces={
            "y": SiteTrace(("b",), (mode,)),
            "empty": empty,
            "x": SiteTrace(("a", "b"), (first, skip, mode, power, mode)),
        },
    )
    rows = list(cache.get(step))
    numbers, indices = cache.steps[id(step)]
    assert not numbers.requires_grad and not indices.requires_grad
    assert indices.dtype == torch.long and numbers.dtype == torch.float32
    assert rows[1][4][:4].tolist() == [2, 2, 1, 0]
    expected = ((first, 1), (mode, 2), (power, 3), (mode, 4), (mode, 1))
    for (token, domain, previous, unit, mask), (choice, position) in zip(
        rows, expected, strict=True
    ):
        _assert_same_bits(token, numbers.new_tensor(actor.memory.token_features(choice, position)))
        _assert_same_bits(
            domain, numbers.new_tensor(choice.domain_features(actor.memory.mode_count))
        )
        _assert_same_bits(
            previous[: len(choice.behavior_parameters)],
            numbers.new_tensor(choice.behavior_parameters),
        )
        _assert_same_bits(unit, numbers.new_tensor(choice.unit_sample))
        assert mask[1 : 1 + len(choice.allowed)].tolist() == list(choice.allowed)
        assert all(
            t.untyped_storage().data_ptr() == numbers.data_ptr()
            for t in (token, domain, previous, unit)
        )
        assert mask.untyped_storage().data_ptr() == indices.data_ptr()
    _assert_same_bits(rows, list(cache.get(step)))
    blank = SimpleNamespace(snapshot=SimpleNamespace(agent_ids=("x",)), traces={"x": empty})
    assert cache.get(blank) is None


def test_actor_inputs_fall_back_for_other_architectures_and_precision(tmp_path):
    actor = _model(tmp_path, "tm312-lab-gpu-integrated-72203").actor
    actor.charger_only = True
    assert ActorInputCache.for_actor(actor) is None
    actor.charger_only = False
    actor.skip_unused_replay_prefixes = True
    assert ActorInputCache.for_actor(actor).skip_unused
    actor.skip_unused_replay_prefixes = False
    assert ActorInputCache.for_actor(actor.double()) is None
    actor.memory = torch.nn.Identity()
    assert ActorInputCache.for_actor(actor.float()) is None


def test_actor_inputs_released_after_exception(tmp_path):
    _, snapshot = storage_site(tmp_path / "source")
    model = _model(tmp_path / "agent", "tm312-lab-gpu-integrated-72203")
    (site,) = snapshot.agent_ids
    groups = tuple(g.group_id for g in snapshot.groups_for(site))
    step = PrefixStep(snapshot, {site: _trace(groups, 2)}, 0.5, {}, {}, True, False, 900.0)
    model.learner.rollout.add(step)

    def interrupted(*args, prepared=None, **kwargs):
        assert prepared is not None
        assert model.learner._actor_inputs.steps
        raise RuntimeError("interrupted")

    with (
        patch.object(model.actor, "replay", interrupted),
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        model.learner.update()
    assert model.learner._actor_inputs is None
    assert model.learner.rollout.steps[0] is step


def test_phase_timing_includes_a_partial_boundary_update(tmp_path):
    model = _model(tmp_path / "model", "tm312-lab-gpu-integratedref-72203")
    model.on_episode_start(episode=0, training=True)
    _, frame = storage_site(tmp_path / "source")
    (site,) = frame.agent_ids
    groups = tuple(g.group_id for g in frame.groups_for(site))
    step = PrefixStep(frame, {site: _trace(groups, 2)}, 0.1, {}, {}, False, True, 900.0, 0.0)
    model.learner.rollout.add(step)
    model.on_episode_end(episode=0, training=True)
    phases = model.consume_latest_training_metrics()
    assert phases["Runtime/ppo_calls"] == 1 and phases["Runtime/ppo_0_steps"] == 1
    assert phases["Runtime/ppo_0_seconds"] >= phases["Runtime/ppo_0_actor_seconds"] > 0
    assert "TI_MARL/train_actor_loss" in phases
    model.on_episode_start(episode=1, training=True)
    model.on_episode_end(episode=1, training=True)
    assert model.consume_latest_training_metrics() == {"Runtime/ppo_calls": 0}
