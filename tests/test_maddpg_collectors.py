"""Static configuration and learning against supplied transitions, without a simulator."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml

from algorithms.configuration.project import validate_config
from algorithms.registry import build_execution_unit
from algorithms.runtime.controller import SimulationController
from algorithms.runtime.maddpg_collectors import MADDPGCollectors, simulator_seeds
from algorithms.runtime.resume import resume_signature
from algorithms.utils.replay_buffer import (
    MultiAgentReplayBuffer,
    RewardWeightedMultiAgentReplayBuffer,
)
from algorithms.utils.replay_memory import replay_memory_budget
from utils.checkpoint_manager import CheckpointManager


def recipe():
    return yaml.safe_load(Path("configs/templates/maddpg/maddpg_local.yaml").read_text())


def test_single_is_default_and_only_static_maddpg_opts_in():
    cfg = recipe()
    del cfg["training"]["simulators"]
    assert validate_config(cfg).training.simulators == 1
    old_signature = resume_signature(cfg)
    cfg["training"]["simulators"] = 1
    assert resume_signature(cfg) == old_signature
    for invalid in (0, -1, True, 1.5):
        cfg["training"]["simulators"] = invalid
        with pytest.raises(ValueError):
            validate_config(cfg)
    cfg["training"]["simulators"] = 4
    assert validate_config(cfg).training.simulators == 4
    assert resume_signature(cfg) != old_signature
    cfg["checkpointing"]["resume_mode"] = "episode"
    cfg["checkpointing"].update(resume_training=True, checkpoint_local_path="previous")
    with pytest.raises(ValueError, match="resume_mode=weights"):
        validate_config(cfg)
    cfg["checkpointing"]["resume_mode"] = "weights"
    assert validate_config({**cfg, "job": {"profile": "evaluate"}}).training.simulators == 1
    cfg["pipeline"][0]["algorithm"] = "MATD3"
    with pytest.raises(ValueError, match="static MADDPG"):
        validate_config(cfg)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("cloning", [False, True])
def test_checkpoint_only_exposes_occupied_rows_and_round_trips(tmp_path, weighted, cloning):
    cls = RewardWeightedMultiAgentReplayBuffer if weighted else MultiAgentReplayBuffer
    options = (
        {"behavior_action_stratified_sampling": True, "behavior_action_priority_scope": "ev"}
        if weighted
        else {}
    )
    replay = cls(11, 2, 1, **options)
    if weighted:
        replay.set_behavior_action_priority_masks([[True], []])
    action = [[0.5], []]
    for step in (1, 2, 3):
        obs = [[0.1, step], [step]]
        replay.push(obs, action, [step, 1], obs, False, cloning_actions=action if cloning else None)
    copied = replay.get_state()
    views = replay.get_state(tensor_views=True)
    assert views["states"][0].data_ptr() == replay._states[0].ctypes.data
    tensors = [
        t for v in views.values() for t in (v if isinstance(v, list) else [v]) if torch.is_tensor(t)
    ]
    budget = replay_memory_budget(
        [2, 1], [1, 0], 11, 3, weighted=weighted, cloning=cloning, event_columns=int(weighted)
    )
    assert budget["sampling_index_bytes"] == 11 * int(weighted)
    assert budget["full_replay_bytes"] == 11 * (budget["bytes_per_transition"] + int(weighted))
    assert (
        sum(t.untyped_storage().nbytes() for t in tensors)
        == budget["active_checkpoint_payload_bytes"]
    )
    assert not np.shares_memory(copied["states"][0], replay._states[0])
    path = tmp_path / "replay.pt"
    torch.save(views, path)
    for state in (torch.load(path, weights_only=False), copied):
        restored = cls(11, 2, 1)
        restored.set_state(state)
        assert restored.position == replay.position
        for key in ("states", "actions", "next_states", "cloning_actions", "rewards", "dones"):
            for actual, expected in zip(restored.get_state()[key], copied[key], strict=True):
                np.testing.assert_array_equal(actual, expected)
        if weighted:
            np.testing.assert_array_equal(restored._priorities, replay._priorities)


def obs(value):
    return [np.array([value, value], dtype=np.float32), np.array([value], dtype=np.float32)]


def send_recorded_frames(connection, config, seed):
    """Serve two fixed transitions over the real process transport, independent of actions."""
    seeds = simulator_seeds(config["simulator"], config["training"]["simulators"])
    index = seeds.index(seed)
    origin = 10 * index
    with connection:
        while (message := connection.recv()) is not None:
            command, identity, actions = message
            if command == "reset":
                response = ("fixture", obs(origin), obs(origin))
            else:
                episode, step = identity
                assert command == "step" and episode == 0 and step <= index
                next_obs = obs(origin + step + 1)
                response = (actions, [origin, origin / 2], next_obs, next_obs, step == index, False)
            connection.send(("ok", identity, response))


def test_worker_start_failure_releases_already_started_collectors(monkeypatch):
    from contextlib import contextmanager

    exited = []

    @contextmanager
    def worker(wrapper, index, seed):
        if index == 2:
            raise OSError("no process slots")
        try:
            yield index
        finally:
            exited.append(index)

    monkeypatch.setattr("algorithms.runtime.maddpg_collectors.MADDPGWorker", worker)
    with pytest.raises(OSError, match="no process slots"):
        with MADDPGCollectors(SimpleNamespace(config={"simulator": {"random_seed": 2}}), 4):
            pytest.fail("A group with a missing worker must not start training")
    assert exited == [1]


def test_seed_collisions_and_random_split_budget(monkeypatch):
    monkeypatch.setattr("algorithms.runtime.randomness.derived_seed", lambda *args: 0)
    simulator = {"random_seed": 1, "random_episode_split": True, "episodes": 2**30 - 1}
    seeds = simulator_seeds(simulator, 4)
    assert len(set(seeds)) == 4 and max(seeds) < 4
    assert simulator_seeds(simulator, 2) == seeds[:2]
    with pytest.raises(ValueError, match="distinct seeds"):
        simulator_seeds(simulator, 5)


@pytest.mark.parametrize("count", (1, 2, 3))
def test_one_learner_updates_from_separate_trajectories(tmp_path, monkeypatch, count):
    cfg = recipe()
    stage = cfg["pipeline"][0]
    for net in stage["networks"].values():
        net["layers"] = [12, 8]
    stage["replay_buffer"].update(capacity=16, batch_size=2)
    stage["exploration"]["params"].update(
        n_step_returns=2,
        n_step_gamma=0.5,
        actor_frame_stack_steps=2,
        random_exploration_steps=0,
        end_initial_exploration_time_step=0,
        reward_normalization=False,
    )
    cfg["training"].update(simulators=count, steps_between_training_updates=2)
    cfg["topology"].update(num_agents=2, observation_dimensions=[2, 1], action_dimensions=[1, 0])
    cfg["tracking"]["mlflow_step_sample_interval"] = 1
    cfg["simulator"]["random_seed"] = 37
    cfg = validate_config(cfg).to_dict()
    monkeypatch.setattr(
        "algorithms.agents.maddpg_agent._select_torch_device", lambda **kw: torch.device("cpu")
    )
    learner = build_execution_unit(cfg)
    wrapper = SimpleNamespace(
        model=learner,
        config=cfg,
        _entity_model_observations_direct=False,
        learning_step=0,
        global_step=0,
        steps_between_training_updates=2,
        target_update_interval=2,
        checkpoint_manager=Mock(),
        _synchronize_model_cuda_for_timing=lambda: None,
        _enforce_update_duration_guard=Mock(),
        _enforce_step_duration_guard=Mock(),
        _enforce_resource_guards=Mock(),
    )
    wrapper._refresh_update_schedule = lambda: SimulationController._refresh_update_schedule(
        wrapper
    )
    monkeypatch.setattr("algorithms.runtime.maddpg_collectors._layout", lambda w: "fixture")
    monkeypatch.setattr("algorithms.runtime.maddpg_collectors._worker", send_recorded_frames)
    with MADDPGCollectors(wrapper, count) as collector:
        collector.reset(0)
        for worker in collector.workers:
            assert worker.policy.actors is learner.actors
            assert worker.policy.replay_buffer is learner.replay_buffer
        before = [p.detach().clone() for p in learner.actors[0].parameters()]
        for step in (0, 1):
            done = step == 1
            wrapper.learning_step += 1
            wrapper._refresh_update_schedule()
            learner.set_observation_context(
                raw_observations=obs(1 + step), encoded_observations=obs(1 + step)
            )
            actions = learner.decide(obs(1 + step), False)
            collector.dispatch()
            learner.update(
                obs(1 + step),
                actions,
                [1.0, 0.5],
                obs(2 + step),
                done,
                False,
                update_step=wrapper.update_step,
                update_target_step=wrapper.update_target_step,
                initial_exploration_done=True,
                global_learning_step=wrapper.learning_step,
            )
            collector.consume({"episode": 0})
        # The third stream has one extra recorded interval after the primary ends.
        collector.finish_remaining_steps({"episode": 0})
        collector.finish_episode(2)
        record = collector.report["episodes"][0]
        counts = [2, 2, 3][:count]
        total = sum(counts)
        assert record["transitions_per_simulator"] == counts and wrapper.learning_step == total
        assert record["joint_transitions_per_second"] > 0
        assert record["worker_wait_seconds"] >= 0
        assert wrapper._enforce_update_duration_guard.call_count == sum(counts[1:])
        assert wrapper._enforce_step_duration_guard.call_count == int(count == 3)
        assert record["worker_update_seconds"] == pytest.approx(
            sum(
                call.kwargs["update_duration"]
                for call in wrapper._enforce_update_duration_guard.call_args_list
            )
        )
    replay = learner.replay_buffer.get_state()
    expected = [1.5, 1, 15, 10, 30, 30, 20][:total]
    np.testing.assert_array_equal(replay["rewards"][:, 0, 0], expected)
    # Each observation stack and n-step target belongs to exactly one stream.
    states = replay["states"][0]
    np.testing.assert_array_equal(states[1], [2, 2, 1, 1])
    if count >= 2:
        np.testing.assert_array_equal(states[3], [11, 11, 10, 10])
    if count == 3:
        np.testing.assert_array_equal(states[-1], [22, 22, 21, 21])
    assert learner.exploration_step == total
    assert any(not torch.equal(p, q) for p, q in zip(before, learner.actors[0].parameters()))
    np.testing.assert_array_equal(replay["rewards"][:, 1, 0], np.array(expected) / 2)
    metrics = learner.consume_latest_training_metrics()
    assert np.isfinite(metrics["MADDPG/average_actor_loss"])
    assert np.isfinite(metrics["MADDPG/critic_loss_agent_1"])
    assert metrics["MADDPG/actor_action_l2_agent_1"] == 0
    assert all(np.isfinite(value) for value in metrics.values())
    manager = CheckpointManager(str(tmp_path), interval=None)
    checkpoint = manager.save_final(learner, wrapper.learning_step)
    entry = json.loads((tmp_path / "checkpoints" / "index.json").read_text())["entries"][0]
    assert entry["replay_memory"] == learner.replay_memory_budget()
    assert entry["replay_memory"]["transitions"] == total
    restored = build_execution_unit(cfg)
    restored.load_checkpoint(checkpoint)
    np.testing.assert_array_equal(restored.replay_buffer.get_state()["rewards"], replay["rewards"])
    assert all(
        torch.equal(p, q)
        for p, q in zip(restored.actors[0].parameters(), learner.actors[0].parameters())
    )


def test_worker_action_audit_uses_its_own_inputs_and_persistent_directory(tmp_path, monkeypatch):
    from loguru import logger

    from algorithms.runtime import maddpg_collectors as module

    wrapper = Mock()
    wrapper.simulator.reset.return_value = ({"time": 0}, {"origin": "worker"})
    wrapper.simulator.step.side_effect = [
        SimpleNamespace(
            observations={"time": i},
            info={"time": i},
            rewards=[0.0],
            terminated=i == 2,
            truncated=False,
        )
        for i in (1, 2)
    ]
    wrapper._clip_actions.side_effect = lambda _: [[0.5]]
    captured = []
    audit = Mock()
    audit.before.side_effect = (
        lambda w, applied, step: captured.append(
            (
                w._entity_current_payload,
                w._entity_current_info,
                w._last_proposed_actions,
                applied,
                step,
            )
        )
        or step
    )
    ctor = Mock(return_value=audit)
    monkeypatch.setattr("algorithms.comparators.interface.ComparatorView", Mock())
    monkeypatch.setattr("algorithms.runtime.action_audit.RequestedActionAudit", ctor)
    monkeypatch.setattr(
        "algorithms.runtime.controller.SimulationController", Mock(return_value=wrapper)
    )
    monkeypatch.setattr("algorithms.runtime.simulator.create_environment", Mock())
    monkeypatch.setattr("algorithms.runtime.randomness.seed_all", Mock())
    monkeypatch.setattr(module, "_layout", lambda _: "layout")
    monkeypatch.setattr(module, "_frame", lambda w, p, **kw: (p, []))
    monkeypatch.setattr(logger, "remove", Mock())
    monkeypatch.setattr(logger, "add", Mock())
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config = {
        "tracking": {
            "log_level": "INFO",
            "action_audit": {
                "typed_interfaces_dir": "interfaces",
                "simulator_bindings_path": "bindings",
            },
        },
        "simulator": {"export": {}},
        "runtime": {
            "job_dir": str(tmp_path),
            "collector_audit_directory": "results/action-audit/collector-2",
        },
    }
    connection = Mock()
    connection.recv.side_effect = [
        ("reset", (0, 0), False),
        ("step", (0, 0), [[2.0]]),
        ("step", (0, 1), [[3.0]]),
        None,
    ]
    module._worker(connection, config, 37)
    assert [r.args[0][0] for r in connection.send.call_args_list] == ["ok"] * 3
    assert ctor.call_args.kwargs["folder"] == tmp_path / "results/action-audit/collector-2"
    assert captured == [
        ({"time": 0}, {"origin": "worker"}, [[2.0]], [[0.5]], 0),
        ({"time": 1}, {"time": 1}, [[3.0]], [[0.5]], 1),
    ]
    assert [c.args for c in audit.after.call_args_list] == [(0, {"time": 1}), (1, {"time": 2})]
    audit.finish.assert_called_once()
