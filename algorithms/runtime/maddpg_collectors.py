"""One additional CPU simulator for a static, shared MADDPG learner."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
import traceback
from copy import deepcopy
from multiprocessing.connection import wait
from pathlib import Path
from time import perf_counter


def _layout(wrapper):
    env = wrapper.describe_environment()
    fields = (
        "building_names",
        "raw_observation_names",
        "encoded_observation_names",
        "encoders",
        "action_names_by_agent",
        "action_bounds",
        "seconds_per_time_step",
    )
    layout = {key: env[key] for key in fields}
    layout["observation_bounds"] = [
        (s.low.tolist(), s.high.tolist()) for s in wrapper.observation_space
    ]
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()


def _frame(wrapper, payload, *, reset=False):
    if wrapper._entity_interface_mode:
        rows = wrapper._apply_entity_layout(
            payload,
            force_attach=reset,
            model_observations=wrapper._entity_model_observations_direct,
            attach_model=False,
        )
        if wrapper._topology_changed_during_step:
            raise ValueError("The second MADDPG simulator changed topology during collection")
    else:
        rows = payload
    encoded = wrapper._model_observations(rows)
    return rows, encoded


def _worker(connection, config, seed):
    # The child constructs only the environment and its wrapper. All neural
    # networks, optimizers and replay storage stay in the parent process.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from loguru import logger

    from algorithms.runtime.controller import SimulationController
    from algorithms.runtime.randomness import seed_all
    from algorithms.runtime.simulator import SimulatorAdapter, create_environment

    env = None
    try:
        logger.remove()
        logger.add(sys.stderr, level=str(config["tracking"]["log_level"]).upper())
        seed_all(seed)
        torch.set_num_threads(1)
        config["simulator"]["random_seed"] = seed
        config["simulator"]["export"].update(mode="none", export_kpis_on_episode_end=False)
        config["tracking"].update(mlflow_enabled=False, metrics_enabled=False)
        with tempfile.TemporaryDirectory(prefix="maddpg-collector-") as directory:
            config["runtime"].update(job_dir=directory, log_dir=directory)
            env = create_environment(config, Path(directory))
            wrapper = SimulationController(
                env, config=config, progress_path=str(Path(directory) / "progress.json")
            )
            episode = -1
            step = 0
            done = True
            while True:
                message = connection.recv()
                if message is None:
                    return
                command, identity, data = message
                if command == "reset":
                    if not done or identity != (episode + 1, 0):
                        raise RuntimeError("Unexpected collector episode boundary")
                    episode, step = identity
                    done = False
                    wrapper._entity_model_observations_direct = data
                    wrapper._prepare_episode_reset()
                    payload, _ = wrapper.simulator.reset()
                    raw, encoded = _frame(wrapper, payload, reset=True)
                    response = (_layout(wrapper), None if data else raw, encoded)
                else:
                    if command != "step" or done or identity != (episode, step):
                        raise RuntimeError("Unexpected collector step")
                    applied = wrapper._clip_actions(data)
                    result = wrapper.simulator.step(wrapper._to_env_actions(applied))
                    raw, encoded = _frame(wrapper, result.observations)
                    rewards = wrapper._shape_rewards(result.rewards, raw)
                    response = (
                        applied,
                        rewards,
                        None if wrapper._entity_model_observations_direct else raw,
                        encoded,
                        result.terminated,
                        result.truncated,
                    )
                    done = result.terminated or result.truncated
                    step += 1
                connection.send(("ok", identity, response))
    except EOFError:
        pass
    except Exception:
        connection.send(("error", None, traceback.format_exc()))
    finally:
        if env is not None:
            SimulatorAdapter(env).close()
        connection.close()


class SecondMADDPGCollector:
    """One bounded request in flight; only the parent writes the replay."""

    def __init__(self, wrapper):
        from algorithms.runtime.randomness import RandomStreams, derived_seed

        self.wrapper = wrapper
        config = wrapper.config
        first_seed = int(config["simulator"]["random_seed"])
        self.seed = (first_seed + 1 + derived_seed(first_seed, "collector", 1) % 65535) % 65536
        self.streams = RandomStreams(derived_seed(config["training"]["seed"], "collector", 1))
        context = mp.get_context("spawn")
        self.connection, self._child = context.Pipe()
        self.process = context.Process(
            target=_worker, args=(self._child, deepcopy(config), self.seed), daemon=True
        )
        self.episodes = []
        self.pending = False
        self.closed = False

    def __enter__(self):
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            self._child.close()
        return self

    def __exit__(self, kind, value, tb):
        self.close(graceful=kind is None)

    def close(self, *, graceful=True):
        if self.closed:
            return
        self.closed = True
        try:
            if graceful and self.process.is_alive():
                self.connection.send(None)
        finally:
            self.connection.close()
            self.process.join(2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
            self.process.close()

    def _receive(self):
        ready = wait([self.connection, self.process.sentinel])
        if self.connection not in ready:
            raise RuntimeError(f"MADDPG collector exited with code {self.process.exitcode}")
        status, identity, data = self.connection.recv()
        if status != "ok":
            raise RuntimeError(f"MADDPG collector failed:\n{data}")
        if identity != (self.episode, self.step):
            raise RuntimeError("Received a transition from a different collector episode or step")
        return data

    def reset(self, episode):
        self.episode, self.step, self.done = episode, 0, False
        wrapper = self.wrapper
        self.policy = wrapper.model.new_collection_view()
        self.policy.random_streams = self.streams
        self.connection.send(("reset", (episode, 0), wrapper._entity_model_observations_direct))
        layout, self.raw, self.encoded = self._receive()
        if layout != _layout(wrapper):
            raise ValueError(
                "MADDPG collectors require matching named layouts, encoders and bounds"
            )
        self.episodes.append(
            {
                "episode": episode,
                "transitions": 0,
                "layout_sha256": layout,
                "worker_wait_seconds": 0.0,
            }
        )
        self.started_at = perf_counter()

    def finish_episode(self, primary_transitions):
        record = self.episodes[-1]
        record["primary_transitions"] = primary_transitions
        record["collection_and_learning_seconds"] = perf_counter() - self.started_at
        total = primary_transitions + record["transitions"]
        record["joint_transitions_per_second"] = total / record["collection_and_learning_seconds"]

    def dispatch(self):
        if self.done:
            return
        if self.pending:
            raise RuntimeError("MADDPG collector already has an outstanding action")
        learner = self.wrapper.model
        self.policy.exploration_step, self.policy.sigma = learner.exploration_step, learner.sigma
        self.policy.set_episode_context(episode_step=self.step)
        self.policy.set_observation_context(
            raw_observations=self.raw, encoded_observations=self.encoded
        )
        actions = self.policy.decide(self.encoded, deterministic=False)
        learner.exploration_step, learner.sigma = self.policy.exploration_step, self.policy.sigma
        self.connection.send(("step", (self.episode, self.step), actions))
        self.pending = True

    def consume(self):
        if not self.pending:
            return
        from algorithms.runtime.randomness import agent_scope

        started = perf_counter()
        actions, rewards, raw, encoded, terminated, truncated = self._receive()
        self.episodes[-1]["worker_wait_seconds"] += perf_counter() - started
        self.pending = False
        self.done = terminated or truncated
        self.policy.set_episode_context(
            episode_step=self.step, next_episode_step=None if self.done else self.step + 1
        )
        self.policy.set_transition_context(
            raw_observations=self.raw,
            raw_next_observations=raw,
            encoded_observations=self.encoded,
            encoded_next_observations=encoded,
        )
        wrapper = self.wrapper
        wrapper.learning_step += 1
        wrapper._refresh_update_schedule()
        learner = wrapper.model
        with agent_scope(learner, "learning"):
            learner.update(
                self.encoded,
                actions,
                rewards,
                encoded,
                terminated,
                truncated,
                update_target_step=wrapper.update_target_step,
                global_learning_step=wrapper.learning_step,
                update_step=wrapper.update_step,
                initial_exploration_done=wrapper.initial_exploration_done,
                collector=self.policy,
            )
        self.step += 1
        self.episodes[-1]["transitions"] = self.step
        self.raw, self.encoded = raw, encoded
        wrapper.checkpoint_manager.maybe_save(
            agent=learner,
            step=wrapper.learning_step,
            initial_exploration_done=wrapper.initial_exploration_done,
            update_step=wrapper.update_step,
        )
