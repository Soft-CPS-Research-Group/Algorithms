"""Ordered CPU collectors for a fixed-layout MADDPG learner and one shared replay."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
import traceback
from contextlib import ExitStack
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
            raise ValueError("A MADDPG simulator changed topology during collection")
    else:
        rows = payload
    encoded = wrapper._model_observations(rows)
    return rows, encoded


def _audit_directory(index):
    root = Path("results") / "action-audit"
    return root / f"collector-{index}" if index else root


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
        audit_settings = config["tracking"].get("action_audit")
        if audit_settings:
            from algorithms.comparators.interface import ComparatorView
            from algorithms.configuration.common import ActionAuditConfig
            from algorithms.runtime.action_audit import RequestedActionAudit

            audit_view = ComparatorView(ActionAuditConfig.model_validate(audit_settings))
            audit_folder = (
                Path(config["runtime"]["job_dir"]) / config["runtime"]["collector_audit_directory"]
            )
        with tempfile.TemporaryDirectory(prefix="maddpg-collector-") as directory:
            config["runtime"].update(job_dir=directory, log_dir=directory)
            expected_inputs = config["runtime"].get("input_identity")
            env = create_environment(config, Path(directory))
            if expected_inputs and config["runtime"].get("input_identity") != expected_inputs:
                raise ValueError("MADDPG simulator inputs differ from the primary simulator")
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
                    payload, info = wrapper.simulator.reset()
                    audit = (
                        RequestedActionAudit(
                            wrapper, audit_view, episode, False, folder=audit_folder
                        )
                        if audit_settings
                        else None
                    )
                    raw, encoded = _frame(wrapper, payload, reset=True)
                    response = (_layout(wrapper), None if data else raw, encoded)
                else:
                    if command != "step" or done or identity != (episode, step):
                        raise RuntimeError("Unexpected collector step")
                    applied = wrapper._clip_actions(data)
                    if audit:
                        wrapper._entity_current_payload = payload
                        wrapper._entity_current_info = info
                        wrapper._last_proposed_actions = data
                        record = audit.before(wrapper, applied, step)
                    result = wrapper.simulator.step(wrapper._to_env_actions(applied))
                    if audit:
                        audit.after(record, result.info)
                        payload, info = result.observations, result.info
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
                    if audit and done:
                        audit.finish()
                connection.send(("ok", identity, response))
    except EOFError:
        pass
    except Exception:
        connection.send(("error", None, traceback.format_exc()))
    finally:
        if env is not None:
            SimulatorAdapter(env).close()
        connection.close()


class MADDPGWorker:
    """One bounded request in flight; only the parent writes the replay."""

    def __init__(self, wrapper, index, seed):
        from algorithms.runtime.randomness import RandomStreams, derived_seed

        self.wrapper = wrapper
        config = wrapper.config
        self.index = index
        self.seed = seed
        self.streams = RandomStreams(derived_seed(config["training"]["seed"], "collector", index))
        context = mp.get_context("spawn")
        self.connection, self._child = context.Pipe()
        child_config = deepcopy(config)
        child_config.setdefault("runtime", {})["collector_audit_directory"] = str(
            _audit_directory(index)
        )
        self.process = context.Process(
            target=_worker, args=(self._child, child_config, self.seed), daemon=True
        )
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
            raise RuntimeError(
                f"MADDPG collector {self.index} exited with code {self.process.exitcode}"
            )
        try:
            status, identity, data = self.connection.recv()
        except EOFError as error:
            raise RuntimeError(f"MADDPG collector {self.index} closed its connection") from error
        if status != "ok":
            raise RuntimeError(f"MADDPG collector {self.index} failed:\n{data}")
        if identity != (self.episode, self.step):
            raise RuntimeError("Received a transition from a different collector episode or step")
        return data

    def start_reset(self, episode):
        self.episode, self.step, self.done = episode, 0, False
        wrapper = self.wrapper
        self.policy = wrapper.model.new_collection_view()
        self.policy.random_streams = self.streams
        self.connection.send(("reset", (episode, 0), wrapper._entity_model_observations_direct))

    def finish_reset(self, expected_layout):
        layout, self.raw, self.encoded = self._receive()
        if layout != expected_layout:
            raise ValueError(
                "MADDPG collectors require matching named layouts, encoders and bounds"
            )
        self.wait_seconds = 0.0
        self.update_seconds = 0.0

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

    def consume(self, guard_context=None):
        if not self.pending:
            return 0.0
        from algorithms.runtime.randomness import agent_scope

        started = perf_counter()
        actions, rewards, raw, encoded, terminated, truncated = self._receive()
        self.wait_seconds += perf_counter() - started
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
        wrapper._synchronize_model_cuda_for_timing()
        update_started = perf_counter()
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
        wrapper._synchronize_model_cuda_for_timing()
        update_duration = perf_counter() - update_started
        self.update_seconds += update_duration
        if guard_context is not None:
            wrapper._enforce_update_duration_guard(
                update_duration=update_duration, step=self.step, rewards=rewards, **guard_context
            )
        self.step += 1
        self.raw, self.encoded = raw, encoded
        wrapper.checkpoint_manager.maybe_save(
            agent=learner,
            step=wrapper.learning_step,
            initial_exploration_done=wrapper.initial_exploration_done,
            update_step=wrapper.update_step,
        )
        return update_duration


def simulator_seeds(simulator, count):
    """Stable prefix of distinct seeds, including SoftCPS's random-window bound."""
    from algorithms.runtime.randomness import derived_seed

    if count == 1:
        return [simulator.get("random_seed")]
    first = int(simulator["random_seed"])
    seeds = [first]
    # Keep seeds compact as in the two-simulator implementation. CityLearn's
    # random episode splitter multiplies the seed by (episode + 1).
    available = 2**32
    if simulator.get("random_episode_split"):
        available = (available - 1) // (simulator["episodes"] + 1) + 1
    if count > available:
        raise ValueError("Too many simulators for distinct seeds with this episode budget")
    used = {first}
    for index in range(1, count):
        domain = min(available, 65536 * (index // 65536 + 1))
        seed = (first + 1 + derived_seed(first, "collector", index) % (domain - 1)) % domain
        while seed in used:
            seed = (seed + 1) % domain
        used.add(seed)
        seeds.append(seed)
    return seeds


class MADDPGCollectors:
    """Fan out each step and ingest replies in simulator order on the single learner."""

    def __init__(self, wrapper, count):
        self.wrapper = wrapper
        self.seeds = simulator_seeds(wrapper.config["simulator"], count)
        self.workers = []
        self.stack = ExitStack()
        self.report = {"simulator_seeds": self.seeds, "episodes": []}
        if wrapper.config.get("tracking", {}).get("action_audit"):
            self.report["training_audit_directory_per_simulator"] = [
                str(_audit_directory(i)) for i in range(count)
            ]

    def __enter__(self):
        try:
            for index, seed in enumerate(self.seeds[1:], 1):
                worker = MADDPGWorker(self.wrapper, index, seed)
                self.workers.append(self.stack.enter_context(worker))
        except BaseException:
            self.stack.__exit__(*sys.exc_info())
            raise
        return self

    def close(self):
        self.stack.close()

    def __exit__(self, kind, value, tb):
        return self.stack.__exit__(kind, value, tb)

    def reset(self, episode):
        self.episode = episode
        self.layout = _layout(self.wrapper) if self.workers else None
        for worker in self.workers:
            worker.start_reset(episode)
        for worker in self.workers:
            worker.finish_reset(self.layout)
        self.started_at = perf_counter()

    @property
    def done(self):
        return all(worker.done for worker in self.workers)

    def dispatch(self):
        for worker in self.workers:
            worker.dispatch()

    def consume(self, guard_context=None):
        return sum(worker.consume(guard_context) for worker in self.workers)

    def finish_remaining_steps(self, guard_context):
        # A longer random episode can continue after the primary simulator stops.
        # Apply the same budgets to each collection round and each individual update.
        while not self.done:
            step = max(worker.step for worker in self.workers if not worker.done)
            started = perf_counter()
            self.dispatch()
            update_duration = self.consume(guard_context)
            self.wrapper._enforce_step_duration_guard(
                step_duration=max(0.0, perf_counter() - started - update_duration),
                step=step,
                rewards=None,
                **guard_context,
            )
            self.wrapper._enforce_resource_guards(
                phase="collector_step_end",
                step=step,
                **guard_context,
            )

    def finish_episode(self, primary_transitions):
        counts = [primary_transitions, *(worker.step for worker in self.workers)]
        duration = perf_counter() - self.started_at
        self.report["episodes"].append(
            {
                "episode": self.episode,
                "layout_sha256": self.layout,
                "primary_transitions": primary_transitions,
                "transitions": sum(counts[1:]),
                "transitions_per_simulator": counts,
                "worker_update_seconds": sum(worker.update_seconds for worker in self.workers),
                "worker_wait_seconds": sum(worker.wait_seconds for worker in self.workers),
                "collection_and_learning_seconds": duration,
                "joint_transitions_per_second": sum(counts) / duration,
            }
        )
