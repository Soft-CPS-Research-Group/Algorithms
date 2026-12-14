"""Abstract interface that the training wrapper interacts with.

The wrapper holds a single :class:`ExecutionUnit` and stays agnostic to
whether it's a single agent, a pipeline of stages (vertical hierarchy), or
an ensemble of agents at the same level (horizontal fan-out). This is the
abstraction that allows the wrapper code to remain unchanged when the
architecture is extended to N levels.

Concrete implementations:
    * :class:`algorithms.agents.base_agent.BaseAgent` — single agent.
    * :class:`algorithms.pipeline.Pipeline` — ordered chain of stages.
      Threads ``context`` from each stage to the next.
    * :class:`algorithms.pipeline.Ensemble` — N agents at the same level.
      Fan-out across observations; same parent context broadcast to all.

Method signatures mirror the long-standing :class:`BaseAgent` contract so
that existing single-agent code paths (and the wrapper that drives them)
keep working unchanged once :class:`BaseAgent` adopts this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from algorithms.contracts import StageContext, Transition, UpdateSchedule


@runtime_checkable
class TopologyTransactional(Protocol):
    """Capability contract for units that can roll back topology changes."""

    def snapshot_topology_state(self) -> Any:
        """Capture all state that topology attachment may mutate."""
        ...

    def restore_topology_state(self, snapshot: Any) -> None:
        """Restore a snapshot after topology attachment fails."""
        ...


class ExecutionUnit(ABC):
    """Abstract contract for anything the wrapper drives.

    The default implementations cover the optional hooks (lifecycle,
    persistence) so that simple agents can override only what they need.
    Composite units (:class:`Pipeline`, :class:`Ensemble`) override these
    defaults to delegate to their children.
    """

    # Optional series stay outside the legacy scalar/checkpoint layout.
    # The runtime sets these on subscribed agents before predict and update.
    forecast_observations: Optional[Dict[str, Any]] = None
    next_forecast_observations: Optional[Dict[str, Any]] = None
    _use_raw_observations: bool = False

    @property
    def use_raw_observations(self) -> bool:
        """Whether this unit wants raw (unencoded) observations from the wrapper."""
        return self._use_raw_observations

    @use_raw_observations.setter
    def use_raw_observations(self, value: bool) -> None:
        self._use_raw_observations = value

    # When True, this unit's update() is skipped by Pipeline so its weights
    # remain frozen (useful for two-phase HIRO training).
    frozen: bool = False

    # Opt in only for decisions that use neither torch modules nor global RNGs.
    deterministic_numpy_policy: bool = False

    # Learners that retain their own emitted environment action may only be
    # used as the leaf of a Pipeline.
    requires_final_pipeline_stage: bool = False

    def decide(
        self,
        observations: Any,
        deterministic: Optional[bool] = None,
        *,
        context: Optional[StageContext] = None,
    ) -> Any:
        """Typed runtime entry; legacy numerical predict methods keep their API."""
        if deterministic and self.deterministic_numpy_policy:
            return self.predict(
                observations, deterministic, context=None if context is None else context.value
            )

        from contextlib import nullcontext

        from algorithms.runtime.evaluation import evaluation_mode
        from algorithms.runtime.randomness import agent_scope

        with (
            agent_scope(self, "evaluation" if deterministic else "exploration"),
            evaluation_mode(self) if deterministic else nullcontext(),
        ):
            return self.predict(
                observations, deterministic, context=None if context is None else context.value
            )

    def learn_transition(self, transition: Transition, schedule: UpdateSchedule) -> None:
        """Deliver a transition without moving replay/rollout logic into the core."""
        from algorithms.runtime.randomness import agent_scope

        if self.frozen:
            return None
        with agent_scope(self, "learning"):
            return self.update(
                observations=transition.observations,
                actions=transition.submitted_actions,
                rewards=transition.rewards,
                next_observations=transition.next_observations,
                terminated=transition.terminated,
                truncated=transition.truncated,
                update_target_step=schedule.update_targets,
                global_learning_step=schedule.global_step,
                update_step=schedule.update,
                initial_exploration_done=schedule.exploration_done,
            )

    def prepare_training(self, output_dir: str, context: Optional[Dict[str, Any]] = None) -> None:
        """Optional one-time preparation before environment attachment.

        Offline agents optimize on their transition dataset here. Online agents
        use the default no-op; the common wrapper still owns simulation/evaluation.
        """
        return None

    # ------------------------------------------------------------------
    # Core interaction loop
    # ------------------------------------------------------------------
    @abstractmethod
    def predict(
        self,
        observations: List[npt.NDArray[np.float64]],
        deterministic: Optional[bool] = None,
        *,
        context: Any = None,
    ) -> Any:
        """Return actions (or a signal for the next stage) for this step.

        Parameters
        ----------
        observations
            Per-agent observation list as supplied by the wrapper.
        deterministic
            If True the unit must produce a deterministic output (used for
            evaluation runs).
        context
            Output of the parent stage when this unit runs inside a
            :class:`~algorithms.pipeline.Pipeline`. The root stage and
            standalone single agents always receive ``None``.

        Notes on the ``context`` contract
        ---------------------------------
        - **Type is unconstrained.** It can be a scalar, list, dict, numpy
          array, torch tensor, or any custom object. The pipeline never
          inspects it — both stages on either side of a hand-off must
          agree on the shape.
        - **Treat it as immutable.** A non-leaf stage may broadcast the
          same context object to many sibling members of an Ensemble;
          mutating it from one member is a race waiting to happen.
        - **Leaf stages return env actions** (``List[List[float]]``). The
          wrapper consumes whatever the final stage returns and feeds it
          to the environment, so the leaf's output type is fixed.
        - **Non-leaf stages return whatever they want** to hand down to
          their child. If a stage is conceptually a "manager", its return
          value defines the directive for the layer below.
        - When in doubt, document the contract on the agent class itself
          (e.g. CommunityCoordinator promises to emit a 1-D array of
          building-level setpoints).
        """

    @abstractmethod
    def update(
        self,
        observations: List[npt.NDArray[np.float64]],
        actions: List[npt.NDArray[np.float64]],
        rewards: List[float],
        next_observations: List[npt.NDArray[np.float64]],
        terminated: bool,
        truncated: bool,
        *,
        update_target_step: bool,
        global_learning_step: int,
        update_step: bool,
        initial_exploration_done: bool,
    ) -> None:
        """Update internal state / network parameters for this step.

        Implementations must honour the scheduling flags supplied by
        :class:`utils.wrapper_citylearn.Wrapper_CityLearn`.
        """

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------
    def select_evaluation_policy(self) -> Dict[str, Any]:
        """Select before hashing/evaluation; learned policies default to final weights."""
        return {"selection": "final"}

    def on_episode_start(self, *, episode: int, training: bool) -> None:
        """Observe the start of an episode."""
        _ = episode, training

    def on_episode_end(self, *, episode: int, training: bool) -> None:
        """Observe the end of an episode."""
        _ = episode, training

    def record_topology_transition(
        self,
        *,
        observations: List[npt.NDArray[np.float64]],
        actions: List[npt.NDArray[np.float64]],
        rewards: List[float],
        terminated: bool,
        truncated: bool,
        global_learning_step: int,
    ) -> None:
        """Record a transition whose successor has a different topology."""
        _ = observations, actions, rewards, terminated, truncated, global_learning_step

    def is_initial_exploration_done(self, global_learning_step: int) -> bool:
        """Return whether warm-up is complete. Default: always ``True``."""
        _ = global_learning_step
        return True

    def attach_environment(
        self,
        *,
        observation_names: List[List[str]],
        action_names: List[List[str]],
        action_space: List[Any],
        observation_space: List[Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Optional hook providing environment metadata after construction."""

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_checkpoint(self, output_dir: str, step: int) -> Optional[str]:
        """Persist training state and return the checkpoint path."""
        raise NotImplementedError("Execution unit does not implement checkpoint saving.")

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Restore training state from ``checkpoint_path``."""
        raise NotImplementedError("Execution unit does not implement checkpoint loading.")

    def export_artifacts(
        self,
        output_dir: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Export inference artefacts and return metadata describing them.

        Default implementation returns an empty payload; concrete units
        (single agents, composites) override to emit real artefacts.
        """
        _ = output_dir, context
        return {"format": "none", "artifacts": []}
