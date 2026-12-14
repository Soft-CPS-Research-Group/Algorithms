import errno
import os
from pathlib import Path

import pytest

from algorithms.exceptions import DeferredCheckpointError
from algorithms.runtime.checkpoint_index import resolve_index
from utils.checkpoint_manager import CheckpointManager


class DummyAgent:
    def __init__(self):
        self.saved_steps = []

    def save_checkpoint(self, output_dir: str, step: int):
        path = Path(output_dir) / f"dummy_{step}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("checkpoint")
        self.saved_steps.append(step)
        return str(path)


def test_episode_checkpoint_without_symlink_support(tmp_path, monkeypatch):
    def unsupported(*args, **kwargs):
        raise PermissionError(errno.EPERM, "symlink unavailable")

    monkeypatch.setattr(Path, "symlink_to", unsupported)
    manager = CheckpointManager(str(tmp_path), interval=None, checkpoint_on_episode_end=True)

    class Agent:
        def save_checkpoint(self, output_dir, step):
            artifact = Path(output_dir) / "latest_checkpoint.pth"
            artifact.write_text(str(step))
            return artifact

    first, second = [
        manager.save_episode_end(Agent(), step=step, episode=i, deterministic=False)
        for i, step in enumerate((5, 10))
    ]
    entry, latest, _ = resolve_index(tmp_path)
    assert entry["step"] == 10 and latest == second
    assert first.read_text() == "5"
    alias = tmp_path / "checkpoints" / second.name
    assert alias.is_file() and not alias.is_symlink()
    assert alias.read_bytes() == second.read_bytes()


def test_checkpoint_manager_saves(tmp_path):
    manager = CheckpointManager(base_dir=str(tmp_path), interval=5)
    agent = DummyAgent()

    # Should skip when step not aligned
    assert manager.maybe_save(agent, step=4, initial_exploration_done=True, update_step=True) is None

    # Should skip before exploration done
    assert manager.maybe_save(agent, step=5, initial_exploration_done=False, update_step=True) is None

    # Should save when conditions met
    path = manager.maybe_save(agent, step=5, initial_exploration_done=True, update_step=True)
    assert path is not None
    assert Path(path).exists()
    assert agent.saved_steps == [5]


def test_checkpoint_manager_can_skip_update_step_gate(tmp_path):
    manager = CheckpointManager(
        base_dir=str(tmp_path),
        interval=5,
        require_update_step=False,
    )
    agent = DummyAgent()

    path = manager.maybe_save(agent, step=5, initial_exploration_done=True, update_step=False)
    assert path is not None
    assert Path(path).exists()


def test_checkpoint_manager_can_skip_initial_exploration_gate(tmp_path):
    manager = CheckpointManager(
        base_dir=str(tmp_path),
        interval=5,
        require_initial_exploration_done=False,
    )
    agent = DummyAgent()

    path = manager.maybe_save(agent, step=5, initial_exploration_done=False, update_step=True)
    assert path is not None
    assert Path(path).exists()


class _TPPORolloutAgent:
    def save_checkpoint(self, output_dir: str, step: int):
        raise DeferredCheckpointError(
            "TPPO cannot save a checkpoint with a nonempty rollout. Save at a "
            "completed optimizer or episode boundary."
        )


class _BrokenAgent:
    def save_checkpoint(self, output_dir: str, step: int):
        raise ValueError("checkpoint storage is unavailable")


class _MatchingBrokenAgent:
    def save_checkpoint(self, output_dir: str, step: int):
        raise ValueError(
            "TPPO cannot save a checkpoint with a nonempty rollout. Save at a "
            "completed optimizer or episode boundary."
        )


def test_checkpoint_manager_defers_only_nonempty_tppo_rollout(tmp_path):
    manager = CheckpointManager(base_dir=str(tmp_path), interval=1)

    assert manager.maybe_save(
        _TPPORolloutAgent(), step=1, initial_exploration_done=True, update_step=True
    ) is None


def test_checkpoint_manager_propagates_unrelated_value_error(tmp_path):
    manager = CheckpointManager(base_dir=str(tmp_path), interval=1)

    with pytest.raises(ValueError, match="checkpoint storage is unavailable"):
        manager.maybe_save(
            _BrokenAgent(), step=1, initial_exploration_done=True, update_step=True
        )


def test_checkpoint_manager_propagates_value_error_with_deferred_checkpoint_text(tmp_path):
    manager = CheckpointManager(base_dir=str(tmp_path), interval=1)

    with pytest.raises(ValueError, match="nonempty rollout"):
        manager.maybe_save(
            _MatchingBrokenAgent(), step=1, initial_exploration_done=True, update_step=True
        )


def test_checkpoint_manager_saves_final_unaligned_step(tmp_path):
    manager = CheckpointManager(base_dir=str(tmp_path), interval=5)
    agent = DummyAgent()

    path = manager.save_final(agent, step=7)

    assert path is not None
    assert Path(path).exists()
    assert agent.saved_steps == [7]


def test_checkpoint_manager_skips_final_when_disabled(tmp_path):
    manager = CheckpointManager(base_dir=str(tmp_path), interval=None, save_final=False)
    agent = DummyAgent()

    assert manager.save_final(agent, step=7) is None
    assert agent.saved_steps == []


def test_checkpoint_manager_preserves_trainable_episode_boundaries(tmp_path):
    manager = CheckpointManager(
        base_dir=str(tmp_path),
        interval=None,
        checkpoint_on_episode_end=True,
        keep_episode_checkpoints=True,
    )
    agent = DummyAgent()

    path = manager.save_episode_end(
        agent,
        step=35039,
        episode=0,
        deterministic=False,
    )

    assert path is not None
    assert path.name == "dummy_35039.pth"
    assert path.parent.name.startswith("step_000000035039_")
    assert path.read_text() == "checkpoint"
    assert agent.saved_steps == [35039]
    latest = tmp_path / "checkpoints" / "dummy_35039.pth"
    assert os.path.samefile(path, latest)

    repeated = manager.save_episode_end(
        agent,
        step=35039,
        episode=0,
        deterministic=False,
    )
    assert repeated != path
    assert path.read_text() == "checkpoint"  # previous generation retained
    assert os.path.samefile(repeated, latest)
    assert agent.saved_steps == [35039, 35039]


def test_checkpoint_manager_does_not_save_deterministic_episode_boundary(tmp_path):
    manager = CheckpointManager(
        base_dir=str(tmp_path),
        interval=None,
        checkpoint_on_episode_end=True,
    )
    agent = DummyAgent()

    assert manager.save_episode_end(
        agent,
        step=35039,
        episode=0,
        deterministic=True,
    ) is None
    assert agent.saved_steps == []
