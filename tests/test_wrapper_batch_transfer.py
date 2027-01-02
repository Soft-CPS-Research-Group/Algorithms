"""Synthetic wrapper boundaries, including changes to the site inventory."""

from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pytest
from gymnasium import spaces

from algorithms.configuration.common import EntityEncodingConfig
from algorithms.configuration.project import validate_config
from tests.test_common_runtime_contract import base_config
from tests.test_entity_transfer import _actions, _fixture
from tests.test_wrapper_entity_mode import _DummyEntityEnv, _DummyModel, _entity_config
from utils.wrapper_citylearn import Wrapper_CityLearn


def _wrapper(fast, env=None):
    cfg = _entity_config()
    cfg["tracking"]["progress_updates_enabled"] = False
    if fast:
        cfg["simulator"]["entity_encoding"]["batch_transfer"] = True
    wrapper = Wrapper_CityLearn(env=env or _DummyEntityEnv(), config=cfg, job_id="transfer")
    assert wrapper._entity_adapter.batch_entity_transfer is fast
    return wrapper


def test_optional_transfer_preserves_recipe_by_default():
    config = base_config()
    before = validate_config(config).to_dict()
    config["simulator"].setdefault("entity_encoding", {})["batch_transfer"] = False
    assert validate_config(config).to_dict() == before
    assert "batch_transfer" not in before["simulator"]["entity_encoding"]
    config["simulator"]["entity_encoding"]["batch_transfer"] = True
    enabled = validate_config(config).to_dict()
    assert enabled["simulator"]["entity_encoding"].pop("batch_transfer")
    assert enabled == before


def test_clip_exact_including_mixed_widths_and_failures():
    assert not EntityEncodingConfig().batch_transfer
    control, trial = _wrapper(False), _wrapper(True)
    bounds = [
        (np.array([-1.0, 0.0]), np.array([1.0, 1.0])),
        (np.array([-1.0]), np.array([0.0])),
        (np.array([]), np.array([])),
    ]
    for controller in (control, trial):
        controller._get_action_bounds_cache = lambda: bounds
    for lo in (0.0, -0.0, 0.3):
        bounds[0][0][1] = lo
        for value in (0.0, -0.0, 0.7, -1.5, 2):
            actions = [[0.5, value], [-0.0], []]
            expected = control._clip_actions(actions)
            actual = trial._clip_actions(actions)
            assert [np.asarray(r).tobytes() for r in actual] == [
                np.asarray(r).tobytes() for r in expected
            ]
    for bad in ([[0.2, float("nan")], [0.0], []], [[0.1], [], []], [[1.1, 0.1], [1.0], []]):
        for controller in (control, trial):
            controller.config["simulator"]["action_policy"] = "reject"
        with pytest.raises(ValueError) as original:
            control._clip_actions(bad)
        with pytest.raises(ValueError) as candidate:
            trial._clip_actions(bad)
        assert str(original.value) == str(candidate.value)


def test_rebuild_uses_one_snapshot_and_rolls_back():
    wrapper = _wrapper(True)
    wrapper.set_model(_DummyModel())
    frame = wrapper.env._observation_payload(0)
    expected = wrapper._apply_entity_layout(frame, force_attach=False)
    actions = [[0.5, 0.1, -0.0]]
    tables = wrapper._to_env_actions(actions)
    assert wrapper._entity_adapter._transfer_plan is not None
    old = wrapper._snapshot_entity_layout_state()
    wrapper.env._version = 1
    payload = wrapper.env._observation_payload(1)
    with (
        patch.object(
            wrapper, "_snapshot_entity_layout_state", side_effect=AssertionError("duplicate")
        ),
        patch.object(
            wrapper, "_attach_model_environment_metadata", side_effect=RuntimeError("attach")
        ),
        pytest.raises(RuntimeError, match="attach"),
    ):
        wrapper._apply_entity_layout(payload, force_attach=False, rollback_state=old)
    assert wrapper._entity_topology_version == old["wrapper"]["_entity_topology_version"]
    assert wrapper.action_names == old["wrapper"]["action_names"]
    assert wrapper._entity_adapter.batch_entity_transfer
    wrapper.env._version = 0
    restored = wrapper._apply_entity_layout(frame, force_attach=False)
    assert [r.tobytes() for r in restored] == [r.tobytes() for r in expected]
    _actions(tables, wrapper._to_env_actions(actions))
    wrapper.env._version = 1
    assert len(wrapper._apply_entity_layout(payload, force_attach=False)) == 2


def test_synthetic_deterministic_wrapper_reuses_outer_snapshot():
    counts = []
    for enabled in (False, True):
        wrapper = _wrapper(enabled)
        wrapper.set_model(_DummyModel())
        with (
            patch.object(
                wrapper,
                "_snapshot_entity_layout_state",
                wraps=wrapper._snapshot_entity_layout_state,
            ) as snapshot,
            patch.object(wrapper.model, "update", side_effect=AssertionError("unexpected update")),
        ):
            wrapper.learn(episodes=1, deterministic=True)
            counts.append(snapshot.call_count)
        assert len(wrapper.action_space) == 2
    assert counts[0] == counts[1] + 1


class _Sites(_DummyEntityEnv):
    """Two deterministic synthetic layouts, with one additional site in the second."""

    def __init__(self, sites):
        super().__init__()
        self.seconds_per_time_step = 900
        self.frames = [_fixture(n) for n in (sites, sites + 1)]
        self.frames[1][1]["meta"]["topology_version"] = 1
        self.bounds = [spaces.Box(-1.0, 1.0, (3,), np.float32) for _ in range(sites + 1)]

    def _building_ids(self, version):
        return self.frames[version][0].entity_specs["tables"]["building"]["ids"]

    def _specs(self, version):
        return self.frames[version][0].entity_specs

    def _observation_payload(self, version):
        return self.frames[version][1]

    @property
    def observation_space(self):
        return self.frames[self._version][0].observation_space

    @property
    def action_names(self):
        return self.frames[self._version][3]

    @property
    def flat_action_space(self):
        return self.bounds[: len(self.action_names)]


def profile_wrapper(sites=40, pairs=24, changes=4):
    """Time the steady wrapper and a cold topology change, without simulator or policy."""
    controllers = [_wrapper(flag, _Sites(sites)) for flag in (False, True)]
    samples = {stage: [[], []] for stage in ("layout", "clip", "actions", "rebuild")}
    for i in range(-2, pairs + changes):
        version = int(i >= pairs and (i - pairs) % 2 == 0)
        outputs = [None, None]
        for arm in (i % 2, 1 - i % 2):
            obj = controllers[arm]
            obj.env._version = version
            _, payload, actions, _ = obj.env.frames[version]
            payload["tables"]["building"][0, 0] = i / pairs
            payload["edges"]["charger_to_ev_connected_mask"][0] = i % 2
            start = perf_counter_ns()
            rollback = None
            if obj._entity_adapter.needs_rebuild(payload):
                rollback = obj._snapshot_entity_layout_state()
            rows = obj._apply_entity_layout(
                payload,
                force_attach=False,
                attach_model=False,
                rollback_state=rollback if arm else None,
            )
            after = perf_counter_ns()
            clipped = obj._clip_actions(actions)
            route = perf_counter_ns()
            tables = obj._to_env_actions(clipped)
            end = perf_counter_ns()
            outputs[arm] = ([r.tobytes() for r in rows], np.asarray(clipped).tobytes(), tables)
            if 0 <= i < pairs:
                samples["layout"][arm].append((after - start) / 1e6)
                samples["clip"][arm].append((route - after) / 1e6)
                samples["actions"][arm].append((end - route) / 1e6)
            elif i >= pairs:
                samples["rebuild"][arm].append((after - start) / 1e6)
        assert outputs[0][:2] == outputs[1][:2]
        _actions(outputs[0][2], outputs[1][2])
    return {stage: tuple(map(median, timings)) for stage, timings in samples.items()}


def test_stable_and_changed_layout_with_ev_masks():
    profile_wrapper(sites=3, pairs=2, changes=2)
