"""Contracts for batched observations and per-transition reward evidence."""

import math
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from gymnasium import spaces

from algorithms.runtime.diagnostics import Diagnostics
from tests.test_wrapper_batch_transfer import _Sites, _wrapper
from tests.test_wrapper_entity_mode import _DummyModel


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("clip", [False, True])
def test_normalization_matches_independent_sites(normalize, clip):
    wrapper = _wrapper(True, _Sites(3))
    adapter = wrapper._entity_adapter
    adapter.normalization_enabled = normalize
    adapter.clip = clip
    rows = [
        np.array([-0.0, np.inf, -np.inf, np.nan, 2.3]),
        np.array([3, -2, 4, 17], dtype=np.float32)[::2],
        np.empty(0),
    ]
    limits = [spaces.Box(0.0, 3.0, row.shape, np.float32) for row in rows]
    wrapper.observation_space = limits
    before = [row.tobytes() for row in rows]
    for lower in (0.0, -0.0, -1.0, 1.0):
        limits[0].low[0] = lower
        expected = [wrapper.get_encoded_observations(i, row) for i, row in enumerate(rows)]
        with patch.object(adapter, "normalize_observation", side_effect=AssertionError):
            actual = wrapper.get_all_encoded_observations(rows)
        for e, v in zip(expected, actual, strict=True):
            assert e.dtype == v.dtype and e.shape == v.shape
            assert e.tobytes() == v.tobytes() and v.flags.owndata
        actual[0][0] = 77.0
        assert before == [row.tobytes() for row in rows]


def test_wrong_bounds_keep_fallback_and_warnings_and_special_profiles():
    wrapper = _wrapper(True, _Sites(2))
    adapter = wrapper._entity_adapter
    rows = wrapper._apply_entity_layout(wrapper.env.frames[0][1], force_attach=False)
    space = wrapper.observation_space[1]
    space.low[0] = space.high[0]
    assert adapter.normalize_batch(rows, wrapper.observation_space) is None
    actual = wrapper.get_all_encoded_observations(rows)
    assert adapter._warned_invalid_bounds
    assert actual[1][0] == rows[1][0]
    space.low[0] = -1
    adapter.encoding_profile = "maddpg_v1"
    assert adapter.normalize_batch(rows, wrapper.observation_space) is None


def _diagnostics(payload):
    diagnostics = Diagnostics()
    diagnostics.env = SimpleNamespace(
        reward_function=SimpleNamespace(get_last_components=lambda: payload)
    )
    diagnostics.reward_diagnostics_detail = "per_agent"
    return diagnostics


def test_scalar_and_nested_reward_evidence_cannot_be_overwritten():
    row = {"cost": -0.0}
    payload = {"community": {"cost": 3.0}, "per_agent": [row, {"cost": 2.0}]}
    diag = _diagnostics(payload)
    with patch("algorithms.runtime.diagnostics.deepcopy", side_effect=AssertionError):
        first = diag._get_reward_components_payload()
    assert first == payload and list(first) == list(payload)
    assert math.copysign(1, first["per_agent"][0]["cost"]) == -1
    row["cost"] = 4.0
    payload["community"]["cost"] = 7.0
    assert first["per_agent"][0]["cost"] == 0.0 and first["community"]["cost"] == 3.0
    payload["per_agent"].append(row)
    second = diag._get_reward_components_payload()
    assert second["per_agent"][0] is second["per_agent"][2] is not row
    payload["per_agent"].pop()
    row["nested"] = [5]
    third = diag._get_reward_components_payload()
    assert third == deepcopy(payload)
    row["nested"].clear()
    assert third["per_agent"][0]["nested"] == [5]


def test_metrics_keep_per_agent_order_and_nonfinite_defaults():
    diag = _diagnostics(
        {
            "per_agent": [{"a": -0.0, "b": np.inf}, None, {"a": np.nan}, {"a": "2", "b": -2.0}],
            "community": {"x": -np.inf},
        }
    )
    metrics = diag._build_reward_component_metrics()
    assert metrics["RewardComponent/a_mean"] == 2.0 / 3.0
    assert metrics["RewardComponent/b_sum"] == -2.0
    assert metrics["RewardComponent/community/x"] == 0.0
    assert math.copysign(1, metrics["RewardComponent/agent_0/a"]) == -1
    assert metrics["RewardComponent/agent_1/a"] == 0.0
    assert metrics["RewardComponent/agent_2/a"] == 2.0


def test_supplied_reward_evidence_takes_precedence():
    wrapper = _wrapper(True)
    wrapper.set_model(_DummyModel())
    step = wrapper.env.step

    def supplied(actions):
        obs, rewards, terminated, truncated, info = step(actions)
        return obs, rewards, terminated, truncated, {**info, "reward_components": {"seen": 1}}

    with (
        patch.object(wrapper.env, "step", supplied),
        patch.object(wrapper, "_get_reward_components_payload", side_effect=AssertionError),
    ):
        wrapper.learn(episodes=1, deterministic=True)
    assert wrapper._entity_current_info["reward_components"] == {"seen": 1}
