import numpy as np
import pytest

from algorithms.agents.cc_level2_capacity_agent import RolloutBufferV2
from algorithms.utils.hierarchical_ppo import HierarchicalRolloutBuffer
from algorithms.utils.ppo import RolloutBuffer


@pytest.mark.parametrize(
    ("buffer_type", "dimensions", "observation"),
    [
        pytest.param(RolloutBuffer, {"obs_dim": 1}, {"obs": [0.0]}, id="building"),
        pytest.param(
            HierarchicalRolloutBuffer,
            {"c_dim": 1, "b_dim": 1, "num_buildings": 2},
            {"community": [0.0], "buildings": [[0.0], [0.0]]},
            id="community",
        ),
        pytest.param(
            RolloutBufferV2,
            {"c_dim": 1, "num_buildings": 2},
            {"community": [0.0]},
            id="capacity",
        ),
        pytest.param(
            RolloutBufferV2,
            {"c_dim": 1, "num_buildings": 2, "per_building": True},
            {"community": [0.0]},
            id="capacity-factored",
        ),
    ],
)
@pytest.mark.parametrize("last_done", [False, True])
def test_gae_separates_episodes_and_bootstraps_open_rollouts(
    buffer_type, dimensions, observation, last_done
):
    buffer = buffer_type(num_steps=4, **dimensions)
    scale = np.array([1.0, 2.0]) if dimensions.get("per_building") else 1.0
    for reward, done in zip([1.0, 2.0, 100.0, 3.0], [False, True, False, last_done]):
        buffer.add(
            **observation,
            action=0.0,
            logprob=0.0,
            reward=reward * scale,
            done=done,
            value=0.25 * scale,
        )

    buffer.compute_gae(last_value=5.0 * scale, last_done=last_done, gamma=1.0, gae_lambda=1.0)

    bootstrap = 0.0 if last_done else 5.0
    expected = np.array(
        [reward * scale for reward in (3.0, 2.0, 103.0 + bootstrap, 3.0 + bootstrap)]
    )
    np.testing.assert_allclose(buffer.returns, expected)
    np.testing.assert_allclose(buffer.advantages, expected - buffer.values)
