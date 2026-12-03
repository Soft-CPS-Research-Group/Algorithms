import numpy as np
from gymnasium.spaces import Box

from utils.wrapper_citylearn import Wrapper_CityLearn
from utils.preprocessing import NormalizeWithMissing, PeriodicNormalization


class MinimalEnv:
    central_agent = False

    @property
    def buildings(self):
        # Simulator 2.0 action histories use stable member identities.
        return [type("Building", (), {"name": f"Building_{i + 1}"})()
                for i in range(len(self.action_space))]

    def __init__(self):
        self.observation_names = [[
            "month",
            "outdoor_dry_bulb_temperature",
            "non_shiftable_load"
        ]]
        self.observation_space = [
            type(
                "space",
                (),
                {
                    "high": np.array([12, 40, 1000], dtype=float),
                    "low": np.array([1, -20, 0], dtype=float),
                },
            )()
        ]
        self.action_space = [Box(np.array([-1], dtype=np.float32), np.array([1], dtype=np.float32))]
        self.action_names = ["a1"]
        self.reward_function = type("reward", (), {"__dict__": {"param": 1}})()
        self.time_steps = 1
        self.seconds_per_time_step = 3600
        self.time_step_ratio = 1.0
        self.random_seed = 0
        self.episode_tracker = type("tracker", (), {"episode_time_steps": self.time_steps})()
        self.unwrapped = self

    def reset(self):
        return [np.array([1, 0, 0], dtype=float)], {}

    def get_metadata(self):
        return {"buildings": [{}]}


def test_default_encoder_rules_applied():
    env = MinimalEnv()
    wrapper = Wrapper_CityLearn(env=env, config={"training": {}, "checkpointing": {}, "tracking": {}}, job_id="test")
    encoders = wrapper.set_encoders()

    assert isinstance(encoders[0][0], PeriodicNormalization)
    assert encoders[0][0].x_max == 12
    assert isinstance(encoders[0][1], NormalizeWithMissing)
    assert encoders[0][1].clip is True
    assert isinstance(encoders[0][2], NormalizeWithMissing)
