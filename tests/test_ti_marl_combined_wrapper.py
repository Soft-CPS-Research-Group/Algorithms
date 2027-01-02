"""Optional timings for the V5 battery frames in test_ti_marl_forty_ppo.

The caller supplies each exogenous payload and the policy's actual commands.
Only the CPU wrapper boundaries are timed here. The typed policy, forecasts,
audit, settlement and PPO stay on the original collection path.
"""

from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pytest

from algorithms.runtime.controller import SimulationController
from algorithms.runtime.randomness import capture_rng, restore_rng
from algorithms.runtime.simulator import SimulatorAdapter
from tests.test_ti_marl_integrated_profile import _bits
from utils.entity_adapter import EntityContractAdapter


def combined_wrapper(ctrl, batch=None):
    """None omits the probe, False selects the control and True selects aa73ae6."""
    if batch is None:
        return None
    if not hasattr(EntityContractAdapter, "batch_entity_transfer") or not hasattr(
        SimulationController, "_clip_finite_rows"
    ):
        pytest.skip("Optional entity transfer comparison requires aa73ae6")
    return _WrapperProbe(ctrl, batch)


class _WrapperProbe:
    def __init__(self, ctrl, batch):
        self.ctrl = ctrl
        payload = ctrl._entity_current_payload
        config = {
            **ctrl.config,
            "tracking": {**ctrl.config["tracking"], "metrics_enabled": False},
            "simulator": {"entity_encoding": {"batch_transfer": batch}},
        }
        # Bootstrap metadata from the prepared frame. Never reset or step
        # the environment, reattach the learner, or reseed its policy.
        rng = capture_rng()
        try:
            with patch.object(SimulatorAdapter, "reset", return_value=(payload, {})):
                wrapper = SimulationController(ctrl.env, config=config)
            wrapper.model = ctrl.model
            assert wrapper._entity_adapter.batch_entity_transfer is batch
            assert wrapper.model.requires_entity_observation_context
            assert not wrapper._can_use_direct_entity_model_observations()
            self.rows = wrapper._apply_entity_layout(payload, force_attach=True, attach_model=False)
        finally:
            restore_rng(rng)
        self.wrapper = wrapper
        self.sites = tuple(ctrl.env.building_names)
        assert tuple(ctrl.env.entity_specs["actions"]["building"]["ids"]) == self.sites
        assert wrapper.action_names == [["electrical_storage"] for _ in self.sites]
        assert len(self.rows) == len(self.sites)
        self.proof = [
            _bits(
                (
                    self.sites,
                    wrapper.action_names,
                    wrapper.observation_names,
                    wrapper._entity_adapter._latest_observation_origins,
                    [(s.low, s.high) for s in wrapper.observation_space],
                    self.rows,
                )
            )
        ]

    def decision(self, times):
        start = perf_counter_ns()
        inputs = self.wrapper._model_observations(self.rows)
        times["wrapper_encode_predict"] = (perf_counter_ns() - start) / 1e6
        self.proof.append(_bits(inputs))
        return inputs

    def submit(self, actions, times):
        start = perf_counter_ns()
        self.ctrl._last_proposed_actions = [np.asarray(row).copy() for row in actions]
        proposed = perf_counter_ns()
        clipped = self.wrapper._clip_actions(actions)
        routed = perf_counter_ns()
        tables = self.wrapper._to_env_actions(clipped)["tables"]
        end = perf_counter_ns()
        times["wrapper_proposal"] = (proposed - start) / 1e6
        times["wrapper_clip"] = (routed - proposed) / 1e6
        times["wrapper_actions"] = (end - routed) / 1e6
        # The synthetic V5 codec already emits bounded storage commands.
        # Compare bytes so clipping or routing cannot silently change -0.0.
        assert _bits(actions) == _bits(clipped)
        assert _bits(tables["building"]) == _bits(np.asarray(clipped, dtype=np.float64))
        assert not tables["charger"].size and not tables["deferrable_appliance"].size
        self.proof.append(_bits((self.ctrl._last_proposed_actions, clipped, tables)))
        return clipped

    def transition(self, times):
        payload = self.ctrl._entity_current_payload
        assert not self.wrapper._entity_adapter.needs_rebuild(payload)
        start = perf_counter_ns()
        rows = self.wrapper._apply_entity_layout(payload, force_attach=False, attach_model=False)
        layout = perf_counter_ns()
        # Match SimulationController.update's consecutive reads of current
        # and successor rows, including the normal observation cache hits.
        current = self.wrapper._model_observations(self.rows)
        successor = self.wrapper._model_observations(rows)
        end = perf_counter_ns()
        times["wrapper_layout"] = (layout - start) / 1e6
        times["wrapper_encode_update"] = (end - layout) / 1e6
        self.proof.append(_bits((rows, current, successor)))
        self.rows = rows
        return current, successor
