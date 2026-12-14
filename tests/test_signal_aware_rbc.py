from __future__ import annotations

import math

import numpy as np
import pytest

from algorithms.agents.baseline_policies import (
    RBCSmartLocalPolicy,
    SignalAwareRBC,
    SignalAwareRBCSmartLocal,
)
from algorithms.agents.rbc_agent import ElectricalServiceInfo


class _Box:
    def __init__(self, low, high):
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)


def test_thesis_rbc_requests_the_physical_minimum_for_urgent_ev_service():
    rule = RBCSmartLocalPolicy({"algorithm": {"hyperparameters": {
        "thesis_thresholds": {"pv_surplus": 0.025, "local_import": 0.7, "low_headroom": 0.2},
        "ev_service_margin_rate": 0.10,
        "ev_service_floor_rate": 0.25,
        "ev_deadline_buffer_hours": 0.5,
        "ev_service_lookahead_hours": 4,
    }}})
    rule.step_hours = 0.25
    ctx = {
        "connected": True,
        "soc": 0.7028419375,
        "required_soc": 0.7732895017,
        "hours_to_departure": 1.5,
        "capacity": 40.0,
        "max_power": 11.04,
        "min_power": 4.14,
        "charge_factor": 0.95 * math.sqrt(0.96),
        "can_charge": 1.0,
        "available_charge_action": 1.0,
    }
    bounds = (-1.0, 1.0)
    rate = rule._minimum_ev_service_charge_rate(ctx)
    assert rule._ev_service_is_urgent(ctx)
    assert rule._ev_charging_slack_hours(ctx) == pytest.approx(
        1.5 - (ctx["required_soc"] - ctx["soc"]) * 40.0 / (11.04 * ctx["charge_factor"])
    )
    assert rule._safe_ev_charge_rate(ctx, rate, bounds) == pytest.approx(0.375)
    assert rule._safe_ev_charge_rate({**ctx, "available_charge_action": 0.3}, rate, bounds) == 0.0

    later = {**ctx, "hours_to_departure": 7.0}
    assert not rule._ev_service_is_urgent(later)
    assert rule._minimum_ev_service_charge_rate(later) < rate


@pytest.mark.parametrize(
    ("running_phase", "slack_steps", "remaining_steps", "expected"),
    [
        ("L3", 5.0, 4.0, True),
        ("L2", 5.0, 4.0, False),
        ("L3", 1.0, 1.0, False),
        ("L3", 3.0, 4.0, False),
        ("L3", 5.0, math.nan, False),
    ],
)
def test_programme_start_waits_only_for_a_running_peak_it_can_avoid(
    running_phase, slack_steps, remaining_steps, expected
):
    rule = RBCSmartLocalPolicy({"algorithm": {"hyperparameters": {}}})
    requested = "deferrable_appliance_washer"
    running = "deferrable_appliance_dishwasher"
    rule._agent_buildings = {0: "site"}
    rule._action_labels = [[requested, running]]
    rule._dataset_info = {
        "electrical_service_info": {"site": ElectricalServiceInfo(phase_import_kw={"L3": 3.24})},
        "programme_phases": {("site", requested): "L3", ("site", running): running_phase},
    }
    readings = {
        f"{requested}_pending": 1.0,
        f"{requested}_can_start": 1.0,
        f"{requested}_slack_steps": slack_steps,
        f"{requested}_hours_until_latest_start": 0.25 * slack_steps,
        f"{requested}_cycle_peak_power_kw": 2.12,
        f"{running}_running": 1.0,
        f"{running}_remaining_duration_steps": remaining_steps,
        f"{running}_cycle_peak_power_kw": 2.11,
    }
    columns = {name: index for index, name in enumerate(readings)}
    observed = np.array(list(readings.values()))
    assert rule._should_wait_for_running_programmes(0, observed, columns, requested) is expected
    if slack_steps <= 1:
        assert rule._urgent_programme_slack_hours(observed, columns, requested) == 0.25 * slack_steps
    else:
        assert rule._urgent_programme_slack_hours(observed, columns, requested) is None


def _agent() -> SignalAwareRBC:
    agent = SignalAwareRBC(
        {
            "algorithm": {
                "hyperparameters": {
                    "control_evs": False,
                    "control_deferrables": False,
                    "price_charge_rate": 0.6,
                    "price_discharge_rate": 0.45,
                }
            }
        }
    )
    agent.attach_environment(
        observation_names=[
            [
                "electrical_storage_soc_ratio",
                "electricity_pricing",
                "electricity_pricing_predicted_1",
                "electricity_pricing_predicted_2",
                "electricity_pricing_predicted_3",
                "import_power_kw",
            ]
        ],
        action_names=[["electrical_storage"]],
        action_space=[_Box(low=[-1.0], high=[1.0])],
        observation_space=[],
        metadata={"seconds_per_time_step": 3600},
    )
    return agent


def test_signal_aware_rbc_scales_price_context():
    agent = _agent()
    observations = [np.asarray([0.5, 0.10, 0.10, 0.10, 0.10, 8.0], dtype=np.float32)]
    obs = observations[0]
    obs_map = agent._obs_index[0]

    agent.predict(observations, context=2.0)
    expensive = agent._get_price_context(obs, obs_map)

    agent.predict(observations, context=0.5)
    cheap = agent._get_price_context(obs, obs_map)

    assert expensive["price"] == pytest.approx(0.20)
    assert expensive["expensive"] is True
    assert cheap["price"] == pytest.approx(0.05)
    assert cheap["cheap"] is True


def test_signal_aware_rbc_neutral_multiplier_matches_base_policy():
    # context=1.0 is the neutral multiplier: price appears unchanged.
    agent = _agent()
    observations = [np.asarray([0.5, 0.10, 0.10, 0.10, 0.10, 8.0], dtype=np.float32)]

    assert agent.predict(observations, context=1.0) == agent.predict(observations, context=None)


def test_signal_aware_rbc_neutral_context_falls_back_to_smart_policy():
    agent = _agent()
    observations = [np.asarray([0.5, 0.10, 0.08, 0.10, 0.12, 0.0], dtype=np.float32)]

    assert agent.predict(observations, context=1.0) == [[0.0]]
    assert agent.predict(observations, context=None) == [[0.0]]


def test_signal_aware_rbc_multiplier_changes_storage_action():
    agent = _agent()
    cheap_observations = [np.asarray([0.5, 0.10, 0.08, 0.10, 0.12, 0.0], dtype=np.float32)]
    expensive_observations = [np.asarray([0.5, 0.10, 0.08, 0.10, 0.12, 8.0], dtype=np.float32)]

    assert agent.predict(cheap_observations, context=0.5) == [[0.6]]
    assert agent.predict(expensive_observations, context=2.0)[0][0] < 0.0


def _strict_local_agent(policy_cls):
    agent = policy_cls(
        {
            "algorithm": {
                "hyperparameters": {
                    "control_evs": False,
                    "control_deferrables": False,
                    "price_charge_rate": 0.6,
                    "price_discharge_rate": 0.45,
                }
            }
        }
    )
    agent.attach_environment(
        observation_names=[
            [
                "community_net_electricity_consumption",
                "electrical_storage_soc_ratio",
                "electricity_pricing",
                "electricity_pricing_predicted_1",
                "electricity_pricing_predicted_2",
                "electricity_pricing_predicted_3",
                "import_power_kw",
            ]
        ],
        action_names=[["electrical_storage"]],
        action_space=[_Box(low=[-1.0], high=[1.0])],
        observation_space=[],
        metadata={"seconds_per_time_step": 3600},
    )
    return agent


def test_signal_aware_strict_local_neutral_is_exact_local_smart_control():
    signal_aware = _strict_local_agent(SignalAwareRBCSmartLocal)
    control = _strict_local_agent(RBCSmartLocalPolicy)
    observations = [
        np.asarray([999.0, 0.5, 0.10, 0.08, 0.10, 0.12, 0.0], dtype=np.float32)
    ]

    assert "community_net_electricity_consumption" not in signal_aware._obs_index[0]
    assert signal_aware.predict(observations, context=1.0) == control.predict(observations)
    assert signal_aware.predict(observations, context=None) == control.predict(observations)


def test_signal_aware_strict_local_price_changes_storage_without_community_input():
    agent = _strict_local_agent(SignalAwareRBCSmartLocal)
    observations = [
        np.asarray([999.0, 0.5, 0.10, 0.08, 0.10, 0.12, 0.0], dtype=np.float32)
    ]

    assert agent.predict(observations, context=1.0) == [[0.0]]
    assert agent.predict(observations, context=0.5) == [[0.6]]


def test_signal_aware_strict_local_optional_discount_charge_is_neutral_at_one():
    agent = SignalAwareRBCSmartLocal(
        {
            "algorithm": {
                "hyperparameters": {
                    "control_evs": False,
                    "control_deferrables": False,
                    "signal_price_charge_rate": 0.6,
                }
            }
        }
    )
    agent.attach_environment(
        observation_names=[
            [
                "electrical_storage_soc_ratio",
                "electricity_pricing",
                "electricity_pricing_predicted_1",
                "electricity_pricing_predicted_2",
                "electricity_pricing_predicted_3",
                "import_power_kw",
            ]
        ],
        action_names=[["electrical_storage"]],
        action_space=[_Box(low=[-1.0], high=[1.0])],
        observation_space=[],
        metadata={"seconds_per_time_step": 3600},
    )
    observations = [
        np.asarray([0.5, 0.10, 0.08, 0.10, 0.12, 0.0], dtype=np.float32)
    ]

    assert agent.price_charge_rate == 0.0
    assert agent.predict(observations, context=1.0) == [[0.0]]
    assert agent.predict(observations, context=0.5) == [[0.6]]
    assert agent.price_charge_rate == 0.0


def test_signal_aware_strict_local_linear_discount_has_continuous_authority():
    agent = SignalAwareRBCSmartLocal(
        {
            "algorithm": {
                "hyperparameters": {
                    "control_evs": False,
                    "control_deferrables": False,
                    "signal_price_charge_rate": 0.6,
                    "signal_price_response_mode": "linear_discount",
                    "signal_price_charge_reference_multiplier": 0.9,
                    "signal_price_charge_gain_max": 1.5,
                }
            }
        }
    )
    agent.attach_environment(
        observation_names=[
            [
                "electrical_storage_soc_ratio",
                "electricity_pricing",
                "electricity_pricing_predicted_1",
                "electricity_pricing_predicted_2",
                "electricity_pricing_predicted_3",
                "import_power_kw",
            ]
        ],
        action_names=[["electrical_storage"]],
        action_space=[_Box(low=[-1.0], high=[1.0])],
        observation_space=[],
        metadata={"seconds_per_time_step": 3600},
    )
    observations = [
        np.asarray([0.5, 0.10, 0.08, 0.10, 0.12, 0.0], dtype=np.float32)
    ]

    assert agent.predict(observations, context=1.0) == [[0.0]]
    assert agent.predict(observations, context=0.95) == [[pytest.approx(0.3)]]
    assert agent.predict(observations, context=0.90) == [[pytest.approx(0.6)]]
    assert agent.predict(observations, context=0.85) == [[pytest.approx(0.9)]]
    assert agent.predict(observations, context=0.50) == [[pytest.approx(0.9)]]
    assert agent.price_charge_rate == 0.0


def test_signal_aware_strict_local_bidirectional_price_has_symmetric_authority():
    agent = SignalAwareRBCSmartLocal(
        {
            "algorithm": {
                "hyperparameters": {
                    "control_evs": False,
                    "control_deferrables": False,
                    "signal_price_charge_rate": 0.6,
                    "signal_price_discharge_rate": 0.6,
                    "signal_price_response_mode": "linear_bidirectional",
                    "signal_price_charge_reference_multiplier": 0.85,
                    "signal_price_discharge_reference_multiplier": 1.15,
                    "signal_price_charge_gain_max": 1.5,
                    "signal_price_discharge_gain_max": 1.5,
                }
            }
        }
    )
    agent.attach_environment(
        observation_names=[
            [
                "electrical_storage_soc_ratio",
                "electricity_pricing",
                "electricity_pricing_predicted_1",
                "electricity_pricing_predicted_2",
                "electricity_pricing_predicted_3",
                "import_power_kw",
            ]
        ],
        action_names=[["electrical_storage"]],
        action_space=[_Box(low=[-1.0], high=[1.0])],
        observation_space=[],
        metadata={"seconds_per_time_step": 3600},
    )
    charging = [
        np.asarray([0.5, 0.10, 0.08, 0.10, 0.12, 0.0], dtype=np.float32)
    ]
    importing = [
        np.asarray([0.7, 0.10, 0.08, 0.10, 0.12, 8.0], dtype=np.float32)
    ]

    assert agent.predict(charging, context=1.0) == [[0.0]]
    assert agent.predict(charging, context=0.925) == [[pytest.approx(0.3)]]
    assert agent.predict(charging, context=0.85) == [[pytest.approx(0.6)]]
    assert agent.predict(importing, context=1.075)[0][0] == pytest.approx(-0.3)
    assert agent.predict(importing, context=1.15)[0][0] == pytest.approx(-0.6)
    assert agent.predict(importing, context=1.30)[0][0] == pytest.approx(-0.9)
