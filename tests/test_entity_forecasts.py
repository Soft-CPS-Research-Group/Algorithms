"""Opt-in forecasts must reach each policy without changing model vectors."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from algorithms.configuration.forecasts import forecast_requests, simulator_forecasts
from algorithms.configuration.project import validate_config
from algorithms.pipeline import Ensemble, Pipeline
from algorithms.registry import build_execution_unit
from algorithms.runtime.controller import SimulationController
from algorithms.runtime.entity_forecasts import deliver_forecasts, with_published_prices
from algorithms.runtime.simulator import create_environment

PRICE = {"signals": ["price_per_kwh"], "hours": 2}
SOLAR = {"signals": ["solar_kw"]}


def recipe():
    path = Path("configs/templates/dynamic/rbc_basic_entity_dynamic_assets_only_local.yaml")
    config = yaml.safe_load(path.read_text())
    name = "citylearn_three_phase_electrical_service_demo_15min_parquet"
    config["simulator"].update(
        topology_mode="static",
        dataset_name=name,
        dataset_path=f"datasets/{name}/schema.json",
        simulation_end_time_step=7,
        episode_time_steps=8,
        export={"mode": "none"},
    )
    return config


def test_config_defaults_and_member_order():
    config = recipe()
    assert "forecast_observations" not in validate_config(config).to_dict()["pipeline"][0]
    config["pipeline"][0].update(count=3, forecast_observations=[PRICE, None, SOLAR])
    resolved = validate_config(config).to_dict()
    requests = forecast_requests(resolved["pipeline"])
    assert set(requests) == {(0, 0), (0, 2)}
    assert requests[0, 2].hours == 24
    assert simulator_forecasts(resolved["pipeline"], "entity") == {
        "signals": ["price_per_kwh", "solar_kw"],
        "hours": 24,
        "method": "daily_persistence",
    }


@pytest.mark.parametrize(
    "request_config",
    [
        {},
        {"signals": []},
        {"signals": ["bad"]},
        {"signals": ["solar_kw", "solar_kw"]},
        {**PRICE, "hours": True},
        {**PRICE, "hours": 0},
        {**PRICE, "hours": 25},
        {**PRICE, "hours": float("inf")},
        {**PRICE, "hour": 1},
        [PRICE, SOLAR],
    ],
)
def test_invalid_selection_rejected(request_config):
    config = recipe()
    config["pipeline"][0]["forecast_observations"] = request_config
    with pytest.raises(ValueError, match="forecast_observations"):
        validate_config(config)


def test_reject_flat_mixed_information_and_misaligned_shorter_window(tmp_path):
    config = recipe()
    config["simulator"]["interface"] = "flat"
    config["pipeline"][0]["forecast_observations"] = PRICE
    with pytest.raises(ValueError, match="requires simulator.interface"):
        validate_config(config)
    config["simulator"]["interface"] = "entity"
    config["pipeline"][0].update(
        count=2, forecast_observations=[PRICE, {**SOLAR, "method": "actual_future"}]
    )
    with pytest.raises(ValueError, match="same forecast method"):
        validate_config(config)
    config["pipeline"][0]["forecast_observations"] = [SOLAR, {**PRICE, "hours": 0.3}]
    with pytest.raises(ValueError, match="whole simulation steps"):
        create_environment(validate_config(config).to_dict(), tmp_path)


def test_real_controller_gets_selected_fields_before_predict_and_transition(tmp_path):
    config = recipe()
    config["pipeline"][0]["forecast_observations"] = {"signals": ["non_shiftable_kw"], "hours": 1}
    config = validate_config(config).to_dict()
    with closing(create_environment(config, tmp_path)) as env:
        wrapper = SimulationController(env, config=config)
        agent = build_execution_unit(config)
        wrapper.set_model(agent)
        decisions, transitions = [], []
        agent.set_entity_observation_context = lambda **kw: decisions.append(
            kw["observation_payload"]
        )
        agent.set_entity_transition_context = lambda **kw: transitions.append(kw)
        raw, _ = wrapper.simulator.reset()
        wrapper._entity_current_payload = raw
        observations = wrapper._apply_entity_layout(raw, force_attach=False)
        actions = wrapper.predict(observations, deterministic=True)
        forecast = decisions[0]["forecasts"]
        assert agent.forecast_observations is forecast
        assert set(forecast) == {"non_shiftable_kw", "valid"}
        assert forecast["non_shiftable_kw"].shape == (len(env.buildings), 4)
        assert not forecast["valid"]["non_shiftable_kw"].any()
        assert agent.next_forecast_observations is None
        step = wrapper.simulator.step(wrapper._to_env_actions(actions))
        wrapper._entity_next_payload = step.observations
        following = wrapper._apply_entity_layout(step.observations, force_attach=False)
        wrapper.update(observations, actions, step.rewards, following, False, False, learn=False)
        assert transitions[0]["observation_payload"]["meta"]["time_step"] == 0
        assert transitions[0]["next_observation_payload"]["meta"]["time_step"] == 1
        assert agent.next_forecast_observations["valid"]["non_shiftable_kw"].all()


def test_pipeline_members_receive_only_requested_values_and_own_rows():
    calls = []
    manager = SimpleNamespace(set_entity_observation_context=lambda **kw: calls.append(kw))
    members = [SimpleNamespace() for _ in range(3)]
    model = Pipeline([manager, Ensemble(members)])
    stages = [
        {"forecast_observations": SOLAR},
        {"count": 3, "forecast_observations": [None, PRICE, {"signals": ["solar_kw"], "hours": 1}]},
    ]
    grid = np.arange(3 * 96).reshape(3, 96).astype(np.float32)
    payload = {
        "meta": {
            "seconds_per_time_step": 900,
            "algorithms_day_ahead_tariff": {},
            "forecast_observations": {"method": "daily_persistence", "steps": 96},
        },
        "forecasts": {
            "solar_kw": grid,
            "price_per_kwh": grid,
            "published_price": np.zeros_like(grid),
            "valid": {"solar_kw": np.ones_like(grid), "price_per_kwh": np.ones_like(grid)},
        },
    }
    requests = forecast_requests(stages)
    deliver_forecasts(model, requests, payload, {})
    assert "algorithms_day_ahead_tariff" not in calls[0]["observation_payload"]["meta"]
    assert calls[0]["observation_payload"]["meta"]["forecast_observations"]["signals"] == [
        "solar_kw"
    ]
    assert manager.forecast_observations["solar_kw"].shape == (3, 96)
    assert not hasattr(members[0], "forecast_observations")
    assert set(members[1].forecast_observations) == {"valid", "published_price", "price_per_kwh"}
    np.testing.assert_array_equal(members[1].forecast_observations["price_per_kwh"], grid[1:2, :8])
    assert members[1].forecast_observations["published_price"].shape == (1, 8)
    np.testing.assert_array_equal(members[2].forecast_observations["solar_kw"], grid[2:3, :4])
    manager.forecast_observations["solar_kw"].fill(-1)
    assert members[2].forecast_observations["solar_kw"][0, 0] == 192
    assert grid[0, 0] == 0
    payload["meta"]["forecast_observations"]["method"] = "actual_future"
    with pytest.raises(ValueError, match="method differs"):
        deliver_forecasts(model, requests, payload, {})


def test_short_tariff_uses_only_published_deliveries():
    data = np.zeros((1, 3), dtype=np.float32)
    payload = {
        "forecasts": {
            "price_per_kwh": data,
            "published_price": data,
            "valid": {"price_per_kwh": data},
        }
    }
    board = {"A": ([0.1, 999, 0.3, 0.4], [True, False, True, True])}
    result = with_published_prices(payload, [SimpleNamespace(name="A")], board)
    np.testing.assert_allclose(result["forecasts"]["price_per_kwh"], [[0.1, 0, 0.3]])
    np.testing.assert_array_equal(result["forecasts"]["published_price"], [[1, 0, 1]])
    assert not data.any()


@pytest.mark.parametrize("padding, end, rows", [(True, 8, 9), (True, 7, 8), (False, 7, 8)])
def test_received_tariff_only_extends_for_a_synthetic_terminal_row(tmp_path, padding, end, rows):
    from citylearn.forecast import forecast_window

    config = recipe()
    config["pipeline"][0]["forecast_observations"] = PRICE
    (tmp_path / "prices.csv").write_text("electricity_pricing\n" + "0.1\n" * 8)
    clocks = []

    def factory(**kwargs):
        return SimpleNamespace(
            root_directory=tmp_path,
            seconds_per_time_step=900,
            episode_tracker=SimpleNamespace(simulation_end_time_step=end),
            entity_specs={"forecasts": {}},
            set_forecast_price_release_steps=clocks.append,
            schema={
                "buildings": {"A": {"pricing": "prices.csv"}},
                "terminal_observation_padding": padding,
                "robustness": {"enabled": True},
                "seconds_per_time_step": 900,
                "timezone": "Europe/Lisbon",
                "start_date": "2025-01-01",
                "derived_forecasts": {
                    "price_source": "publication_aware_day_ahead_market_input",
                    "price_unpublished_fallback": "daily_persistence",
                    "price_publication_time_local": "13:00",
                },
            },
        )

    create_environment(validate_config(config).to_dict(), tmp_path, env_factory=factory)
    (clock,) = clocks
    np.testing.assert_array_equal(clock[:8], np.full(8, -44))
    window = forecast_window(
        issue_step=6,
        steps=3,
        seconds_per_time_step=900,
        non_shiftable_kwh=np.zeros(rows),
        solar_kwh=np.zeros(rows),
        price_per_kwh=np.full(rows, 0.1),
        price_release_steps=clock,
    )
    np.testing.assert_array_equal(window.published_price, [True, True, False])


def test_adapter_limits_market_reads_to_subscribed_window_and_preserves_legacy_board():
    from algorithms.runtime.day_ahead_tariff import market_curve
    from algorithms.runtime.simulator import SimulatorAdapter

    source = "publication_aware_day_ahead_market_input"
    env = SimpleNamespace(
        seconds_per_time_step=900,
        buildings=[SimpleNamespace(name="A")],
        episode_tracker=SimpleNamespace(episode_start_time_step=0),
        schema={
            "seconds_per_time_step": 900,
            "timezone": "Europe/Lisbon",
            "start_date": "2025-01-01",
            "derived_forecasts": {
                "price_source": source,
                "price_unpublished_fallback": "daily_persistence",
                "price_publication_time_local": "13:00",
            },
        },
    )
    adapter = SimulatorAdapter(env)
    widths = []

    def at(issue, sites, *, steps=96):
        widths.append(steps)
        curve = market_curve(np.arange(100), np.zeros(100), issue, 96, steps=steps)
        assert len(curve[0]) == len(curve[1]) == steps
        return {site: curve for site in sites}

    adapter._day_ahead_tariff = SimpleNamespace(at=at)
    meta = {
        "time_step": 0,
        "spec_version": "entity_v1",
        "forecast_config": {"price_source": source},
    }
    data = np.zeros((1, 8), dtype=np.float32)
    adapter._with_decision_evidence({"meta": meta, "forecasts": {"solar_kw": data}})
    assert not widths
    selected = adapter._with_decision_evidence(
        {
            "meta": meta,
            "forecasts": {
                "price_per_kwh": data,
                "published_price": data,
                "valid": {"price_per_kwh": data},
            },
        }
    )
    np.testing.assert_array_equal(selected["forecasts"]["price_per_kwh"][0], np.arange(8))
    assert "algorithms_day_ahead_tariff" not in selected["meta"]
    legacy = adapter._with_decision_evidence({"meta": meta})
    assert "algorithms_day_ahead_tariff" in legacy["meta"]

    def no_replay(*args):
        pytest.fail("A received forecast must not be perturbed a second time")

    adapter._forecast_disturbances = no_replay
    received = {
        "meta": {**meta, "forecast_observations": {"disturbances_applied": True}},
        "forecasts": {"price_per_kwh": data, "valid": {"price_per_kwh": data}},
    }
    result = adapter._with_decision_evidence(received)
    assert not result["forecasts"]["valid"]["price_per_kwh"].any()
    assert widths == [8, 96]
