"""Parity of on-demand LocalMPC inputs, with no simulation jobs or solver calls."""

import json

import numpy as np
import pandas as pd
import pytest

from algorithms.comparators.local_mpc import LocalMPC, SiteMPC
from algorithms.comparators.mpc_windows import MPCWindows, prepare_inputs
from algorithms.configuration.comparators import LocalMPCSettings
from algorithms.forecasting.local_mpc_archive import prepare as issue_mpc
from algorithms.forecasting.reference_archive import prepare as issue_common
from algorithms.runtime.inputs import validated_agent_assets


def release(root, start, n, value):
    root.mkdir()
    pd.DataFrame(
        {"timestamp_utc": pd.date_range(start, periods=n, freq="15min", tz="UTC")}
    ).to_parquet(root / "clock")
    pd.DataFrame(
        {"non_shiftable_load": np.arange(n) + value, "solar_generation": np.arange(n) * 0.1}
    ).to_parquet(root / "energy")
    pd.DataFrame({"electricity_pricing": np.arange(n) * 0.01 + value}).to_parquet(root / "tariff")
    schema = {
        "time_axis": {"calendar_file": "clock"},
        "timezone": "Europe/Lisbon",
        "dataset_contract_version": "pt-site-library-test",
        "seconds_per_time_step": 900,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": n - 1,
        "derived_forecasts": {
            "price_source": "publication_aware_day_ahead_market_input",
            "price_publication_time_local": "13:00",
            "price_unpublished_fallback": "daily_persistence",
        },
        "buildings": {
            "A": {
                "energy_simulation": "energy",
                "pricing": "tariff",
                "pv": {"attributes": {"generation_mode": "absolute", "nominal_power": 5}},
            }
        },
    }
    path = root / "schema.json"
    path.write_text(json.dumps(schema))
    return path


@pytest.fixture
def datasets(tmp_path):
    past = release(tmp_path / "past", "2024-12-31", 110, 1)
    current = release(tmp_path / "current", "2025-01-01", 210, 1000)
    margins = tmp_path / "margins.json"
    errors = {"calibration_end_utc": "2025-01-01T00:00:00Z", "calibration_error_kw": [1.25, 0.3]}
    margins.write_text(json.dumps({"A": errors, "B": errors}))
    return current, past, margins


def policy(current, inputs, **settings):
    return LocalMPC(
        {
            "simulator": {"dataset_path": str(current), "simulation_end_time_step": 100},
            "algorithm": {
                "hyperparameters": {
                    "mpc_window_inputs_path": str(inputs),
                    "time_limit_seconds": 2,
                    "mip_relative_gap": 0.01,
                    **settings,
                }
            },
        }
    )


def test_summary_retains_achieved_gaps_without_decision_files(tmp_path, datasets):
    inputs = tmp_path / "startup.json"
    inputs.write_text(json.dumps(prepare_inputs(*datasets)))
    agent = policy(datasets[0], inputs, decision_log="summary")
    unit = SiteMPC(
        agent.config, "A", agent.settings, agent._site_forecast, agent.forecast, agent.boundary
    )
    agent.sites["A"] = unit
    logs = tmp_path / "logs"
    agent.prepare_training(logs)
    agent.on_episode_start(episode=0, training=False)
    for status, value in [
        ("optimal", 0.0),
        ("within_tolerance", 0.005),
        ("limit_reached", 0.04),
        ("optimal", None),
        ("limit_reached", float("inf")),
    ]:
        unit._record({"solver": {"status": status, "has_solution": True, "mip_gap": value}})
    unit._record({"solver": {"status": "infeasible", "has_solution": False, "mip_gap": 0.0}})
    unit._record({"reason": "no active controls"})
    agent.on_episode_end(episode=0, training=False)

    summary = logs / "mpc-decision-summary.json"
    assert list(logs.iterdir()) == [summary]
    site = json.loads(summary.read_text())["sites"]["A"]
    assert site["failed_solves"] == 1
    assert sum(site["outcomes"].values()) == 7
    assert site["mip_gap"] == {
        "count": 3,
        "unavailable": 2,
        "mean": pytest.approx(0.015),
        "maximum": 0.04,
    }

    agent.on_episode_start(episode=1, training=False)
    agent.on_episode_end(episode=1, training=False)
    assert json.loads(summary.read_text())["sites"]["A"]["mip_gap"] == {
        "count": 0,
        "unavailable": 0,
        "mean": None,
        "maximum": None,
    }


@pytest.mark.parametrize("mode", ["issued", "perfect"])
def test_same_tariffs_calibration_and_previous_day_as_publisher(tmp_path, datasets, mode):
    current, past, margins = datasets
    inputs = tmp_path / "startup.json"
    inputs.write_text(json.dumps(prepare_inputs(*datasets)))
    agent = policy(current, inputs, demand_and_solar=mode)
    assert agent._forecast_workspace is None and not list(tmp_path.rglob("*.jsonl"))
    assert agent._site_forecast("A", 209 * 900)["published_price"][-1] is False
    assert agent._site_forecast("A", 209 * 900)["price_eur_per_kwh"][-1] == pytest.approx(1002.08)
    common = tmp_path / "common.jsonl"
    archive = tmp_path / "issued.jsonl"
    issue_common(current, common, 0, 97, history_schema=past, frozen_calibration=margins)
    issue_mpc(current, common, archive, "previous_day", history_schema=past)
    records = [json.loads(line) for line in archive.read_text().splitlines()]
    assert len(records) == 98
    for row in records:
        if mode == "perfect":
            steps = row["issued_at_seconds"] // 900 + np.arange(96)
            row.update(
                actual_future=True,
                non_shiftable_kw=((1000 + steps) * 4).tolist(),
                solar_kw=(steps * 0.1 * 4).tolist(),
            )
        assert agent._site_forecast("A", row["issued_at_seconds"]) == row
    expected = 96 if mode == "issued" else 1095
    assert agent._site_forecast("A", 0)["non_shiftable_kw"][-1] == expected * 4


def test_perfect_year_end_continuation_does_not_publish_future_prices(tmp_path, datasets):
    current, _, _ = datasets
    inputs = tmp_path / "startup.json"
    inputs.write_text(json.dumps(prepare_inputs(*datasets)))
    tail = tmp_path / "tail.parquet"
    pd.DataFrame(
        {
            "site_id": ["A"] * 95,
            "timestamp_utc": pd.date_range("2025-01-01", periods=305, freq="15min", tz="UTC")[210:],
            "non_shiftable_load_kwh": np.full(95, 8.5),
            "solar_generation_kwh": np.full(95, 0.7),
        }
    ).to_parquet(tail)
    agent = policy(current, inputs, demand_and_solar="perfect", perfect_continuation_path=str(tail))
    record = agent._site_forecast("A", 209 * 900)
    assert record["non_shiftable_kw"][1:] == [34.0] * 95
    assert record["solar_kw"][1:] == [2.8] * 95
    assert record["published_price"][1:] == [False] * 95
    assert record["price_eur_per_kwh"][-1] == pytest.approx(1002.08)


def test_new_site_sees_only_settled_own_meters_and_common_price(tmp_path, datasets):
    current, _, _ = datasets
    schema = json.loads(current.read_text())
    schema["buildings"]["B"] = {**schema["buildings"]["A"], "include": False}
    schema["topology_events"] = [
        {"operation": "add_member", "target_member_id": "B", "time_step": 100, "id": "b-in"},
        {"operation": "remove_member", "target_member_id": "B", "time_step": 105, "id": "b-out"},
    ]
    current.write_text(json.dumps(schema))
    inputs = tmp_path / "startup.json"
    data = prepare_inputs(*datasets)
    assert list(data["previous_day_kwh"]) == ["A"]
    inputs.write_text(json.dumps(data))
    archive = MPCWindows(current, schema, inputs)
    assert "B" not in archive.at(99 * 900)
    assert archive.at(100 * 900)["B"]["non_shiftable_kw"] == [None] * 96
    rows = archive.at(101 * 900)
    assert rows["B"]["non_shiftable_kw"] == [4400] * 96
    assert rows["B"]["price_eur_per_kwh"] == rows["A"]["price_eur_per_kwh"]
    assert rows["B"]["meter_history"] == "settled_since_reset"
    assert "B" not in archive.at(105 * 900)


def test_native_forecast_rejects_mixed_inputs_and_invalid_calibration(tmp_path, datasets):
    current, _, _ = datasets
    inputs = tmp_path / "startup.json"
    data = prepare_inputs(*datasets)
    inputs.write_text(json.dumps(data))
    settings = {
        "mpc_window_inputs_path": str(inputs),
        "time_limit_seconds": 2,
        "mip_relative_gap": 0.01,
    }
    for other in (
        {"issued_forecasts_path": "issued.jsonl"},
        {"forecast_candidate": "four_matching_days"},
    ):
        with pytest.raises(ValueError):
            LocalMPCSettings.model_validate({**settings, **other})
    assets = validated_agent_assets(
        {"pipeline": [{"algorithm": "LocalMPC", "hyperparameters": settings}]}
    )
    assert any(p == inputs for _, p in assets)
    schema = json.loads(current.read_text())
    with pytest.raises(ValueError, match="undisturbed"):
        MPCWindows(current, {**schema, "robustness": {"enabled": True}}, inputs)
    data["calibration"]["A"]["calibration_end_utc"] = "2025-01-01T00:15:00Z"
    inputs.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="margins"):
        MPCWindows(current, schema, inputs)
    current.write_text(json.dumps(schema, indent=2))
    with pytest.raises(ValueError, match="do not match"):
        MPCWindows(current, schema, inputs)


@pytest.mark.parametrize("perfect", [False, True])
def test_entity_mpc_uses_observations_and_only_compact_startup(tmp_path, datasets, perfect, monkeypatch):
    from tests.ti_marl_fixtures import with_series

    current, *_ = datasets
    inputs = tmp_path / "startup.json"
    inputs.write_text(json.dumps(prepare_inputs(*datasets)))
    mode = "perfect" if perfect else "issued"
    legacy = policy(current, inputs, demand_and_solar=mode)
    boundary = legacy.boundary if perfect else None
    original = legacy._site_forecast("A", 96 * 900)
    monkeypatch.setattr(
        "algorithms.comparators.mpc_windows._measurements",
        lambda *args: pytest.fail("The observed path must not reload the annual site meters"),
    )
    source = MPCWindows(current, json.loads(current.read_text()), inputs, observed=True, perfect_boundary=boundary)
    payload = with_series({"meta": {}}, ["A"], method="actual_future" if perfect else "daily_persistence")
    f = payload["forecasts"]
    for signal in ("price_per_kwh", "solar_kw", "non_shiftable_kw", "published_price"):
        key = "price_eur_per_kwh" if signal == "price_per_kwh" else signal
        f[signal] = np.asarray([original[key]])
    assert source.from_observation(payload, ["A"], 96 * 900)["A"] == original
    f["solar_kw"][0, 10] = 4.25
    f["valid"]["non_shiftable_kw"][0, 11] = 0
    observed = source.from_observation(payload, ["A"], 96 * 900)["A"]
    assert observed["solar_kw"][10] == 4.25
    assert observed["non_shiftable_kw"][11] is None
    assert not source.series
    with pytest.raises(ValueError, match="current entity"):
        source.at(0)
    if not perfect:
        f["published_price"][0, 2] = False
        first = source.from_observation(payload, ["A"], 0)["A"]
        assert first["non_shiftable_kw"] == legacy._site_forecast("A", 0)["non_shiftable_kw"]
        assert first["price_eur_per_kwh"][2] == source.prior_prices[2]
