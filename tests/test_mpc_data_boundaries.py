"""Pure data/decision-journal regressions; no simulator and no solver."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from algorithms.agents.milp_policy import MILPPolicy
from algorithms.comparators.mpc_data import ForecastBoundary, pv_scale
from algorithms.comparators.mpc_forecasts import ExpectedArrivals
from algorithms.configuration.comparators import LocalMPCSettings
from scripts.prepare_local_mpc_forecasts import prepare, read_history


def release(root, start, n, load=1.0, pv=None):
    root.mkdir()
    pd.DataFrame(
        {"timestamp_utc": pd.date_range(start, periods=n, freq="15min", tz="UTC")}
    ).to_parquet(root / "clock")
    pd.DataFrame(
        {"non_shiftable_load": np.full(n, load), "solar_generation": np.ones(n)}
    ).to_parquet(root / "energy")
    schema = {
        "time_axis": {"calendar_file": "clock"},
        "seconds_per_time_step": 900,
        "buildings": {"A": {"energy_simulation": "energy", "pv": pv}},
    }
    path = root / "schema.json"
    path.write_text(json.dumps(schema))
    return path, schema


def parameters(mode, **extra):
    return LocalMPCSettings.model_validate(
        dict(
            issued_forecasts_path="issued",
            demand_and_solar=mode,
            time_limit_seconds=2,
            mip_relative_gap=0.01,
            **extra,
        )
    )


def test_paired_release_boundary_and_real_continuation(tmp_path):
    path, schema = release(tmp_path / "main", "2025-12-31", 96)
    sim = {"simulation_end_time_step": 96}
    with pytest.raises(ValueError, match="measured intervals"):
        ForecastBoundary(path, schema, sim, parameters("perfect"))
    for mode in ("perfect", "issued"):
        boundary = ForecastBoundary(
            path, schema, sim, parameters(mode, horizon_boundary="shorten_at_dataset_end")
        )
        assert [boundary.decision_end("A", i, 96) for i in [0, 48, 95]] == [96, 96, 96]
    more = tmp_path / "extra"
    tail = pd.DataFrame(
        {
            "site_id": "A",
            "timestamp_utc": pd.date_range("2026-01-01", periods=95, freq="15min", tz="UTC"),
            "non_shiftable_load_kwh": np.arange(95) + 10,
            "solar_generation_kwh": 0.3,
        }
    )

    def preflight():
        return ForecastBoundary(
            path, schema, sim, parameters("perfect", perfect_continuation_path=str(more))
        )

    tail.iloc[:-1].to_parquet(more)
    with pytest.raises(ValueError, match="measured intervals"):
        preflight()
    tail.iloc[::-1].to_parquet(more)
    window = preflight()
    output = window.perfect("A", pd.read_parquet(path.parent / "energy"), 95, 191, 1)
    np.testing.assert_equal(output.non_shiftable_load.to_numpy(), [1, *range(10, 105)])
    np.testing.assert_equal(output.solar_generation.to_numpy(), [1, *([0.3] * 95)])
    assert window.decision_end("A", 95, 96) == 191
    assert (
        window.perfect("A", pd.read_parquet(path.parent / "energy"), 95, 191, 0)
        .solar_generation.eq(0)
        .all()
    )
    pd.concat([tail, tail.iloc[:1]]).to_parquet(more)
    with pytest.raises(ValueError, match="Duplicate"):
        preflight()


def test_native_per_kw_and_zero_then_commissioned(tmp_path):
    path, schema = release(
        tmp_path / "data",
        "2025-01-01",
        4,
        pv={"attributes": {"nominal_power": 0, "generation_mode": "per_kw"}},
    )
    schema["topology_events"] = [
        dict(
            id="pv",
            target_member_id="A",
            operation="add_asset",
            time_step=2,
            target_asset_type="pv",
            target_asset_id="A/PV",
            overrides=dict(nominal_power=45.36, generation_mode="absolute"),
        )
    ]
    raw = read_history(schema, path.parent, "A", False, 0)
    np.testing.assert_array_equal(raw[:, 1], [0, 0, 4, 4])
    assert pv_scale({"attributes": {"nominal_power": 10, "generation_mode": "per_kw"}}) * 800 == 2


def test_history_does_not_read_overlapping_future_or_rebase_tariffs(tmp_path):
    history, _ = release(tmp_path / "history", "2024-12-31", 192, load=0.5)
    scenario, _ = release(tmp_path / "scenario", "2025-01-01", 96, load=10)
    source = tmp_path / "source"
    source.write_text(
        json.dumps(
            dict(
                site="A",
                issued_at_seconds=0,
                received_at_seconds=0,
                valid_from_seconds=0,
                interval_seconds=900,
                price_eur_per_kwh=[0.1] * 96,
                calibration_error_kw=[0.1, 0.2],
                calibration_end_seconds=-900,
            )
        )
        + "\n"
    )
    output = tmp_path / "result"
    with pytest.raises(ValueError, match="96 earlier"):
        prepare(scenario, source, output, "previous_day")
    assert not output.exists()
    prepare(scenario, source, output, "previous_day", history_schema=history)
    record = json.loads(output.read_text())
    assert record["non_shiftable_kw"] == [2.0] * 96
    assert record["mpc_calendar_origin_utc"] == "2025-01-01T00:00:00+00:00"
    assert record["issued_at_seconds"] == 0 and record["calibration_end_seconds"] == -900


@pytest.mark.parametrize("bad_day", [date(2023, 2, 1), date(2024, 11, 15), date(2025, 1, 1)])
def test_expected_arrivals_training_mask(bad_day):
    origin = date(2023, 1, 1)
    with pytest.raises(ValueError, match="training partition"):
        ExpectedArrivals(
            first_day=origin, training_days=[0, 1, 6, (bad_day - origin).days], sessions=[]
        )


def test_ev_augmented_publisher_separates_passive_history_from_causal_arrivals(tmp_path):
    history, historic = release(tmp_path / "past", "2024-12-03", 29 * 96, load=0.5)
    scenario, current = release(tmp_path / "today", "2025-01-01", 96, load=4.5)
    for path, model, n in ((history, historic, 29 * 96), (scenario, current, 96)):
        model["buildings"]["A"]["weather"] = "weather"
        path.write_text(json.dumps(model))
        pd.DataFrame(
            {"direct_solar_irradiance": np.ones(n), "diffuse_solar_irradiance": np.zeros(n)}
        ).to_parquet(path.parent / "weather")
    release_times = dict(
        site="A",
        issued_at_seconds=0,
        received_at_seconds=0,
        valid_from_seconds=0,
        interval_seconds=900,
    )
    tariff = tmp_path / "common"
    tariff.write_text(
        json.dumps(
            {
                **release_times,
                "price_eur_per_kwh": [0.1] * 96,
                "calibration_error_kw": [0.1, 0.1],
                "calibration_end_seconds": -900,
            }
        )
    )
    irradiance = tmp_path / "sun"
    irradiance.write_text(json.dumps({**release_times, "irradiance": [1] * 96}))
    arrivals = tmp_path / "arrivals"
    arrivals.write_text(
        json.dumps(
            {
                "A": {
                    "first_day": "2023-01-01",
                    "training_days": [0, 1, 6],
                    "sessions": [[97, 99, 1.5, 3.0]],
                }
            }
        )
    )
    result = tmp_path / "issued"
    prepare(
        scenario,
        tariff,
        result,
        "four_matching_days_with_ev",
        history_schema=history,
        arrivals_path=arrivals,
        irradiance_path=irradiance,
    )
    published = json.loads(result.read_text())
    assert published["non_shiftable_kw"] == [2.0] * 96
    assert published["expected_arrivals_kw"] == [0, 3, 3] + [0] * 93


def test_decision_journal_streams_and_migrates(tmp_path):
    policy = MILPPolicy.__new__(MILPPolicy)
    policy._temporary_log = policy._decision_log = None
    policy._record({"step": 0})
    policy.prepare_training(tmp_path)
    for step in (1, 2):
        policy._record({"step": step})
    policy._export_decisions(tmp_path)
    expected = [{"step": i} for i in range(3)]
    assert [
        json.loads(row) for row in (tmp_path / "milp_decisions.jsonl").read_text().splitlines()
    ] == expected
    assert json.loads((tmp_path / "milp_decisions.json").read_text()) == expected


def test_common_publisher_warms_tariffs_and_meters_and_keeps_frozen_margins(tmp_path):
    from scripts.prepare_ti_marl_forecasts import prepare as publish

    history, historic = release(tmp_path / "past", "2024-12-31", 96, load=2)
    scenario, current = release(tmp_path / "now", "2025-01-01", 96, load=5)
    for path, model, base in ((history, historic, 100), (scenario, current, 1000)):
        model["simulation_end_time_step"] = 95
        model["derived_forecasts"] = {
            "price_source": "publication_aware_day_ahead_market_input",
            "price_horizon_steps": [4, 24, 96],
        }
        model["buildings"]["A"]["pricing"] = "tariff"
        path.write_text(json.dumps(model))
        tariffs = {"electricity_pricing": np.full(96, 7)}
        tariffs.update(
            {
                f"electricity_pricing_predicted_{j}": base + j * 100 + np.arange(96)
                for j in (1, 2, 3)
            }
        )
        pd.DataFrame(tariffs).to_parquet(path.parent / "tariff")
    current["buildings"]["A"]["include"] = False
    current["topology_events"] = [
        dict(id="join", target_member_id="A", operation="add_member", time_step=1)
    ]
    scenario.write_text(json.dumps(current))
    margins = tmp_path / "margins.json"
    values = {"A": {"calibration_error_kw": [1, 2], "calibration_end_utc": "2024-12-31T23:45:00Z"}}
    margins.write_text(json.dumps(values))
    output = tmp_path / "published"
    publish(scenario, output, 0, 0, history_schema=history, frozen_calibration=margins)
    record = json.loads(output.read_text())
    assert record["non_shiftable_kw"] == [8] * 96
    assert record["price_eur_per_kwh"][:5] == [7, 293, 294, 295, 1100]
    assert len(record["price_eur_per_kwh"]) == 96 and None not in record["price_eur_per_kwh"]
    assert record["calibration_error_kw"] == [1, 2] and record["calibration_end_seconds"] == -900
    end = tmp_path / "end"
    publish(scenario, end, 95, 95, history_schema=history, frozen_calibration=margins)
    assert json.loads(end.read_text())["price_eur_per_kwh"][-1] == 1394
    values["A"]["calibration_end_utc"] = "2025-01-02T00:00:00Z"
    margins.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="causal"):
        publish(
            scenario,
            tmp_path / "rejected",
            0,
            0,
            history_schema=history,
            frozen_calibration=margins,
        )


def test_continuation_needed_only_for_members_active_near_dataset_end(tmp_path):
    path, schema = release(tmp_path / "data", "2025-12-30", 192)
    schema["topology_events"] = [
        dict(id="leave", target_member_id="A", operation="remove_member", time_step=96)
    ]
    window = ForecastBoundary(
        path, schema, {"simulation_end_time_step": 192}, parameters("perfect")
    )
    assert window.decision_end("A", 95, 96) == 191
