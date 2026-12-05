"""Issue-time provenance and price feed publication through the reference preparer."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts.prepare_ti_marl_forecasts import prepare


def issue_price(tmp_path, source, issue, filename, *, sentinel=0):
    steps = np.arange(245, dtype=float)
    spot = 0.1 + steps / 1000
    spot[issue + 1] += sentinel
    columns = {"electricity_pricing": spot}
    horizons = (2, 8, 64)
    for i, horizon in enumerate(horizons, 1):
        estimates = steps + 1000 * i
        if source != "publication_aware_day_ahead_market_input":
            # Perfect lookahead in a native column written at an earlier row.
            estimates = np.roll(spot, -horizon)
        columns[f"electricity_pricing_predicted_{i}"] = estimates
    pd.DataFrame(columns).to_parquet(tmp_path / "tariff.parquet")
    pd.DataFrame({"non_shiftable_load": steps * 0, "solar_generation": steps * 0}).to_parquet(tmp_path / "meters.parquet")
    schema = {
        "seconds_per_time_step": 900, "simulation_end_time_step": len(steps) - 1,
        "timezone": "Europe/Lisbon", "start_date": "2025-01-01",
        "dataset_contract_version": "pt-site-library-1",
        "buildings": {"A": {"energy_simulation": "meters.parquet", "pricing": "tariff.parquet"}},
    }
    if source is not None:
        schema["derived_forecasts"] = {
            "price_source": source, "price_horizon_steps": horizons, "persistence_period_seconds": 86400,
            "price_publication_time_local": "13:00",
        }
    path, output = tmp_path / "schema.json", tmp_path / filename
    path.write_text(json.dumps(schema))
    prepare(path, output, issue, issue)
    return json.loads(output.read_text())


@pytest.mark.parametrize("source", ["actual_future", "known_future_market_input", "daily_persistence", None])
def test_preparer_ignores_native_lookahead_and_preserves_known_spot(tmp_path, source):
    before = issue_price(tmp_path, source, 100, "before")
    after = issue_price(tmp_path, source, 100, "after", sentinel=91)
    assert before == after
    assert before["price_eur_per_kwh"][:2] == pytest.approx([0.200, 0.105])
    assert before["published_price"] == [True] + [False] * 95


def test_preparer_marks_publication_at_the_source_issue_and_uses_declared_horizons(tmp_path):
    known = "publication_aware_day_ahead_market_input"
    before = issue_price(tmp_path, known, 51, "before")  # 12:45 Lisbon
    after = issue_price(tmp_path, known, 52, "after")  # 13:00, new OMIE delivery day available
    assert after["price_eur_per_kwh"][:3] == pytest.approx([0.152, 1051.0, 1052.0])
    assert after["published_price"][:3] == [True, True, True]
    assert before["price_eur_per_kwh"][64] == 3051 and not before["published_price"][64]
    assert after["price_eur_per_kwh"][64] == 3052 and after["published_price"][64]
    assert not after["published_price"][63]  # Source row 51 was issued before publication.
    assert not before["published_price"][41]  # 23:00 Lisbon is already the next Madrid delivery day.


@pytest.mark.parametrize("date", ["2024-02-17", "2024-03-30", "2024-10-26"])
def test_dense_market_curve_uses_actual_calendar_and_publication_clock(tmp_path, date):
    from algorithms.runtime.day_ahead_tariff import DayAheadTariff

    origin = pd.Timestamp(f"{date} 05:45", tz="Europe/Lisbon")
    times = pd.date_range(origin, periods=220, freq="15min")
    pd.DataFrame({"timestamp_utc": times.tz_convert("UTC")}).to_parquet(tmp_path / "calendar.parquet")
    # Advancing the table to tomorrow must only affect prices released by the decision.
    rates = np.arange(len(times), dtype=float) / 1000
    schema = {"start_date": date, "timezone": "Europe/Lisbon", "dataset_contract_version": "pt-site-library-1",
              "time_axis": {"calendar_file": "calendar.parquet"},
              "derived_forecasts": {"price_source": "publication_aware_day_ahead_market_input",
                                    "price_publication_time_local": "13:00"},
              "buildings": {"A": {"pricing": "tariff.parquet"}}}
    def tariff(rates):
        pd.DataFrame({"electricity_pricing": rates}).to_parquet(tmp_path / "tariff.parquet")
        return DayAheadTariff(schema, tmp_path)

    original = tariff(rates)
    market_days = times.tz_convert("Europe/Madrid").date
    revised = tariff(rates + 17 * (market_days != market_days[0]))
    before, after = 28, 29  # 12:45 and 13:00 local, including on DST transition weekends
    assert original.at(before, ["A"]) == revised.at(before, ["A"])
    values, flags = revised.at(after, ["A"])["A"]
    assert len(values) == len(flags) == 96
    assert all(flags)
    np.testing.assert_array_equal(values, (rates + 17 * (market_days != market_days[0]))[after:after + 96])
    tail, published = revised.at(218, ["A"])["A"]
    assert tail[2:] == [None] * 94 and not any(published[2:])
