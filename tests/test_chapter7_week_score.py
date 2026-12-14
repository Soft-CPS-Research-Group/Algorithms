import json

import pandas as pd
import pytest

from scripts.score_chapter7_week import scored_peak


@pytest.mark.parametrize("has_kpi_manifest", [True, False])
def test_peak_uses_scored_intervals_and_keeps_native_quarter_hour_units(tmp_path, has_kpi_manifest):
    export = tmp_path / "simulation_data" / "recorded"
    export.mkdir(parents=True)
    prefix, scored, follow_up = 4, 672, 96
    total = prefix + scored + follow_up
    if has_kpi_manifest:
        (export / "exported_kpis.manifest.json").write_text(json.dumps({
            "simulator_version": "3.0.2",
            "seconds_per_time_step": 900,
            "episode_start_time_step": 0,
            "episode_end_time_step": total,
            "completed_intervals": total,
        }))
    else:
        (tmp_path / "result.json").write_text(json.dumps({
            "status": "completed",
            "kpi_source": "not_collected",
            "episode_execution": [{
                "episode": 0,
                "training": False,
                "start_time_step": 0,
                "end_time_step": total,
                "time_steps": total + 1,
            }],
        }))
    energy = [30.0] * prefix + [-1.0] * (scored - 1) + [2.5] + [10.0] * follow_up
    trace = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=total, freq="15min", tz="UTC"),
        "Net Electricity Consumption-kWh": energy,
    })
    meter = export / "exported_data_community_ep0_part00000.parquet"
    trace.to_parquet(meter)
    week = {
        "start_time_step": prefix,
        "scored_steps": scored,
        "continuation_steps": follow_up,
    }
    assert scored_peak(tmp_path, week) == 10.0
    if not has_kpi_manifest:
        trace["timestamp"] += pd.Timedelta(minutes=15)
        trace.to_parquet(meter)
        with pytest.raises(ValueError, match="different quarter-hour clock"):
            scored_peak(tmp_path, week)
