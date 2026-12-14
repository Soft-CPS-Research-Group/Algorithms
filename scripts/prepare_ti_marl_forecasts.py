"""Reproduce a causal 24-hour Predictor feed for short Core-30 experiments.

Each record covers 96 physical quarter-hours. Load and absolute PV use the
previous day's observations or a ridge model fitted to earlier meter readings.
Prices use declared, publication-aware tariff columns or persistence from
observed prices. Every delivery records whether its price was already published.
"""

import argparse
from pathlib import Path

from algorithms.forecasting.reference_archive import (
    FIRST_FIT_ISSUE,
    LEAD_GROUPS,
    SLOTS_PER_DAY,
    MeterForecaster,
    historical_passive_export,
    new_archive,
    prepare,
    programme_meter_limits,
    programme_meter_record,
)
from algorithms.forecasting.weather_pv import HISTORY, SOLAR_LEADS, WEATHER_COLUMNS, WeatherPV

__all__ = [
    "FIRST_FIT_ISSUE",
    "HISTORY",
    "LEAD_GROUPS",
    "SLOTS_PER_DAY",
    "SOLAR_LEADS",
    "WEATHER_COLUMNS",
    "MeterForecaster",
    "WeatherPV",
    "historical_passive_export",
    "new_archive",
    "prepare",
    "programme_meter_limits",
    "programme_meter_record",
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schema", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--first", type=int, required=True, help="First issue time, in native steps"
    )
    parser.add_argument("--last", type=int, required=True, help="Last issue time, inclusive")
    parser.add_argument(
        "--calibration-end", type=int, help="Exclusive end of the frozen preparation window"
    )
    parser.add_argument(
        "--meter-fit-end",
        type=int,
        help="Use a fitted passive demand and solar forecast. Excludes this native step and later labels.",
    )
    parser.add_argument(
        "--weather-fit-end",
        type=int,
        help="Use live base demand for one quarter and issued weather for three hours. "
        "Solar model labels end strictly before this native step.",
    )
    parser.add_argument(
        "--passive-export-history",
        action="store_true",
        help="Include a separate same-quarter passive export estimate for the supervisor.",
    )
    parser.add_argument(
        "--programme-meter-history",
        action="store_true",
        help="Include prevalidated passive flow estimates for appliance-only sites.",
    )
    parser.add_argument(
        "--history-schema",
        type=Path,
        help="Preceding meter and issued-tariff release on the same UTC grid",
    )
    parser.add_argument(
        "--frozen-calibration",
        type=Path,
        help="Per-site JSON with calibration_error_kw and timezone-aware calibration_end_utc",
    )
    parser.add_argument(
        "--published-release",
        type=Path,
        help="Delivered Predictor JSONL with its supplier's .publication.json manifest",
    )
    parser.add_argument(
        "--development-meters",
        type=Path,
        help="Parquet of site-received meter history, including missing readings",
    )
    options = parser.parse_args()
    prepare(
        options.schema,
        options.output,
        options.first,
        options.last,
        options.calibration_end,
        meter_fit_end=options.meter_fit_end,
        weather_fit_end=options.weather_fit_end,
        passive_export_history=options.passive_export_history,
        programme_meter_history=options.programme_meter_history,
        history_schema=options.history_schema,
        frozen_calibration=options.frozen_calibration,
        published_release=options.published_release,
        development_meters=options.development_meters,
    )
