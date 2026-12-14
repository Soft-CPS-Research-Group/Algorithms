"""Fit the nominal study's local MPC reserves and import budgets on preparation data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.comparators.mpc_data import calendar_origin
from algorithms.comparators.mpc_operating_profile import (
    CURVES,
    SEASONS,
    SLOTS_PER_DAY,
    season_index,
)
from algorithms.forecasting.local_mpc_archive import read_history
from algorithms.oracles.citylearn_total_energy import _dataset_root

CALIBRATION_END = pd.Timestamp("2025-01-01T00:00:00Z")


def flexible_power(profile, origin, eligible):
    """Spread each fully eligible EV energy request over its connected intervals."""
    if pd.Timestamp(profile["first_day"], tz="UTC") != origin:
        raise ValueError("Calibration and EV arrival histories have different origins")
    changes = np.zeros(eligible.size + 1)
    declared_days = set(profile["training_days"])
    for start, end, energy, limit in profile["sessions"]:
        if (
            0 <= start < end <= eligible.size
            and start // SLOTS_PER_DAY in declared_days
            and eligible[start:end].all()
        ):
            kw = min(limit, energy * 4 / (end - start))
            changes[start] += kw
            changes[end] -= kw
    return np.maximum(0.0, np.cumsum(changes[:-1]))


def fit(history_path, cohort_path, split_path, arrivals_path, output_path, *, as_of=None):
    history = json.loads(history_path.read_text())
    cohort = json.loads(cohort_path.read_text())
    segments = json.loads(split_path.read_text())["training_eligible_segments"]
    arrivals = json.loads(arrivals_path.read_text())
    root = _dataset_root(history_path, history)
    origin = calendar_origin(history, root)
    cutoff = CALIBRATION_END if as_of is None else pd.Timestamp(as_of)
    if cutoff.tzinfo is None or not origin < cutoff <= CALIBRATION_END:
        raise ValueError("Calibration cutoff must be a UTC date in the preparation period")
    clock = pd.date_range(origin, cutoff, freq="15min", inclusive="left")
    steps = len(clock)
    admissible = np.zeros(steps, dtype=bool)
    for segment in segments:
        start, stop = segment["step_window"]
        if start >= steps and as_of is not None:
            continue
        if not 0 <= start < min(stop, steps) or (as_of is None and stop > steps) or (
            clock[start] != pd.Timestamp(segment["start_utc"])
        ):
            raise ValueError("Expected the frozen 2023–2024 preparation partition")
        admissible[start:min(stop, steps)] = True
    lag_admissible = np.roll(admissible, SLOTS_PER_DAY)
    lag_admissible[:SLOTS_PER_DAY] = False
    if origin != origin.normalize() or cutoff != cutoff.normalize() or steps % SLOTS_PER_DAY:
        raise ValueError("Calibration requires complete UTC days")
    day_month = clock.month.to_numpy()[::SLOTS_PER_DAY]
    day_eligible = admissible.reshape(-1, SLOTS_PER_DAY).all(axis=1)
    day_lag_eligible = lag_admissible.reshape(-1, SLOTS_PER_DAY).all(axis=1)
    cells = {
        season: (day_eligible & (season_index(day_month) == i))
        for i, season in enumerate(SEASONS)
    }
    profile_days = cells if as_of is None else {
        season: mask if (mask & day_lag_eligible).any() else day_eligible
        for season, mask in cells.items()
    }
    if not (day_eligible & day_lag_eligible).any():
        raise ValueError("Calibration requires at least one pair of complete eligible days")

    sites = {}
    for site, definition in cohort["buildings"].items():
        if not definition.get("include", True):
            continue
        load, pv, _ = read_history(history, root, site, False, 0, steps).T
        net = (load - pv).reshape(-1, SLOTS_PER_DAY)
        residual = net - np.roll(net, 1, axis=0)
        ev = flexible_power(arrivals[site], origin, admissible).reshape(net.shape)
        profiles = {}
        for season, eligible in profile_days.items():
            residuals = residual[eligible & day_lag_eligible]
            imports = np.maximum(0.0, np.quantile(residuals, 0.90, axis=0))
            exports = np.maximum(0.0, -np.quantile(residuals, 0.10, axis=0))
            passive = np.maximum(0.0, np.quantile(net[eligible], 0.80, axis=0))
            flex = ev[eligible]
            # The seasonal component leaves room for irregular charging; the
            # clock component favours the times when vehicles are usually present.
            budget = passive + 0.6 * flex.mean(axis=0) + 0.4 * np.quantile(flex, 0.90) + 0.15
            profiles[season] = {
                key: value.round(5).tolist()
                for key, value in zip(CURVES, (imports, exports, budget))
            }
        sites[site] = profiles
    output_path.write_text(json.dumps({
        "schema": "local-mpc-operating-profile-v1",
        "calibration_end_utc": cutoff.isoformat(),
        "eligible_days": {s: int(mask.sum()) for s, mask in profile_days.items()},
        "eligible_residual_days": {s: int((mask & day_lag_eligible).sum()) for s, mask in profile_days.items()},
        "reserve_penalty_eur_per_kwh": 0.12,
        "peak_penalty_eur_per_kwh": 0.85,
        "import_excess_bands_kw": [0.0, 2.0, 5.0],
        "sites": sites,
    }, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("history_schema", "cohort_schema", "temporal_windows", "ev_arrivals", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--as-of", help="Calibrate on eligible complete days strictly before this UTC block")
    args = parser.parse_args()
    fit(args.history_schema, args.cohort_schema, args.temporal_windows, args.ev_arrivals, args.output, as_of=args.as_of)
