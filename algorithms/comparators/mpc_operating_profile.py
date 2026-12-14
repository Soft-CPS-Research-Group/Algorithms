"""Frozen site profiles for the previous-day local MPC."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

CURVES = ("import_reserve_kw", "export_reserve_kw", "import_budget_kw")
SEASONS = ("winter", "spring", "summer", "autumn")
SLOTS_PER_DAY = 96


def season_index(month):
    return (month % 12) // 3


class OperatingProfiles:
    def __init__(self, path, origin):
        payload = json.loads(Path(path).read_text())
        if payload["schema"] != "local-mpc-operating-profile-v1":
            raise ValueError("Unsupported MPC operating profile")
        self.origin = origin
        self.calibration_end = pd.Timestamp(payload["calibration_end_utc"])
        if self.calibration_end.tzinfo is None:
            raise ValueError("MPC calibration cutoff requires a timezone")
        self.reserve_penalty = float(payload["reserve_penalty_eur_per_kwh"])
        self.peak_penalty = float(payload["peak_penalty_eur_per_kwh"])
        self.peak_bands = tuple(float(x) for x in payload["import_excess_bands_kw"])
        if not all(math.isfinite(x) and x > 0 for x in (self.reserve_penalty, self.peak_penalty)):
            raise ValueError("An MPC profile requires positive finite penalty coefficients")
        if (
            not self.peak_bands
            or self.peak_bands[0] != 0.0
            or any(
                not math.isfinite(b) or a >= b for a, b in zip(self.peak_bands, self.peak_bands[1:])
            )
        ):
            raise ValueError("MPC peak bands must start at zero and increase")
        self.sites = {}
        for site, seasons in payload["sites"].items():
            values = np.asarray([[seasons[s][key] for key in CURVES] for s in SEASONS], dtype=float)
            if values.shape != (4, len(CURVES), SLOTS_PER_DAY) or (
                np.any(~np.isfinite(values)) or np.any(values < 0)
            ):
                raise ValueError(f"{site}: invalid seasonal MPC curves")
            self.sites[site] = values

    def curves(self, site, start, size):
        first = self.origin + pd.Timedelta(minutes=15 * start)
        if first < self.calibration_end:
            raise ValueError("MPC decision precedes the frozen calibration cutoff")
        times = pd.date_range(first, periods=size, freq="15min")
        seasons = season_index(times.month.to_numpy())
        slots = times.hour.to_numpy() * 4 + times.minute.to_numpy() // 15
        return self.sites[site][seasons, :, slots].T
