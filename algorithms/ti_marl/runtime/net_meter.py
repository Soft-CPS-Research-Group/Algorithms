"""Causal calibration of signed passive grid flow, by site and forecast lead."""

import numpy as np


class NetMeterBounds:
    """Check yesterday's forecasts against completed quarters before publishing a bound."""

    leads = np.arange(1, 13)
    day = 96

    def __init__(self):
        shape = (len(self.leads) + 2, len(self.leads))
        self.origins = np.full(shape[0], -1, dtype=int)
        self.predicted = np.full(shape, np.nan)
        self.published = np.full((2, *shape), np.nan)
        self.max_error = np.zeros((2, shape[1]))
        self.pairs = np.zeros(shape[1], dtype=int)
        self.confirmed = np.zeros((2, shape[1]), dtype=int)
        self.checked = np.zeros(2, dtype=int)
        self.misses = np.zeros(2, dtype=int)
        self.programme_curves = None
        self.programme_misses = np.zeros((2, self.day))
        self.last = None
        self.bounds = ()

    def programme_bounds(self, block, measured_export, floor):
        """Use only the site's prior training bounds and completed meter quarters."""
        if measured_export is not None and np.isfinite(measured_export):
            slot = (block - 1) % self.day
            error = np.array([-measured_export, measured_export]) - self.programme_curves[:, slot]
            self.programme_misses[:, slot] = np.maximum(self.programme_misses[:, slot], error)
        slots = (block + np.arange(1, self.day)) % self.day
        bounds = self.programme_curves + 1.1 * self.programme_misses + floor
        return tuple(map(tuple, bounds[:, slots]))

    def update(self, block, measured_export, forecast_import, floor):
        if block == self.last:
            return self.bounds
        if self.last != block - 1:
            self.pairs.fill(0)
            self.confirmed.fill(0)
        self.last = block
        origins = block - 1 - self.leads
        slots = origins % len(self.origins)
        columns = self.leads - 1
        prior = self.predicted[slots, columns]
        valid = (origins >= 0) & (self.origins[slots] == origins) & np.isfinite(prior)
        # Assess each published bound exactly as issued, before updating its margin.
        if measured_export is None or not np.isfinite(measured_export):
            valid.fill(False)
        else:
            actual = np.array([-measured_export, measured_export])[:, None]
            published = self.published[:, slots, columns]
            check = valid & np.isfinite(published)
            self.checked += check.sum(axis=1)
            self.misses += (check & (actual > published + 1e-6)).sum(axis=1)
            residual = actual - np.stack((prior, -prior))
            passed = (self.pairs >= self.day) & valid & (residual <= 1.1 * self.max_error + floor + 1e-6)
            self.confirmed = np.where(passed, self.confirmed + 1, 0)
            self.max_error[:, valid] = np.maximum(self.max_error[:, valid], residual[:, valid])
        if not valid.all():
            self.confirmed[:, ~valid] = 0
        self.pairs = np.where(valid, self.pairs + 1, 0)
        i = block % len(self.origins)
        self.origins[i] = block
        self.predicted[i] = forecast_import
        series = np.stack((forecast_import, -forecast_import))
        eligible = (self.confirmed >= self.day) & np.isfinite(series)
        offered = np.where(eligible, np.maximum(0.0, series + 1.1 * self.max_error + floor), np.nan)
        self.published[:, i] = offered
        self.bounds = tuple(
            tuple(float(v) if np.isfinite(v) else None for v in row) for row in offered
        )
        return self.bounds
