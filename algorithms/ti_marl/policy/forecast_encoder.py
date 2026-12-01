"""Preserve the order of the 24-hour operating and incentive curves."""

import numpy as np
import torch
from torch import nn

from algorithms.ti_marl.runtime.forecasts import (
    ELECTRICAL_BOUNDARIES,
    HORIZON,
    PUBLISHED_FAULTS,
    physical_envelope_features,
    site_fault_indicators,
)


class ForecastEncoder(nn.Module):
    def __init__(self, d_model: int, *, operating_bounds=False):
        super().__init__()
        self.operating_bounds = operating_bounds
        width = 7 * HORIZON + 7
        if operating_bounds:
            width += len(ELECTRICAL_BOUNDARIES) * HORIZON * 2 + 8 + len(PUBLISHED_FAULTS)
        self.projection = nn.Sequential(nn.Linear(width, d_model), nn.Tanh())

    def forward(self, snapshot, agent_ids):
        reference = self.projection[0].weight
        by_site = {row.site: row for row in getattr(snapshot, "outlooks", ())}
        incentive = getattr(snapshot, "incentive", ()) or (0.0,) * HORIZON
        if not agent_ids:
            return reference.new_zeros((0, reference.shape[0]))
        rows = []
        tails = []
        available = []
        for site in agent_ids:
            curve = by_site.get(site)
            available.append(curve is not None)
            if curve is None:
                rows.append(((0.0,) * HORIZON,) * 7)
                tails.append((0.0,) * 7)
            else:
                channels = (*curve.values, *curve.quality)
                rows.append((*[v[:HORIZON] for v in channels], incentive))
                offset = (snapshot.clock_seconds % 900) / 900
                tails.append((*[v[HORIZON] if len(v) > HORIZON else 0.0 for v in channels], offset))
        batch = reference.new_tensor(rows)
        # Only compress physical kW channels; preserve prices and offsets.
        batch[:, 1:3] = torch.log1p(batch[:, 1:3].clamp_min(0))
        tail = reference.new_tensor(tails)
        tail[:, 1:3] = torch.log1p(tail[:, 1:3].clamp_min(0))
        values = [batch.flatten(1), tail]
        if self.operating_bounds:
            records = []
            for site in agent_ids:
                curve = by_site.get(site)
                calibration = getattr(curve, "calibration_error_kw", None)
                stamps = (
                    getattr(curve, "issued_at_seconds", None),
                    getattr(curve, "received_at_seconds", None),
                )
                clock = getattr(snapshot, "clock_seconds", 0.0)
                quality = [
                    item
                    for stamp in stamps
                    for item in (
                        np.log1p(max(clock - stamp, 0.0)) if stamp is not None else 0.0,
                        stamp is not None,
                    )
                ]
                quality.extend(
                    item
                    for bound in (calibration or (None, None))
                    for item in (np.arcsinh(bound) if bound is not None else 0.0, bound is not None)
                )
                records.append(
                    np.concatenate(
                        (
                            physical_envelope_features(snapshot, site),
                            quality,
                            site_fault_indicators(snapshot, site),
                        )
                    )
                )
            values.append(reference.new_tensor(np.stack(records)))
        return self.projection(torch.cat(values, dim=1)) * reference.new_tensor(available)[:, None]
