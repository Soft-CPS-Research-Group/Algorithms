"""Preserve the order and source timing of the 24-hour operating curves."""

import numpy as np
import torch
from torch import nn

from algorithms.ti_marl.runtime.forecasts import BLOCK_SECONDS, HORIZON, policy_forecast_series


class ForecastEncoder(nn.Module):
    legacy_width = 7 * HORIZON + 7
    # Three clocks for each of the three channels, including a partial final quarter.
    timing_width = 3 * 3 * (HORIZON + 1)

    def __init__(self, d_model: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(self.legacy_width + self.timing_width, d_model), nn.Tanh()
        )

    def _expand_legacy_columns(self, tensor):
        weight = self.projection[0].weight
        if tensor.shape == (weight.shape[0], self.legacy_width):
            return torch.nn.functional.pad(tensor, (0, self.timing_width))
        return tensor

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "projection.0.weight"
        if key in state_dict:
            state_dict[key] = self._expand_legacy_columns(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def restore_optimizer_columns(self, optimizer):
        state = optimizer.state.get(self.projection[0].weight, {})
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if key in state:
                state[key] = self._expand_legacy_columns(state[key])

    def forward(self, snapshot, agent_ids):
        reference = self.projection[0].weight
        by_site = {row.site: row for row in getattr(snapshot, "outlooks", ())}
        incentives = getattr(snapshot, "incentives_by_site", {})
        common_incentive = getattr(snapshot, "incentive", ()) or (0.0,) * HORIZON
        if not agent_ids:
            return reference.new_zeros((0, reference.shape[0]))
        rows = []
        tails = []
        available = []
        # An unknown clock is zero. Adding one to every known feature also
        # distinguishes a just-received observation (age zero) from unknown.
        timing = np.zeros((len(agent_ids), 3, HORIZON + 1, 3), dtype=np.float32)
        for i, site in enumerate(agent_ids):
            curve = by_site.get(site)
            incentive = incentives.get(site, common_incentive)
            available.append(curve is not None or any(incentive))
            if curve is None:
                rows.append((*(((0.0,) * HORIZON,) * 6), incentive))
                tails.append((0.0,) * 7)
            else:
                values, quality = policy_forecast_series(curve)
                channels = (*values, *quality)
                rows.append((*[v[:HORIZON] for v in channels], incentive))
                offset = (snapshot.clock_seconds % BLOCK_SECONDS) / BLOCK_SECONDS
                tails.append((*[v[HORIZON] if len(v) > HORIZON else 0.0 for v in channels], offset))
                ids = getattr(curve, "delivery_source_ids", ())
                if ids:
                    lookup = [(0.0, 0.0, 0.0)]
                    for issue, receipt, period in curve.delivery_timings:
                        durations = np.array(
                            [
                                snapshot.clock_seconds - issue,
                                snapshot.clock_seconds - receipt,
                                period,
                            ]
                        )
                        lookup.append(1.0 + np.log1p(durations / BLOCK_SECONDS))
                    slots = np.asarray(ids)
                    timing[i, :, : slots.shape[1], :] = np.asarray(lookup)[slots]
        batch = reference.new_tensor(rows)
        batch[:, 1:3] = torch.log1p(batch[:, 1:3].clamp_min(0))
        tail = reference.new_tensor(tails)
        tail[:, 1:3] = torch.log1p(tail[:, 1:3].clamp_min(0))
        features = torch.cat(
            (batch.flatten(1), tail, reference.new_tensor(timing).flatten(1)), dim=1
        )
        return self.projection(features) * reference.new_tensor(available)[:, None]
