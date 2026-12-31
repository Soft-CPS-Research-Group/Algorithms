"""Preserve the order and source timing of the 24-hour operating curves."""

import numpy as np
import torch
from torch import nn

from algorithms.ti_marl.contracts.models import InterfaceSnapshot
from algorithms.ti_marl.runtime.forecasts import (
    BLOCK_SECONDS,
    ELECTRICAL_BOUNDARIES,
    HORIZON,
    PUBLISHED_FAULTS,
    OperatingSnapshot,
    physical_envelope_features,
    policy_forecast_series,
    site_fault_indicators,
)


class ForecastEncoder(nn.Module):
    # Opt-in during a single update. The rollout owns all source snapshots
    # until both the critic and actor have finished their last replay.
    _replay_inputs = None

    legacy_width = 7 * HORIZON + 7
    # Three clocks for each of the three channels, including a partial final quarter.
    timing_width = 3 * 3 * (HORIZON + 1)

    def __init__(self, d_model: int, *, operating_bounds=False):
        super().__init__()
        self.operating_bounds = operating_bounds
        self.bounds_width = len(ELECTRICAL_BOUNDARIES) * HORIZON * 2 + 8 + len(PUBLISHED_FAULTS) if operating_bounds else 0
        self.projection = nn.Sequential(
            nn.Linear(self.legacy_width + self.timing_width + self.bounds_width, d_model), nn.Tanh()
        )

    def _expand_legacy_columns(self, tensor):
        weight = self.projection[0].weight
        if tensor.ndim == 2 and tensor.shape[0] == weight.shape[0]:
            old_width = tensor.shape[1]
            if old_width == self.legacy_width + self.bounds_width or old_width == self.legacy_width:
                return torch.nn.functional.pad(tensor, (0, weight.shape[1] - old_width))
            if self.bounds_width and old_width == self.legacy_width + self.timing_width:
                # The earlier TI encoder placed timing immediately after the base view.
                return torch.cat((tensor[:, :self.legacy_width], tensor.new_zeros((tensor.shape[0], self.bounds_width)), tensor[:, self.legacy_width:]), dim=1)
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
        if not agent_ids:
            return reference.new_zeros((0, reference.shape[0]))
        cache = self._replay_inputs
        if (
            cache is not None
            and type(self) is ForecastEncoder
            and type(snapshot) in (InterfaceSnapshot, OperatingSnapshot)
            and reference.device.type in ("cpu", "cuda")
            and not torch.is_autocast_enabled(reference.device.type)
            and not torch.is_inference_mode_enabled()
        ):
            key = (
                id(snapshot), tuple(agent_ids), reference.device, reference.dtype,
                self.operating_bounds,
            )
            prepared = cache.get(key)
            if prepared is not None:
                features, mask = prepared
                return self.projection(features) * mask
        else:
            cache = None
        by_site = {row.site: row for row in getattr(snapshot, "outlooks", ())}
        incentives = getattr(snapshot, "incentives_by_site", {})
        common_incentive = getattr(snapshot, "incentive", ()) or (0.0,) * HORIZON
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
        values.append(reference.new_tensor(timing).flatten(1))
        features = torch.cat(values, dim=1)
        projected = self.projection(features)
        mask = reference.new_tensor(available)[:, None]
        if cache is not None:
            # Never retain a projection, a gradient, or a centralised context.
            cache[key] = (features, mask)
        return projected * mask
