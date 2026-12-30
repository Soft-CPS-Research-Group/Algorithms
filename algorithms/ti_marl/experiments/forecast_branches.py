"""Experimental V5 actor view of causal forecasts, with tied projection weights.

Install on both collection and replay/evaluation. This changes the policy function
but deliberately adds no keys to the parent actor or Adam state. Record the arm
outside the state dict. The critic, physical reservation and raw snapshot stay
untouched. No future meter readings or batch statistics enter the contrasts.
"""

from __future__ import annotations

from math import log

import torch
from torch import Tensor, nn

from algorithms.ti_marl.policy.forecast_encoder import ForecastEncoder
from algorithms.ti_marl.policy.joint import JointActor
from algorithms.ti_marl.runtime.forecasts import ESTIMATED, HORIZON, PERSISTENCE, PUBLISHED

# Fixed physical units, independent of the dates, sites and length of a run.
_PRICE_UNIT = 0.10  # EUR/kWh
_LOG_KW_UNIT = log(2.0)  # log1p(1 kW), applied to the two already logged channels
_END = 7 * HORIZON  # 3 curves, 3 quality flags and the incentive


def _split(packed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Recover the six policy channels in order, including the optional last slot."""
    blocks = packed[:, :_END].reshape(-1, 7, HORIZON)
    tail = packed[:, _END : _END + 6]
    series = torch.cat((blocks[:, :6], tail.unsqueeze(-1)), dim=-1)
    values, flags = series.chunk(2, dim=1)
    valid = (flags == ESTIMATED) | (flags == PUBLISHED) | (flags == PERSISTENCE)
    return values.masked_fill(~valid, 0), flags.masked_fill(~valid, 0), valid


def _views(packed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Keep the original input and expose bounded-quality levels and changes vs now."""
    values, flags, valid = _split(packed)
    # ForecastEncoder uses the policy-authorised values and delivery clocks. Mask
    # unavailable cells in both paths, including any associated clock metadata.
    clean = packed.clone()
    channels = torch.cat((values, flags), dim=1)
    clean[:, : 6 * HORIZON] = channels[:, :, :HORIZON].flatten(1)
    clean[:, _END : _END + 6] = channels[:, :, -1]
    timing = packed[:, -ForecastEncoder.timing_width :].reshape(-1, 3, HORIZON + 1, 3)
    clean[:, -ForecastEncoder.timing_width :] = timing.masked_fill(~valid.unsqueeze(-1), 0).flatten(
        1
    )

    price = torch.asinh(values[:, :1] / _PRICE_UNIT)
    power = values[:, 1:] / _LOG_KW_UNIT
    level = torch.cat((price, power), dim=1)
    # A missing current slot cannot be treated as a measured zero. Later valid
    # leads still participate in the level path. Each site has its own anchor.
    contrast = (level - level[:, :, :1]).masked_fill(~(valid & valid[:, :, :1]), 0)
    quality = flags / float(PERSISTENCE)
    return clean, torch.cat((level, quality), dim=-1), contrast


class _ForecastBranches(nn.Sequential):
    """Reuse the original six sets of columns for separate nonlinear residuals."""

    def forward(self, packed: Tensor) -> Tensor:
        clean, levels, contrasts = _views(packed)
        original = super().forward(clean)
        weight = self[0].weight
        # The six extra leads in the legacy tail precede the clock offset.
        ordered = torch.cat(
            (
                weight[:, : 6 * HORIZON].reshape(weight.shape[0], 6, HORIZON),
                weight[:, _END : _END + 6].unsqueeze(-1),
            ),
            dim=-1,
        )
        signal, quality = ordered.permute(1, 2, 0).chunk(2)
        # One projection per channel, preserving the learned lead order. No
        # branch uses the bias twice. The additional output has magnitude <= 1.
        levels_out = torch.bmm(levels.transpose(0, 1), torch.cat((signal, quality), dim=1))
        changes_out = torch.bmm(contrasts.transpose(0, 1), signal)
        return original + 0.5 * (levels_out.tanh() + changes_out.tanh()).mean(dim=0)


def install_forecast_branches(actor: JointActor) -> JointActor:
    """Enable this experiment in-place without replacing any parameter object."""
    if not isinstance(actor, JointActor) or actor.variant != "V5-Choice-Critic":
        raise ValueError("Forecast branches require the V5 joint actor")
    encoder = actor.forecasts
    if not isinstance(encoder, ForecastEncoder) or not encoder.operating_bounds:
        raise ValueError("Expected the V5 forecast encoder with operating bounds")
    projection = encoder.projection
    if isinstance(projection, _ForecastBranches):
        return actor
    if (
        type(projection) is not nn.Sequential
        or len(projection) != 2
        or not isinstance(projection[0], nn.Linear)
        or not isinstance(projection[1], nn.Tanh)
        or projection[0].in_features
        != encoder.legacy_width + encoder.bounds_width + encoder.timing_width
    ):
        raise ValueError("Unexpected V5 forecast projection")
    encoder.projection = _ForecastBranches(*projection).train(projection.training)
    return actor
