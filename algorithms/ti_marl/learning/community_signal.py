"""Quarter-hour community incentives and their separate, realised return."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from algorithms.ti_marl.runtime.forecasts import BLOCK_SECONDS, HORIZON, SiteOutlook, policy_forecast_series


@dataclass(frozen=True)
class CoordinatorContext:
    agent_ids: tuple[str, ...]
    outlooks: tuple[SiteOutlook, ...]
    clock_seconds: float
    measured_peak_kw: float | None


class ImportPeak:
    """Daily maximum of completed quarter-hour means, calculated from meter energy."""

    def __init__(self):
        self.day = self.block = None
        self.peak = self.kwh = self.covered = 0.0

    def observe(self, start, duration, energy, exported_kwh=0.0, *, day=None):
        if not all(math.isfinite(v) and v >= 0 for v in (energy, exported_kwh)):
            raise ValueError("Community grid import must be non-negative kWh")
        day = math.floor(start / 86400) if day is None else day
        block = math.floor(start / BLOCK_SECONDS)
        if day != self.day:
            self.day, self.peak = day, 0.0
        if block != self.block:
            self.block, self.kwh, self.covered = block, 0.0, 0.0
        if start + duration > (block + 1) * BLOCK_SECONDS + 1e-6:
            raise ValueError("Meter interval crosses an incentive block")
        self.covered += duration
        self.kwh += energy - exported_kwh
        if not math.isclose(self.covered, BLOCK_SECONDS):
            return 0.0
        previous = self.peak
        self.peak = max(previous, self.kwh * 3600 / BLOCK_SECONDS)
        return self.peak - previous


def community_input(snapshot):
    """No household commitments or flexible-load decisions enter the manager."""
    if not snapshot.outlooks:
        raise ValueError("The coordinator requires community forecast inputs")
    admitted_values, admitted_quality = zip(*(policy_forecast_series(row) for row in snapshot.outlooks))
    values = np.asarray(admitted_values, dtype=np.float32)[:, :, :HORIZON]
    quality = np.asarray(admitted_quality)[:, :, :HORIZON]
    known = quality > 0
    # Prices are intensive. Physical loads and solar are extensive.
    price = (values[:, 0] * known[:, 0]).sum(0) / known[:, 0].sum(0).clip(1)
    net_load = np.log1p(np.maximum((values[:, 1] * known[:, 1]).sum(0), 0))
    solar = np.log1p(np.maximum((values[:, 2] * known[:, 2]).sum(0), 0))
    angle = 2 * math.pi * (snapshot.clock_seconds % 86400) / 86400
    coverage = known.mean(0).reshape(-1)
    return np.concatenate(
        (
            price,
            net_load,
            solar,
            coverage,
            [math.log1p(snapshot.measured_peak_kw or 0), math.sin(angle), math.cos(angle)],
        )
    ).astype(np.float32)


class CommunityPolicy(nn.Module):
    def __init__(self, knots, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(6 * HORIZON + 3, width), nn.Tanh())
        self.location = nn.Linear(width, knots)
        self.log_scale = nn.Parameter(torch.full((knots,), -0.7))
        self.value = nn.Linear(width, 1)

    def forward(self, x):
        latent = self.encode(x)
        return Normal(self.location(latent), self.log_scale.clamp(-4, 1).exp()), self.value(
            latent
        ).squeeze(-1)


def site_forecast_inputs(snapshot, sites):
    """Keep the authorised demand and PV forecast of each active site."""
    by_site = {row.site: row for row in snapshot.outlooks}
    values = np.zeros((len(sites), 3, HORIZON), dtype=np.float32)
    known = np.zeros_like(values)
    for index, site in enumerate(sites):
        if site in by_site:
            admitted_values, admitted_quality = policy_forecast_series(by_site[site])
            available = np.asarray([channel[:HORIZON] for channel in admitted_quality]) > 0
            measured = np.asarray([channel[:HORIZON] for channel in admitted_values])
            values[index] = np.where(available, measured, 0)
            known[index] = available
    tariff_coverage = known[:, 0].sum(axis=0)
    values[:, 0] = values[:, 0].sum(axis=0) / tariff_coverage.clip(1)
    known[:, 0] = tariff_coverage > 0
    values[:, 1:] = np.log1p(values[:, 1:].clip(min=0))
    return np.concatenate((values, known), axis=1).reshape(len(sites), -1)


class PerSiteCommunityPolicy(nn.Module):
    def __init__(self, width, *, common=False):
        super().__init__()
        self.common = common
        self.encode = nn.Sequential(nn.Linear(6 * HORIZON, width), nn.Tanh())
        self.attention = nn.MultiheadAttention(width, 1, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.location = nn.Linear(width, HORIZON)
        self.log_scale = nn.Parameter(torch.full((HORIZON,), -0.7))
        self.value = nn.Linear(width, 1)

    def forward(self, x):
        entities = self.encode(x).unsqueeze(0)
        context, _ = self.attention(entities, entities, entities, need_weights=False)
        latent = self.norm(entities + context).squeeze(0)
        pooled = latent.mean(dim=0)
        distribution = Normal(
            self.location(pooled if self.common else latent), self.log_scale.clamp(-4, 1).exp()
        )
        value = self.value(pooled).squeeze(-1)
        return distribution, value


@dataclass
class BlockDecision:
    inputs: np.ndarray
    raw: np.ndarray
    old_log_prob: np.ndarray
    reward: float = 0.0
    duration: float = 0.0


class CommunitySignal(nn.Module):
    def __init__(self, config, width, device, seed, gamma, timebase_seconds=3600.0):
        super().__init__()
        self.kind = config["signal"]
        self.per_site = self.kind == "learned_per_site"
        self.matched = self.per_site or self.kind == "learned_common"
        self.phase = config["training_phase"]
        self.bound = config["max_adjustment_eur_kwh"]
        self.peak_weight = config["peak_weight_per_kw"]
        self.knots = HORIZON if self.matched else config["curve_knots"]
        self.ppo_epochs = config.get("ppo_epochs", 4)
        self.clip_eps = config.get("clip_eps", 0.2)
        self.gamma = gamma
        self.timebase_seconds = timebase_seconds
        self.rng = np.random.default_rng(seed)
        self.network = (
            PerSiteCommunityPolicy(width, common=not self.per_site)
            if self.matched else CommunityPolicy(self.knots, width)
        ).to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config["learning_rate"])
        self.reset()

    def reset(self):
        self.peak = ImportPeak()
        self.block = None
        self.curve = ()
        self.site_curves = {}
        self.decisions = []

    @torch.no_grad()
    def _sample(self, inputs, training):
        device = self.network.location.weight.device
        distribution, _ = self.network(torch.as_tensor(inputs, device=device))
        if self.phase != "coordinator" or not training:
            return distribution.mean.cpu().numpy()
        raw = distribution.sample()
        old_log_prob = distribution.log_prob(raw).sum(dim=-1).cpu().numpy()
        self.decisions.append(BlockDecision(inputs, raw.cpu().numpy(), old_log_prob))
        return self.decisions[-1].raw

    def curves_for(self, snapshot, training):
        sites = tuple(sorted(snapshot.agent_ids))
        if not sites:
            return {}
        if not self.matched:
            return dict.fromkeys(sites, self.curve_for(snapshot, training))
        block = math.floor(snapshot.clock_seconds / BLOCK_SECONDS)
        if block == self.block:
            return {site: self.site_curves[site] for site in sites if site in self.site_curves}
        shape = (len(sites), HORIZON) if self.per_site else (HORIZON,)
        if self.phase == "local" and training:
            raw = self.rng.normal(size=shape)
        elif self.phase == "local":
            raw = np.zeros(shape)
        else:
            raw = self._sample(site_forecast_inputs(snapshot, sites), training)
        curves = self.bound * np.tanh(raw)
        self.site_curves = (
            {site: tuple(map(float, curve)) for site, curve in zip(sites, curves, strict=True)}
            if self.per_site else dict.fromkeys(sites, tuple(map(float, curves)))
        )
        self.block = block
        return self.site_curves

    @torch.no_grad()
    def value_for(self, snapshot):
        sites = tuple(sorted(snapshot.agent_ids))
        if not sites:
            return 0.0
        inputs = site_forecast_inputs(snapshot, sites) if self.matched else community_input(snapshot)
        device = self.network.location.weight.device
        return float(self.network(torch.as_tensor(inputs, device=device))[1])

    def curve_for(self, snapshot, training):
        if self.matched:
            curves = self.curves_for(snapshot, training)
            return next(iter(curves.values()), ())
        block = math.floor(snapshot.clock_seconds / BLOCK_SECONDS)
        if block == self.block:
            return self.curve
        x = community_input(snapshot)
        if self.kind == "neutral":
            curve = np.zeros(HORIZON)
        elif self.kind == "rule":
            net = np.expm1(x[HORIZON : 2 * HORIZON]) - np.expm1(x[2 * HORIZON : 3 * HORIZON])
            centered = net - np.median(net)
            curve = self.bound * centered / max(1.0, float(np.max(np.abs(centered))))
        else:
            if self.phase == "local" and training:
                # Vary the signal independently of the tariff so the leaf can
                # learn its separate effect. Only the real bill is settled.
                raw = self.rng.normal(size=self.knots)
            else:
                raw = self._sample(x, training)
            curve = self.bound * np.interp(
                np.arange(HORIZON), np.linspace(0, HORIZON - 1, self.knots), np.tanh(raw)
            )
        self.block = block
        self.curve = tuple(float(v) for v in curve)
        return self.curve

    def observe_reward(self, reward, seconds):
        if self.decisions:
            record = self.decisions[-1]
            record.reward += self.gamma ** (record.duration / self.timebase_seconds) * reward
            record.duration += seconds

    def finish(self, bootstrap=0.0):
        """Fit the coordinator with PPO on its recorded quarter-hour decisions."""
        if not self.decisions:
            return {}
        decisions, self.decisions = self.decisions, []
        returns = []
        value = float(bootstrap)
        for step in reversed(decisions):
            value = step.reward + self.gamma ** (step.duration / self.timebase_seconds) * value
            returns.append(value)
        device = self.network.location.weight.device
        observations = [torch.as_tensor(d.inputs, device=device) for d in decisions]
        actions = [torch.as_tensor(d.raw, device=device) for d in decisions]
        old_log_probs = [torch.as_tensor(d.old_log_prob, device=device) for d in decisions]
        targets = torch.tensor(returns[::-1], device=device, dtype=torch.float32)
        with torch.no_grad():
            advantages = targets - torch.stack([self.network(x)[1] for x in observations])
        for _ in range(self.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            actor_loss, critic_loss = 0.0, 0.0
            for x, raw, old, target, advantage in zip(
                observations, actions, old_log_probs, targets, advantages, strict=True
            ):
                distribution, value = self.network(x)
                ratio = (distribution.log_prob(raw).sum(-1) - old).exp()
                clipped = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
                policy = -torch.minimum(ratio * advantage, clipped * advantage).mean()
                regression = torch.nn.functional.smooth_l1_loss(value, target)
                ((policy + regression) / len(decisions)).backward()
                actor_loss += float(policy.detach()) / len(decisions)
                critic_loss += float(regression.detach()) / len(decisions)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
        return {
            "TI_MARL/manager_blocks": len(decisions),
            "TI_MARL/manager_policy_loss": actor_loss,
            "TI_MARL/manager_value_loss": critic_loss,
        }
