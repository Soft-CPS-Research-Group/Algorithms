"""Hybrid action distributions for fixed-input actor–critic comparators."""

import logging

import torch
from torch import nn
from torch.distributions import Beta, Categorical
from torch.nn import functional as F

from algorithms.comparators.hybrid_layout import (
    ELECTRICAL_BOUNDARIES,
    GROUP_WIDTH,
    OUTLOOK_WIDTH,
    PUBLISHED_FAULTS,
    READING_WIDTH,
)


def mlp(in_features, width, output):
    return nn.Sequential(
        nn.Linear(in_features, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, output),
    )


def action_vector(modes, fractions):
    return torch.cat((modes, fractions.unsqueeze(-1)), dim=-1).flatten(-2)


def padded_encoder(inputs, width):
    return nn.Sequential(
        nn.Linear(inputs, width),
        nn.LayerNorm(width),
        nn.GELU(),
        nn.Linear(width, width),
        nn.LayerNorm(width),
        nn.GELU(),
    )


class PaddedSiteEncoder(nn.Module):
    """Pool present equipment within each site, preserving each port's published limits."""

    def __init__(self, layout, width):
        super().__init__()
        self.slots = layout.action_slots
        self.grid_rows = len(ELECTRICAL_BOUNDARIES)
        self.limit_rows = self.grid_rows + layout.group_limits
        self.kinds = [(kind, n) for kind, n in layout.counts.items() if n]
        site_width = READING_WIDTH * len(layout.spec["site"])
        pv_width = 1 + READING_WIDTH * len(layout.spec["pv"])
        port_widths = {
            kind: GROUP_WIDTH + READING_WIDTH * len(layout.spec[kind]) for kind, _ in self.kinds
        }
        # A row ends with the limits matrix, physical envelopes, fault flags and outlook.
        tail_width = self.grid_rows * 96 * 2 + len(PUBLISHED_FAULTS) + OUTLOOK_WIDTH
        self.widths = (
            site_width,
            pv_width,
            *(port_widths[k] * n for k, n in self.kinds),
            self.limit_rows * (5 + self.slots),
            tail_width,
        )
        self.pv = padded_encoder(pv_width, width)
        self.group = nn.Sequential(nn.Linear(6, width), nn.GELU())
        self.ports = nn.ModuleDict(
            {
                k: padded_encoder(port_widths[k] + self.grid_rows + width, width)
                for k, _ in self.kinds
            }
        )
        self.site = padded_encoder(site_width + tail_width + self.grid_rows * 5 + width + 1, width)

    def forward(self, rows):
        common, pv, *ports, limits, tail = rows.split(self.widths, dim=-1)
        count = len(rows)
        matrix = limits.reshape(count, self.limit_rows, 5 + self.slots)
        grid, groups = matrix.split((self.grid_rows, self.limit_rows - self.grid_rows), dim=1)
        # Group rows can reorder along with a slot permutation. Summing their
        # embeddings through the incidence matrix keeps each limit with its ports.
        weights = groups[:, :, 5:]
        sizes = weights.ne(0).sum(-1, keepdim=True).to(rows.dtype)
        embedded = self.group(torch.cat((groups[:, :, :5], sizes), dim=-1))
        shared_limits = weights.transpose(1, 2) @ embedded
        port_limits = torch.cat((grid[:, :, 5:].transpose(1, 2), shared_limits), dim=-1)

        present = pv[:, :1]
        pooled = self.pv(pv) * present
        start = 0
        for (kind, n), block in zip(self.kinds, ports, strict=True):
            block = block.reshape(count, n, -1)
            mask = block[:, :, :1]
            features = torch.cat((block, port_limits[:, start : start + n]), dim=-1)
            pooled = pooled + (self.ports[kind](features) * mask).sum(dim=1)
            present = present + mask.sum(dim=1)
            start += n
        return self.site(
            torch.cat(
                (
                    common,
                    tail,
                    grid[:, :, :5].flatten(1),
                    pooled / present.clamp_min(1),
                    present / (1 + self.slots),
                ),
                dim=-1,
            )
        )


def chosen_bounds(bounds, modes):
    index = modes[..., None, None].expand(*modes.shape, 1, 2)
    return bounds.gather(-2, index).squeeze(-2).unbind(-1)


def sampled_choices(mask, bounds, modes):
    low, high = chosen_bounds(bounds, modes)
    return torch.stack((mask.sum(-1) > 1, high > low), dim=-1)


def scale_fraction(bounds, modes, unit):
    low, high = chosen_bounds(bounds, modes)
    return low + (high - low) * unit


def mixed_distribution(logits, params, mask, bounds, deterministic, given=None, *, score=True):
    masked = logits.masked_fill(~mask, -torch.inf)
    evaluate = deterministic and given is None and not score
    cat = None if evaluate else Categorical(logits=masked)
    if given is not None:
        mode = given[0]
    elif deterministic:
        mode = masked.argmax(-1)
    else:
        mode = cat.sample()
    chosen = params.gather(-2, mode[..., None, None].expand(*mode.shape, 1, 2)).squeeze(-2)
    alpha = F.softplus(chosen[..., 0]) + 1
    beta = F.softplus(chosen[..., 1]) + 1
    if evaluate:
        # Preserve Beta.mean's arithmetic and let the original distributions
        # validate exceptional inputs, including a completely masked slot.
        raw = alpha / (alpha + beta)
        if torch.isfinite(masked.gather(-1, mode[..., None])).all() and torch.isfinite(raw).all():
            return mode, raw, scale_fraction(bounds, mode, raw), None, None
        cat = Categorical(logits=masked)
    distribution = Beta(alpha, beta)
    raw = (
        given[1]
        if given is not None
        else (distribution.mean if deterministic else distribution.sample())
    )
    low, high = chosen_bounds(bounds, mode)
    width = high - low
    log_width = torch.where(width > 0, width, 1.0).log()
    # The likelihoods of the mode and its bounded parameter are distinct PPO
    # factors. Singleton modes and powers are excluded from the actor update.
    scores = torch.stack((cat.log_prob(mode), distribution.log_prob(raw) - log_width), dim=-1)
    entropies = torch.stack((cat.entropy(), distribution.entropy() + log_width), dim=-1)
    sampled = torch.stack((mask.sum(-1) > 1, high > low), dim=-1)
    fractions = low + width * raw
    return mode, raw, fractions, scores.masked_fill(~sampled, 0), entropies.masked_fill(~sampled, 0)


class SiteActorNetwork(nn.Module):
    """Accelerate independent frozen MLPs without moving the learner or its RNG."""

    def __init__(self, settings):
        super().__init__()
        self._use_actor_cuda = getattr(settings, "actor_cuda", False)
        self._cuda_actors = None

    def _actor_outputs(self, actors, rows, deterministic):
        if (
            deterministic
            and self._use_actor_cuda
            and not torch.is_grad_enabled()
            and rows.device.type == "cpu"
            and rows.dtype == torch.float32
            and rows.is_contiguous()
            and not torch.is_autocast_enabled("cpu")
        ):
            try:
                if self._cuda_actors is None:
                    if torch.cuda.is_available():
                        from algorithms.comparators.off_policy_cuda import MatchedActors

                        self._cuda_actors = MatchedActors()
                    else:
                        self._use_actor_cuda = False
                if self._cuda_actors is not None:
                    return self._cuda_actors(actors, rows)
            except (ImportError, OSError, RuntimeError) as error:
                self._cuda_actors = None
                self._use_actor_cuda = False
                logging.getLogger(__name__).warning("Using CPU actors for this learner: %s", error)
        return torch.stack([actor(row) for actor, row in zip(actors, rows, strict=True)])


class OnPolicyNetwork(SiteActorNetwork):
    """Independent local heads, or MAT's causal action decoder over sites."""

    def __init__(self, family, inputs, slots, site_count, settings, *, layout=None):
        super().__init__(settings)
        self.family = family
        self.slots = slots
        width = settings.hidden_size
        if family == "MAT":
            self.embedding = nn.Linear(inputs, width)
            self.previous_action = nn.Linear(slots * 4, width, bias=False)
            self.site_positions = nn.Parameter(torch.zeros(site_count, width))
            layer = nn.TransformerEncoderLayer(
                width, settings.attention_heads, width * 4, dropout=0, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, settings.attention_layers)
            decoder_layer = nn.TransformerDecoderLayer(
                width, settings.attention_heads, width * 4, dropout=0, batch_first=True
            )
            self.decoder = nn.TransformerDecoder(decoder_layer, settings.attention_layers)
            self.head = nn.Linear(width, slots * 9)
            self.state = nn.Linear(inputs, width)
            layer = nn.TransformerEncoderLayer(
                width, settings.attention_heads, width * 4, dropout=0, batch_first=True
            )
            self.central = nn.TransformerEncoder(layer, settings.attention_layers)
            self.value = nn.Linear(width, 1)
        elif family == "PaddedMAPPO":
            self.actor = nn.Sequential(padded_encoder(inputs, width), nn.Linear(width, slots * 9))
            if settings.critic_pooling == "legacy_site":
                self.state = padded_encoder(inputs, width)
            else:
                if layout is None:
                    raise ValueError("The equipment-pooled critic requires the padded inventory")
                self.state = PaddedSiteEncoder(layout, width)
            self.value = nn.Linear(width, 1)
        else:
            self.heads = nn.ModuleList(mlp(inputs, width, slots * 9) for _ in range(site_count))
            self.value = mlp(inputs * site_count, width, site_count)

    def values(self, rows):
        if self.family == "PaddedMAPPO":
            return self.value(self.state(rows).mean(dim=0)).expand(len(rows))
        if self.family == "MAT":
            return self.value(self.central(self.state(rows).unsqueeze(0))).reshape(-1)
        return self.value(rows.flatten())

    def _heads(self, hidden):
        logits, shapes = hidden.reshape(-1, self.slots, 9).split((3, 6), -1)
        return logits, shapes.unflatten(-1, (3, 2))

    def _mat_decode(self, memory, shifted):
        count = len(shifted)
        tokens = self.previous_action(shifted) + self.site_positions[:count]
        mask = torch.ones(count, count, dtype=torch.bool, device=memory.device).triu(1)
        # Each batch item belongs to one acting site. Its decoder can attend
        # to the public proposal prefix and its own encoded observations only.
        return self.decoder(tokens.expand(len(memory), -1, -1), memory, tgt_mask=mask)

    def policy(self, rows, masks, bounds, deterministic=False, given=None, *, score=True):
        if self.family != "MAT":
            outputs = (
                self.actor(rows)
                if self.family == "PaddedMAPPO"
                else self._actor_outputs(self.heads, rows, deterministic and given is None)
            )
            logits, shapes = self._heads(outputs)
            return mixed_distribution(
                logits, shapes, masks, bounds, deterministic, given, score=score
            )

        site_positions = self.site_positions[: len(rows)]
        memory = self.encoder(torch.stack((site_positions, self.embedding(rows)), dim=1))
        if given is not None:
            fractions = scale_fraction(bounds, given[0], given[1])
            sequence = action_vector(F.one_hot(given[0], 3).float(), fractions)
            shifted = torch.cat((torch.zeros_like(sequence[:1]), sequence[:-1]), dim=0)
            decoded = self._mat_decode(memory, shifted)
            positions = torch.arange(len(rows), device=rows.device)
            logits, shapes = self._heads(self.head(decoded[positions, positions]))
            return mixed_distribution(logits, shapes, masks, bounds, deterministic, given)

        shifted = [rows.new_zeros(self.slots * 4)]
        outputs = []
        for i in range(len(rows)):
            decoded = self._mat_decode(memory[i : i + 1], torch.stack(shifted))
            logits, shapes = self._heads(self.head(decoded[0, -1]))
            choice = mixed_distribution(
                logits[0], shapes[0], masks[i], bounds[i], deterministic, score=score
            )
            outputs.append(choice)
            shifted.append(action_vector(F.one_hot(choice[0], 3).float(), choice[2]))
        return tuple(
            torch.stack(parts) if parts[0] is not None else None
            for parts in zip(*outputs, strict=True)
        )
