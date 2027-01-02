"""MADDPG and MATD3 over mixed actions with unreconciled joint replay."""

import logging
import random
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from algorithms.comparators.hybrid_networks import action_vector, mlp


def _fractions(one_hot, parameters, bounds):
    parameters = (1 + parameters) / 2
    mapped = bounds[..., 0] + (bounds[..., 1] - bounds[..., 0]) * parameters
    return (one_hot * mapped).sum(-1)


class UniformJointReplay:
    """Store numerical transitions separately from the learner's neural modules."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = []
        self.next_index = 0

    def __len__(self):
        return len(self.entries)

    def append(self, transition):
        if len(self.entries) < self.capacity:
            self.entries.append(transition)
        else:
            self.entries[self.next_index] = transition
        self.next_index = (self.next_index + 1) % self.capacity

    def sample(self, size):
        return random.sample(self.entries, size)


class OffPolicyLearner(nn.Module):
    def __init__(self, family, input_size, slots, sites, settings):
        super().__init__()
        self.settings = settings
        self.slots = slots
        self.twin = family == "ThesisMATD3"
        self.actors = nn.ModuleList(mlp(input_size, settings.hidden_size, slots * 6) for _ in sites)
        self.critics = nn.ModuleList(
            nn.ModuleList(
                mlp(len(sites) * (input_size + slots * 4), settings.hidden_size, 1)
                for _ in range(1 + self.twin)
            )
            for _ in sites
        )
        self.target_actors = deepcopy(self.actors).requires_grad_(False)
        self.target_critics = deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizers = [
            torch.optim.Adam(a.parameters(), lr=settings.actor_lr) for a in self.actors
        ]
        self.critic_optimizers = [
            torch.optim.Adam(c.parameters(), lr=settings.critic_lr) for c in self.critics
        ]
        self.replay = UniformJointReplay(settings.replay_capacity)
        self.updates = 0
        self._use_actor_cuda = getattr(settings, "actor_cuda", False)
        self._cuda_actors = None

    def _actor_outputs(self, rows, deterministic):
        # Leave exploratory decisions, mixed precision and already resident
        # CUDA models on their original path. Only cache frozen CPU actors.
        if (
            deterministic
            and self._use_actor_cuda
            and rows.device.type == "cpu"
            and rows.dtype == torch.float32
            and not torch.is_autocast_enabled("cpu")
        ):
            try:
                if self._cuda_actors is None:
                    from algorithms.comparators.off_policy_cuda import MatchedActors

                    self._cuda_actors = MatchedActors()
                return self._cuda_actors(self.actors, rows)
            except (ImportError, OSError, RuntimeError) as error:
                self._cuda_actors = None
                self._use_actor_cuda = False
                logging.getLogger(__name__).warning("Using CPU actors for this learner: %s", error)
        return torch.stack([actor(row) for actor, row in zip(self.actors, rows, strict=True)])

    def _policy(self, actor, state, mask, bounds, *, draw_mode=False, noise=0.0, clip=0.0):
        logits, magnitude = actor(state).unflatten(-1, (self.slots, 6)).split(3, -1)
        logits = logits.masked_fill(~mask, -torch.inf)
        if draw_mode:
            one_hot = F.gumbel_softmax(logits, tau=1.0, hard=True)
        else:
            one_hot = F.one_hot(logits.argmax(-1), 3).to(magnitude)
        parameters = magnitude.tanh()
        if noise:
            parameters = (
                parameters + (noise * torch.randn_like(parameters)).clamp(-clip, clip)
            ).clamp(-1, 1)
        return one_hot, _fractions(one_hot, parameters, bounds)

    @torch.no_grad()
    def propose(self, rows, masks, bounds, deterministic, warmup):
        warmup = warmup and not deterministic
        if warmup:
            # The actors are deterministic MLPs. Neither head contributes during warm-up.
            dtype = rows.dtype
            if torch.is_autocast_enabled(rows.device.type) and dtype != torch.float64:
                dtype = torch.get_autocast_dtype(rows.device.type)
            logits = rows.new_zeros(masks.shape, dtype=dtype)
        else:
            # Keep each actor's original matrix-vector products. Only batch the
            # independent action transforms after the site-specific networks.
            outputs = self._actor_outputs(rows, deterministic)
            logits, magnitude = outputs.unflatten(-1, (self.slots, 6)).split(3, -1)
            parameters = magnitude.tanh()
        logits = logits.masked_fill(~masks, -torch.inf)
        if deterministic:
            modes = logits.argmax(-1)
            one_hot = F.one_hot(modes, 3).to(logits)
        else:
            # Gumbel and magnitude draws must alternate in site order and keep
            # their original shapes to reproduce the next RNG state as well.
            choices, draws = [], []
            noise = self.settings.exploration_std
            for site_logits in logits:
                choices.append(F.gumbel_softmax(site_logits, tau=1.0, hard=True))
                if warmup:
                    draws.append(torch.empty_like(site_logits).uniform_(-1, 1))
                elif noise:
                    draws.append(torch.randn_like(site_logits))
            one_hot = torch.stack(choices)
            modes = one_hot.argmax(-1)
            if warmup:
                parameters = torch.stack(draws)
            elif noise:
                clip = self.settings.exploration_clip
                parameters = (parameters + (noise * torch.stack(draws)).clamp(-clip, clip)).clamp(
                    -1, 1
                )
        fractions = _fractions(one_hot, parameters, bounds)
        return modes, fractions, action_vector(one_hot, fractions)

    @staticmethod
    def _critic_input(state, actions):
        return torch.cat((state.flatten(1), actions.flatten(1)), dim=-1)

    def remember(self, transition):
        self.replay.append(transition)

    def train_step(self, gamma):
        settings = self.settings
        if len(self.replay) < settings.replay_batch_size:
            return
        batch = self.replay.sample(settings.replay_batch_size)
        rows, actions, rewards, masks_now, bounds_now, next_rows, masks, bounds, terminal = (
            torch.stack(items) for items in zip(*batch, strict=True)
        )
        with torch.no_grad():
            target_actions = torch.stack(
                [
                    action_vector(
                        *self._policy(
                            actor,
                            next_rows[:, i],
                            masks[:, i],
                            bounds[:, i],
                            noise=settings.target_std if self.twin else 0.0,
                            clip=settings.target_clip if self.twin else 0.0,
                        )
                    )
                    for i, actor in enumerate(self.target_actors)
                ],
                1,
            )
            target_input = self._critic_input(next_rows, target_actions)
        inputs = self._critic_input(rows, actions)
        for networks, targets, optimizer in zip(
            self.critics, self.target_critics, self.critic_optimizers, strict=True
        ):
            with torch.no_grad():
                future = torch.stack([net(target_input).squeeze(-1) for net in targets]).amin(0)
                desired = rewards + gamma * (~terminal).float() * future
            loss = torch.stack(
                [F.mse_loss(net(inputs).squeeze(-1), desired) for net in networks]
            ).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        self.updates += 1
        if self.twin and self.updates % 2:
            return
        # Each site differentiates its own action. Others retain the original
        # joint replay proposals, as in the centralised MADDPG update.
        for i, (actor, networks, optimizer) in enumerate(
            zip(self.actors, self.critics, self.actor_optimizers, strict=True)
        ):
            proposal = action_vector(
                *self._policy(actor, rows[:, i], masks_now[:, i], bounds_now[:, i], draw_mode=True)
            )
            replaced = torch.cat(
                (actions[:, :i], proposal.unsqueeze(1), actions[:, i + 1 :]), dim=1
            )
            with torch.no_grad():
                networks.requires_grad_(False)
            try:
                loss = -networks[0](self._critic_input(rows, replaced)).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            finally:
                networks.requires_grad_(True)

        with torch.no_grad():
            for current, target in (
                (self.actors, self.target_actors),
                (self.critics, self.target_critics),
            ):
                for p, q in zip(current.parameters(), target.parameters(), strict=True):
                    q.lerp_(p, settings.polyak)
