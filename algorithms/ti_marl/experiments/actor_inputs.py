"""Pack only immutable V5 actor replay inputs during one PPO update."""

import torch

from algorithms.ti_marl.policy.joint import (
    Choice,
    JointActor,
    PrefixMemory,
    SiteTrace,
    _last_replay_read,
)


def _aligned(width):
    # Keep both linear inputs 16-byte aligned, including on subsequent rows.
    return (width + 3) // 4 * 4


class ActorInputCache:
    @classmethod
    def for_actor(cls, actor):
        if (
            type(actor) is not JointActor
            or type(actor.memory) is not PrefixMemory
            or actor.variant != "V5-Choice-Critic"
            or actor.fixed_allocation_modes is not None
            or actor.charger_only
            or actor.independent
        ):
            return None
        device = actor.domain_context.weight.device
        if (
            device.type not in ("cpu", "cuda")
            or torch.is_autocast_enabled(device.type)
            or any(p.dtype != torch.float32 or p.device != device for p in actor.parameters())
        ):
            return None
        obj = cls(actor.memory, device, skip_unused=actor.skip_unused_replay_prefixes)
        obj.by_site = actor._actor_sites is not None
        return obj

    def __init__(self, memory, device, *, skip_unused=False):
        self.memory = memory
        self.device = device
        self.skip_unused = skip_unused
        self.steps = {}
        self.by_site = False
        self.token_width = memory.token.in_features
        self.domain_start = _aligned(self.token_width)
        self.previous_start = self.domain_start + 8 + memory.mode_count
        self.previous_width = max(memory.mode_count, 2)
        self.width = _aligned(self.previous_start + self.previous_width + 1)

    def _pack(self, step):
        numbers, indices = [], []
        count = self.memory.mode_count
        for site in step.snapshot.agent_ids:
            trace = step.traces[site]
            if type(trace) is not SiteTrace or any(type(c) is not Choice for c in trace.choices):
                return None
            # start() produces one token per site. An inapplicable stage never
            # extends the prefix, but a forced mode or fixed power does.
            position = 1
            last_read = _last_replay_read(trace.choices, self.skip_unused)
            for k, choice in enumerate(trace.choices):
                if k > last_read:
                    break
                if choice.stage == "inapplicable":
                    continue
                params = choice.behavior_parameters
                allowed = choice.allowed
                if len(params) > self.previous_width or len(allowed) > count:
                    return None
                index = (
                    allowed.index(choice.mode) if choice.sampled and choice.stage == "mode" else 0
                )
                indices.append([index, *allowed, *([0] * (count - len(allowed)))])
                token = self.memory.token_features(choice, position)
                domain = token[count : count + 8 + count]
                row = token + [0.0] * (self.domain_start - len(token)) + domain + list(params)
                row.extend([0.0] * (self.width - len(row) - 1))
                row.append(choice.unit_sample)
                numbers.append(row)
                position += 1
        if not numbers:
            return None
        return (
            torch.tensor(numbers, dtype=torch.float32, device=self.device),
            torch.tensor(indices, dtype=torch.long, device=self.device),
        )

    def get(self, step):
        # The rollout keeps every step alive until the end of the update.
        key = id(step)
        if key not in self.steps:
            self.steps[key] = self._pack(step)
        packed = self.steps[key]
        if packed is None:
            return None
        numbers, indices = packed
        if self.by_site:
            return SiteRows(self, numbers, indices)
        # The views are ephemeral. Only two dense tensors survive across epochs.
        return zip(
            numbers[:, : self.token_width].unbind(),
            numbers[:, self.domain_start : self.previous_start].unbind(),
            numbers[:, self.previous_start : -1].unbind(),
            numbers[:, -1].unbind(),
            indices.unbind(),
            strict=True,
        )


class SiteRows:
    """Cursor over the existing aligned matrices, also usable by eager replay."""

    def __init__(self, cache, numbers, indices):
        self.cache = cache
        self.numbers = numbers
        self.indices = indices
        self.offset = 0

    def take(self, n):
        start = self.offset
        self.offset += n
        return self.numbers[start : self.offset], self.indices[start : self.offset]

    def __iter__(self):
        return self

    def __next__(self):
        if self.offset >= len(self.indices):
            raise StopIteration
        i = self.offset
        self.offset += 1
        data, cache = self.numbers[i], self.cache
        return (
            data[: cache.token_width],
            data[cache.domain_start : cache.previous_start],
            data[cache.previous_start : -1],
            data[-1],
            self.indices[i],
        )
