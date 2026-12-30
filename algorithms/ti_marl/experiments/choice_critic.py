"""Experimental V5 critic with a direct route for free choices.

The ordinary prefix attention and value head remain in place. Each free choice
also contributes once to a running sum outside the attention softmax. This is
a training-only architecture switch. Record the arm with the recipe because the
checkpoint format is deliberately identical to that of PrefixCritic.
"""

from __future__ import annotations

from collections import defaultdict
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from algorithms.ti_marl.policy.joint import Choice, PrefixCritic, PrefixMemory

# A diagnostic can switch off the readout for one critic in the current context
# without touching module state, parameters or other workers.
_bypass: ContextVar[object | None] = ContextVar("choice_critic_bypass", default=None)


@dataclass(frozen=True)
class _Prefix:
    tokens: tuple[Tensor, ...]
    direct: Tensor | None = None


class _ChoiceMemory(PrefixMemory):
    def __init__(self, source: PrefixMemory):
        # Keep optimizer references, parameter order, dtype, device and RNG intact.
        nn.Module.__init__(self)
        self.mode_count = source.mode_count
        for name, child in source.named_children():
            self.add_module(name, child)
        self.training = source.training

    def start(self, ordered_groups, context):
        return _Prefix(super().start(ordered_groups, context))

    def _contrast(self, group: Tensor, choice: Choice) -> Tensor:
        # The input layout is PrefixMemory.extend's one-hot, domain, fraction,
        # position and witness. Use only action columns, without the token bias.
        # Neither the admissible set nor the witness receives a second vote.
        count = self.mode_count
        if choice.stage == "mode":
            centered = [0.0] * count
            for i in choice.allowed:
                centered[i] = -1.0 / len(choice.allowed)
            centered[choice.mode] += 1.0
            delta = F.linear(group.new_tensor(centered), self.token.weight[:, :count])
        else:
            column = count + len(choice.domain_features(count))
            delta = self.token.weight[:, column] * (
                choice.fraction - 0.5 * (choice.lower + choice.upper)
            )
        # The same action index can refer to different devices. Keep a bounded
        # interaction with the group's own context even at zero attention.
        return delta * (1.0 + 0.5 * group.tanh())

    def extend(self, prefix: _Prefix, group: Tensor, choice: Choice):
        if choice.stage == "inapplicable":
            return prefix
        tokens = super().extend(prefix.tokens, group, choice)
        direct = prefix.direct
        if choice.sampled:
            delta = self._contrast(group, choice)
            direct = delta if direct is None else direct + delta
        return _Prefix(tokens, direct)

    def read(self, prefix: _Prefix, query: Tensor):
        base = super().read(prefix.tokens, query)
        if prefix.direct is None or _bypass.get() is self:
            return base
        return base + prefix.direct


def install_choice_critic(critic: PrefixCritic) -> PrefixCritic:
    """Enable this arm on one V5 critic, before or after loading native weights."""
    if not isinstance(critic, PrefixCritic):
        raise TypeError("Expected a V5 PrefixCritic")
    if isinstance(critic.memory, _ChoiceMemory):
        return critic
    if type(critic.memory) is not PrefixMemory:
        raise TypeError("Cannot combine this arm with a custom prefix memory")
    critic.memory = _ChoiceMemory(critic.memory)
    return critic


@torch.no_grad()
def choice_credit_diagnostics(critic: PrefixCritic, snapshot, traces) -> dict[str, dict]:
    """Compare raw V5 increments with this route on/off under the *same* weights.

    Only sampled decisions are counted. These summaries measure resolution, not
    the accuracy of action rankings, gradient sizes or benefits in simulation.
    """
    if not isinstance(critic, PrefixCritic) or not isinstance(critic.memory, _ChoiceMemory):
        raise TypeError("Install the choice critic before measuring it")
    on = critic.prefix_values(snapshot, traces)
    token = _bypass.set(critic.memory)
    try:
        off = critic.prefix_values(snapshot, traces)
    finally:
        _bypass.reset(token)
    pairs = defaultdict(list)
    for site, values in on.items():
        trace = traces[site]
        if not trace.has_policy_decision:
            continue
        for c, a, b in zip(trace.choices, values.diff(), off[site].diff(), strict=True):
            if c.sampled:
                pairs[f"{c.group_type}/{c.stage}"].append(torch.stack((a, b)))
    result = {}
    for key, items in pairs.items():
        pair = torch.stack(items).double()
        if not torch.isfinite(pair).all():
            raise ValueError(f"Nonfinite prefix increments for {key}")
        direct, native = pair.unbind(1)
        result[key] = dict(
            n=len(items),
            zero=int((direct == 0).sum()),
            off_zero=int((native == 0).sum()),
            rms=float(direct.square().mean().sqrt()),
            off_rms=float(native.square().mean().sqrt()),
            delta_rms=float((direct - native).square().mean().sqrt()),
        )
    return result
