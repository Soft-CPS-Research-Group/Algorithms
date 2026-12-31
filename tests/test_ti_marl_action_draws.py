"""Verify exact collection draws and the unused last prefix on a two-battery site."""

from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch.distributions import Beta, Categorical

from algorithms.ti_marl.policy.joint import Choice
from tests.test_ti_marl_integrated_profile import _bits
from tests.test_ti_marl_prefix import storage_site


@pytest.fixture(params=["cpu", "cuda"])
def site(request, tmp_path):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    agent, frame = storage_site(tmp_path)
    actor = agent.actor.to(request.param)
    assert not actor.pack_action_draws
    actor.reuse_action_density = True
    return actor, frame


@torch.no_grad()
def test_parallel_draws_keep_parameters_samples_scores_and_next_rng(site):
    actor, _ = site
    ref = actor.condition.weight
    mode = Choice("x", "stationary_storage", "mode", 0, (2, 0, 1))
    power = Choice("x", "stationary_storage", "power", 1, lower=0.1, upper=0.77, scale_kw=5)

    def collect(enabled):
        actor.pack_action_draws = enabled
        rng = np.random.default_rng(72204)
        choices = []
        with patch.object(actor, "_distribution") as distribution:
            for values in ((-100.0, 0.1, -0.5), (-0.0, 0.0, 0.0)):
                distribution.return_value = Categorical(logits=ref.new_tensor(values))
                choices.append(actor._choose(mode, ref, (), False, rng))
            distribution.return_value = Beta(*ref.new_tensor([1.13, 2.71]).unbind())
            choices.append(actor._choose(power, ref, (), False, rng))
            for endpoint in (0.0, 1.0):
                # Exercise the exact same clamped draw in the physical density.
                fixed = Mock()
                fixed.beta.return_value = endpoint
                choices.append(actor._choose(power, ref, (), False, fixed))
        return _bits((choices, rng.bit_generator.state, rng.random()))

    assert collect(False) == collect(True)


@pytest.mark.parametrize("charge", [True, False])
@torch.no_grad()
def test_only_unused_last_token_is_skipped(site, charge):
    actor, frame = site
    head = actor.mode_heads["stationary_storage"]
    head.weight.zero_()
    head.bias.copy_(head.bias.new_tensor([-100, 100, -100] if charge else [100, -100, -100]))

    def collect(enabled):
        torch.manual_seed(72203)
        actor.pack_action_draws = enabled
        with patch.object(actor.memory, "extend", wraps=actor.memory.extend) as extend:
            result = actor(frame)
        trace = result.traces["Building_1"]
        assert result.diagnostics["Building_1"]["verified"]
        assert trace.choices[-1].stage == ("power" if charge else "inapplicable")
        rng = torch.cuda.get_rng_state(head.weight.device) if head.weight.is_cuda else None
        return extend.call_count, _bits(
            (result.traces, result.bundles, result.executed, torch.get_rng_state(), rng)
        )

    count, control = collect(False)
    calls, candidate = collect(True)
    assert calls == count - int(head.weight.is_cuda)
    assert candidate == control


@pytest.mark.parametrize("stage", ["mode", "power", "invalid_draw"])
@torch.no_grad()
def test_invalid_distribution_or_draw_keeps_exception_and_draw_count(site, stage):
    actor, _ = site
    ref = actor.condition.weight
    if stage == "mode":
        choice = Choice("x", "stationary_storage", "mode", 0, (0, 1, 2))
        actor.mode_heads[choice.group_type].bias[0] = float("nan")
    else:
        choice = Choice("x", "stationary_storage", "power", 1, upper=0.9, scale_kw=5)
        if stage == "power":
            actor.beta_heads[choice.group_type].bias[0] = float("nan")

    def run(enabled):
        actor.pack_action_draws = enabled
        rng = Mock()
        rng.beta.return_value = float("nan")
        with pytest.raises(ValueError) as error:
            actor._choose(choice, ref, (ref,), False, rng)
        return str(error.value), rng.beta.call_count, rng.choice.call_count

    expected = run(False)
    assert expected[1:] == (int(stage == "invalid_draw"), 0)
    assert run(True) == expected
