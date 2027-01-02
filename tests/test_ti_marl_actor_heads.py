"""V5 replay head parity across live weights, masks, powers and reused plans."""

from dataclasses import replace

import torch
from torch.distributions import Beta, Categorical, kl_divergence
from torch.nn import functional as F

from algorithms.ti_marl.experiments.actor_heads import ActorHeadGraphs
from algorithms.ti_marl.experiments.replay_validation import ReplayValidation
from tests import test_ti_marl_actor_inputs
from tests.test_ti_marl_actor_inputs import _assert_same_bits, _recorded
from tests.test_ti_marl_neural_replay import _model

device = test_ti_marl_actor_inputs.device


def _inputs(choice, context):
    previous = context.new_tensor(choice.behavior_parameters)
    if choice.stage == "mode":
        allowed = torch.tensor(choice.allowed, device=context.device)
        index = torch.tensor(choice.allowed.index(choice.mode), device=context.device)
        return allowed, index, previous
    return None, context.new_tensor(choice.unit_sample), previous


def _eager(actor, x, choice, allowed, sample, previous, checks):
    if choice.stage == "mode":
        logits = actor.mode_heads[choice.group_type](x)
        dist = Categorical(logits=logits[allowed], validate_args=False)
        old = Categorical(logits=previous, validate_args=False)
    else:
        y = actor.condition(x + actor.selected_mode.weight[choice.mode])
        a, b = (F.softplus(actor.beta_heads[choice.group_type](y)) + 1.0).unbind()
        dist = Beta(a, b, validate_args=False)
        old = Beta(*previous.unbind(), validate_args=False)
    score, entropy = actor._score(dist, choice, x, sample=sample, checks=checks)
    checks.record(old)
    with torch.no_grad():
        kl = kl_divergence(old, dist).clamp_min(0)
    return score, entropy, kl


def test_head_replay_shared_condition_and_live_weights(tmp_path, device):
    actor = _model(tmp_path, "tm312-lab-gpu-actorcuda-72203").actor
    _, mode, power, _ = _recorded(("a", "b"), 3).choices
    narrow = replace(mode, allowed=(2, 0), behavior_parameters=(-1.0, -0.5))
    changed = replace(power, lower=0.1, upper=0.82, mode=2, unit_sample=0.87, scale_kw=2.3)
    choices = (mode, power, narrow, changed, replace(mode, mode=1), narrow, power)
    data = torch.linspace(-1, 1, actor.d_model * len(choices), device=device).view(len(choices), -1)
    graphs = ActorHeadGraphs(actor)

    def run(fast):
        x = data.clone().requires_grad_()
        actor.zero_grad(set_to_none=True)
        checks = ReplayValidation()
        scores = []
        for i, choice in enumerate(choices):
            context = actor.condition(x[i])
            args = (context, choice, *_inputs(choice, context), checks)
            row = graphs.score(*args) if fast else None
            assert (row is not None) == (fast and device == "cuda")
            scores.append(row if row is not None else _eager(actor, *args))
        assert checks.valid() and all(not row[2].requires_grad for row in scores)
        loss = torch.stack([p * (k + 0.1) - 0.01 * h for k, (p, h, _) in enumerate(scores)]).sum()
        loss.backward()
        return scores, x.grad, {k: v.grad for k, v in actor.named_parameters()}

    try:
        for _ in range(2):
            _assert_same_bits(run(False), run(True))
            with torch.no_grad():
                actor.condition.weight.add_(0.03125)
                actor.mode_heads[mode.group_type].bias[1].sub_(5.0)
                actor.beta_heads[power.group_type].bias[0].add_(0.4)
                actor.selected_mode.weight[1].add_(0.25)
        assert len(graphs.plans) == (3 if device == "cuda" else 0)
        assert graphs.hits == (2 * len(choices) if device == "cuda" else 0)
    finally:
        graphs.close()
    assert not graphs.plans and graphs.stream is None


def test_head_validation_retains_prior_values_and_rejects_mixed_inputs(tmp_path, device):
    actor = _model(tmp_path, "tm312-lab-gpu-actorcuda-72203").actor
    _, mode, power, _ = _recorded(("a", "b"), 3).choices
    context = torch.ones(actor.d_model, device=device, requires_grad=True)
    graphs = ActorHeadGraphs(actor)
    try:
        checks = ReplayValidation()
        allowed, sample, previous = _inputs(power, context)
        assert graphs.score(context, power, allowed, sample.double(), previous, checks) is None
        assert graphs.score(context, power, allowed, sample, previous[:0], checks) is None
        with torch.no_grad():
            assert graphs.score(context, power, allowed, sample, previous, checks) is None
        assert not graphs.plans and not graphs.hits
        if device == "cuda":
            for bad, valid in (
                (replace(power, unit_sample=1.1), power),
                (replace(power, behavior_parameters=(-1.0, 0.5)), power),
                (replace(mode, behavior_parameters=(float("nan"), 1.0, 2.0)), mode),
            ):
                checks = ReplayValidation()
                for c in (bad, valid):
                    assert graphs.score(context, c, *_inputs(c, context), checks) is not None
                assert not checks.valid()
    finally:
        graphs.close()
