"""Synthetic V5 prefix readouts, without environment or optimization steps."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from algorithms.ti_marl.experiments.choice_critic import (
    choice_credit_diagnostics,
    install_choice_critic,
)
from algorithms.ti_marl.policy.joint import Choice, PrefixCritic, PrefixMemory, SiteTrace
from tests.test_ti_marl_policy_runtime import compile_snapshot

SITE = "Building_1"
BAT, EV = "stationary_storage", "ev_session"
B, E = f"{SITE}:battery_1", f"{SITE}:charger_1"


@pytest.fixture
def case(tmp_path):
    compiler, snap = compile_snapshot(tmp_path, buildings=(SITE,))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        critic = PrefixCritic(compiler.type_registry, d_model=16, relation_layers=1).eval()
    trace = SiteTrace(
        (B, E),
        (
            Choice(B, BAT, "mode", 1, (0, 1, 2)),
            Choice(E, EV, "mode", 1, (0, 1)),
            Choice(B, BAT, "power", 1, lower=0.1, upper=0.7, fraction=0.2, scale_kw=5.0),
            Choice(E, EV, "power", 1, lower=0.5, upper=1.0, fraction=0.9, scale_kw=7.4),
        ),
    )
    return critic, snap, trace


def changed(trace, index, **kwargs):
    choices = list(trace.choices)
    choices[index] = replace(choices[index], **kwargs)
    return replace(trace, choices=tuple(choices))


def values(critic, snap, trace):
    return critic.prefix_values(snap, {SITE: trace})[SITE]


def test_empty_prefix_and_community_are_identical(case):
    critic, snap, trace = case
    control = deepcopy(critic)
    idle = control(snap)[SITE]
    before, base = control.prefix_values(snap, {SITE: trace}, include_community=True)
    assert install_choice_critic(critic) is critic
    after, updated = critic.prefix_values(snap, {SITE: trace}, include_community=True)
    assert torch.equal(idle, critic(snap)[SITE])
    assert torch.equal(before[SITE][0], after[SITE][0])
    assert torch.equal(updated, base)
    assert not critic.memory.training
    assert type(control.memory) is PrefixMemory
    assert torch.equal(before[SITE], values(control, snap, trace))


@pytest.mark.parametrize(
    "index,kwargs", [(0, {"mode": 2}), (2, {"fraction": 0.6}), (3, {"fraction": 0.6})]
)
def test_free_choices_under_complete_loss_of_attention_output(case, index, kwargs):
    critic, snap, trace = case
    other = changed(trace, index, **kwargs)
    # Stronger than low attention: all tokens have the same projected value.
    with torch.no_grad():
        critic.memory.value.weight.zero_()
        critic.memory.value.bias.zero_()
    assert torch.equal(values(critic, snap, trace), values(critic, snap, other))
    install_choice_critic(critic)
    first, second = values(critic, snap, trace), values(critic, snap, other)
    assert first.shape == (1 + len(trace.choices),)
    assert torch.equal(first[: index + 1], second[: index + 1])
    difference = first[index + 1] - second[index + 1]
    assert difference.abs() > 1e-6
    grad = torch.autograd.grad(difference, critic.memory.token.weight)[0]
    assert torch.isfinite(grad).all()
    count = critic.memory.mode_count
    column = count + len(trace.choices[index].domain_features(count))
    active = grad[:, :count] if index == 0 else grad[:, column]
    assert active.abs().sum() > 0


def test_fully_saturated_attention_still_separates_modes(case):
    critic, _, trace = case
    ordinary = critic.memory
    width = ordinary.token.out_features
    with torch.no_grad():
        ordinary.query.weight.zero_()
        ordinary.query.bias.fill_(1)
        ordinary.key.weight.copy_(torch.eye(width))
        ordinary.key.bias.zero_()
        ordinary.order_encoder.requires_grad_(False)
    group = torch.full((width,), -100.0)
    query = torch.full((width,), 100.0)
    choice = trace.choices[0]
    twin = replace(choice, mode=2)
    start = ordinary.start([], query)
    one = ordinary.extend(start, group, choice)
    two = ordinary.extend(start, group, twin)
    assert torch.equal(ordinary.read(one, query), ordinary.read(two, query))
    memory = install_choice_critic(critic).memory
    state = memory.start([], query)
    first = memory.read(memory.extend(state, group, choice), query)
    second = memory.read(memory.extend(state, group, twin), query)
    assert not torch.equal(first, second)


def test_order_and_no_lookahead(case):
    critic, snap, trace = case
    install_choice_critic(critic)
    a, b, x, y = trace.choices
    swap = SiteTrace((E, B), (b, a, y, x))
    full = values(critic, snap, swap)
    assert not torch.equal(full, values(critic, snap, trace))
    for k in range(len(swap.choices) + 1):
        truncated = replace(swap, choices=swap.choices[:k])
        torch.testing.assert_close(values(critic, snap, truncated), full[: k + 1])


def test_forced_choices_and_inapplicable_power(case):
    critic, snap, _ = case
    idle = Choice(B, BAT, "mode", 0, (0,))
    active = Choice(E, EV, "mode", 1, (1,))
    skip = Choice(B, BAT, "inapplicable", 0)
    fixed = Choice(E, EV, "power", 1, lower=0.5, upper=0.5, fraction=0.5, scale_kw=7.4)
    forced = SiteTrace((B, E), (idle, active, skip, fixed))
    before = values(critic, snap, forced)
    install_choice_critic(critic)
    assert torch.equal(values(critic, snap, forced), before)
    assert choice_credit_diagnostics(critic, snap, {SITE: forced}) == {}
    free = changed(forced, 0, allowed=(0, 2))
    after = values(critic, snap, free)
    assert torch.equal(after[2], after[3])
    assert set(choice_credit_diagnostics(critic, snap, {SITE: free})) == {f"{BAT}/mode"}


def test_only_action_contrast_bypasses_attention(case):
    critic, _, trace = case
    memory = install_choice_critic(critic).memory
    group = torch.ones(16)
    state = memory.start([group], group)
    chosen = replace(trace.choices[0], mode=0, allowed=(0, 2))
    opposite = replace(chosen, mode=2)
    first = memory.extend(state, group, chosen)
    second = memory.extend(state, group, opposite)
    assert torch.equal(first.direct, -second.direct)
    low = replace(trace.choices[2], lower=0.25, upper=0.75, fraction=0.25)
    high = replace(low, fraction=0.75)
    mid = replace(low, fraction=0.5)
    assert torch.equal(memory.extend(first, group, mid).direct, first.direct)
    a = memory.extend(second, group, low)
    b = memory.extend(first, group, high)
    assert torch.equal(a.direct, -b.direct)
    assert torch.equal(first.direct, memory.extend(state, group, chosen).direct)


@pytest.mark.parametrize("install_first", [False, True])
def test_checkpoint_parameter_identity_rng_and_adam(case, install_first):
    original, snap, trace = case
    critic = deepcopy(original)
    params = list(critic.named_parameters())
    optimizer = torch.optim.Adam(critic.parameters())
    # Synthetic moments, no optimizer or simulator step.
    p = critic.memory.token.weight
    optimizer.state[p] = dict(
        step=torch.tensor(11.0), exp_avg=torch.ones_like(p), exp_avg_sq=torch.full_like(p, 2.0)
    )
    opt = deepcopy(optimizer.state_dict())
    weights = deepcopy(original.state_dict())
    rng = torch.get_rng_state()
    if install_first:
        install_choice_critic(critic)
    critic.load_state_dict(weights, strict=True)
    optimizer.load_state_dict(opt)
    install_choice_critic(critic)
    install_choice_critic(critic)
    assert torch.equal(rng, torch.get_rng_state())
    assert list(critic.state_dict()) == list(weights)
    assert all(torch.equal(value, weights[name]) for name, value in critic.state_dict().items())
    assert all(
        a == b and x is y for (a, x), (b, y) in zip(params, critic.named_parameters(), strict=True)
    )
    assert critic.memory.token.weight is p
    assert optimizer.state[p]["step"].item() == 11
    assert torch.all(optimizer.state[p]["exp_avg"] == 1)
    assert torch.all(optimizer.state[p]["exp_avg_sq"] == 2)
    original.load_state_dict(critic.state_dict(), strict=True)
    install_choice_critic(original)
    assert torch.equal(values(original, snap, trace), values(critic, snap, trace))


def test_diagnostics_use_same_weights_and_leave_inputs_untouched(case):
    critic, snap, trace = case
    with pytest.raises(TypeError):
        choice_credit_diagnostics(critic, snap, {SITE: trace})
    native = values(critic, snap, trace).detach().diff()
    install_choice_critic(critic)
    on = values(critic, snap, trace)
    rng = torch.get_rng_state()
    out = choice_credit_diagnostics(critic, snap, {SITE: trace})
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(out) == 4
    for i, choice in enumerate(trace.choices):
        row = out[f"{choice.group_type}/{choice.stage}"]
        assert row["n"] == 1
        assert row["off_rms"] == pytest.approx(abs(native[i].item()))
        assert row["rms"] == pytest.approx(abs(on.diff()[i].item()))
        assert row["delta_rms"] == pytest.approx(abs(on.diff()[i].item() - native[i].item()))
    assert torch.equal(on, values(critic, snap, trace))
    assert all(p.grad is None for p in critic.parameters())
    assert choice_credit_diagnostics(critic, snap, {SITE: replace(trace, supervised=True)}) == {}


def test_cannot_patch_actor_or_combine_custom_memory(case):
    critic, _, _ = case
    with pytest.raises(TypeError):
        install_choice_critic(critic.memory)

    class OtherMemory(PrefixMemory):
        pass

    critic.memory = OtherMemory(16, 3)
    with pytest.raises(TypeError):
        install_choice_critic(critic)


def test_prefix_memory_never_carries_other_sites_or_previous_intervals(tmp_path):
    compiler, snap = compile_snapshot(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        critic = PrefixCritic(compiler.type_registry, d_model=16, relation_layers=1).eval()
    install_choice_critic(critic)
    traces = {
        site: SiteTrace(
            (f"{site}:battery_1",), (Choice(f"{site}:battery_1", BAT, "mode", 0, (0, 1, 2)),)
        )
        for site in snap.agent_ids
    }
    initial = critic.prefix_values(snap, traces)
    modified = {**traces, SITE: changed(traces[SITE], 0, mode=1)}
    next_values = critic.prefix_values(snap, modified)
    assert not torch.equal(initial[SITE], next_values[SITE])
    assert torch.equal(initial["Building_2"], next_values["Building_2"])
    assert torch.equal(critic.prefix_values(snap, traces)[SITE], initial[SITE])
    assert choice_credit_diagnostics(critic, snap, traces)[f"{BAT}/mode"]["n"] == 2


def test_diagnostics_restore_readout_even_when_ablation_fails(case, monkeypatch):
    critic, snap, trace = case
    install_choice_critic(critic)
    normal = critic.prefix_values
    before = values(critic, snap, trace)
    calls = 0

    def fail_off(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted ablation")
        return normal(*args)

    monkeypatch.setattr(critic, "prefix_values", fail_off)
    with pytest.raises(RuntimeError, match="interrupted ablation"):
        choice_credit_diagnostics(critic, snap, {SITE: trace})
    assert torch.equal(before, values(critic, snap, trace))


def test_diagnostic_reports_exact_ties_when_attention_is_disabled(case):
    critic, snap, trace = case
    install_choice_critic(critic)
    with torch.no_grad():
        critic.memory.value.weight.zero_()
        critic.memory.value.bias.zero_()
    stats = choice_credit_diagnostics(critic, snap, {SITE: trace})
    for row in stats.values():
        assert row["off_zero"] == row["n"] == 1
        assert row["zero"] == 0
        assert row["rms"] == row["delta_rms"] > row["off_rms"] == 0
