"""Synthetic V5 replay. No optimizer or environment steps."""

from dataclasses import replace
from math import log

import pytest
import torch

from algorithms.ti_marl.experiments.choice_imitation import (
    HEADS,
    choice_imitation_loss,
    demonstration_trace,
)
from algorithms.ti_marl.policy.joint import Choice, JointActor, SiteTrace
from tests.test_ti_marl_policy_runtime import compile_snapshot
from tests.test_ti_marl_prefix import storage_site

SITE = "Building_1"
EV, BAT, APP = "ev_session", "stationary_storage", "deferrable"
CHARGER, STORAGE, WASHER = (f"{SITE}:{key}" for key in ("charger_1", "battery_1", "deferrable_1"))


@pytest.fixture
def case(tmp_path):
    compiler, snapshot = compile_snapshot(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27)
        actor = JointActor(
            compiler.type_registry,
            variant="V5-Choice-Critic",
            d_model=16,
            attention_heads=4,
            relation_layers=1,
            operating_bounds=True,
            group_context_kind="action_conditioned",
        ).eval()
    trace = SiteTrace(
        (STORAGE, WASHER, CHARGER),
        (
            Choice(STORAGE, BAT, "mode", 2, (0, 2)),
            Choice(WASHER, APP, "mode", 1, (0, 1)),
            Choice(CHARGER, EV, "mode", 1, (0, 1)),
            Choice(STORAGE, BAT, "power", 2, lower=0.2, upper=0.8, scale_kw=5, fraction=0.2),
            Choice(CHARGER, EV, "power", 1, lower=0.4, upper=0.8, scale_kw=7.4, fraction=0.8),
        ),
    )
    return actor, snapshot, trace


def changed(trace, index, **fields):
    choices = list(trace.choices)
    choices[index] = replace(choices[index], **fields)
    return replace(trace, choices=tuple(choices))


def test_endpoint_targets_use_admissible_logits_and_physical_mean(case):
    actor, snapshot, trace = case
    with torch.no_grad():
        for kind, logits in ((BAT, [0.0, 90.0, log(3)]), (EV, [0.0, 0.0, 90.0])):
            actor.mode_heads[kind].weight.zero_()
            actor.mode_heads[kind].bias.copy_(torch.tensor(logits))
            actor.beta_heads[kind].weight.zero_()
            actor.beta_heads[kind].bias.zero_()  # symmetric Beta, mean = 1/2
    state = {k: v.clone() for k, v in actor.state_dict().items()}
    rng = torch.get_rng_state()
    out = choice_imitation_loss(actor, snapshot, {SITE: trace})
    assert out.counts == {h: 1 for h in HEADS}
    expected = {
        (BAT, "mode"): -log(0.75),
        (EV, "mode"): log(2),
        (BAT, "power"): 0.1 * (0.3 - 0.05),  # (2.5 - 1) kW / 5 kW
        (EV, "power"): 0.1 * (0.2 - 0.05),  # (5.92 - 4.44) kW / 7.4 kW
    }
    for h, value in expected.items():
        assert out.means[h].item() == pytest.approx(value)
    total = out.balanced_mean()
    assert total.item() == pytest.approx(sum(expected.values()) / 4)
    total.backward()
    assert actor.mode_heads[BAT].bias.grad[1] == actor.mode_heads[EV].bias.grad[2] == 0
    assert actor.mode_heads[BAT].bias.grad[2] < 0 and actor.mode_heads[EV].bias.grad[1] < 0
    assert actor.beta_heads[BAT].bias.grad[0] > 0 and actor.beta_heads[EV].bias.grad[0] < 0
    assert actor.mode_heads[APP].weight.grad is None
    assert actor.beta_heads[APP].weight.grad is None
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None)
    assert torch.equal(rng, torch.get_rng_state()) and not actor.training
    assert all(torch.equal(value, state[k]) for k, value in actor.state_dict().items())


def test_native_constructor_replay_matches_mode_loss_and_mean(tmp_path):
    agent, snapshot = storage_site(tmp_path)
    actor = agent.actor.eval()
    with torch.no_grad():
        # Force the deterministic argmax, leaving both admissible mode sets intact.
        head = actor.mode_heads[BAT]
        head.weight.zero_()
        head.bias.copy_(head.bias.new_tensor([0.0, 2.0, 1.0]))
        traces = actor(snapshot, deterministic=True).traces
        scores = actor.replay(snapshot, traces)[SITE]
    result = choice_imitation_loss(actor, snapshot, traces)
    mode_scores = [-s for k, s, _ in scores if traces[SITE].choices[k].stage == "mode"]
    assert result.counts[BAT, "mode"] == len(mode_scores) == 2
    assert result.counts[BAT, "power"] == 2
    torch.testing.assert_close(result.means[BAT, "mode"], torch.stack(mode_scores).mean())
    assert result.means[BAT, "power"].item() == pytest.approx(0, abs=1e-12)


def test_partial_supervision_preserves_teacher_prefix(case):
    actor, snapshot, trace = case
    reference = choice_imitation_loss(actor, snapshot, {SITE: trace})
    labeled = {(SITE, CHARGER, "power")}
    partial = choice_imitation_loss(actor, snapshot, {SITE: trace}, labels=labeled)
    assert set(partial.means) == {(EV, "power")}
    torch.testing.assert_close(partial.balanced_mean(), reference.means[EV, "power"])
    partial.balanced_mean().backward()
    assert actor.beta_heads[EV].bias.grad.abs().sum() > 0
    assert actor.mode_heads[EV].bias.grad is None
    assert actor.beta_heads[BAT].bias.grad is None


def test_free_power_even_when_mode_forced_and_idle_has_no_power_label(case):
    actor, snapshot, trace = case
    trace = changed(trace, 0, mode=0)
    trace = changed(trace, 3, mode=0, stage="inapplicable")
    trace = changed(trace, 2, allowed=(1,))
    out = choice_imitation_loss(actor, snapshot, {SITE: trace})
    assert set(out.means) == {(BAT, "mode"), (EV, "power")}
    assert out.counts[EV, "mode"] == out.counts[BAT, "power"] == 0


@pytest.mark.parametrize(
    "reason", ["missing", "supervised", "unresolved", "empty", "no_labels", "forced"]
)
def test_no_loss_if_no_usable_decisions(case, reason):
    actor, snapshot, trace = case
    if reason in {"supervised", "unresolved"}:
        trace = replace(trace, **{reason: True})
    elif reason == "empty":
        trace = SiteTrace((), ())
    elif reason == "forced":
        trace = changed(changed(trace, 0, allowed=(2,)), 2, allowed=(1,))
        trace = changed(changed(trace, 3, upper=0.2), 4, lower=0.8)
    out = choice_imitation_loss(
        actor,
        snapshot,
        {} if reason == "missing" else {SITE: trace},
        labels=set() if reason == "no_labels" else None,
    )
    assert out.counts == {h: 0 for h in HEADS}
    assert not out.means and out.balanced_mean() is None


@pytest.mark.parametrize(
    "index, change",
    [
        (0, dict(allowed=(0, 1))),
        (0, dict(allowed=(0, 2, 2))),
        (0, dict(allowed=(-1, 2))),
        (0, dict(group_type=EV)),
        (3, dict(mode=1)),
        (4, dict(fraction=0.81)),
        (4, dict(fraction=float("nan"))),
        (4, dict(scale_kw=0)),
        (4, dict(scale_kw=float("inf"))),
        (4, dict(lower=0.9)),
        (3, dict(stage="inapplicable")),
    ],
)
def test_bad_teacher_records_rejected(case, index, change):
    actor, snapshot, trace = case
    with pytest.raises(ValueError):
        choice_imitation_loss(actor, snapshot, {SITE: changed(trace, index, **change)})


def test_invalid_site_variant_or_huber_delta(case):
    actor, snapshot, trace = case
    with pytest.raises(ValueError, match="site"):
        choice_imitation_loss(actor, snapshot, {"stale": trace})
    with pytest.raises(ValueError, match="huber_delta"):
        choice_imitation_loss(actor, snapshot, {SITE: trace}, huber_delta=0.0)
    actor.variant = "V2-Site-Return"
    with pytest.raises(ValueError, match="V5"):
        choice_imitation_loss(actor, snapshot, {SITE: trace})


def test_mixed_prefix_matches_native_replay_including_forced_history(case, monkeypatch):
    actor, snapshot, trace = case
    trace = changed(trace, 1, allowed=(1,))
    trace = changed(trace, 2, witness=(1.0, 0.6, 0.5))
    trace = changed(trace, 3, fraction=0.35, unit_sample=0.25)
    trace = changed(trace, 4, fraction=0.6, unit_sample=0.5)
    native = actor._distribution
    calls = []

    def record(group, prefix, choice):
        calls.append((choice, torch.stack(prefix).detach().clone()))
        return native(group, prefix, choice)

    monkeypatch.setattr(actor, "_distribution", record)
    traces = {SITE: trace, "Building_2": SiteTrace((), (), unresolved=True)}
    scores = actor.replay(snapshot, traces)[SITE]
    reference = calls.copy()
    calls.clear()
    out = choice_imitation_loss(actor, snapshot, traces)
    assert len(reference) == len(calls) == 4
    for (first, history), (second, actual) in zip(reference, calls, strict=True):
        assert first == second
        torch.testing.assert_close(history, actual, rtol=0, atol=0)
    for k, score, _ in scores:
        c = trace.choices[k]
        if c.stage == "mode":
            torch.testing.assert_close(-score, out.means[c.group_type, c.stage])


def test_heads_are_counted_and_averaged_independently_across_sites(case):
    actor, snapshot, trace = case
    key = "Building_2:battery_1"
    idle = SiteTrace(
        (key,),
        (
            Choice(key, BAT, "mode", 0, (0, 1)),
            Choice(key, BAT, "inapplicable", 0),
        ),
    )
    one = choice_imitation_loss(actor, snapshot, {SITE: trace})
    two = choice_imitation_loss(actor, snapshot, {"Building_2": idle})
    both = choice_imitation_loss(actor, snapshot, {SITE: trace, "Building_2": idle})
    assert two.counts[BAT, "mode"] == 1 and len(two.means) == 1
    assert both.counts == {h: (2 if h == (BAT, "mode") else 1) for h in HEADS}
    expected = (one.means[BAT, "mode"] + two.means[BAT, "mode"]) / 2
    torch.testing.assert_close(both.means[BAT, "mode"], expected)
    for h in HEADS:
        if h != (BAT, "mode"):
            torch.testing.assert_close(one.means[h], both.means[h])


def test_cannot_drop_unlabelled_machine_from_teacher_prefix(case):
    actor, snapshot, trace = case
    missing = replace(
        trace, order=(STORAGE, CHARGER), choices=trace.choices[:1] + trace.choices[2:]
    )
    with pytest.raises(ValueError, match="Incomplete group context"):
        choice_imitation_loss(actor, snapshot, {SITE: missing})


@pytest.fixture
def native_teacher(tmp_path):
    agent, snapshot = storage_site(tmp_path)
    actor = agent.actor.eval()
    with torch.no_grad():
        head = actor.mode_heads[BAT]
        head.weight.zero_()
        head.bias.copy_(head.bias.new_tensor([0.0, 2.0, 1.0]))
        teacher = actor(snapshot, deterministic=True)
    return actor, snapshot, teacher


def test_reconstruct_real_constructor_prefix_from_reordered_bundle(native_teacher):
    actor, snapshot, teacher = native_teacher
    (bundle,) = teacher.executed
    assert teacher.diagnostics[SITE]["verified"]
    assert not bundle.interventions
    rng = torch.get_rng_state()
    trace = demonstration_trace(actor, snapshot, replace(bundle, decisions=bundle.decisions[::-1]))
    assert torch.equal(rng, torch.get_rng_state())
    expected = teacher.traces[SITE]
    assert trace.order == expected.order
    assert trace.choices[1].witness[0] == 1
    for target, actual in zip(expected.choices, trace.choices, strict=True):
        assert actual.unit_sample == pytest.approx(target.unit_sample)
        assert not actual.behavior_parameters and actual.old_log_prob == 0
        assert (
            replace(
                actual,
                unit_sample=target.unit_sample,
                behavior_parameters=target.behavior_parameters,
                old_log_prob=target.old_log_prob,
            )
            == target
        )
    scores = choice_imitation_loss(actor, snapshot, {SITE: trace})
    assert scores.counts[BAT, "mode"] == scores.counts[BAT, "power"] == 2
    assert scores.means[BAT, "power"].item() == pytest.approx(0, abs=1e-12)
    with torch.no_grad():
        assert actor(snapshot, deterministic=True).executed == teacher.executed


@pytest.mark.parametrize(
    "reason", ["fallback", "missing", "duplicate", "stale", "mode", "mask", "power", "idle"]
)
def test_bad_bundles_never_clipped_or_repaired(native_teacher, reason):
    actor, snapshot, teacher = native_teacher
    (bundle,) = teacher.executed
    first, last = bundle.decisions
    if reason == "fallback":
        domain = actor._site_reservation(snapshot, SITE, 5.0, False, None)
        bundle = domain.verified_fallback(SITE)
        assert bundle.interventions
    elif reason == "missing":
        bundle = replace(bundle, decisions=(first,))
    elif reason == "duplicate":
        bundle = replace(bundle, decisions=(first, last, last))
    elif reason == "stale":
        bundle = replace(bundle, agent_id="unknown")
    else:
        invalid = {
            "mode": replace(first, mode="IDLE"),
            "mask": replace(first, mode_index=99),
            # Equipment limit allows 5 kW but site import is capped at 3 kW.
            "power": replace(first, fraction=1.0),
            "idle": replace(first, mode="IDLE", mode_index=0, fraction=0.1),
        }
        bundle = replace(bundle, decisions=(invalid[reason], last))
    with pytest.raises(ValueError):
        demonstration_trace(actor, snapshot, bundle)


def test_reconstruction_rejects_charge_when_port_disabled(native_teacher):
    actor, snapshot, teacher = native_teacher
    (bundle,) = teacher.executed
    blocked = replace(
        snapshot,
        action_groups=tuple(replace(group, enabled=False) for group in snapshot.action_groups),
    )
    with pytest.raises(ValueError, match="Inadmissible demonstrated mode"):
        demonstration_trace(actor, blocked, bundle)
    idle = replace(
        bundle,
        decisions=tuple(
            replace(d, mode="IDLE", mode_index=0, fraction=0) for d in bundle.decisions
        ),
    )
    trace = demonstration_trace(actor, blocked, idle)
    assert [c.stage for c in trace.choices] == ["mode", "mode", "inapplicable", "inapplicable"]
    assert not any(c.sampled for c in trace.choices)
