"""Real V5 decoder over a synthetic backend. No training or optimizer steps."""

from dataclasses import fields, replace

import pytest
import torch

from algorithms.ti_marl.experiments.teacher_pretrain import (
    _advice,
    install_teacher,
    teacher_targets,
)
from algorithms.ti_marl.runtime.forecasts import OperatingSnapshot, SiteOutlook
from tests.test_ti_marl_charging_panels import charging_site  # noqa: F401
from tests.test_ti_marl_prefix import storage_site

SITE = "Building_1"
BAT = "stationary_storage"


@pytest.fixture
def example(tmp_path):
    agent, base = storage_site(tmp_path)
    curve = SiteOutlook(SITE, ((0.10, 0.10), (1.0, 1.0), (5.0, 1.0)), ((2, 2), (1, 1), (1, 1)))
    curve = replace(
        curve,
        values=tuple(row * 48 for row in curve.values),
        quality=tuple(row * 48 for row in curve.quality),
    )
    snapshot = OperatingSnapshot(
        **{f.name: getattr(base, f.name) for f in fields(base)}, outlooks=(curve,)
    )
    with torch.no_grad():
        head = agent.actor.mode_heads[BAT]
        head.weight.zero_()
        head.bias.copy_(head.bias.new_tensor([0.0, 2.0, 1.0]))
        traces = agent.actor.eval()(snapshot, deterministic=True).traces
    return agent, snapshot, traces


def test_teacher_support_and_gradients(example):
    agent, snap, traces = example
    targets, eligible, labels, modes = teacher_targets(agent.actor, snap, traces)
    assert eligible == labels == {BAT + ".mode": 2, BAT + ".power": 2}
    assert modes == {BAT + ".CHARGE_STATIONARY": 2}
    for c in traces[SITE].choices:
        if c.stage == "power":
            assert targets[SITE, c.group_id, c.stage] == c.upper
    trainer = install_teacher(agent)
    trainer.accumulate(snap, traces)
    assert agent.actor.mode_heads[BAT].bias.grad[1] < 0
    assert all(p.grad is None for p in agent.critic.parameters())
    state = agent.learner.state_dict()
    proof = state["teacher_pretrain"]
    assert proof["actor_initial_sha256"] == proof["actor_sha256"]
    assert proof["critic_initial_sha256"] == proof["critic_sha256"]
    assert proof["labelled_steps"] == 1 and proof["updates"] == 0
    assert not state["actor_optimizer"]["state"] and not state["critic_optimizer"]["state"]
    assert not trainer.optimizer.state and not len(agent.learner.rollout)


@pytest.mark.parametrize("reason", ["unpublished", "future", "invalid", "fallback", "absent"])
def test_abstain(example, reason):
    a, s, t = example
    curve = s.outlooks[0]
    if reason == "absent":
        s = replace(s, outlooks=())
    elif reason == "fallback":
        t = {SITE: replace(t[SITE], supervised=True)}
    elif reason == "invalid":
        s = replace(
            s, observation_parts=tuple(replace(p, policy_input=False) for p in s.observation_parts)
        )
    elif reason == "future":
        s = replace(s, outlooks=(replace(curve, issued_at_seconds=1.0),))
    else:
        s = replace(s, outlooks=(replace(curve, policy_quality=((2, 0), *curve.quality[1:])),))
    trainer = install_teacher(a)
    trainer.accumulate(s, t)
    trainer.flush()
    assert trainer.labelled_steps == trainer.updates == 0
    assert all(p.grad is None for p in a.actor.parameters())


def test_masked_prices_do_not_leak_and_power_requires_matching_direction(example):
    a, s, t = example
    c = s.outlooks[0]
    c = replace(c, policy_values=((0.30, 0.10), (4.0, 1.0), (1.0, 1.0)))
    s = replace(s, outlooks=(c,))
    _, _, labels, modes = teacher_targets(a.actor, s, t)
    assert modes == {BAT + ".DISCHARGE_STATIONARY": 2}
    assert labels[BAT + ".power"] == 0


def test_ev_requires_complete_service_and_values_urgency(example):
    _, s, _ = example
    g = replace(s.action_groups[0], group_type="ev_session")
    r = dict(
        connected_state=1,
        connected_ev_soc=0.5,
        connected_ev_required_soc_departure=0.6,
        connected_ev_battery_capacity_kwh=20,
        hours_until_departure=2,
        charger_efficiency_ratio=0.95,
    )
    assert _advice(g, r, [0.3, 0.1, 0.1], 0)[0] == "IDLE"
    assert _advice(g, r, [0.1, 0.3, 0.3], 0)[0] == "CHARGE_EV"
    r["hours_until_departure"] = 0.25
    assert _advice(g, r, [0.3, 0.1, 0.1], 0) == ("CHARGE_EV", 5.0)
    for k in r:
        assert _advice(g, {key: v for key, v in r.items() if key != k}, [0.3, 0.1], 0) is None


def test_real_chargers_have_admissible_power_labels(example, charging_site):  # noqa: F811
    a, s, _ = example
    site = replace(
        charging_site,
        outlooks=s.outlooks,
        observation_parts=tuple(
            replace(p, values=(1.5,)) if p.observation_id == "hours_until_departure" else p
            for p in charging_site.observation_parts
        ),
    )
    with torch.no_grad():
        head = a.actor.mode_heads["ev_session"]
        head.weight.zero_()
        head.bias.copy_(head.bias.new_tensor([0.0, 2.0, 1.0]))
        traces = a.actor.eval()(site, deterministic=True).traces
    targets, eligible, labels, modes = teacher_targets(a.actor, site, traces)
    assert modes["ev_session.CHARGE_EV"] > 0
    assert labels["ev_session.power"] > 0
    for c in traces[SITE].choices:
        if c.group_type == "ev_session" and c.stage == "power" and c.sampled:
            assert c.lower <= targets[SITE, c.group_id, c.stage] <= c.upper


def test_installed_hook_refuses_empty_episode_and_never_uses_ppo(example):
    a, s, t = example
    trainer = install_teacher(a)
    with pytest.raises(RuntimeError, match="complete training"):
        a.update([], [], [], [], False, False)
    a._current_episode_is_training = True
    a._next_snapshot = s
    a._pending = dict(
        snapshot=replace(s, outlooks=()),
        prefix_traces=t,
        raw_bundles=(),
        final_bundles=(),
        commands=(),
        typed_commands=(),
        reservations={},
    )
    a.reward_profile = "environment"
    a.update([], [], [1e9], [], True, False)
    assert a._pending is None and a._current_snapshot is s
    assert not len(a.learner.rollout)
    assert trainer.updates == 0 and trainer.steps == 1 and not trainer.labelled_steps
    with pytest.raises(RuntimeError, match="No causal teacher"):
        a.on_episode_end(episode=0, training=True)
