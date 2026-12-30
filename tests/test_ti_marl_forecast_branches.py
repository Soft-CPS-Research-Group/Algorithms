"""Synthetic V5 inputs. No data downloads, simulator episodes or optimizer steps."""

from dataclasses import fields, replace
from math import asinh, tanh
from types import SimpleNamespace

import pytest
import torch

from algorithms.ti_marl.experiments.forecast_branches import install_forecast_branches
from algorithms.ti_marl.runtime.forecasts import (
    ESTIMATED,
    HORIZON,
    MISSING,
    PERSISTENCE,
    PUBLISHED,
    ForecastInputs,
    OperatingSnapshot,
    SiteOutlook,
)
from tests.test_ti_marl_prefix import storage_site


@pytest.fixture
def case(tmp_path):
    with torch.random.fork_rng(devices=[]):
        agent, snapshot = storage_site(tmp_path)
    return agent, snapshot


def curve(site="Building_1", n=HORIZON):
    return SiteOutlook(
        site=site,
        values=tuple((v,) * n for v in (0.10, 1.0, 3.0)),
        quality=tuple((q,) * n for q in (PUBLISHED, ESTIMATED, PERSISTENCE)),
    )


def change(rows, channel, slot, value):
    out = list(map(list, rows))
    out[channel][slot] = value
    return tuple(map(tuple, out))


def encode(actor, *curves, sites=None):
    snapshot = SimpleNamespace(outlooks=curves, clock_seconds=1800)
    return actor.forecasts(snapshot, sites if sites is not None else [c.site for c in curves])


def test_install_preserves_weights_optimizer_references_rng_and_critic(case):
    agent, _ = case
    actor = agent.actor.eval()
    parameters = tuple(map(id, actor.parameters()))
    state = {k: v.clone() for k, v in actor.state_dict().items()}
    reference = encode(actor, curve()).detach()
    critic = agent.critic.forecasts.projection
    rng = torch.get_rng_state()
    assert install_forecast_branches(actor) is actor
    assert tuple(map(id, actor.parameters())) == parameters
    assert agent.critic.forecasts.projection is critic
    assert not actor.forecasts.projection.training
    assert actor.state_dict().keys() == state.keys()
    assert all(torch.equal(value, state[k]) for k, value in actor.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())
    after = encode(actor, curve())
    assert 0 < (after - reference).abs().max() <= 1
    install_forecast_branches(actor)
    actor.load_state_dict(state, strict=True)
    torch.testing.assert_close(encode(actor, curve()), after, rtol=0, atol=0)
    with pytest.raises(ValueError, match="V5"):
        install_forecast_branches(agent.critic)


@pytest.mark.parametrize("channel", [0, 1, 2])
@pytest.mark.parametrize("slot", [0, 49, HORIZON])
def test_unavailable_leads_and_hidden_physical_values_cannot_leak(case, channel, slot):
    agent, _ = case
    actor = install_forecast_branches(agent.actor)
    a = curve(n=HORIZON + 1)
    quality = change(a.quality, channel, slot, MISSING)
    a = replace(a, policy_values=a.values, policy_quality=quality)
    b = replace(
        a,
        values=change(a.values, channel, 8, 999.0),
        policy_values=change(a.policy_values, channel, slot, float("nan")),
        delivery_timings=((0.0, 900.0, 900.0),),
        delivery_source_ids=change(((0,) * (HORIZON + 1),) * 3, channel, slot, 1),
    )
    torch.testing.assert_close(encode(actor, a), encode(actor, b), atol=0, rtol=0)
    seen_zero = replace(
        b, policy_quality=a.quality, policy_values=change(a.values, channel, slot, 0.0)
    )
    assert not torch.equal(encode(actor, a), encode(actor, seen_zero))


@pytest.mark.parametrize("slot", [3, HORIZON])
def test_contrast_uses_its_own_current_published_input_and_correct_horizon(case, slot):
    agent, _ = case
    actor = install_forecast_branches(agent.actor)
    projection = actor.forecasts.projection
    idx = slot if slot < HORIZON else 7 * HORIZON
    with torch.no_grad():
        projection[0].weight.zero_()
        projection[0].bias.zero_()
        projection[0].weight[0, idx] = 1.0
    a = curve(n=HORIZON + 1)
    b = replace(a, site="B", values=change(a.values, 0, slot, -0.10))
    c = replace(b, site="C", quality=change(b.quality, 0, 0, MISSING))
    x = encode(actor, a, b, c)
    level = asinh(1.0)
    assert x[0, 0].item() == pytest.approx(tanh(0.10) + tanh(level) / 6)
    assert x[1, 0].item() == pytest.approx(tanh(-0.10) - (tanh(level) + tanh(2 * level)) / 6)
    assert x[2, 0].item() == pytest.approx(-x[0, 0].item())
    torch.testing.assert_close(encode(actor, c, a, b, sites=("B", "C", a.site)), x[[1, 2, 0]])
    torch.testing.assert_close(encode(actor, a), x[:1])


def test_no_curve_empty_and_incentive_only_keep_original_path(case):
    agent, _ = case
    actor = agent.actor
    snapshot = SimpleNamespace(outlooks=(), incentive=(0.012,) * HORIZON)
    base = actor.forecasts(snapshot, ["A"])
    install_forecast_branches(actor)
    assert encode(actor, sites=[]).shape == (0, actor.d_model)
    assert not encode(actor, sites=["A"]).count_nonzero()
    torch.testing.assert_close(actor.forecasts(snapshot, ["A"]), base, rtol=0, atol=0)


def test_native_actor_replay_gradients_reach_all_channels_without_changing_the_snapshot(case):
    agent, snapshot = case
    actor = install_forecast_branches(agent.actor)
    data = {field.name: getattr(snapshot, field.name) for field in fields(snapshot)}
    full = OperatingSnapshot(**data, outlooks=(curve(),))
    with torch.no_grad():
        evaluation = actor(full, deterministic=True)
    assert evaluation.bundles == evaluation.executed
    site = full.agent_ids[0]
    scores = actor.replay(full, evaluation.traces, include_kl=True)[site]
    assert scores
    for i, log_p, _, kl in scores:
        assert log_p.item() == pytest.approx(
            evaluation.traces[site].choices[i].old_log_prob, abs=1e-5
        )
        assert kl.item() == pytest.approx(0.0, abs=1e-6)
    sum(log_p for _, log_p, _, _ in scores).backward()
    grad = actor.forecasts.projection[0].weight.grad
    assert torch.isfinite(grad).all()
    assert all(col.count_nonzero() for col in grad[:, : 6 * HORIZON].split(HORIZON, dim=1))
    assert full.outlooks == (curve(),)


def test_unreceived_delivery_does_not_change_actor_inputs(case):
    agent, snapshot = case
    actor = install_forecast_branches(agent.actor)
    site = snapshot.agent_ids[0]

    def value(price, now):
        record = {
            "site": site,
            "issued_at_seconds": 0.0,
            "received_at_seconds": 900.0,
            "valid_from_seconds": 0.0,
            "interval_seconds": 900.0,
            "price_eur_per_kwh": [price] * HORIZON,
            "published_price": [True] * HORIZON,
            "non_shiftable_kw": [0.0] * HORIZON,
            "solar_kw": [0.0] * HORIZON,
        }
        live = ForecastInputs(900).snapshot(snapshot, {site: record}, now=now)
        return actor.forecasts(live, live.agent_ids)

    torch.testing.assert_close(value(0.1, 0), value(-0.2, 0), rtol=0, atol=0)
    assert not torch.equal(value(0.1, 900), value(-0.2, 900))


@pytest.mark.parametrize("channel", [1, 2])
def test_power_level_is_log2_and_quality_is_a_distinct_normalised_input(case, channel):
    agent, _ = case
    actor = install_forecast_branches(agent.actor)
    projection = actor.forecasts.projection
    a = curve()
    with torch.no_grad():
        projection[0].weight.zero_()
        projection[0].bias.zero_()
        projection[0].weight[0, channel * HORIZON + 1] = 1.0
        projection[0].weight[1, (channel + 3) * HORIZON + 1] = 1.0
    y = encode(actor, a)
    q = a.quality[channel][1]
    # The unmodified curve is a constant 1 kW (load) or 3 kW (solar).
    expected_raw = torch.log1p(torch.tensor(a.values[channel][1])).item()
    assert y[0, 0].item() == pytest.approx(tanh(expected_raw) + tanh(channel) / 6)
    assert y[0, 1].item() == pytest.approx(tanh(q) + tanh(q / 3) / 6)


def test_masked_leads_do_not_contribute_gradients(case):
    agent, _ = case
    actor = install_forecast_branches(agent.actor)
    a = curve()
    a = replace(a, quality=change(a.quality, 0, 7, MISSING))
    encode(actor, a).sum().backward()
    grad = actor.forecasts.projection[0].weight.grad
    assert not grad[:, 7].count_nonzero()
    assert not grad[:, 3 * HORIZON + 7].count_nonzero()
    assert grad[:, 8].count_nonzero()
    assert grad[:, 3 * HORIZON + 8].count_nonzero()
