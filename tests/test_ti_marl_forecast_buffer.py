"""Only policy-visible forecast inputs may outlive one critic or actor call."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from algorithms.ti_marl.policy import forecast_encoder
from algorithms.ti_marl.policy.forecast_encoder import ForecastEncoder
from algorithms.ti_marl.runtime.forecasts import HORIZON, OperatingSnapshot, SiteOutlook
from tests import test_ti_marl_actor_inputs

device = test_ti_marl_actor_inputs.device
_assert_same_bits = test_ti_marl_actor_inputs._assert_same_bits


def _frame():
    curve = SiteOutlook(
        "A",
        ((-99.0,) * (HORIZON + 1),) * 3,
        ((1,) * (HORIZON + 1),) * 3,
        policy_values=tuple((v,) * (HORIZON + 1) for v in (0.25, 1.25, 3.5)),
        delivery_timings=((0.0, 60.0, 900.0),),
        delivery_source_ids=((1,) * HORIZON + (0,),) * 3,
    )
    return OperatingSnapshot(
        contract_version="ti_marl_v1",
        compiler_version="synthetic",
        topology_version=0,
        time_step=0,
        agent_ids=("A", "B", "C"),
        modules=(),
        entities=(),
        fault_evidence=(),
        health=(),
        observation_parts=(),
        action_groups=(),
        dependencies=(),
        constraints=(),
        shared_resources=(),
        outlooks=(curve,),
        clock_seconds=120.0,
        incentives_by_site={"B": (-0.0, 0.1) * (HORIZON // 2)},
        reservation_envelopes={"A:charging_headroom_kw": (5.0, 4.0)},
    )


def test_repeated_forecast_inputs_keep_live_projections_and_gradients(device):
    frame = _frame()
    sites = frame.agent_ids
    critic, actor = (ForecastEncoder(8).to(device) for _ in range(2))
    assert critic._replay_inputs is actor._replay_inputs is None
    ref_critic, ref_actor = deepcopy(critic), deepcopy(actor)
    cache = critic._replay_inputs = actor._replay_inputs = {}
    with torch.no_grad():
        _assert_same_bits(critic(frame, sites), ref_critic(frame, sites))
    (prepared,) = cache.values()
    features, mask = prepared
    assert mask.flatten().tolist() == [1, 1, 0]
    assert features[0, 0].item() == 0.25
    assert all(not t.requires_grad and t.grad_fn is None for t in prepared)
    for model, original in ((critic, ref_critic), (actor, ref_actor)):
        with torch.no_grad():
            model.projection[0].bias.add_(0.25)
            original.projection[0].bias.add_(0.25)
        expected = original(frame, sites)
        with patch.object(forecast_encoder, "policy_forecast_series", side_effect=AssertionError):
            actual = model(frame, list(sites))
        _assert_same_bits(expected, actual)
        for out in (expected, actual):
            out.square().sum().backward()
        _assert_same_bits(
            [p.grad for p in original.parameters()], [p.grad for p in model.parameters()]
        )
    assert len(cache) == 1


def test_forecast_cache_keys_and_exclusions(device):
    frame = _frame()
    sites = frame.agent_ids
    changed = replace(frame, incentives_by_site={"C": (0.2,) * HORIZON})
    cache = {}
    for bounds, dtype in ((False, torch.float32), (True, torch.float32), (False, torch.float64)):
        encoder = ForecastEncoder(8, operating_bounds=bounds).to(device=device, dtype=dtype)
        original = deepcopy(encoder)
        encoder._replay_inputs = cache
        for snap, ids in ((frame, sites), (frame, sites[::-1]), (frame, ("B",)), (changed, sites)):
            expected = original(snap, ids)
            _assert_same_bits(encoder(snap, ids), expected)
            _assert_same_bits(encoder(snap, ids), expected)
        assert encoder(frame, ()).shape == (0, 8)
    assert len(cache) == 12
    encoder._replay_inputs = {}
    encoder(SimpleNamespace(**vars(frame)), sites)
    with torch.inference_mode():
        encoder(frame, sites)
    assert not encoder._replay_inputs
