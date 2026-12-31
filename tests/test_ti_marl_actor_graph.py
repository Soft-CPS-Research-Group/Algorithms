"""Verify exact replay across distinct masks, repeated reads and partial updates."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from algorithms.ti_marl.experiments.actor_graph import ActorReadGraphs
from algorithms.ti_marl.experiments.actor_inputs import ActorInputCache
from algorithms.ti_marl.learning.prefix_ppo import PrefixStep
from tests import test_ti_marl_actor_inputs
from tests.test_ti_marl_actor_inputs import _assert_same_bits, _recorded
from tests.test_ti_marl_neural_replay import _model
from tests.test_ti_marl_prefix import storage_site

device = test_ti_marl_actor_inputs.device


def test_repeated_actor_reads_and_mask_sizes(tmp_path, device):
    actor = _model(tmp_path, "tm312-lab-gpu-actorcuda-72203").actor
    _, frame = storage_site(tmp_path / "source")
    (site,) = frame.agent_ids
    keys = tuple(g.group_id for g in frame.groups_for(site))
    sample = _recorded(keys, 3)
    _, mode, power, skip = sample.choices
    narrow = replace(mode, allowed=(2, 0), behavior_parameters=(-1.0, -0.5))
    other = replace(power, lower=0.1, upper=0.95, unit_sample=0.91, behavior_parameters=(3.0, 1.1))
    choices = (mode, narrow, power, other, skip, *([mode] * 8))
    traces = {site: replace(sample, choices=choices)}
    step = SimpleNamespace(snapshot=frame, traces=traces)
    cache = ActorInputCache.for_actor(actor)

    def run(graphs):
        actor._read_graphs = graphs
        actor.zero_grad(set_to_none=True)
        replay = actor.replay(frame, traces, include_kl=True, prepared=cache.get(step))
        loss = torch.stack([p * (k + 0.1) - 0.01 * h for k, p, h, _ in replay[site]]).sum()
        loss.backward()
        return replay, {key: p.grad for key, p in actor.named_parameters()}

    graphs = ActorReadGraphs(actor)
    try:
        for _ in range(2):
            _assert_same_bits(run(None), run(graphs))
            if device == "cuda":
                assert set(graphs.plans) == set(range(1, 11))
                assert set(graphs.density.plans) == {(True, 2), (True, 3), (False, 2)}
            with torch.no_grad():
                actor.memory.key.weight.add_(0.05)
                actor.mode_heads["stationary_storage"].bias[1].sub_(100.0)
    finally:
        actor._read_graphs = None
        graphs.close()
    assert not graphs.plans and (graphs.density is None or not graphs.density.plans)


def test_invalid_record_releases_actor_plans_and_preserves_ledger(tmp_path, device):
    model = _model(tmp_path, "tm312-lab-gpu-actorcuda-72203")
    _, frame = storage_site(tmp_path / "source")
    (site,) = frame.agent_ids
    trace = _recorded(tuple(g.group_id for g in frame.groups_for(site)), 3)
    first, mode, power, last = trace.choices
    trace = replace(trace, choices=(first, mode, replace(power, unit_sample=1.1), last))
    step = PrefixStep(frame, {site: trace}, 0.5, {}, {}, True, False, 900.0)
    model.learner.rollout.add(step)
    with pytest.raises(ValueError) as original:
        model.actor.replay(frame, step.traces, include_kl=True)
    captured = []
    close = ActorReadGraphs.close

    def record(graphs):
        captured.append(graphs)
        close(graphs)

    with patch.object(ActorReadGraphs, "close", record), pytest.raises(ValueError) as actual:
        model.learner.update()
    assert str(original.value) == str(actual.value)
    assert bool(captured) == (device == "cuda")
    assert all(not g.plans and not g.density.plans for g in captured)
    assert model.actor._read_graphs is None and model.learner._actor_inputs is None
    assert model.learner.rollout.steps[0] is step
