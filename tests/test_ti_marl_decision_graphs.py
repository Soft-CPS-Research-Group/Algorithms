"""Verify exact V5 collection parameters, random draws and physical densities."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from algorithms.ti_marl.experiments.decision_graphs import DecisionGraphs
from tests import test_ti_marl_actor_inputs
from tests.test_ti_marl_actor_inputs import _recorded
from tests.test_ti_marl_integrated_profile import _bits
from tests.test_ti_marl_neural_replay import _model

device = test_ti_marl_actor_inputs.device


def _inputs(tmp_path, device):
    actor = _model(tmp_path, "tm312-lab-gpu-actorcuda-72203").actor.eval()
    actor.action_cuda = True
    _, mode, power, _ = _recorded(("a", "b"), 3).choices
    mode = replace(mode, allowed=(2, 0, 1))
    data = torch.linspace(-1, 1, 12 * actor.d_model, device=device).view(12, -1)
    return actor, mode, power, data


def _rng(device):
    return _bits((torch.get_rng_state(), torch.cuda.get_rng_state() if device == "cuda" else None))


@pytest.mark.parametrize("prefix_cuda", [False, True])
@torch.no_grad()
def test_decision_graphs_keep_draws_densities_and_rng(tmp_path, device, prefix_cuda):
    actor, mode, power, data = _inputs(tmp_path, device)
    actor.prefix_cuda = prefix_cuda
    choices = (
        mode,
        power,
        replace(mode, allowed=(2, 0)),
        replace(power, lower=0.1, upper=0.75, mode=2),
    )
    graphs = DecisionGraphs(actor)
    assert actor._decision_graphs is None

    def collect(plans):
        rng = np.random.default_rng(72204)
        values = []
        with patch.object(actor, "_decision_graphs", plans):
            for i in range(3):
                for j, choice in enumerate(choices):
                    c = replace(choice, margins_kw=(0.125 * i, None if i else -0.0))
                    state = tuple(data[i : i + j + 1])
                    values.append(actor._choose(c, data[8 + i], state, False, rng))
        return _bits((values, rng.bit_generator.state, rng.random()))

    before = _rng(device)
    try:
        graphs.prepare()
        assert collect(None) == collect(graphs)
        assert not graphs.plans and not graphs.hits
        for _ in range(2):
            graphs.prepare()
            assert collect(None) == collect(graphs)
            actor.condition.weight.add_(0.125)
            actor.mode_heads[mode.group_type].bias[1].sub_(5.0)
            actor.beta_heads[power.group_type].bias[0].add_(0.2)
            actor.memory.key.weight.mul_(0.75)
            data.mul_(-1.0)
        assert len(graphs.plans) == (4 if device == "cuda" else 0)
        assert graphs.hits == (24 if device == "cuda" else 0)
        assert graphs.score_hits == (12 if device == "cuda" and prefix_cuda else 0)
        assert _rng(device) == before
    finally:
        graphs.close()
    assert graphs.stream is None and graphs.power is None and not graphs.plans and not graphs.counts
    assert graphs.parameters(mode, data[0], (data[1],)) is None


@torch.no_grad()
def test_power_graph_clamps_endpoints_and_validates_once(tmp_path, device):
    if device != "cuda":
        pytest.skip("CUDA graph capture")
    actor, _, power, data = _inputs(tmp_path, device)
    actor.prefix_cuda = True
    graphs = DecisionGraphs(actor)
    try:
        graphs.prepare()
        state = (data[0], data[1])
        for _ in range(3):
            assert graphs.parameters(power, data[2], state) is None
        graphs.prepare()
        for draw in (0.0, 1.0, 1.0 - 2**-31, 1.0e-43, 0.123456789):
            choice = replace(power, lower=0.11, upper=0.765, scale_kw=3.01234)
            rng = Mock()
            rng.beta.return_value = draw
            expected = actor._choose(choice, data[2], state, False, rng)
            with patch.object(actor, "_decision_graphs", graphs):
                result = actor._choose(choice, data[2], state, False, rng)
            assert _bits(result) == _bits(expected)
            assert (
                rng.beta.call_count == 2
                and rng.beta.call_args_list[0] == rng.beta.call_args_list[1]
            )
        assert graphs.score_hits == 5
        rng = Mock()
        rng.beta.return_value = float("nan")
        with patch.object(actor, "_decision_graphs", graphs), pytest.raises(ValueError):
            actor._choose(power, data[2], state, False, rng)
        assert rng.beta.call_count == 1
    finally:
        graphs.close()


@torch.no_grad()
def test_only_owner_captures_and_workers_keep_separate_outputs(tmp_path, device):
    if device != "cuda":
        pytest.skip("CUDA concurrency")
    actor, mode, power, data = _inputs(tmp_path, device)
    graphs = DecisionGraphs(actor)
    graphs.prepare()
    calls = [
        (
            replace(mode if i % 2 else power, margins_kw=(float(i), -0.25)),
            data[i],
            (data[i + 1], data[i + 2]),
        )
        for i in range(8)
    ]

    @torch.no_grad()
    def worker(args):
        graphs.prepare()  # A worker cannot start a capture, even on a cache miss.
        return graphs.parameters(*args)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert list(pool.map(worker, calls)) == [None] * len(calls)
        assert not graphs.plans
        graphs.prepare()
        assert len(graphs.plans) == 2
        expected = []
        for c, group, state in calls:
            dist = actor._distribution(group, state, c, validate_args=False)
            if c.stage == "mode":
                expected.append(torch.stack((dist.probs, dist.logits)).double().cpu().numpy())
            else:
                expected.append(
                    tuple(torch.stack((dist.concentration1, dist.concentration0)).tolist())
                )
        with ThreadPoolExecutor(max_workers=2) as pool:
            actual = list(pool.map(worker, calls))
        assert _bits(actual) == _bits(expected)
        assert graphs.hits == len(calls)
    finally:
        graphs.close()


def test_decision_graphs_are_bounded_and_only_for_ordinary_inference(tmp_path, device):
    actor, mode, _, data = _inputs(tmp_path, device)
    graphs = DecisionGraphs(actor)
    args = mode, data[0], (data[1],)
    try:
        with torch.no_grad():
            graphs.prepare()
            assert graphs.parameters(mode, data[0].double(), (data[1],)) is None
            assert graphs.parameters(replace(mode, allowed=(0,)), *args[1:]) is None
            with actor.condition.register_forward_hook(lambda *_: None):
                assert graphs.parameters(*args) is None
        assert graphs.parameters(*args) is None
        assert not graphs.counts
        with torch.no_grad():
            for length in range(1, 8):
                for _ in range(3):
                    assert graphs.parameters(mode, data[0], tuple(data[1 : length + 1])) is None
            graphs.prepare()
            assert len(graphs.plans) == (6 if device == "cuda" else 0)
            assert graphs.parameters(mode, data[0], tuple(data[1:8])) is None
            if device == "cuda":
                with actor.condition.register_forward_hook(lambda *_: None):
                    assert graphs.parameters(*args) is None
                actor.mode_heads[mode.group_type].bias[0] = float("nan")
                assert graphs.parameters(*args) is None
                actor.condition.weight = torch.nn.Parameter(actor.condition.weight.clone())
                graphs.prepare()
                assert not graphs.plans
    finally:
        graphs.close()


@torch.no_grad()
@pytest.mark.parametrize("stage", ["prepare", "dispatch"])
def test_decision_failure_releases_plans(tmp_path, device, stage):
    if device != "cuda":
        pytest.skip("CUDA graph capture")
    actor, _, _, data = _inputs(tmp_path, device)
    contexts = {"a": (data[0], {}), "b": (data[1], {})}
    graphs = actor._decision_graphs = DecisionGraphs(actor)
    graphs.prepare()
    fault = RuntimeError("interrupted")
    failing = (
        patch.object(graphs, "prepare", side_effect=fault)
        if stage == "prepare"
        else patch("algorithms.ti_marl.policy.joint.dispatch_sites", side_effect=fault)
    )
    with (
        patch.object(actor, "_contexts", return_value=contexts),
        failing,
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        actor(None)
    assert actor._decision_graphs is graphs.actor is graphs.stream is None
    assert not graphs.counts and not graphs.plans
