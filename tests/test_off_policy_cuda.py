"""CPU-compatible actor proposals, including the state kept for joint replay."""

import pytest
import torch

from algorithms.comparators.off_policy import OffPolicyLearner
from algorithms.configuration.comparators import MADDPGSettings, MATD3Settings


def _learner(family):
    settings = MADDPGSettings if family == "ThesisMADDPG" else MATD3Settings
    hp = settings(
        typed_interfaces_dir="unused",
        simulator_bindings_path="unused",
        reference_sites=40,
        hidden_size=32,
    )
    learner = OffPolicyLearner(family, 97, 3, range(40), hp).eval()
    assert learner._use_actor_cuda
    return learner


def _inputs():
    rows = torch.randn(40, 97)
    masks = torch.rand(40, 3, 3) > 0.4
    masks[..., 0] |= ~masks.any(-1)
    bounds = torch.rand(40, 3, 3, 2).sort(-1).values
    bounds[~masks] = 0
    return rows, masks, bounds


def _compare(learner, inputs):
    state = torch.get_rng_state()
    learner._use_actor_cuda = False
    expected = learner.propose(*inputs, deterministic=True, warmup=False)
    learner._use_actor_cuda = True
    actual = learner.propose(*inputs, deterministic=True, warmup=False)
    assert torch.equal(state, torch.get_rng_state())
    for left, right in zip(expected, actual, strict=True):
        assert left.dtype == right.dtype and left.device == right.device
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))


def test_actor_cuda_failure_returns_the_original_cpu_proposal(caplog):
    learner = _learner("ThesisMADDPG")

    def incompatible_backend(*args):
        raise RuntimeError("different reduction")

    learner._cuda_actors = incompatible_backend
    _compare(learner, _inputs())
    assert not learner._use_actor_cuda
    assert learner._cuda_actors is None
    assert "different reduction" in caplog.text


@pytest.mark.parametrize("family", ["ThesisMADDPG", "ThesisMATD3"])
def test_matched_cuda_keeps_all_cpu_proposal_bits_and_refreshes_weights(family):
    if not (
        torch.cuda.is_available()
        and torch.backends.mkl.is_available()
        and torch.backends.cpu.get_cpu_capability() == "AVX2"
        and torch.get_num_threads() == 1
    ):
        pytest.skip("Requires CUDA and one CPU thread with AVX2 MKL")
    pytest.importorskip("triton")
    torch.manual_seed(22)
    learner = _learner(family)
    state_keys = tuple(learner.state_dict())
    _compare(learner, _inputs())
    assert learner._cuda_actors is not None
    cache = learner._cuda_actors._layers
    for _ in range(4):
        _compare(learner, _inputs())
        assert learner._cuda_actors._layers is cache
    with torch.no_grad():
        learner.actors[0][-1].bias.add_(1)
    _compare(learner, _inputs())
    assert learner._cuda_actors._layers is not cache
    assert tuple(learner.state_dict()) == state_keys


@pytest.mark.parametrize("family", ["ThesisMADDPG", "ThesisMATD3"])
def test_missing_gpu_and_explicit_cpu_skip_cuda(family, monkeypatch):
    learner = _learner(family)
    inputs = _inputs()
    calls = []

    def unavailable():
        calls.append(True)
        return False

    monkeypatch.setattr(torch.cuda, "is_available", unavailable)
    _compare(learner, inputs)
    assert not learner._use_actor_cuda and learner._cuda_actors is None
    learner.propose(*inputs, deterministic=True, warmup=False)
    assert calls == [True]
