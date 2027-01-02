"""V5 group replay must preserve each use of a shared embedding."""

import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from algorithms.ti_marl.experiments.critic_fit import fixed_prefix_credit
from algorithms.ti_marl.experiments.critic_groups import CriticGroupGraphs
from algorithms.ti_marl.experiments.critic_inputs import CriticSiteInputs
from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream
from algorithms.ti_marl.experiments.rollout_session import release_idle_segments
from algorithms.ti_marl.learning.prefix_ppo import credit_for_stages
from algorithms.ti_marl.policy.joint import PrefixCritic
from tests.test_ti_marl_actor_inputs import _assert_same_bits
from tests.test_ti_marl_critic_inputs import _snapshots
from tests.test_ti_marl_forty_ppo import profile_many
from tests.test_ti_marl_neural_replay import _model


@pytest.mark.parametrize("seed", [72203, 72204])
def test_group_replay_is_a_separate_v5_arm(tmp_path, seed):
    name = f"tm312-lab-gpu-groupcuda-{seed}"
    ref = _model(tmp_path / "ref", name.replace("groupcuda", "actorfitcuda"), seed)
    assert ref.learner.actor_fit_cuda and not ref.learner.critic_group_cuda
    model = _model(tmp_path / "run", name, seed)
    assert model.learner.actor_fit_cuda and model.learner.critic_group_cuda
    saved = model.save_checkpoint(tmp_path, 1631)
    payload = torch.load(saved, weights_only=False, map_location="cpu")
    assert payload["lab"] == dict(arm="groupcuda", run_name=name, seed=seed, version=1)
    model.learner.critic_group_cuda = False
    with pytest.raises(ValueError, match="identity"):
        model.save_checkpoint(tmp_path, 1631)
    with pytest.raises(ValueError, match="integrated"):
        _model(tmp_path, name, 1)


@pytest.fixture
def cuda():
    if not torch.cuda.is_available() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {
        ":16:8",
        ":4096:8",
    }:
        pytest.skip("Strict CUDA workspace required")
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield torch.device("cuda", torch.cuda.current_device())
    finally:
        torch.set_deterministic_debug_mode(previous)


def test_variable_groups_repeat_live_weights_and_split_gradients(cuda):
    torch.manual_seed(17)
    critic = SimpleNamespace(
        group_type=torch.nn.Embedding(3, 32, device=cuda),
        group_index={"a": 0, "b": 1, "c": 2},
    )
    weight = critic.group_type.weight
    cache = CriticGroupGraphs(critic, _capture_stream(cuda))
    lengths = (0, 3, 1, 2, 0, 5, 6, 3, 2)
    x = torch.randn(sum(lengths), 32, device=cuda, requires_grad=True)
    groups = tuple(
        tuple(SimpleNamespace(group_type=t) for t in s) for s in ("aba", "a", "bc", "baa")
    )

    def reference():
        rows = iter(x.split(lengths))
        outputs = []
        for site in groups:
            tokens = []
            for group in site:
                token = weight[critic.group_index[group.group_type]]
                part = next(rows)
                tokens.append(token + part.mean(0) if len(part) else token)
            outputs.append(torch.stack(tokens))
        return tuple(outputs)

    def prepare(*, matrix=False):
        return cache.prepare(critic, x, lengths, groups, matrix=matrix)

    try:
        with torch.no_grad():
            assert prepare() is None
        assert cache.prepare(critic, x.detach(), lengths, groups) is None
        for _ in range(5):
            assert prepare() is None
        for _ in range(3):
            with torch.no_grad():
                weight.mul_(-0.75)
                x.normal_()
            eager, captured = reference(), prepare()
            _assert_same_bits(eager, captured)
            upstream = tuple(torch.randn_like(out) for out in eager)

            def gradients(outputs):
                return torch.autograd.grad(outputs[::-1], (x, weight), upstream[::-1])

            expected = gradients(eager)
            _assert_same_bits(expected, gradients(captured))
            matrix = prepare(matrix=True)
            _assert_same_bits(torch.cat(eager), matrix)
            _assert_same_bits(
                expected, torch.autograd.grad(matrix, (x, weight), torch.cat(upstream))
            )
        assert cache.hits == 6 and len(cache.plans) == 1
        with torch.no_grad():
            weight.add_(0.25)
            x.neg_()
            fixed = cache.prepare(critic, x.detach(), lengths, groups, fixed=True)
            _assert_same_bits(reference(), fixed)
            assert cache.fixed_hits == 1
            assert cache.prepare(critic, x.detach(), lengths, groups[::-1], fixed=True) is None
        assert cache.prepare(critic, x, lengths, groups[::-1]) is None
        assert cache.prepare(critic, x, lengths[::-1], groups) is None
        with patch.object(torch.cuda, "mem_get_info", return_value=(0, 0)) as available:
            for _ in range(10):
                assert cache.prepare(critic, x, lengths, groups[::-1]) is None
            available.assert_called_once()
            assert prepare() is not None
        critic.group_type = torch.nn.Embedding(3, 32, device=cuda)
        assert prepare() is None
    finally:
        cache.close()
    assert not cache.plans and cache.weight is cache.stream is None


def test_routes_match_only_current_ordered_coefficients(tmp_path):
    compiler, frame, _ = _snapshots(tmp_path)
    critic = PrefixCritic(compiler.type_registry, d_model=32, relation_layers=1)
    ids = ("a", "b", "c", "d", "e")
    groups, constraints = [], []
    for i, site in enumerate(ids):
        row = tuple(
            replace(g, group_id=f"{site}{j}", owner_agent_id=site)
            for j, g in enumerate(frame.action_groups[:2])
        )
        groups.append(row)
        if site == "e":
            continue
        coefficients = ((1.0, 0.0), (1.0, 0.0), (1.0, -0.0), (0.0, 1.0))[i]
        constraints.append(
            replace(
                frame.constraints[0],
                owner_agent_id=site,
                upper_bound=2.0 + i,
                member_group_ids=tuple(g.group_id for g in row),
                member_group_coefficients=tuple((g.group_id, x) for g, x in zip(row, coefficients)),
            )
        )
    snapshot = replace(
        frame, agent_ids=ids, action_groups=sum(groups, ()), constraints=tuple(constraints)
    )

    def pack(enabled):
        return CriticSiteInputs._pack(
            critic,
            snapshot,
            groups,
            [()] * len(ids),
            torch.zeros(len(ids), 32),
            reuse_routes=enabled,
        ).connections

    expected, actual = pack(False), pack(True)
    _assert_same_bits(expected, actual)
    assert not torch.equal(actual[0][0], actual[1][0])
    assert actual[0][1] is actual[1][1]
    assert actual[0][1] is not actual[2][1] and actual[0][1] is not actual[3][1]
    assert actual[4] is None
    assert pack(True)[0][1] is not actual[0][1]


def test_group_replay_exact_ppo_and_gradient_order(cuda):
    reports = profile_many(
        sites=12,
        frames=6,
        size=9,
        width=32,
        layers=1,
        varied=True,
        arms=("actorfitcuda", "groupcuda"),
    )
    assert "replay_critic_groups_hits" not in reports["actorfitcuda"]
    trial = reports["groupcuda"]
    assert trial["replay_critic_groups_hits"] > 0
    assert trial["replay_critic_groups_plans"] == 1
    assert trial["critic_adam"] == 4


def test_fixed_prefixes_follow_recorded_sites_including_skips(cuda):
    rows = {
        f"site-{12 - i}": torch.tensor(
            [-0.0, 0.0, -0.0, -1.25, 0.375, 0.375][: i % 6 + 1], device=cuda
        )
        for i in range(12)
    }
    assert fixed_prefix_credit(rows, 1.0) is None
    with torch.no_grad():
        scale = 1.117
        actual = fixed_prefix_credit(rows, scale)
        expected = {
            k: credit_for_stages("V5-Choice-Critic", row, 0.0) / scale for k, row in rows.items()
        }
        assert tuple(actual) == tuple(expected)
        _assert_same_bits(actual, expected)
        assert fixed_prefix_credit(dict(rows, extra=rows["site-1"].double()), scale) is None


def test_fixed_groups_replay_current_weights_in_repeated_ppo(cuda):
    reports = profile_many(
        sites=12,
        frames=4,
        size=9,
        width=32,
        layers=1,
        varied=True,
        arms=("solvercuda", "typedcuda"),
        repeats=2,
    )
    assert "replay_critic_fixed_hits" not in reports["solvercuda"]
    assert "replay_critic_matrix_hits" not in reports["solvercuda"]
    assert "replay_critic_row_hits" not in reports["solvercuda"]
    row = reports["typedcuda"]
    for result in (row, *row["repetitions"]):
        assert result["replay_critic_fixed_hits"] == row["steps"]
        assert 0 < result["replay_critic_matrix_hits"] <= result["replay_critic_fit_hits"]
        assert result["replay_critic_row_hits"] == result["replay_critic_matrix_hits"]


def test_release_only_growing_idle_segments_of_one_native_device():
    mib = 2**20
    stats = {
        "reserved_bytes.all.current": 600 * mib,
        "active_bytes.all.current": 300 * mib,
        "inactive_split_bytes.all.current": 45 * mib,
    }
    with (
        patch.object(torch.cuda, "get_allocator_backend", return_value="native") as backend,
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as capture,
        patch.object(torch.cuda, "device_count", return_value=1) as count,
        patch.object(torch.cuda, "memory_stats", return_value=stats),
        patch.object(torch.cuda, "empty_cache") as release,
    ):
        device = torch.device("cuda")
        release_idle_segments(device, 0)
        stats["inactive_split_bytes.all.current"] = 44 * mib
        release_idle_segments(device, 600 * mib)
        release_idle_segments(torch.device("cpu"), 0)
        count.return_value = 2
        release_idle_segments(device, 0)
        count.return_value = 1
        backend.return_value = "cudaMallocAsync"
        release_idle_segments(device, 0)
        backend.return_value = "native"
        capture.return_value = True
        release_idle_segments(device, 0)
        release.assert_not_called()
        capture.return_value = False
        release_idle_segments(device, 0)
        release.assert_called_once_with()


def test_interrupted_group_replay_releases_graphs(cuda):
    seen = []
    original = CriticGroupGraphs.prepare

    def interrupt(cache, critic, *args, **kwargs):
        result = original(cache, critic, *args, **kwargs)
        if result is not None:
            seen.append((cache, critic))
            raise RuntimeError("group replay interrupted")
        return result

    with (
        patch.object(CriticGroupGraphs, "prepare", interrupt),
        pytest.raises(RuntimeError, match="group replay interrupted"),
    ):
        profile_many(sites=10, frames=3, size=6, width=32, layers=1, arms=("groupcuda",))
    ((cache, critic),) = seen
    assert not cache.plans and not cache.counts
    assert cache.stream is cache.weight is None
    assert critic._site_inputs is critic._site_graphs is critic._sequence_graphs is None
