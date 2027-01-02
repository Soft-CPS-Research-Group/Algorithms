"""Integration edges for the packed critic and the batched actor checks."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from algorithms.ti_marl.experiments.actor_inputs import ActorInputCache
from algorithms.ti_marl.experiments.input_buffer import transfer_replay_inputs
from algorithms.ti_marl.experiments.prefix_sequences import CriticSequenceGraphs
from algorithms.ti_marl.experiments.replay_validation import ReplayValidation
from algorithms.ti_marl.policy.joint import Choice, SiteTrace
from tests import test_ti_marl_actor_inputs
from tests.test_ti_marl_actor_inputs import _assert_same_bits, _recorded
from tests.test_ti_marl_neural_replay import _model
from tests.test_ti_marl_policy_runtime import compile_snapshot
from tests.test_ti_marl_prefix import storage_site

device = test_ti_marl_actor_inputs.device


def test_packed_traces_preserve_site_order_across_empty_and_forced_prefixes(tmp_path, device):
    _, frame = compile_snapshot(
        tmp_path / "source", buildings=("Building_3", "Building_2", "Building_1")
    )
    ref = _model(tmp_path / "control", "tm312-lab-gpu-integratedref-72203").actor
    actor = _model(tmp_path / "trial", "tm312-lab-gpu-integrated-72203").actor
    traces = {}
    for site, n in zip(frame.agent_ids, (1, 0, 3), strict=True):
        group = next(g for g in frame.groups_for(site) if g.group_type == "stationary_storage")
        key = group.group_id
        mode = Choice(key, group.group_type, "mode", 0, (0,))
        draw = replace(mode, allowed=(2, 0, 1))
        choices = (mode, draw, mode) if n == 3 else (mode,) * n
        traces[site] = SiteTrace((key,), choices)
    step = SimpleNamespace(snapshot=frame, traces=traces)
    cache = ActorInputCache.for_actor(actor)
    assert len(list(cache.get(step))) == 2
    expected = ref.replay(frame, traces, include_kl=True)
    actual = actor.replay(frame, traces, include_kl=True, prepared=cache.get(step))
    _assert_same_bits(expected, actual)


def test_invalid_parameters_and_samples_raise_original_error(tmp_path, device):
    _, frame = storage_site(tmp_path / "source")
    (site,) = frame.agent_ids
    trace = _recorded(tuple(g.group_id for g in frame.groups_for(site)), 3)
    ref = _model(tmp_path / "ref", "tm312-lab-gpu-integratedref-72203").actor
    fast = _model(tmp_path / "candidate", "tm312-lab-gpu-integrated-72203").actor
    for index, change in (
        (1, dict(behavior_parameters=(float("nan"), 1.0, 0.0))),
        (2, dict(behavior_parameters=(1.0, -1.0))),
        (2, dict(behavior_parameters=(0.0, 1.0))),
        (2, dict(unit_sample=1.2)),
        (2, dict(unit_sample=float("nan"))),
    ):
        choices = list(trace.choices)
        choices[index] = replace(choices[index], **change)
        traces = {site: replace(trace, choices=tuple(choices))}
        with pytest.raises(ValueError) as original:
            ref.replay(frame, traces, include_kl=True)
        with patch.object(fast, "_replay", wraps=fast._replay) as calls:
            with pytest.raises(ValueError) as trial:
                step = SimpleNamespace(snapshot=frame, traces=traces)
                prepared = ActorInputCache.for_actor(fast).get(step)
                fast.replay(frame, traces, include_kl=True, prepared=prepared)
            assert calls.call_count == 2
        assert str(trial.value) == str(original.value)
    for actor in (ref, fast):
        with torch.no_grad():
            actor.mode_heads["stationary_storage"].bias[0] = float("nan")
        with pytest.raises(ValueError, match="logits"):
            actor.replay(frame, {site: trace}, include_kl=True)


def test_one_batch_per_kl_replay_only(tmp_path, device):
    _, frame = storage_site(tmp_path / "source")
    (site,) = frame.agent_ids
    traces = {site: _recorded(tuple(g.group_id for g in frame.groups_for(site)), 3)}
    actor = _model(tmp_path / "candidate", "tm312-lab-gpu-integrated-72203").actor
    with patch.object(
        ReplayValidation, "valid", autospec=True, side_effect=ReplayValidation.valid
    ) as calls:
        with torch.no_grad():
            actor(frame)
        actor.replay(frame, traces)
        assert calls.call_count == 0
        actor.replay(frame, traces, include_kl=True)
        assert calls.call_count == 1
        (checks,) = calls.call_args.args
        assert len(checks.logits) == len(checks.alphas) == len(checks.betas) == 2
        assert len(checks.indices[3]) == len(checks.samples) == 1


@pytest.mark.parametrize("width", [128, 256])
def test_multisite_gradients_and_fallback_for_long_prefixes(tmp_path, device, width):
    if device != "cuda":
        pytest.skip("Only CUDA uses sequence graphs")
    from algorithms.ti_marl.policy.joint import PrefixCritic

    compiler, frame = compile_snapshot(
        tmp_path, buildings=("Building_3", "Building_2", "Building_1")
    )
    torch.manual_seed(72203)
    critic = PrefixCritic(
        compiler.type_registry, d_model=width, relation_layers=2, centralised=True
    ).cuda()
    cases = []
    for lengths in [(0, 3, 3), (2, 1, 3), (9, 10, 0)]:
        traces = {}
        for site, n in zip(frame.agent_ids, lengths):
            group = next(g for g in frame.groups_for(site) if g.group_type == "stationary_storage")
            choices = tuple(
                Choice(group.group_id, group.group_type, "mode", i % 3, (0, 1, 2)) for i in range(n)
            )
            traces[site] = SiteTrace(
                (group.group_id,),
                (*choices, Choice(group.group_id, group.group_type, "inapplicable", 0)),
            )
        cases.append(traces)

    def collect(graphs):
        critic._sequence_graphs = graphs
        critic.zero_grad(set_to_none=True)
        values = [critic.prefix_values(frame, traces, include_community=True) for traces in cases]
        terms = [
            (v - i * 0.1).square().mean()
            for row, base in values
            for i, v in enumerate([*row.values(), base])
        ]
        torch.stack(terms).sum().backward()
        with torch.no_grad():
            fixed = [critic.prefix_values(frame, traces) for traces in cases]
        return values, fixed, {k: p.grad for k, p in critic.named_parameters()}

    graphs = CriticSequenceGraphs(next(critic.parameters()).device)
    steps = [SimpleNamespace(snapshot=frame, traces=traces) for traces in cases]
    graphs.prepare(critic, steps)
    assert len(graphs.inputs) == 8  # One ten-decision trace exceeds the capture limit.
    assert all(not x.requires_grad for tensors in graphs.inputs.values() for x in tensors)
    try:
        for _ in range(2):
            _assert_same_bits(collect(None), collect(graphs))
            assert set(graphs.plans) == {1, 2, 3, 4, 10}
            with torch.no_grad():
                critic.memory.value.weight.add_(0.1)
    finally:
        critic._sequence_graphs = None
        graphs.close()
    assert not graphs.plans and not graphs.inputs
    assert CriticSequenceGraphs(next(critic.parameters()).device).stream is graphs.stream


def test_custom_critic_memory_and_alternate_activation_stay_eager(tmp_path):
    from algorithms.ti_marl.policy.joint import PrefixMemory

    class ResidualMemory(PrefixMemory):
        def read(self, prefix, query):
            return super().read(prefix, query) + query

    model = _model(tmp_path, "tm312-lab-gpu-integrated-72203")
    critic = model.critic
    trace = SiteTrace((), ())
    # The eligibility guard must run before CUDA capture or allocation.
    graphs = object.__new__(CriticSequenceGraphs)
    assert graphs.accepts(critic, trace)
    with patch.object(critic, "memory", ResidualMemory(32, critic.memory.mode_count)):
        assert not graphs.accepts(critic, trace)
    critic.value_head[1] = torch.nn.GELU(approximate="tanh")
    assert not graphs.accepts(critic, trace)


@pytest.mark.parametrize("arm", ["integrated", "solvercuda", "typedcuda"])
def test_inputs_are_local_and_ordered_even_after_centralised_credit(tmp_path, device, arm):
    model = _model(tmp_path, f"tm312-lab-gpu-{arm}-72203")
    actor, critic = model.actor, model.critic
    a, c = actor.encoder, critic.encoder
    assert critic.centralised and type(a) is type(c)
    _, frame = compile_snapshot(tmp_path / "source")
    x, y = frame.agent_ids
    different = replace(
        frame,
        observation_parts=tuple(
            replace(p, values=tuple(v + 17 for v in p.values), estimated=True)
            if p.owner_agent_id == y and p.scope == "local" and p.policy_input
            else p
            for p in frame.observation_parts
        ),
    )
    _, one = compile_snapshot(tmp_path / "single", buildings=(x,))
    frames = (frame, different, replace(frame, agent_ids=(y, x)), one)
    traces = {}
    for site in frame.agent_ids:
        g = next(g for g in frame.groups_for(site) if g.group_type == "stationary_storage")
        choice = Choice(g.group_id, g.group_type, "mode", 1, (0, 1, 2))
        traces[site] = SiteTrace((g.group_id,), (choice,))

    def requests(s):
        return [(s, site) for site in s.agent_ids]

    with torch.no_grad():
        original = [actor._contexts(s) for s in frames]
        expected = actor.replay(frame, traces, include_kl=True)[x]
        assert expected
        _assert_same_bits(original[0][x], original[1][x])
        assert not torch.equal(original[0][y][0], original[1][y][0])
        for enc in (a, c):
            enc.begin_replay_preparation_cache()
        try:
            for s in frames:
                critic.prefix_values(s, include_community=True)
            original_cache = dict(c._replay_preparation_cache)
            assert len(original_cache) == len(frames)
            transfer_replay_inputs(critic, actor)
            assert not c._replay_preparation_cache
            with patch.object(
                a, "_feature_array", side_effect=AssertionError("unexpected rebuild")
            ):
                for s in frames:
                    req = requests(s)
                    prepared = a._prepared_requests(req)
                    assert prepared is original_cache[tuple((id(s), site) for _, site in req)]
                    assert all(
                        not t.requires_grad and t.grad_fn is None for t in prepared.tensors.values()
                    )
                    assert prepared.parts_by_request == tuple(
                        tuple(p for p in s.parts_for(site) if p.policy_input) for _, site in req
                    )
                actual = [actor._contexts(s) for s in frames]
                for s in (frame, different):
                    _assert_same_bits(expected, actor.replay(s, traces, include_kl=True)[x])
            _assert_same_bits(original, actual)
            assert a._prepared_requests(requests(frame)[::-1]) is not a._prepared_requests(
                requests(frame)
            )
            assert a._prepared_requests(requests(replace(frame))) is not a._prepared_requests(
                requests(frame)
            )
        finally:
            for enc in (a, c):
                enc.end_replay_preparation_cache()


def test_restricted_views_and_mismatched_registries_keep_independent_inputs(tmp_path, device):
    model = _model(tmp_path, "tm312-lab-gpu-integrated-72203")
    _, frame = compile_snapshot(tmp_path / "source")
    actor, critic = model.actor, model.critic
    a, c = actor.encoder, critic.encoder
    for enc in (a, c):
        enc.begin_replay_preparation_cache()
    try:
        req = [(frame, site) for site in frame.agent_ids]
        item = c._prepared_requests(req)
        for obj, key, value in (
            (actor, "fixed_allocation_modes", {}),
            (actor, "charger_only", True),
            (critic, "fixed_allocation", True),
            (critic, "charger_only", True),
            (a, "scope_index", {}),
            (c, "sensor_index", {}),
            (a, "_replay_preparation_cache_enabled", False),
        ):
            with patch.object(obj, key, value):
                transfer_replay_inputs(critic, actor)
                assert not a._replay_preparation_cache
                assert c._prepared_requests(req) is item
        other = a._prepared_requests(req)
        transfer_replay_inputs(critic, actor)
        assert a._prepared_requests(req) is other and other is not item
    finally:
        for enc in (a, c):
            enc.end_replay_preparation_cache()


def test_interrupted_critic_releases_all_packed_inputs(tmp_path, device):
    from algorithms.ti_marl.learning.prefix_ppo import PrefixStep

    _, frame = storage_site(tmp_path / "source")
    model = _model(tmp_path, "tm312-lab-gpu-integrated-72203")
    (site,) = frame.agent_ids
    groups = tuple(g.group_id for g in frame.groups_for(site))
    step = PrefixStep(frame, {site: _recorded(groups, 3)}, 0.5, {}, {}, True, False, 900.0)
    learner = model.learner
    learner.rollout.add(step)
    plans = []

    def interrupted(*args, **kwargs):
        if device == "cuda":
            current = learner.critic._sequence_graphs
            assert current.inputs
            plans.append(current)
        raise RuntimeError("interrupted")

    with (
        patch.object(learner.critic, "prefix_values", interrupted),
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        learner.update()
    assert learner.critic._sequence_graphs is None and learner._actor_inputs is None
    assert all(not g.plans and not g.inputs for g in plans)
    assert learner.rollout.steps[0] is step
    assert all(
        not net.encoder._replay_preparation_cache_enabled for net in (learner.actor, learner.critic)
    )
