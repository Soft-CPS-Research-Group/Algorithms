"""V5 site preparation must preserve group relations, local routing and gradients."""

from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from algorithms.ti_marl.contracts.models import LocalConstraint
from algorithms.ti_marl.experiments.constraint_graphs import ConstraintGraphs
from algorithms.ti_marl.experiments.critic_fit import CriticFit
from algorithms.ti_marl.experiments.critic_groups import CriticGroupGraphs
from algorithms.ti_marl.experiments.critic_inputs import CriticSiteInputs
from algorithms.ti_marl.experiments.critic_site_graphs import CriticSiteGraphs
from algorithms.ti_marl.experiments.prefix_sequences import CriticSequenceGraphs
from algorithms.ti_marl.policy.joint import Choice, ConstraintMessages, PrefixCritic, SiteTrace
from tests import test_ti_marl_actor_inputs
from tests.test_ti_marl_actor_inputs import _assert_same_bits
from tests.test_ti_marl_policy_runtime import compile_snapshot

device = test_ti_marl_actor_inputs.device


def test_constraint_graph_keeps_separate_site_gradients_and_current_limits(device):
    torch.manual_seed(72203)
    module = ConstraintMessages(32, 2).to(device)
    inputs = torch.randn(9, 3, 32, device=device, requires_grad=True)
    features = torch.randn(9, 2, 8, device=device)
    adjacency = torch.randn(9, 2, 3, device=device)
    adjacency[4, :, 1] = 0.0
    plans = ConstraintGraphs(module)

    def evaluate(graphs):
        module.zero_grad(set_to_none=True)
        inputs.grad = None
        with patch.object(module, "_rollout_graphs", graphs, create=True):
            outputs = []
            for site, data, edges in zip(inputs, features, adjacency):
                prepared = data, *module._routing(edges)
                result = module(dict(zip("abc", site)), (), prepared=prepared)
                outputs.append(torch.stack(list(result.values())))
            total = torch.stack(outputs)
            if torch.is_grad_enabled():
                total.square().sum().backward()
            return total, inputs.grad, [p.grad for p in module.parameters()]

    _assert_same_bits(evaluate(None), evaluate(plans))
    with torch.no_grad():
        module.limit_encoder.weight.add_(0.1)
        features.mul_(-1)
        _assert_same_bits(evaluate(None), evaluate(plans))
    _assert_same_bits(evaluate(None), evaluate(plans))
    assert plans.hits == (24 if device == "cuda" else 0)
    plans.close()
    assert not plans.plans


def _snapshots(tmp_path):
    compiler, frame = compile_snapshot(
        tmp_path, buildings=("Building_3", "Building_2", "Building_1")
    )
    a, b, empty = frame.agent_ids
    x, y = (
        next(g for g in frame.groups_for(site) if g.group_type == "stationary_storage")
        for site in (a, b)
    )
    spare = replace(x, group_id="spare", module_id="absent")
    weighted = LocalConstraint(
        "pair",
        a,
        "group_import_limit_kw",
        upper_bound=2.0,
        member_group_ids=(x.group_id, spare.group_id),
        member_group_coefficients=((x.group_id, 0.5), (spare.group_id, -1.0)),
    )
    other = LocalConstraint("ignored", b, "export_limit_kw", member_group_ids=(spare.group_id,))
    first = replace(
        frame,
        action_groups=(spare, x, y),
        constraints=(
            weighted,
            other,
            LocalConstraint("phase", a, "export_phase_L1_kw", lower_bound=-0.0),
            LocalConstraint("absent", empty, "group_import_limit_kw"),
            LocalConstraint("inactive", b, "group_import_limit_kw", active=False),
        ),
    )
    # Same time step and topology version, new site order and incidence.
    second = replace(
        first,
        agent_ids=(empty, b, a),
        action_groups=(y, x, spare),
        constraints=(replace(other, member_group_ids=()), replace(weighted, upper_bound=0.1)),
    )
    return compiler, first, second


def test_critic_inputs_keep_gradients_and_local_membership(tmp_path, device):
    compiler, first, second = _snapshots(tmp_path)
    torch.manual_seed(72203)
    critic = PrefixCritic(compiler.type_registry, d_model=32, relation_layers=2).to(device)
    assert critic._site_inputs is None
    cache = CriticSiteInputs(critic)

    def evaluate(prepared):
        critic.zero_grad(set_to_none=True)
        outputs, fixed = [], []
        with patch.object(critic, "_site_inputs", prepared):
            for frame in (first, second):
                traces = {}
                for site in frame.agent_ids:
                    groups = frame.groups_for(site)
                    order = tuple(g.group_id for g in reversed(groups))
                    choices = tuple(
                        Choice(g.group_id, g.group_type, "mode", 0, (0, 1, 2)) for g in groups
                    )
                    traces[site] = SiteTrace(order, choices)
                values, community = critic.prefix_values(frame, traces, include_community=True)
                outputs.append((values, community))
                loss = torch.stack([x.square().mean() for x in values.values()]).sum()
                (loss + community.square()).backward()
                with torch.no_grad():
                    fixed.append(critic.prefix_values(frame))
        return outputs, fixed, {k: p.grad for k, p in critic.named_parameters()}

    _assert_same_bits(evaluate(None), evaluate(cache))
    assert len(cache.entries) == 2
    _, data = cache.entries[id(first)]
    assert not len(data.indices[0][0]) and len(data.indices[0][1])
    assert data.connections[1:] == (None, None)
    assert data.connections[0][0].shape == (2, 8)
    for features in (data.counts, data.inventory, *data.connections[0]):
        assert not features.requires_grad and features.grad_fn is None
    with torch.no_grad():
        critic.site_inventory.weight.add_(0.1)
        critic.connections.limit_encoder.weight.sub_(0.03)
    reference = evaluate(None)
    with patch.object(cache, "_pack", side_effect=AssertionError("repeated preparation")):
        _assert_same_bits(reference, evaluate(cache))
    cache.close()
    assert not cache.entries


def test_noncentralised_or_temporary_site_views_stay_eager(tmp_path, device):
    compiler, first, _ = _snapshots(tmp_path)
    critic = PrefixCritic(compiler.type_registry, d_model=32, relation_layers=1).to(device)
    cache = CriticSiteInputs(critic)
    local = critic.group_type.weight
    for name, value in (("centralised", False), ("fixed_allocation", True), ("charger_only", True)):
        with patch.object(critic, name, value):
            assert cache.get(critic, first, (), (), local) is None
    assert cache.get(critic, first, (), (), local.double()) is None
    cache.close()
    assert cache.get(critic, first, (), (), local) is None


def test_compact_gather_requires_disjoint_observation_rows(tmp_path, device):
    compiler, frame, _ = _snapshots(tmp_path)
    critic = PrefixCritic(compiler.type_registry, d_model=32, relation_layers=2).to(device)
    spare, x, y = frame.action_groups
    shared = replace(frame, action_groups=(replace(spare, module_id=x.module_id), x, y))
    cache = CriticSiteInputs(critic, compact=True)

    def evaluate(prepared):
        critic.zero_grad(set_to_none=True)
        with patch.object(critic, "_site_inputs", prepared):
            outputs = [critic.prefix_values(s) for s in (frame, shared)]
            torch.stack([v.sum() for values in outputs for v in values.values()]).sum().backward()
        return outputs, [p.grad for p in critic.parameters()]

    _assert_same_bits(evaluate(None), evaluate(cache))
    assert cache.entries[id(frame)][1].disjoint is not None
    assert cache.entries[id(shared)][1].disjoint is None
    cache.close()


@pytest.mark.parametrize(
    "pack,fit,typed",
    [(False, False, False), (True, False, False), (True, True, False), (True, True, True)],
)
def test_site_graphs_keep_order_skips_live_weights_and_gradients(tmp_path, device, pack, fit, typed):
    if device != "cuda":
        pytest.skip("CUDA graph capture")
    compiler, first, second = _snapshots(tmp_path)
    torch.manual_seed(72204)
    critic = PrefixCritic(compiler.type_registry, d_model=32, relation_layers=2).to(device)
    a = first.agent_ids[0]
    if pack:
        _, b, empty = first.agent_ids
        # Both sites need layouts, one with a single group, the other with
        # repeated tokens and skipped choices. Preserve the differing order.
        first, second = (
            replace(
                frame,
                agent_ids=tuple(s for s in frame.agent_ids if s != empty),
                constraints=(
                    *frame.constraints,
                    LocalConstraint("extra", b, "export_phase_L1_kw", lower_bound=-0.0),
                ),
            )
            for frame in (first, second)
        )
    if typed:
        # Six recorded orders exceed the five-plan budget even before the
        # other site. Incidence and typed observation order must not move.
        # Three and five groups also exercise the matrix path with uneven
        # site rows once the group graph has warmed up.
        extra = (
            replace(first.groups_for(a)[0], group_id="third", module_id="absent-third"),
            *(
                replace(first.groups_for(b)[0], group_id=f"b{i}", module_id=f"absent-b{i}")
                for i in range(4)
            ),
        )
        first, second = (
            replace(frame, action_groups=(*frame.action_groups, *extra))
            for frame in (first, second)
        )
    steps = []
    for i, frame in enumerate((first, second) * (12 if typed else 7)):
        traces = {}
        for site in frame.agent_ids:
            groups = frame.groups_for(site)
            order = tuple(g.group_id for g in groups)
            choices = tuple(
                Choice(g.group_id, g.group_type, "mode", i % 3, (0, 1, 2)) for g in groups
            )
            if site == a:
                # Same layout and extensions, but different skip positions,
                # changing limits, both group orders and repeated group IDs.
                if typed:
                    choices = tuple(permutations(choices))[(i // 2) % 6]
                    order = tuple(c.group_id for c in choices)
                elif frame is first:
                    order = order[::-1]
                power = replace(
                    choices[0],
                    stage="power",
                    lower=0.1,
                    upper=0.9,
                    scale_kw=2.0,
                    fraction=(i + 1) / 16,
                )
                skip = replace(choices[1], stage="inapplicable")
                choices = (*choices, skip, power) if i % 4 < 2 else (skip, *choices, power)
            traces[site] = SiteTrace(order, choices)
        steps.append(SimpleNamespace(snapshot=frame, traces=traces))

    def evaluate(cache=None, sequences=None, sites=None, fitting=None):
        critic.zero_grad(set_to_none=True)
        with (
            patch.object(critic, "_site_inputs", cache),
            patch.object(critic, "_sequence_graphs", sequences),
            patch.object(critic, "_site_graphs", sites),
        ):
            outputs = []
            for i, s in enumerate(steps):
                batch = (1, 3, 32)[i % 3]
                targets = {
                    site: (i + 1.25) / (j + 1) for j, site in enumerate(s.snapshot.agent_ids)
                }
                token = fitting.begin(s, targets, batch) if fitting else None
                values, c = critic.prefix_values(
                    s.snapshot, s.traces, include_community=True, _fit=token
                )
                outputs.append((values, c))
                if pack and torch.is_grad_enabled():
                    # The PPO loop completes one backward per transition.
                    base = (c - 0.7).square() if i % 2 else None
                    if token is not None and token.ready:
                        loss = token.backward(base)
                    else:
                        terms = [(v - targets[k]).square().mean() for k, v in values.items()]
                        if base is not None:
                            terms.append(base)
                        loss = torch.stack(terms).sum()
                        (loss / batch).backward()
                    outputs.append(loss.detach())
            if not pack and torch.is_grad_enabled():
                torch.stack(
                    [x.square().mean() for values, c in outputs for x in (*values.values(), c)]
                ).sum().backward()
        return outputs, {k: p.grad for k, p in critic.named_parameters()}

    cache = CriticSiteInputs(critic, compact=True)
    sequences = CriticSequenceGraphs(critic.group_type.weight.device)
    sites = CriticSiteGraphs(critic, pack=pack, fit=fit, typed=typed)
    if typed:
        cache.group_graphs = CriticGroupGraphs(critic, sites.stream)
    fitting = CriticFit(sites) if fit else None
    try:
        sequences.prepare(critic, steps)
        _assert_same_bits(evaluate(), evaluate(cache, sequences, sites, fitting))
        if typed:
            # Two sites and two distinct electrical layouts per site. Each
            # captures on its sixth occurrence. The first site has six
            # permutations and the second one has a fixed order.
            assert len(sites.plans) == 4
            assert set(sites.orders) == {*permutations(range(3)), tuple(range(5))}
            assert fitting.hits == len(steps) - 12
            assert fitting.matrix_hits > 0 and fitting.row_hits == 0
            groups = [first.groups_for(s) for s in first.agent_ids]
            routes = cache.entries[id(first)][1].connections

            def layouts():
                return sites._layouts(critic, first.agent_ids, groups, routes, steps[0].traces)

            with patch.object(critic, "_sequence_graphs", sequences):
                with patch.object(sequences, "supports", wraps=sequences.supports) as check:
                    assert len(layouts()) == len(first.agent_ids)
                    check.assert_called_once_with(critic)
                with patch.object(critic.value_head[1], "approximate", "tanh"):
                    assert layouts() is None
                with patch.object(sequences, "max_length", 2):
                    assert layouts() is None
                assert layouts() is not None
        if fit:
            assert fitting.hits
            for flag in ("unresolved", "supervised"):
                step = SimpleNamespace(
                    snapshot=first,
                    traces={**steps[0].traces, a: replace(steps[0].traces[a], **{flag: True})},
                )
                assert fitting.begin(step, {}, 32) is None
        assert sites.hits >= 4
        assert bool(sites.packed_hits) == pack
        assert all(p.features.stride(0) % 4 == 0 for p in sites.plans.values())
        with torch.no_grad():
            critic.memory.order_encoder.weight_ih_l0.mul_(0.75)
            critic.value_head[0].bias.sub_(0.2)
            critic.connections.limit_encoder.weight.add_(0.01)
            critic.memory.token.bias.mul_(-1)
            _assert_same_bits(evaluate(), evaluate(cache, sequences, sites, fitting))
        _assert_same_bits(evaluate(), evaluate(cache, sequences, sites, fitting))
    finally:
        if fitting is not None:
            fitting.close()
            assert (
                not fitting.entries
                and not fitting.scales
                and not fitting.totals
                and not fitting.adders
            )
        if cache.group_graphs is not None:
            cache.group_graphs.close()
        sites.close()
        sequences.close()
        cache.close()
    assert sites.stream is None and not sites.plans and not sites.orders


def test_site_capture_is_disabled_for_custom_memory_or_hooks(tmp_path, device):
    compiler, _, _ = _snapshots(tmp_path)
    critic = PrefixCritic(compiler.type_registry, d_model=32, relation_layers=1).to(device)
    with patch.object(critic.memory, "extend", wraps=critic.memory.extend):
        assert CriticSiteGraphs(critic).stream is None
    with critic.memory.key.register_forward_hook(lambda *_: None):
        assert CriticSiteGraphs(critic).stream is None
