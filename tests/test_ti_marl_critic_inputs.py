"""V5 site preparation must preserve group relations, local routing and gradients."""

from dataclasses import replace
from unittest.mock import patch

import torch

from algorithms.ti_marl.contracts.models import LocalConstraint
from algorithms.ti_marl.experiments.constraint_graphs import ConstraintGraphs
from algorithms.ti_marl.experiments.critic_inputs import CriticSiteInputs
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
