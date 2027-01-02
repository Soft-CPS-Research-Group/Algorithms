"""V5 actor route preparation must preserve site order, sampling and gradients."""

from dataclasses import replace
from unittest.mock import patch

import torch

from algorithms.ti_marl.contracts.models import LocalConstraint
from algorithms.ti_marl.experiments.actor_routes import ActorRoutes, actor_group_inputs
from algorithms.ti_marl.policy.joint import Choice, JointActor, SiteTrace
from tests import test_ti_marl_actor_inputs
from tests.test_ti_marl_critic_inputs import _snapshots
from tests.test_ti_marl_integrated_profile import _bits
from tests.test_ti_marl_prefix import storage_site

device = test_ti_marl_actor_inputs.device


def _actor(compiler, device):
    return (
        JointActor(
            compiler.type_registry,
            variant="V5-Choice-Critic",
            d_model=32,
            relation_layers=2,
            group_context_kind="action_conditioned",
        )
        .to(device)
        .eval()
    )


def test_actor_routes_keep_local_contexts_replay_and_gradients(tmp_path, device):
    compiler, first, second = _snapshots(tmp_path)
    torch.manual_seed(72203)
    actor = _actor(compiler, device).train()
    assert actor._routes is None
    cache = ActorRoutes(actor)

    def evaluate(routes):
        actor.zero_grad(set_to_none=True)
        results = []
        with (
            patch.object(actor, "_routes", routes),
            patch.object(actor, "action_cuda", routes is not None),
        ):
            for frame in (first, second):
                with torch.no_grad():
                    contexts = actor._contexts(frame)
                assert tuple(contexts) == frame.agent_ids
                traces = {}
                for site in frame.agent_ids:
                    groups = frame.groups_for(site)
                    assert tuple(contexts[site][1]) == tuple(g.group_id for g in groups)
                    order = tuple(g.group_id for g in reversed(groups))
                    choices = tuple(
                        Choice(g.group_id, g.group_type, "mode", 1, (2, 1, 0))
                        for g in reversed(groups)
                    )
                    traces[site] = SiteTrace(order, choices)
                scores = actor.replay(frame, traces, include_kl=True)
                terms = [p + e * 0.01 for rows in scores.values() for _, p, e, _ in rows]
                torch.stack(terms).sum().backward()
                results.append((contexts, scores))
        assert actor.site_inventory.weight.grad is not None
        assert actor.connections.limit_encoder.weight.grad is not None
        return _bits((results, {k: p.grad for k, p in actor.named_parameters()}))

    assert evaluate(None) == evaluate(cache)
    assert len(cache.entries) == 2
    assert len(cache.group_inputs) == 2
    _, data = cache.entries[id(first)]
    assert data.connections[1:] == (None, None)
    assert data.connections[0][0].shape == (2, 8)
    for tensor in (data.inventory, *data.connections[0]):
        assert not tensor.requires_grad and tensor.grad_fn is None
    # Changed weights must be read again even on a hit for an immutable frame.
    with torch.no_grad():
        actor.site_inventory.weight.add_(0.1)
        actor.connections.limit_encoder.weight.sub_(0.03)
    with patch.object(cache, "_pack", side_effect=AssertionError("repeated preparation")):
        assert evaluate(None) == evaluate(cache)
    cache.close()
    assert not cache.entries and not cache.group_inputs


@torch.no_grad()
def test_actor_routes_one_storage_for_forty_sites_and_distinct_limits(tmp_path, device):
    compiler, frame, _ = _snapshots(tmp_path)
    actor = _actor(compiler, device)
    sites = tuple(f"s{i}" for i in reversed(range(40)))
    template = frame.action_groups[0]
    frame = replace(
        frame,
        agent_ids=sites,
        action_groups=tuple(
            replace(template, owner_agent_id=s, group_id=s, max_charge_power_kw=i + 1.0)
            for i, s in enumerate(sites)
        ),
        constraints=tuple(
            LocalConstraint(s, s, "group_export_limit_kw", upper_bound=i + 0.25)
            for i, s in enumerate(reversed(sites))
        ),
    )
    groups = [frame.groups_for(site) for site in sites]
    cache = ActorRoutes(actor)
    local = actor.site_inventory.weight.new_zeros((len(sites), actor.d_model))
    data = cache.get(actor, frame, groups, local)
    assert _bits(data.inventory) == _bits(local.new_tensor(actor.site_inventory._rows(groups)))
    for site, route in zip(sites, data.connections, strict=True):
        limits = [c for c in frame.constraints if c.owner_agent_id == site]
        edges, fields = actor.connections._fields((site,), limits)
        expected = local.new_tensor(fields), *actor.connections._routing(local.new_tensor(edges))
        assert _bits(route) == _bits(expected)
        assert route[0].untyped_storage().data_ptr() == data.inventory.data_ptr()
        assert route[0].storage_offset() % 64 == 0
    assert cache.get(actor, frame, groups, local) is data
    actor.assemble_actions = True
    reused = ActorRoutes(actor).get(actor, frame, groups, local)
    assert _bits(reused.connections) == _bits(data.connections)
    assert all(row[1] is reused.connections[0][1] for row in reused.connections)
    assert len({row[0].data_ptr() for row in reused.connections}) == len(sites)
    cache.close()


@torch.no_grad()
def test_actor_routes_keep_physical_decisions_and_next_rng(tmp_path, device):
    model, frame = storage_site(tmp_path)
    actor = model.actor.to(device).eval()

    def decide(routes):
        torch.manual_seed(72204)
        with (
            patch.object(actor, "_routes", routes),
            patch.object(actor, "action_cuda", routes is not None),
        ):
            result = actor(frame)
        assert all(d["verified"] for d in result.diagnostics.values())
        return _bits(
            (
                result.traces,
                result.bundles,
                result.executed,
                torch.get_rng_state(),
                torch.cuda.get_rng_state(device) if device == "cuda" else None,
                torch.rand(3, device=device),
            )
        )

    cache = ActorRoutes(actor)
    assert decide(None) == decide(cache)
    assert len(cache.entries) == 1
    cache.close()


def test_actor_routes_reject_foreign_owner_and_restricted_views(tmp_path, device):
    compiler, frame, _ = _snapshots(tmp_path)
    actor = _actor(compiler, device)
    cache = ActorRoutes(actor)
    groups = [frame.groups_for(site) for site in frame.agent_ids]
    local = actor.site_inventory.weight
    assert cache.get(_actor(compiler, device), frame, groups, local) is None
    assert cache.get(actor, frame, groups[::-1], local) is None
    assert cache.get(actor, frame, groups, local.double()) is None
    for name, value in (("fixed_allocation_modes", {}), ("charger_only", True)):
        with patch.object(actor, name, value):
            assert cache.get(actor, frame, groups, local) is None
    assert not cache.entries
    cache.close()
    assert cache.get(actor, frame, groups, local) is None


def test_actor_group_indices_keep_masks_attention_and_backward_order(tmp_path, device):
    compiler, frame, _ = _snapshots(tmp_path)
    actor = _actor(compiler, device).train()
    a, b, empty = frame.agent_ids
    a_parts = tuple(p for p in frame.parts_for(a) if p.policy_input)[:3]
    b_parts = tuple(p for p in frame.parts_for(b) if p.policy_input)[:1]
    # The longest visible sequence belongs to the site without any groups.
    # A trace-only field must not change padding or group-part relations.
    hidden = replace(a_parts[0], policy_input=False, use="trace_only")
    spare = tuple(replace(a_parts[0], owner_agent_id=empty) for _ in range(5))
    cache = ActorRoutes(actor)
    for fields in ((*a_parts, hidden, *b_parts, *spare), (*a_parts, *spare), spare, ()):
        current = replace(frame, observation_parts=fields)
        requests = [(current, s) for s in current.agent_ids]
        groups = [current.groups_for(s) for s in current.agent_ids]
        parts = tuple(
            tuple(p for p in current.parts_for(s) if p.policy_input) for s in current.agent_ids
        )
        total = sum(map(len, parts))
        local = torch.randn(len(groups), actor.d_model, device=device, requires_grad=True)
        encoded = torch.randn(total, actor.d_model, device=device, requires_grad=True)

        def evaluate(fast):
            actor.zero_grad(set_to_none=True)
            local.grad = encoded.grad = None
            calls, backward = [], []

            def observe(module, args, result):
                position = len(calls)
                calls.append(_bits(args[0]))
                result.register_hook(lambda grad: backward.append((position, _bits(grad))))

            with (
                patch.object(actor, "action_cuda", fast),
                patch.object(actor, "_routes", cache),
                actor.group_observation_relation_embedding.register_forward_hook(observe),
            ):
                output = actor._group_contexts_many(
                    requests, groups, local, local.device, preencoded_parts=(parts, encoded)
                )
                output.square().sum().backward()
            assert [i for i, _ in backward] == list(reversed(range(len(calls))))
            return _bits(
                (
                    output,
                    calls,
                    backward,
                    local.grad,
                    encoded.grad,
                    [p.grad for p in actor.parameters()],
                )
            )

        reference = evaluate(False)
        assert id(current) not in cache.group_inputs
        assert evaluate(True) == reference
        data = cache.group_inputs[id(current)][2]
        assert data.active_requests.tolist() == [0, 1]
        assert data.group_padding.tolist() == [[False, False], [False, True], [True, True]]
        assert data.active.tolist() == [i for i, site in enumerate((0, 0, 1)) if parts[site]]
        assert data.part_padding.tolist() == [
            [column >= len(parts[site]) for column in range(max(map(len, parts)))]
            for site in (0, 0, 1)
        ]
        for indices in (
            data.types,
            data.positions,
            data.active,
            data.active_requests,
            *(v for _, v in data.rows),
        ):
            assert indices.untyped_storage().data_ptr() == data.requests.data_ptr()
        with patch(
            "algorithms.ti_marl.experiments.actor_routes._pack_groups",
            side_effect=AssertionError("repeated group preparation"),
        ):
            assert evaluate(True) == reference
        with patch.object(actor, "action_cuda", True), patch.object(actor, "_routes", cache):
            foreign = ((hidden, *parts[0]), *parts[1:])
            assert actor_group_inputs(actor, requests, groups, local, (foreign, encoded)) is None
            assert (
                actor_group_inputs(actor, requests[::-1], groups, local, (parts, encoded)) is None
            )
    cache.close()
    assert not cache.group_inputs
