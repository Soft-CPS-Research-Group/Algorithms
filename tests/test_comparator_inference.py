"""Numerical parity of comparator decisions without training or simulation."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest
import torch

from algorithms.comparators.gnn_dt import GraphDT, feature_width, frame
from algorithms.comparators.hybrid_networks import OnPolicyNetwork
from algorithms.comparators.interface import IndividualDomain
from algorithms.comparators.paspo import PASPO
from tests.test_chapter7_learners import settings
from tests.test_ti_marl_prefix import storage_site


def _same_bits(left, right):
    assert (left.dtype, left.shape, left.device) == (right.dtype, right.shape, right.device)
    assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


@pytest.mark.parametrize(
    ("recipe", "family"), [("mappo", "ThesisMAPPO"), ("mat", "MAT"), ("padded-mappo", "PaddedMAPPO")]
)
@torch.no_grad()
def test_evaluation_matches_full_ppo_distribution(recipe, family):
    torch.manual_seed(22)
    hp = settings(recipe)
    if family == "PaddedMAPPO":
        hp = hp.model_copy(update={"critic_pooling": "legacy_site"})
    actor = OnPolicyNetwork(family, 97, 3, 40, hp).eval()
    automatic = actor._use_actor_cuda
    assert automatic == (family == "ThesisMAPPO")
    for _ in range(2):
        rows = torch.randn(40, 97)
        masks = torch.rand(40, 3, 3) > 0.4
        masks[..., 0] |= ~masks.any(-1)
        bounds = torch.rand(40, 3, 3, 2).sort(-1).values
        bounds[:, 0] = 0
        bounds[~masks] = 0
        state = torch.get_rng_state()
        actor._use_actor_cuda = False
        expected = actor.policy(rows, masks, bounds, deterministic=True)
        actor._use_actor_cuda = automatic
        actual = actor.policy(rows, masks, bounds, deterministic=True, score=False)
        for a, b in zip(expected[:3], actual[:3], strict=True):
            _same_bits(a, b)
        assert actual[3:] == (None, None)
        assert torch.equal(state, torch.get_rng_state())


@torch.no_grad()
def test_graph_reuses_only_settled_history_and_observes_changes():
    torch.manual_seed(22)
    net = GraphDT(NS(width=16, heads=4, return_horizon_steps=96), ()).eval()
    sequence = []
    for step in range(5):
        features = np.zeros((3, feature_width(())), dtype=np.float32)
        features[:, :3] = np.eye(3)
        features[:, 4] = step
        sequence.append(
            frame(features, [(0, 1), (1, 2)], [0.0] * 3, [0, 0, 1], 3.0 - step, block_step=step)
        )
        _same_bits(net(sequence)[-1], net(sequence, latest=True)[-1])
        assert sequence[-1]._encoded is None
        sequence[-1].actions[2] = 0.25
    with patch.object(net, "_encode_frame", wraps=net._encode_frame) as encode:
        net(sequence, latest=True)
        assert encode.call_count == 1
        sequence[1].actions[2] = 0.875
        net(sequence, latest=True)
        assert encode.call_count == 3
        net.actions[0].weight.add_(0.25)
        actual = net(sequence, latest=True)[-1]
        assert encode.call_count == 3 + len(sequence)
    _same_bits(net(sequence)[-1], actual)


@pytest.mark.parametrize("deterministic", [False, True])
@torch.no_grad()
def test_lagrangian_preserves_full_traces_and_draw_order(tmp_path, deterministic):
    torch.manual_seed(22)
    unit, snapshot = storage_site(tmp_path, "V1-Independent")
    actor = unit.actor
    head = actor.mode_heads["stationary_storage"]
    head.weight.zero_()
    head.bias.copy_(head.bias.new_tensor((-30.0, 30.0, -30.0)))
    (site,) = snapshot.agent_ids
    latent, contexts = actor._contexts(snapshot)[site]

    def decode(reuse):
        torch.manual_seed(70)
        actor.reuse_action_density = reuse
        domain = IndividualDomain(snapshot, site, 900, 0.05, 0)
        bundle, _, trace, _ = actor._decode_site(
            snapshot, site, domain, latent, contexts, deterministic, rule_decisions={}
        )
        assert any(c.stage == "power" and c.sampled for c in trace.choices)
        return bundle, trace, torch.get_rng_state().tolist()

    assert decode(True) == decode(False)


def test_paspo_does_not_invoke_encoder_without_an_interval():
    domain = NS(
        fixed_modes={"battery": "IDLE"},
        fraction_bounds=lambda key: (0.0, 0.0),
        select_fraction=lambda key, value: None,
    )
    agent = NS(
        _domain=lambda site: domain,
        _view=lambda *_: torch.ones(3),
        slots=["battery"],
        snapshot=NS(groups_for=lambda site: [NS(group_id="battery", group_type="stationary_storage")]),
        gather=False,
        network=NS(encoder=lambda *_: pytest.fail("unused encoder")),
        codec=NS(encode=lambda snapshot, bundles: bundles),
    )
    (bundle,) = PASPO._predict(agent, "home", None, True)
    assert bundle.decisions[0].fraction == 0.0
    assert agent.sample.prefix_intervals == ()


@pytest.mark.parametrize(
    ("recipe", "family"), [("mappo", "ThesisMAPPO"), ("mat", "MAT"), ("padded-mappo", "PaddedMAPPO")]
)
def test_successor_inputs_are_shared_only_with_the_same_snapshot(recipe, family):
    from tests.test_chapter7_learners import controller

    agent, snapshot = controller(recipe, family)
    agent.learner = NS(rollout=[])
    agent.frozen = False
    agent.snapshot, agent.next_snapshot = snapshot(1), snapshot(2)
    agent.predict([], deterministic=False)
    agent.update(
        [], [], [], [], False, False,
        update_target_step=False, global_learning_step=1, update_step=False,
        initial_exploration_done=True,
    )
    inputs = agent._prepared_successor[1][3]
    agent.snapshot = agent.next_snapshot
    with patch.object(agent, "_view", side_effect=AssertionError("repeated projection")):
        agent.predict([], deterministic=False)
    assert agent.frame["inputs"] is inputs
    assert agent.frame["inputs"][0][0, 0].item() == 2
    assert agent.learner.rollout[0][0]["inputs"][0][0, 0].item() == 1
    agent._prepared_successor = agent.snapshot, ((), {}, (), ())
    agent.snapshot = snapshot(3)
    agent.predict([], deterministic=False)
    assert agent.frame["inputs"][0][0, 0].item() == 3
