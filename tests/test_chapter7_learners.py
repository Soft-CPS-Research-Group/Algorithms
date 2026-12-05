"""Numerical and state-lifecycle checks for the thesis comparators; no simulator."""

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
import yaml

from algorithms.comparators.hybrid import HybridComparator
from algorithms.comparators.hybrid_networks import OnPolicyNetwork
from algorithms.comparators.lagrangian import MAPPOLagrangian
from algorithms.comparators.off_policy import OffPolicyLearner, UniformJointReplay
from algorithms.configuration.project import validate_config
from algorithms.runtime.evaluation import evaluation_mode
from algorithms.ti_marl.learning.operating_reward import TERM_WEIGHTS


def settings(recipe):
    path = Path(__file__).resolve().parents[1] / "configs/templates/comparators" / f"{recipe}.yaml"
    stage = validate_config(yaml.safe_load(path.read_text())).pipeline[0]
    return stage.hyperparameters.model_copy(update={"hidden_size": 8})


def test_comparator_checkpoint_records_job_seed_and_preserves_member_stream(tmp_path):
    from algorithms.registry import build_execution_unit
    from algorithms.runtime.randomness import derived_seed
    from tests.ti_marl_fixtures import write_typed_interfaces

    template = Path(__file__).resolve().parents[1] / "configs/templates/comparators/mappo-lagrangian.yaml"
    config = yaml.safe_load(template.read_text())
    interfaces = write_typed_interfaces(tmp_path / "interfaces")
    bindings = tmp_path / "bindings.yaml"
    bindings.write_text("version: ti_marl_simulator_bindings_v1\nagents: {}\n")
    config["pipeline"][0]["hyperparameters"].update(
        typed_interfaces_dir=str(interfaces), simulator_bindings_path=str(bindings)
    )
    config["training"]["seed"] = 72201
    trained = build_execution_unit(config)
    assert trained.seed == derived_seed(72201, "stage", 0, "member", 0)
    checkpoint = trained.save_checkpoint(tmp_path, 8)
    config["training"]["seed"] = 7001
    frozen = build_execution_unit(config)
    frozen.load_checkpoint(checkpoint)
    assert frozen.checkpoint_training_seed == 72201
    assert frozen.seed == derived_seed(7001, "stage", 0, "member", 0)


def controller(recipe, family):
    agent = HybridComparator.__new__(HybridComparator)
    torch.nn.Module.__init__(agent)
    agent.settings = settings(recipe)
    agent.family = family
    agent.seed = agent.checkpoint_training_seed = 22
    agent.padded = family == "PaddedMAPPO"
    if agent.padded:
        # This small lifecycle fixture uses arbitrary three-column observations.
        agent.settings = agent.settings.model_copy(update={"critic_pooling": "legacy_site"})
    agent.off_policy = family in {"ThesisMADDPG", "ThesisMATD3"}
    agent.warmup = agent.off_policy and agent.settings.warmup_steps > 0
    sites = ("one", "two")
    slots = {site: () for site in sites}
    agent.layout = NS(action_slots=1, signature=sites)
    agent._view = lambda s: (sites, np.full((2, 3), s.index, dtype=np.float32), slots, ())
    agent._inputs = lambda s, ids, slots: (
        np.ones((2, 1, 3), bool),
        np.ones((2, 1, 3, 2), np.float32),
    )
    agent.codec = NS(building_names=sites, encode=lambda snapshot, bundles: [[0.0], [0.0]])
    agent.reservation = lambda site: NS(reconcile=lambda x: x)
    agent.forecasts = NS(step_seconds=900)
    agent._reward = lambda: -1.0
    agent.action_log = None
    agent.training_episode = True
    agent._prepared_successor = None
    if agent.off_policy:
        agent.network = agent.learner = OffPolicyLearner(family, 3, 1, sites, agent.settings)
    else:
        agent.network = OnPolicyNetwork(family, 3, 1, len(sites), agent.settings)
    return agent, lambda n: NS(index=n, agent_ids=sites, action_groups=())


@pytest.mark.parametrize(
    ("recipe", "family"), [("maddpg", "ThesisMADDPG"), ("matd3", "ThesisMATD3")]
)
def test_adjacent_joint_replay_uses_the_same_immutable_successor(recipe, family, tmp_path):
    agent, snapshot = controller(recipe, family)
    agent.snapshot, agent.next_snapshot = snapshot(1), snapshot(2)
    agent.predict([], deterministic=True)
    agent.update(
        [],
        [],
        [],
        [],
        False,
        False,
        update_target_step=False,
        global_learning_step=1,
        update_step=False,
        initial_exploration_done=False,
    )
    (transition,) = agent.learner.replay.sample(1)
    agent.snapshot = agent.next_snapshot
    agent.predict([], deterministic=True)
    assert all(x is y for x, y in zip(transition[5:8], agent.frame["inputs"], strict=True))
    assert transition[0][0, 0].item() == 1
    agent._prepared_successor = agent.snapshot, ((), {}, (), ())
    agent.snapshot = snapshot(3)
    agent.predict([], deterministic=True)
    assert agent.frame["inputs"][0][0, 0].item() == 3
    path = agent.save_checkpoint(tmp_path, 1)
    restored, _ = controller(recipe, family)
    restored.checkpoint_training_seed = 81
    restored.load_checkpoint(path)
    assert restored.checkpoint_training_seed == 22
    for before, after in zip(
        agent.network.parameters(), restored.network.parameters(), strict=True
    ):
        torch.testing.assert_close(before, after)


@pytest.mark.parametrize(
    ("recipe", "family"),
    [("mappo", "ThesisMAPPO"), ("mat", "MAT"), ("padded-mappo", "PaddedMAPPO")],
)
def test_deterministic_evaluation_does_not_invoke_the_central_critic(recipe, family, monkeypatch):
    agent, snapshot = controller(recipe, family)
    agent.snapshot = snapshot(1)
    agent.training_episode = False
    prediction = agent.predict([], deterministic=True)
    monkeypatch.setattr(
        agent.network, "values", lambda *_: pytest.fail("unneeded evaluation critic")
    )
    assert agent.predict([], deterministic=True) == prediction
    assert "value" not in agent.frame


def test_replay_wraps_and_evaluation_does_not_visit_training_samples():
    class NumericalRecord(tuple):
        def __iter__(self):
            raise AssertionError("evaluation walked the numerical replay")

    replay = UniformJointReplay(3)
    for i in range(5):
        replay.append(NumericalRecord((i,)))
    assert sorted(x[0] for x in replay.sample(3)) == [2, 3, 4]
    agent, _ = controller("maddpg", "ThesisMADDPG")
    agent.learner.replay = replay
    with evaluation_mode(agent):
        assert not agent.learner.actors[0].training
    assert agent.learner.actors[0].training


def test_off_policy_updates_start_after_the_warmup_budget(monkeypatch):
    agent, snapshot = controller("maddpg", "ThesisMADDPG")
    agent.settings = agent.settings.model_copy(update={"warmup_steps": 4})
    trained = []
    monkeypatch.setattr(agent.learner, "train_step", lambda gamma: trained.append(gamma))
    for step in (4, 8):
        agent.snapshot, agent.next_snapshot = snapshot(step), snapshot(step + 1)
        agent.predict([], deterministic=True)
        agent.update(
            [],
            [],
            [],
            [],
            False,
            False,
            update_target_step=False,
            global_learning_step=step,
            update_step=True,
            initial_exploration_done=agent.is_initial_exploration_done(step),
        )
        assert len(trained) == int(step > 4)


@pytest.mark.parametrize(
    ("recipe", "family", "delay"), [("maddpg", "ThesisMADDPG", 1), ("matd3", "ThesisMATD3", 2)]
)
def test_off_policy_actor_and_target_update_cadence(recipe, family, delay):
    torch.manual_seed(29)
    hp = settings(recipe).model_copy(update={"replay_batch_size": 2})
    learner = OffPolicyLearner(family, 3, 1, ("a", "b"), hp)
    assert len(learner.critics[0]) == delay
    mask = torch.ones(2, 1, 3, dtype=torch.bool)
    bounds = torch.zeros(2, 1, 3, 2)
    bounds[..., 1] = 1.0
    for row in (1.0, 2.0):
        state = torch.full((2, 3), row)
        _, _, action = learner.propose(state, mask, bounds, deterministic=True, warmup=False)
        learner.remember(
            (
                state,
                action,
                torch.tensor(row),
                mask,
                bounds,
                state + 1,
                mask,
                bounds,
                torch.tensor(False),
            )
        )

    def parameters(modules):
        return torch.cat([p.detach().flatten() for p in modules.parameters()])

    initial = [parameters(ms) for ms in (learner.actors, learner.target_actors, learner.critics)]
    for i in range(1, delay + 1):
        learner.train_step(0.99)
        assert not torch.equal(parameters(learner.critics), initial[2])
        for modules, original in zip(
            (learner.actors, learner.target_actors), initial[:2], strict=True
        ):
            assert torch.equal(parameters(modules), original) == (i < delay)


def test_lagrangian_charges_requested_exceedance_only_in_the_cost_channel():
    agent = MAPPOLagrangian.__new__(MAPPOLagrangian)
    torch.nn.Module.__init__(agent)
    agent.penalties = settings("mappo-lagrangian").reward_penalties.model_copy(
        update={"proposal_exceedance_kwh": 0.0}
    )
    agent.initial_population = 2
    terms = dict.fromkeys(TERM_WEIGHTS, 0.0)
    terms.update(energy_cost_eur=6.0, ev_excess_kwh=0.0)
    agent.info = {"thesis_reward_terms": terms}
    assert agent._term_pair() == (-3.0, 0.0)
    terms["proposal_exceedance_kwh"] = 4.0
    assert agent._term_pair() == (-3.0, 2.0)
