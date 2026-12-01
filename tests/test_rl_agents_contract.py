from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from algorithms.agents.maddpg_agent import MADDPG
from algorithms.agents.matd3_agent import MATD3
from algorithms.agents.masac_agent import MASAC
from algorithms.agents.ppo_agents import HAPPO, IPPO, MAPPO
from algorithms.utils.networks import LateFusionCritic, MultiHeadActor, SemanticMultiHeadActor
from algorithms.registry import build_execution_unit, is_algorithm_supported, _stage_to_agent_view
from utils.config_schema import validate_config


def _agent_view(config: dict) -> dict:
    """Convert pipeline-format config to the agent-facing view expected by agent constructors."""
    return _stage_to_agent_view(config, config["pipeline"][0])


class _Box:
    def __init__(self, low, high):
        self.low = np.asarray(low, dtype=np.float32)
        self.high = np.asarray(high, dtype=np.float32)


def _base_rl_config(name: str) -> dict:
    return {
        "training": {
            "seed": 7,
            "steps_between_training_updates": 1,
            "target_update_interval": 1,
        },
        "tracking": {
            "mlflow_step_sample_interval": 1,
            "training_diagnostics_enabled": True,
        },
        "checkpointing": {
            "checkpoint_artifact": "latest_checkpoint.pth",
            "reset_replay_buffer": False,
            "freeze_pretrained_layers": False,
            "fine_tune": False,
        },
        "topology": {
            "num_agents": 2,
            "observation_dimensions": [3, 2],
            "action_dimensions": [1, 2],
        },
        "pipeline": [
            {
                "algorithm": name,
                "count": 1,
                "hyperparameters": {
                    "gamma": 0.95,
                    "require_cuda": False,
                },
                "networks": {
                    "actor": {
                        "class": "Actor",
                        "layers": [16],
                        "lr": 1.0e-3,
                    },
                    "critic": {
                        "class": "Critic",
                        "layers": [16],
                        "lr": 1.0e-3,
                    },
                },
                "replay_buffer": {
                    "class": "MultiAgentReplayBuffer" if name in {"MATD3", "MASAC"} else "OnPolicyRolloutBuffer",
                    "capacity": 8,
                    "batch_size": 2,
                },
                "exploration": {
                    "strategy": "SAC" if name == "MASAC" else ("GaussianNoise" if name == "MATD3" else "PPO"),
                    "params": {
                        "gamma": 0.95,
                        "tau": 0.01,
                        "sigma": 0.1,
                        "decay": 1.0,
                        "min_sigma": 0.0,
                        "bias": 0.0,
                        "use_amp": False,
                        "end_initial_exploration_time_step": 0,
                        "random_exploration_steps": 0,
                        "initial_exploration_strategy": "uniform_full_range",
                        "train_during_initial_exploration": False,
                        "critic_update_mode": "per_agent",
                        "actor_update_interval": 2 if name == "MATD3" else 1,
                        "target_policy_smoothing": name == "MATD3",
                        "target_policy_noise": 0.01,
                        "target_policy_noise_clip": 0.05,
                        "reward_normalization": False,
                        "rollout_length": 2,
                        "minibatch_size": 2,
                        "ppo_epochs": 1,
                        "gae_lambda": 0.95,
                        "clip_ratio": 0.2,
                        "entropy_coef": 0.01,
                        "value_loss_coef": 0.5,
                        "max_grad_norm": 0.5,
                        "initial_log_std": -0.5,
                        "entropy_alpha": 0.2,
                        "automatic_entropy_tuning": name == "MASAC",
                        "alpha_lr": 1.0e-3,
                        "agent_update_order": "random" if name == "HAPPO" else "fixed",
                    },
                },
            },
        ],
    }


def _attach_bounds(agent) -> None:
    agent.attach_environment(
        observation_names=[["o1", "o2", "o3"], ["o1", "o2"]],
        action_names=[["battery"], ["charger", "deferrable_appliance_1"]],
        action_space=[
            _Box(low=[-2.0], high=[2.0]),
            _Box(low=[0.0, 0.0], high=[7.4, 1.0]),
        ],
        observation_space=[],
        metadata={"seconds_per_time_step": 3600},
    )


def _transition(step: int):
    obs = [
        np.asarray([0.1 + step, 0.2, 0.3], dtype=np.float32),
        np.asarray([0.4, 0.5 + step], dtype=np.float32),
    ]
    next_obs = [
        np.asarray([0.2 + step, 0.2, 0.3], dtype=np.float32),
        np.asarray([0.4, 0.6 + step], dtype=np.float32),
    ]
    rewards = [-1.0 + 0.1 * step, -0.5 + 0.1 * step]
    return obs, next_obs, rewards


@pytest.mark.parametrize("algorithm_name", ["MATD3", "MASAC", "IPPO", "MAPPO", "HAPPO"])
def test_registry_supports_new_rl_agents(algorithm_name):
    assert is_algorithm_supported(algorithm_name)
    agent = build_execution_unit(_base_rl_config(algorithm_name))
    assert agent.__class__.__name__ == algorithm_name


def test_matd3_rejects_invalid_critic_team_reward_mix():
    config = _base_rl_config("MATD3")
    config["pipeline"][0]["exploration"]["params"]["critic_team_reward_mix"] = 1.01

    with pytest.raises(ValueError, match="critic_team_reward_mix"):
        MATD3(_agent_view(config))


@pytest.mark.parametrize("agent_cls", [MADDPG, MATD3, MASAC])
def test_centralized_critic_respects_configured_late_fusion_class(agent_cls):
    config = _base_rl_config(agent_cls.__name__)
    config["pipeline"][0]["replay_buffer"]["class"] = "MultiAgentReplayBuffer"
    config["pipeline"][0]["networks"]["critic"].update(
        {
            "class": "LateFusionCritic",
            "state_layers": [16],
            "action_layers": [8],
            "joint_layers": [16],
        }
    )

    agent = agent_cls(_agent_view(config))

    assert isinstance(agent.critics[0], LateFusionCritic)


@pytest.mark.parametrize("agent_cls", [MADDPG, MATD3])
def test_maddpg_family_respects_configured_multi_head_actor(agent_cls):
    config = _base_rl_config(agent_cls.__name__)
    config["pipeline"][0]["replay_buffer"]["class"] = "MultiAgentReplayBuffer"
    config["pipeline"][0]["networks"]["actor"].update(
        {
            "class": "MultiHeadActor",
            "head_layers": [8],
        }
    )

    agent = agent_cls(_agent_view(config))

    assert isinstance(agent.actors[0], MultiHeadActor)


@pytest.mark.parametrize("agent_cls", [MADDPG, MATD3])
def test_maddpg_family_rebuilds_semantic_actor_after_environment_attach(agent_cls):
    config = _base_rl_config(agent_cls.__name__)
    config["pipeline"][0]["replay_buffer"]["class"] = "MultiAgentReplayBuffer"
    config["pipeline"][0]["networks"]["actor"].update(
        {
            "class": "SemanticMultiHeadActor",
            "head_layers": [8],
        }
    )

    agent = agent_cls(_agent_view(config))
    _attach_bounds(agent)

    assert isinstance(agent.actors[0], SemanticMultiHeadActor)
    assert agent.actors[0].group_indices == [[0]]
    assert agent.actors[1].group_indices == [[0], [1]]


@pytest.mark.parametrize("agent_cls", [MADDPG, MATD3])
def test_maddpg_family_reports_actor_architecture_diagnostics(agent_cls):
    config = _base_rl_config(agent_cls.__name__)
    config["pipeline"][0]["replay_buffer"]["class"] = "MultiAgentReplayBuffer"
    config["pipeline"][0]["networks"]["actor"].update(
        {
            "class": "SemanticMultiHeadActor",
            "head_layers": [8],
        }
    )

    agent = agent_cls(_agent_view(config))
    _attach_bounds(agent)

    metrics = agent.get_diagnostic_metrics()

    assert metrics["MADDPG/actor_count"] == 2.0
    assert metrics["MADDPG/actor_multi_head_enabled_ratio"] == 1.0
    assert metrics["MADDPG/actor_semantic_heads_enabled_ratio"] == 1.0
    assert metrics["MADDPG/actor_semantic_layout_attached"] == 1.0
    assert metrics["MADDPG/actor_semantic_group_count_mean"] == pytest.approx(1.5)
    assert metrics["MADDPG/actor_semantic_ev_action_count"] == 1.0
    assert metrics["MADDPG/actor_semantic_storage_action_count"] == 1.0
    assert metrics["MADDPG/actor_semantic_deferrable_action_count"] == 1.0
    assert metrics["MADDPG/actor_semantic_other_action_count"] == 0.0
    assert metrics["MADDPG/actor_parameter_count_mean"] > 0.0


@pytest.mark.parametrize("algorithm_name", ["MASAC", "IPPO", "MAPPO", "HAPPO"])
def test_config_schema_accepts_new_rl_templates(algorithm_name):
    config_path = {
        "MASAC": Path("configs/templates/rl/masac_local.yaml"),
        "IPPO": Path("configs/templates/rl/ippo_local.yaml"),
        "MAPPO": Path("configs/templates/rl/mappo_local.yaml"),
        "HAPPO": Path("configs/templates/rl/happo_local.yaml"),
    }[algorithm_name]
    with config_path.open("r", encoding="utf-8") as handle:
        validate_config(yaml.safe_load(handle))


@pytest.mark.parametrize("agent_cls", [MATD3, MASAC, IPPO, MAPPO, HAPPO])
def test_rl_agent_predict_update_and_checkpoint_contract(agent_cls, tmp_path):
    agent = agent_cls(_agent_view(_base_rl_config(agent_cls.__name__)))
    _attach_bounds(agent)

    for step in range(2):
        obs, next_obs, rewards = _transition(step)
        agent.set_observation_context(raw_observations=obs, encoded_observations=obs)
        actions = agent.predict(obs, deterministic=False)
        assert len(actions) == 2
        assert -2.0 <= actions[0][0] <= 2.0
        assert 0.0 <= actions[1][0] <= 7.4
        assert 0.0 <= actions[1][1] <= 1.0

        agent.update(
            observations=obs,
            actions=actions,
            rewards=rewards,
            next_observations=next_obs,
            terminated=False,
            truncated=step == 1,
            update_target_step=True,
            global_learning_step=step + 1,
            update_step=True,
            initial_exploration_done=True,
        )

    checkpoint = agent.save_checkpoint(str(tmp_path / "checkpoints"), step=2)
    assert Path(checkpoint).exists()
    diagnostics = agent.get_diagnostic_metrics()
    assert diagnostics


@pytest.mark.parametrize("agent_cls", [MASAC, IPPO, MAPPO, HAPPO])
def test_ppo_agents_export_onnx_contract(agent_cls, tmp_path):
    agent = agent_cls(_agent_view(_base_rl_config(agent_cls.__name__)))
    _attach_bounds(agent)

    metadata = agent.export_artifacts(
        output_dir=str(tmp_path),
        context={
            "config": {
                "bundle": {
                    "require_observations_envelope": True,
                    "artifact_config": {"input_site_key": "site_a"},
                }
            }
        },
    )

    assert metadata["format"] == "onnx"
    assert len(metadata["artifacts"]) == 2
    for artifact in metadata["artifacts"]:
        assert artifact["format"] == "onnx"
        assert artifact["config"]["require_observations_envelope"] is True
        assert (tmp_path / artifact["path"]).exists()


def test_ppo_warm_start_policy_and_behavior_cloning_contract():
    config = _base_rl_config("MAPPO")
    params = config["pipeline"][0]["exploration"]["params"]
    params.update(
        {
            "initial_exploration_strategy": "policy",
            "warm_start_policy": "RandomPolicy",
            "warm_start_policy_deterministic": True,
            "warm_start_policy_phaseout_steps": 100,
            "warm_start_policy_phaseout_mode": "blend",
            "actor_behavior_cloning_weight": 0.5,
            "actor_behavior_cloning_min_weight": 0.5,
            "actor_behavior_cloning_decay_steps": 0,
            "actor_behavior_cloning_extra_updates": 1,
        }
    )
    agent = MAPPO(_agent_view(config))
    _attach_bounds(agent)

    for step in range(2):
        obs, next_obs, rewards = _transition(step)
        agent.set_observation_context(raw_observations=obs, encoded_observations=obs)
        actions = agent.predict(obs, deterministic=False)
        assert len(actions) == 2
        assert agent.get_diagnostic_metrics()["MAPPO/warm_start_policy_enabled"] == 1.0
        assert agent.get_diagnostic_metrics()["MAPPO/warm_start_policy_phaseout_used"] == 1.0

        agent.update(
            observations=obs,
            actions=actions,
            rewards=rewards,
            next_observations=next_obs,
            terminated=False,
            truncated=step == 1,
            update_target_step=True,
            global_learning_step=step + 1,
            update_step=True,
            initial_exploration_done=True,
        )

    metrics = agent.consume_latest_training_metrics()
    assert metrics["MAPPO/behavior_cloning_effective_weight"] == pytest.approx(0.5)
    assert "MAPPO/behavior_cloning_loss_mean" in metrics
    assert metrics["MAPPO/behavior_cloning_extra_updates"] == pytest.approx(1.0)
    assert metrics["MAPPO/policy_eligible_fraction"] == pytest.approx(0.0)


def test_ppo_actor_generated_rollout_is_policy_eligible(monkeypatch, tmp_path):
    config = _base_rl_config("MAPPO")
    params = config["pipeline"][0]["exploration"]["params"]
    params.update(
        {
            "warm_start_policy": "RandomPolicy",
            "warm_start_policy_phaseout_steps": 0,
            "actor_behavior_cloning_weight": 0.5,
            "actor_behavior_cloning_min_weight": 0.5,
            "actor_behavior_cloning_extra_updates": 1,
            "actor_behavior_cloning_replay_capacity": 8,
        }
    )
    agent = MAPPO(_agent_view(config))
    _attach_bounds(agent)

    ordering = {"ppo_batch_seen": False, "extra_bc_ran": False}
    original_stack_observations = agent._stack_agent_observations

    def stack_observations(agent_idx, indices):
        assert ordering["extra_bc_ran"] is False
        ordering["ppo_batch_seen"] = True
        return original_stack_observations(agent_idx, indices)

    def record_extra_bc(*_args, **_kwargs):
        assert ordering["ppo_batch_seen"] is True
        ordering["extra_bc_ran"] = True
        return [0.0], [0.0]

    monkeypatch.setattr(agent, "_stack_agent_observations", stack_observations)
    monkeypatch.setattr(agent, "_run_actor_behavior_cloning_extra_updates", record_extra_bc)

    for step in range(2):
        obs, next_obs, rewards = _transition(step)
        agent.set_observation_context(raw_observations=obs, encoded_observations=obs)
        actions = agent.predict(obs, deterministic=False)
        agent.update(
            observations=obs,
            actions=actions,
            rewards=rewards,
            next_observations=next_obs,
            terminated=False,
            truncated=step == 1,
            update_target_step=True,
            global_learning_step=step + 1,
            update_step=True,
            initial_exploration_done=True,
        )

    metrics = agent.consume_latest_training_metrics()
    assert ordering == {"ppo_batch_seen": True, "extra_bc_ran": True}
    assert len(agent.behavior_cloning_replay) == 2
    assert agent.get_diagnostic_metrics()["MAPPO/behavior_cloning_replay_size"] == pytest.approx(2.0)
    checkpoint = agent.save_checkpoint(str(tmp_path), step=2)
    restored = MAPPO(_agent_view(config))
    _attach_bounds(restored)
    restored.load_checkpoint(checkpoint)
    assert len(restored.behavior_cloning_replay) == 2
    assert metrics["MAPPO/policy_eligible_fraction"] == pytest.approx(1.0)
    assert metrics["MAPPO/behavior_cloning_loss_mean"] > 0.0


def test_masac_behavior_cloning_and_action_regularization_metrics():
    config = _base_rl_config("MASAC")
    params = config["pipeline"][0]["exploration"]["params"]
    params.update(
        {
            "automatic_entropy_tuning": False,
            "actor_behavior_cloning_weight": 0.25,
            "actor_behavior_cloning_min_weight": 0.25,
            "actor_storage_action_l2_penalty": 0.1,
        }
    )
    agent = MASAC(_agent_view(config))
    _attach_bounds(agent)

    for step in range(2):
        obs, next_obs, rewards = _transition(step)
        actions = agent.predict(obs, deterministic=False)
        agent.update(
            observations=obs,
            actions=actions,
            rewards=rewards,
            next_observations=next_obs,
            terminated=False,
            truncated=step == 1,
            update_target_step=True,
            global_learning_step=step + 1,
            update_step=True,
            initial_exploration_done=True,
        )

    metrics = agent.consume_latest_training_metrics()
    assert metrics["MASAC/actor_behavior_cloning_effective_weight"] == pytest.approx(0.25)
    assert "MASAC/actor_behavior_cloning_loss_mean" in metrics
    assert "MASAC/actor_regularization_mean" in metrics


def test_td3_delay_counts_only_successful_critic_updates_and_resumes(tmp_path):
    cfg = _agent_view(_base_rl_config("MATD3"))
    agent = MATD3(cfg)
    _attach_bounds(agent)
    initial = [p.detach().clone() for p in agent.actors[0].parameters()]

    def collect(model, step):
        obs, successor, rewards = _transition(step)
        actions = model.predict(obs)
        model.update(obs, actions, rewards, successor, False, False,
                     update_target_step=step % 2 == 0, global_learning_step=step,
                     update_step=True, initial_exploration_done=True)

    collect(agent, 1)  # Buffer below batch size
    collect(agent, 2)  # Request targets now, before the next delayed actor update.
    assert agent.critic_update_count == 1
    assert all(torch.equal(a, b) for a, b in zip(initial, agent.actors[0].parameters()))
    checkpoint = agent.save_checkpoint(str(tmp_path), 2)
    restored = MATD3(cfg)
    _attach_bounds(restored)
    restored.load_checkpoint(checkpoint)
    assert restored.critic_update_count == 1
    initial_targets = [p.detach().clone() for p in restored.critic_targets[0].parameters()]
    collect(restored, 3)
    assert restored.critic_update_count == 2
    assert any(not torch.equal(a, b) for a, b in zip(initial, restored.actors[0].parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(initial_targets, restored.critic_targets[0].parameters()))
    assert not restored._target_update_pending

    old = torch.load(checkpoint, map_location="cpu", weights_only=False)
    old.pop("critic_update_count")
    old.pop("target_update_pending")
    torch.save(old, tmp_path / "legacy.pt")
    restored.load_checkpoint(str(tmp_path / "legacy.pt"))
    assert restored.critic_update_count == 1
    assert not restored._target_update_pending
    restored.restore_optimizers = False
    restored.load_checkpoint(checkpoint)
    assert restored.critic_update_count == 0 and not restored._target_update_pending


def test_masac_frame_history_matches_replay_and_resets_while_frozen():
    cfg = _agent_view(_base_rl_config("MASAC"))
    cfg["algorithm"]["exploration"]["params"]["actor_frame_stack_steps"] = 2
    agent = MASAC(cfg)
    _attach_bounds(agent)
    obs, successor, rewards = _transition(1)
    first = agent.predict(obs, deterministic=True)
    agent.update(obs, first, rewards, successor, False, False,
                 update_target_step=False, global_learning_step=0,
                 update_step=False, initial_exploration_done=True)
    assert [arr.shape[1] for arr in agent.replay_buffer._states] == [6, 4]
    agent.predict(successor, deterministic=True)
    agent.frozen = True
    agent.on_episode_start(episode=1, training=False)
    restarted = agent.predict(obs, deterministic=True)
    for previous, current in zip(first, restarted):
        np.testing.assert_array_equal(previous, current)


def test_cutoff_flushes_short_n_step_tails_with_correct_discounts():
    cfg = _agent_view(_base_rl_config("MATD3"))
    cfg["algorithm"]["exploration"]["params"].update(n_step_returns=3, n_step_gamma=0.5)
    agent = MATD3(cfg)
    _attach_bounds(agent)
    for step in (0, 1):
        obs, after, rewards = _transition(step)
        actions = agent.predict(obs)
        agent.update(obs, actions, rewards, after, False, step == 1,
                     update_target_step=False, global_learning_step=step,
                     update_step=False, initial_exploration_done=True)
    replay = agent.replay_buffer
    assert len(replay) == 2 and not replay._dones[:2].any()
    assert not agent._n_step_queue
    snapshot = replay.get_state()
    replay.set_state(snapshot)
    replay._build_sample(np.array([1, 0]), include_behavior_actions=True)
    torch.testing.assert_close(agent._sampled_bootstrap_discount().cpu(), torch.tensor([[0.5], [0.25]]))


@pytest.mark.parametrize("agent_cls, should_change", [(HAPPO, True), (MAPPO, False)])
def test_sequential_policy_ratio_accounts_for_previously_updated_actor(agent_cls, should_change):
    def second_actor_gradient(shift):
        torch.manual_seed(172)
        cfg = _agent_view(_base_rl_config(agent_cls.__name__))
        cfg["algorithm"]["exploration"]["params"].update(
            agent_update_order="fixed", max_grad_norm=0.0, entropy_coef=0.0,
        )
        model = agent_cls(cfg)
        _attach_bounds(model)
        original = model.actor_optimizers[0].step
        def shifted_first_step(*args, **kwargs):
            result = original(*args, **kwargs)
            with torch.no_grad():
                model.actors[0].mean_out.bias.add_(shift)
            return result
        model.actor_optimizers[0].step = shifted_first_step
        for t in (0, 1):
            obs, after, rewards = _transition(t)
            action = model.predict(obs)
            model.update(obs, action, rewards, after, t == 1, False,
                         update_target_step=False, global_learning_step=t + 1,
                         update_step=True, initial_exploration_done=True)
        return model.actors[1].mean_out.bias.grad.clone()
    assert (not torch.allclose(second_actor_gradient(0.), second_actor_gradient(0.7))) == should_change


def test_capacity_evaluation_keeps_interval_and_skips_pending_teacher(monkeypatch):
    from algorithms.registry import build_execution_unit
    from algorithms.agents.cc_level2_capacity_agent import _CC_LEVEL2_DISTRICT_FEATURES

    agent = build_execution_unit({"pipeline": [{"algorithm": "CCLevel2Capacity", "hyperparameters": {
        "num_buildings": 2, "hidden_dims": [8, 8], "num_steps": 4,
        "cc_action_interval": 3, "bc_pretrain_enabled": True, "bc_collect_steps": 1,
    }}]})
    names = [list(_CC_LEVEL2_DISTRICT_FEATURES)] * 2
    agent.attach_environment(observation_names=names, action_names=[[], []], observation_space=[None]*2,
                             action_space=[None]*2, metadata={"building_battery_capacity_kwh": [10, 40]})
    values = [np.zeros(len(row), dtype=np.float32) for row in names]
    decisions = []
    original = agent._sample_new_decision
    def track(*args):
        decisions.append(1)
        return original(*args)
    monkeypatch.setattr(agent, "_sample_new_decision", track)
    agent.on_episode_start(episode=0, training=False)
    for _ in range(5):
        agent.decide(values, deterministic=True)
    assert len(decisions) == 2 and not agent._bc_contexts
    assert not agent._bc_pretrain_done
    agent.on_episode_start(episode=1, training=True)
    monkeypatch.setattr(agent, "_run_bc_pretraining", lambda: None)
    agent._bc_collect_steps = 1
    for _ in range(3):
        agent.predict(values, deterministic=False)
        agent.update(values, [], [0., 0.], values, False, False, update_target_step=False,
                     global_learning_step=1, update_step=True, initial_exploration_done=True)
    assert agent._bc_pretrain_done and agent.rollout_buffer._ptr == 0


def test_building_ppo_scores_the_proposed_action_after_runtime_clipping():
    from algorithms.agents.building_agent import BuildingAgent

    model = BuildingAgent({"algorithm": {"hyperparameters": {
        "num_steps": 8, "hidden_dims": [8], "action_dim": 1, "obs_dim": 2,
    }}})
    model.attach_environment(observation_names=[["a", "b"]], action_names=[["ev"]],
                             action_space=[_Box([0.], [1.])], observation_space=[])
    obs = [np.zeros(2, dtype=np.float32)]
    # Force the actor distribution to propose a negative action for this device.
    with torch.no_grad():
        last = list(model.actor_critic.actor_mean.modules())[-1]
        last.weight.zero_()
        last.bias.fill_(-0.75)
    proposal = model.predict(obs, deterministic=True)[0]
    assert proposal[0] < 0
    model.update(obs, [[0.]], [0.], obs, False, False, update_step=True,
                 update_target_step=False, global_learning_step=1, initial_exploration_done=True)
    np.testing.assert_array_equal(model.rollout_buffer.actions[0], proposal)


def test_coordinator_scores_clipped_tail_and_exports_raw_deterministic_signal():
    from algorithms.agents.community_coordinator_agent import _CommunityActorExport
    from algorithms.utils.hierarchical_ppo import HierarchicalActorCritic

    policy = HierarchicalActorCritic(1, 1, hidden_dims=[4], enc_dim=4)
    state, buildings = torch.tensor([[0.5]]), torch.tensor([[[-0.3]]])
    mean, _, _, _ = policy.get_action_and_value(state, buildings, deterministic=True)
    high = torch.full_like(mean, 1.0 - 1e-6)
    _, actual, _, _ = policy.get_action_and_value(state, buildings, high)
    expected = torch.special.log_ndtr((mean - high) / policy.actor_logstd.exp())
    torch.testing.assert_close(actual, expected.squeeze(-1))
    # Export receives raw community and building features.
    exported = _CommunityActorExport(policy.actor_head, [2., 3.], [4., 5.])
    raw = torch.tensor([[4.0, 1.5]])
    torch.testing.assert_close(exported(raw), mean)
