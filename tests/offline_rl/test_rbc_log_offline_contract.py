"""Offline learning from a rule controller's logs: recording, budget and fallback."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from algorithms.configuration.project import validate_config
from algorithms.offline_rl.bc_dataset import ObservationStandardiser
from algorithms.offline_rl.entity_dataset import load_entity_dataset
from algorithms.offline_rl.entity_layout import canonicalize_entity_names
from algorithms.offline_rl.entity_schema import policy_directory
from algorithms.offline_rl.iql_entity_agent import IQLEntityAgent
from algorithms.offline_rl.iql_networks import GaussianPolicy
from algorithms.runtime.offline_transitions import OfflineTransitionRecorder

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "configs/templates/baselines/core30/community.yaml"


def _template():
    return yaml.safe_load(TEMPLATE.read_text())


def test_offline_transition_settings_require_one_deterministic_episode():
    raw = _template()
    raw["tracking"]["offline_transitions"] = {"data_seed": 3, "episode_id": "seg-01", "split": "train"}
    assert validate_config(raw).tracking.offline_transitions.data_seed == 3
    raw["training"]["episodes"] = 1
    with pytest.raises(ValueError, match="one deterministic"):
        validate_config(raw)


def _final_iql_stage(**training):
    raw = yaml.safe_load((ROOT / "configs/templates/research/sousa_core30_iql.yaml").read_text())
    offline = raw["pipeline"][0]["hyperparameters"]["offline_training"]
    offline["parameters"]["checkpoint"] = "final"
    offline.update(training)
    return raw


def test_final_checkpoint_forbids_selection_among_optimizer_seeds():
    assert validate_config(_final_iql_stage(optimizer_seeds=[1]))
    with pytest.raises(ValueError, match="one optimizer seed"):
        validate_config(_final_iql_stage(optimizer_seeds=[1, 2]))


def test_bc_fixed_update_budget_keeps_the_final_weights(tmp_path):
    from torch.utils.data import TensorDataset

    from algorithms.configuration.offline import BCTrainingConfig
    from algorithms.offline_rl.bc_trainer import train_on_split

    generator = torch.Generator().manual_seed(0)
    obs = torch.randn(40, 3, generator=generator)
    actions = torch.tanh(obs[:, :2])
    names = ["a", "b", "c"]
    standardiser = ObservationStandardiser(np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32), names)
    config = BCTrainingConfig(
        hidden_layers=[8], gradient_steps=7, eval_every_n_steps=3, checkpoint="final", batch_size=8
    )
    summary = train_on_split(
        TensorDataset(obs, actions), TensorDataset(obs[:8], actions[:8]), standardiser, tmp_path,
        obs_names=names, action_names=["x", "y"], seed=4, config=config,
    )
    assert summary["gradient_steps"] == 7 and summary["saved_step"] == 7
    steps = [json.loads(line)["step"] for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert steps == [3, 6, 7]
    with pytest.raises(ValueError, match="requires gradient_steps"):
        train_on_split(
            TensorDataset(obs, actions), TensorDataset(obs[:8], actions[:8]), standardiser,
            tmp_path / "epochs", obs_names=names, action_names=["x", "y"], seed=4,
            config=BCTrainingConfig(hidden_layers=[8], epochs=1, checkpoint="final"),
        )


class _Reward:
    def calculate(self, observations):
        return [-1.0, -2.0]

    def get_last_components(self):
        return {"per_agent": [{"cost": 1.0}, {"cost": 2.0}]}


def _fake_controller(tmp_path, energies):
    buildings = [SimpleNamespace(net_electricity_consumption=np.asarray(series), time_step=0) for series in energies]
    env = SimpleNamespace(buildings=buildings, reward_function=_Reward(), seconds_per_time_step=900.0)
    obs_names = [["charger::A/CHG-A::soc", "building::A::load"], ["building::B::load"]]
    act_names = [["electric_vehicle_storage_CHG-A"], []]
    config = {
        "simulator": {
            "interface": "entity", "central_agent": False, "topology_mode": "static",
            "entity_encoding": {"enabled": False}, "dataset_path": str(tmp_path / "schema.json"),
            "reward_function": "RewardFunction", "dataset_name": "toy",
        },
        "pipeline": [{"algorithm": "RBCCommunityPolicy"}],
        "runtime": {"job_dir": str(tmp_path / "job")},
    }
    return SimpleNamespace(
        config=config, env=env, episode_tracker=SimpleNamespace(episode_start_time_step=100),
        observation_names=obs_names, action_names=act_names, _topology_changed_during_step=False,
        _entity_model_observations_direct=True, _resolve_building_names=lambda: ["A", "B"],
    )


def _record(tmp_path, seed, steps=3):
    energies = [[1.0, 2.0, 4.0], [0.5, 0.5, 0.5]]
    controller = _fake_controller(tmp_path, energies)
    recorder = OfflineTransitionRecorder(
        controller, {"data_seed": seed, "episode_id": f"w{seed}", "split": "train"}, episode=0
    )
    states = [[np.array([0.1 * t, 1.0]), np.array([2.0])] for t in range(steps + 1)]
    for t in range(steps):
        for building in controller.env.buildings:
            building.time_step = t
        controller.env.reward_function.calculate(observations=[{}, {}])
        recorder.append(t, states[t], [[0.5], []], [-1.0, -2.0], states[t + 1], t == steps - 1)
    manifest = recorder.finish()
    assert controller.env.reward_function.__class__ is _Reward
    return controller, manifest


def test_recorded_rule_logs_load_with_bootstrapped_cuts_and_executed_ramps(tmp_path):
    controller, manifest = _record(tmp_path, seed=1)
    _record(tmp_path, seed=2)
    folder = Path(controller.config["runtime"]["job_dir"]) / "results" / "offline-transitions"
    frame = __import__("pandas").read_parquet(folder / manifest["file"])
    active = frame[frame.action_dim > 0]
    assert manifest["transitions"] == 3 and manifest["source_window"] == [100, 103]
    assert active.terminated.tolist() == [0, 0, 0] and active.truncated.tolist() == [0, 0, 1]
    # Community power in kW: 6, 10, 18; the first interval has no ramp.
    assert active.ramp_abs_kw.tolist() == [0.0, 4.0, 8.0]
    assert active.has_previous_executed_interval.tolist() == [0, 1, 1]
    train, val, spec, _ = load_entity_dataset(folder, obs_dim=2, action_dim=1, train_data_seeds=[1], val_seeds=[2])
    assert len(train) == 3 and len(val) == 3
    assert float(train._dones.sum()) == 0.0
    expected, _ = canonicalize_entity_names(controller.observation_names[0], controller.action_names[0])
    assert sorted(spec.obs_names) == sorted(expected)


def test_recorder_refuses_encoded_features(tmp_path):
    controller = _fake_controller(tmp_path, [[1.0], [1.0]])
    controller.config["simulator"]["entity_encoding"] = {"enabled": True}
    with pytest.raises(ValueError, match="raw entity features"):
        OfflineTransitionRecorder(controller, {"data_seed": 1, "episode_id": "w", "split": "train"}, 0)


def _member_policy_dir(root, member, observations, actions):
    canonical_obs, canonical_actions = canonicalize_entity_names(observations, actions)
    folder = root / policy_directory(len(observations), len(actions), member)
    folder.mkdir(parents=True)
    policy = GaussianPolicy(len(observations), len(actions), [8], dropout=0.0)
    torch.save(policy.state_dict(), folder / "policy.pt")
    arch = policy.architecture_summary()
    arch.update(obs_dim=len(observations), action_dim=len(actions), obs_names=canonical_obs,
                action_names=canonical_actions, building_id=member)
    (folder / "architecture.json").write_text(json.dumps(arch))
    ObservationStandardiser(
        np.zeros(len(observations), dtype=np.float32), np.ones(len(observations), dtype=np.float32), canonical_obs
    ).save(folder / "obs_standardiser.npz")


class _Rule:
    def predict(self, observations, deterministic=None):
        return [[0.25] for _ in observations]


def test_member_without_policy_is_served_by_the_named_rule(tmp_path, monkeypatch):
    observations = ["charger::A/CHG-A::soc"]
    actions = ["electric_vehicle_storage_CHG-A"]
    _member_policy_dir(tmp_path, "A", observations, actions)
    config = {"algorithm": {"hyperparameters": {
        "model_dir": str(tmp_path), "fallback_policy": {"algorithm": "RBCCommunityPolicy"},
    }}}
    monkeypatch.setattr(IQLEntityAgent, "_attach_fallback", lambda self, *a: setattr(self, "_fallback", _Rule()))
    agent = IQLEntityAgent(config)
    agent.attach_environment(
        observation_names=[observations, ["charger::N/CHG-N::soc"]],
        action_names=[actions, ["electric_vehicle_storage_CHG-N"]],
        action_space=[], observation_space=[], metadata={"building_names": ["A", "NEW"]},
    )
    assert agent.fallback_members == [1]
    raw = [np.array([0.4]), np.array([0.6])]
    agent.set_observation_context(raw_observations=raw, encoded_observations=raw)
    predicted = agent.predict(raw)
    assert predicted[1] == [0.25] and len(predicted[0]) == 1
    exported = agent.export_artifacts(str(tmp_path / "export"))
    assert exported["fallback_members"] == [1]
    assert [item["agent_index"] for item in exported["artifacts"]] == [0]


def test_member_without_policy_still_fails_without_a_fallback(tmp_path):
    observations = ["charger::A/CHG-A::soc"]
    actions = ["electric_vehicle_storage_CHG-A"]
    _member_policy_dir(tmp_path, "A", observations, actions)
    agent = IQLEntityAgent.from_model_dir(tmp_path)
    with pytest.raises(ValueError, match="no policy was loaded"):
        agent.attach_environment(
            observation_names=[observations, ["charger::N/CHG-N::soc"]],
            action_names=[actions, ["electric_vehicle_storage_CHG-N"]],
            action_space=[], observation_space=[], metadata={"building_names": ["A", "NEW"]},
        )


def _day_rows(seed, member, days, base, steps=4):
    import pandas as pd

    rows = []
    for day in range(days):
        for step in range(steps):
            rows.append({
                "seed": seed, "reward": base * (day + 1), "terminated": 0, "truncated": 0,
                "obs_dim": 1, "action_dim": 1, "building_id": member,
                "source_step": day * steps + step, "timestep": day * steps + step,
                "duration_seconds": 86400.0 / steps,
                "obs__building::A::load": float(step), "next_obs__building::A::load": float(step + 1),
                "action__electrical_storage": 0.1,
            })
    return pd.DataFrame(rows)


def test_daily_return_range_normalisation_uses_training_days_only(tmp_path):
    _day_rows(1, "A", days=3, base=-1.0).to_parquet(tmp_path / "seed_1_a.parquet")
    _day_rows(2, "A", days=1, base=-50.0).to_parquet(tmp_path / "seed_2_a.parquet")
    train, val, spec, _ = load_entity_dataset(
        tmp_path, obs_dim=1, action_dim=1, train_data_seeds=[1], val_seeds=[2],
        reward_normalisation="daily_return_range",
    )
    # Daily returns 4 * (-1, -2, -3): range 8, four intervals per day.
    assert spec.reward_normalisation["factor"] == pytest.approx(4 / 8)
    assert spec.reward_normalisation["complete_member_days"] == 3
    assert float(train._rewards[0]) == pytest.approx(-0.5)
    assert float(val._rewards[0]) == pytest.approx(-25.0)


def test_unit_advantage_weights_make_iql_a_likelihood_cloner(tmp_path):
    from algorithms.configuration.offline import IQLTrainingConfig
    from algorithms.offline_rl.iql_entity_trainer import train_entity_single_seed

    _day_rows(1, "A", days=3, base=-1.0).to_parquet(tmp_path / "seed_1_a.parquet")
    _day_rows(2, "A", days=1, base=-1.0).to_parquet(tmp_path / "seed_2_a.parquet")
    config = IQLTrainingConfig(
        hidden_layers=[8], gradient_steps=20, eval_every_n_steps=20, batch_size=4,
        checkpoint="final", checkpoint_every_n_steps=0, beta_advantage=0.0,
        reward_normalisation="daily_return_range",
    )
    summary = train_entity_single_seed(
        tmp_path, tmp_path / "out", obs_dim=1, action_dim=1, seed=3,
        train_data_seeds=[1], val_seeds=[2], config=config,
    )
    weights = summary["advantage_weights"]
    assert weights["near_one_fraction"] == 1.0 and weights["saturated_fraction"] == 0.0
    assert weights["weights_counted"] == 20 * 4
    assert summary["reward_normalisation"]["method"] == "daily_return_range"


def test_named_members_stay_on_the_rule_with_a_shared_policy(tmp_path, monkeypatch):
    observations = ["charger::A/CHG-A::soc"]
    actions = ["electric_vehicle_storage_CHG-A"]
    canonical_obs, canonical_actions = canonicalize_entity_names(observations, actions)
    folder = tmp_path / policy_directory(1, 1)
    folder.mkdir()
    policy = GaussianPolicy(1, 1, [8], dropout=0.0)
    torch.save(policy.state_dict(), folder / "policy.pt")
    arch = policy.architecture_summary()
    arch.update(obs_dim=1, action_dim=1, obs_names=canonical_obs, action_names=canonical_actions)
    (folder / "architecture.json").write_text(json.dumps(arch))
    ObservationStandardiser(np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32), canonical_obs).save(
        folder / "obs_standardiser.npz"
    )
    monkeypatch.setattr(IQLEntityAgent, "_attach_fallback", lambda self, *a: setattr(self, "_fallback", _Rule()))
    agent = IQLEntityAgent({"algorithm": {"hyperparameters": {
        "model_dir": str(tmp_path), "fallback_policy": {"algorithm": "RBCCommunityPolicy"},
        "rule_members": ["NEW"],
    }}})
    agent.attach_environment(
        observation_names=[observations, ["charger::N/CHG-N::soc"]],
        action_names=[actions, ["electric_vehicle_storage_CHG-N"]],
        action_space=[], observation_space=[], metadata={"building_names": ["A", "NEW"]},
    )
    assert agent.fallback_members == [1]
    with pytest.raises(ValueError, match="not in the community"):
        IQLEntityAgent({"algorithm": {"hyperparameters": {
            "model_dir": str(tmp_path), "fallback_policy": {"algorithm": "RBCCommunityPolicy"},
            "rule_members": ["GONE"],
        }}}).attach_environment(
            observation_names=[observations], action_names=[actions],
            action_space=[], observation_space=[], metadata={"building_names": ["A"]},
        )


def test_rule_members_require_a_named_rule():
    from algorithms.configuration.agents import OfflineAgentHyperparameters

    with pytest.raises(ValueError, match="requires fallback_policy"):
        OfflineAgentHyperparameters(model_dir="x", rule_members=["A"])


def test_ramp_relabel_uses_training_scales_for_community_and_member_terms(tmp_path):
    import pandas as pd

    def rows(seed, nets, community):
        out = []
        for member, series in nets.items():
            for t, net in enumerate(series):
                out.append({
                    "seed": seed, "reward": -1.0, "base_reward": -1.0, "terminated": 0, "truncated": 0,
                    "obs_dim": 1, "action_dim": 1, "building_id": member, "source_step": t, "timestep": t,
                    "duration_seconds": 900.0, "building_net_energy_kwh": net,
                    "ramp_abs_kw": community[t], "has_previous_executed_interval": int(t > 0),
                    "obs__building::A::load": 0.0, "next_obs__building::A::load": 0.0,
                    "action__electrical_storage": 0.0,
                })
        return pd.DataFrame(out)

    # Member powers (kW) A: 4, 8, 4; B: 0, 0, 4 -> |dp| A: 4, 4; B: 0, 4 -> s_p = 4.
    rows(1, {"A": [1.0, 2.0, 1.0], "B": [0.0, 0.0, 1.0]}, [0.0, 2.0, 6.0]).to_parquet(tmp_path / "seed_1_a.parquet")
    rows(2, {"A": [1.0, 3.0, 3.0]}, [0.0, 8.0, 0.0]).to_parquet(tmp_path / "seed_2_a.parquet")
    train, val, spec, _ = load_entity_dataset(
        tmp_path, obs_dim=1, action_dim=1, train_data_seeds=[1], val_seeds=[2], ramp_weight=0.5,
    )
    info = spec.reward_normalisation["ramp_relabel"]
    assert info["reward_scale"] == 1.0 and info["community_ramp_scale_kw"] == 4.0
    assert info["member_ramp_scale_kw"] == 4.0
    # Training row A, t=1: -1 - 0.5 * 1 * (2/4 + 4/4) = -1.75.
    expected = {(0, 0): -1.0, (0, 1): -1.75, (0, 2): -1.0 - 0.5 * (6 / 4 + 4 / 4)}
    assert float(train._rewards[1]) == pytest.approx(expected[(0, 1)])
    assert float(train._rewards[2]) == pytest.approx(expected[(0, 2)])
    # Validation uses training scales: A, t=1: dP 8, dp 8.
    assert float(val._rewards[1]) == pytest.approx(-1.0 - 0.5 * (8 / 4 + 8 / 4))
    community_only = load_entity_dataset(
        tmp_path, obs_dim=1, action_dim=1, train_data_seeds=[1], val_seeds=[2],
        ramp_weight=0.5, ramp_terms="community",
    )
    assert float(community_only[0]._rewards[1]) == pytest.approx(-1.0 - 0.5 * 2 / 4)


def _calendar(n=2):
    return [
        {"community_id": f"block-{i}", "dataset_path": "./datasets/x/schema.json",
         "simulation_start_time_step": 96 * i, "simulation_end_time_step": 96 * i + 96,
         "random_seed": 22, "topology_mode": "static"}
        for i in range(n)
    ]


def test_fixed_rule_and_frozen_offline_policy_can_score_a_calendar():
    raw = _template()
    raw.pop("job", None)
    raw["training"].update(episodes=2, community_episodes=_calendar())
    assert validate_config(raw).training.community_episodes
    offline = _final_iql_stage(optimizer_seeds=[1])
    offline["training"].update(episodes=2, community_episodes=_calendar())
    assert validate_config(offline).pipeline[0].frozen


def _battery_policy_dir(root, bias):
    observations = ["electrical_storage_soc", "storage::slot_000::capacity_kwh", "storage::slot_000::nominal_power_kw"]
    actions = ["electrical_storage"]
    canonical_obs, canonical_actions = canonicalize_entity_names(observations, actions)
    folder = root / policy_directory(3, 1)
    folder.mkdir()
    policy = GaussianPolicy(3, 1, [8], dropout=0.0)
    with torch.no_grad():
        for parameter in policy.mean_net.parameters():
            parameter.zero_()
        list(policy.mean_net.parameters())[-1].fill_(bias)
    torch.save(policy.state_dict(), folder / "policy.pt")
    arch = policy.architecture_summary()
    arch.update(obs_dim=3, action_dim=1, obs_names=canonical_obs, action_names=canonical_actions)
    (folder / "architecture.json").write_text(json.dumps(arch))
    ObservationStandardiser(np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32), canonical_obs).save(
        folder / "obs_standardiser.npz"
    )
    return observations, actions


@pytest.mark.parametrize("bias, soc, expected", [(5.0, 0.88, 0.16), (-5.0, 0.25, -0.4), (5.0, 0.5, np.tanh(5.0))])
def test_storage_envelope_keeps_the_battery_inside_the_recorded_soc_range(tmp_path, bias, soc, expected):
    observations, actions = _battery_policy_dir(tmp_path, bias)
    agent = IQLEntityAgent({"algorithm": {"hyperparameters": {
        "model_dir": str(tmp_path), "storage_soc_envelope": {"min_soc": 0.2, "max_soc": 0.9},
    }}})
    agent.attach_environment(observation_names=[observations], action_names=[actions],
                             action_space=[], observation_space=[], metadata={"building_names": ["A"]})
    # 10 kWh, 5 kW, 15 min: a full command moves the SoC by 0.125.
    (action,) = agent.predict([np.array([soc, 10.0, 5.0])])
    assert action[0] == pytest.approx(expected, abs=1e-5)
    exported = agent.export_artifacts(str(tmp_path / "export"))
    assert exported["format"] == "research_torch"
    assert exported["storage_soc_envelope"]["max_soc"] == 0.9
    assert exported["storage_envelope_limited_steps"] == (0 if soc == 0.5 else 1)


def test_storage_envelope_is_only_for_entity_offline_policies():
    from algorithms.configuration.agents import OfflineAgentStageConfig, OfflineStorageEnvelope

    with pytest.raises(ValueError, match="min_soc < max_soc"):
        OfflineStorageEnvelope(min_soc=0.9, max_soc=0.2)
    with pytest.raises(ValueError, match="entity offline policies"):
        OfflineAgentStageConfig(algorithm="IQLAgent", hyperparameters={"model_dir": "x", "storage_soc_envelope": {}})
    OfflineAgentStageConfig(algorithm="IQLEntityAgent", hyperparameters={"model_dir": "x", "storage_soc_envelope": {}})


def _echo_rows(seed, steps=24):
    import pandas as pd

    # The recorded command repeats the previous one, so the echo feature alone predicts it.
    commands = np.sign(np.sin(np.arange(steps + 1) / 3.0)) * 0.5
    return pd.DataFrame([{
        "seed": seed, "reward": -1.0, "terminated": 0, "truncated": 0,
        "obs_dim": 2, "action_dim": 1, "building_id": "A", "timestep": t,
        "obs__building::A::load": float(t % 4), "next_obs__building::A::load": float((t + 1) % 4),
        "obs__storage::slot_000::last_requested_action_normalized": commands[t],
        "next_obs__storage::slot_000::last_requested_action_normalized": commands[t + 1],
        "action__electrical_storage": commands[t + 1],
    } for t in range(steps)])


def test_masked_features_are_hidden_in_training_and_in_inference(tmp_path):
    from algorithms.configuration.offline import IQLTrainingConfig
    from algorithms.offline_rl.iql_entity_trainer import train_entity_single_seed

    echo = "storage::slot_000::last_requested_action_normalized"
    _echo_rows(1).to_parquet(tmp_path / "seed_1_a.parquet")
    _echo_rows(2).to_parquet(tmp_path / "seed_2_a.parquet")
    train, val, spec, scaler = load_entity_dataset(
        tmp_path, obs_dim=2, action_dim=1, train_data_seeds=[1], val_seeds=[2],
        masked_features=[echo, "charger::slot_000::last_requested_action_normalized"],
    )
    column = spec.obs_names.index(echo)
    assert scaler.masked_features == [echo]  # a feature this group does not observe is ignored
    for split in (train, val):
        assert float(split._obs[:, column].abs().max()) == 0.0
        assert float(split._next_obs[:, column].abs().max()) == 0.0
        assert float(split._obs[:, 1 - column].abs().max()) > 0.0

    config = IQLTrainingConfig(
        hidden_layers=[8], gradient_steps=20, eval_every_n_steps=20, batch_size=4,
        checkpoint="final", checkpoint_every_n_steps=0, beta_advantage=0.0,
        masked_observation_features=[echo],
    )
    summary = train_entity_single_seed(
        tmp_path, tmp_path / "out", obs_dim=2, action_dim=1, seed=3,
        train_data_seeds=[1], val_seeds=[2], config=config,
    )
    assert summary["training_objective"]["masked_observation_features"] == [echo]
    assert ObservationStandardiser.load(tmp_path / "out" / "obs_standardiser.npz").masked_features == [echo]
    agent = IQLEntityAgent.from_model_dir(tmp_path / "out")
    state = np.zeros(2)
    state[1 - column] = 2.0
    (low,) = agent.predict([state])
    state[column] = 1.0
    (high,) = agent.predict([state])
    assert low == high
    exported = agent.export_artifacts(str(tmp_path / "export"))
    assert exported["format"] == "research_torch"
    assert exported["masked_observation_features"] == {"obs2_act1": [echo]}


def test_masked_features_must_be_observation_features():
    with pytest.raises(ValueError, match="not observation features"):
        ObservationStandardiser(np.zeros(1), np.ones(1), ["load"], masked_features=["other"])
