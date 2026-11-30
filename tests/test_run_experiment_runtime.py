from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

import run_experiment as runner
from algorithms.agents.base_agent import BaseAgent
from algorithms.contracts import AgentCapabilities
from algorithms.pipeline import Pipeline
from utils.local_metrics import LocalMetricsLogger
from utils.experiment_protocol import file_sha256


@pytest.fixture(autouse=True)
def isolate_dataset_validation_for_runner_unit_tests(monkeypatch):
    # These tests replace CityLearn with a fake. Real input validation is covered
    # by test_runtime_reliability and the complete-job suite.
    def fake_inputs(config, *_args):
        root = config.get("runtime", {}).get("job_dir")
        if root:
            Path(root, "inputs.json").write_text('{"version":"unit-test-inputs","files":[]}')
        return {}
    monkeypatch.setattr("algorithms.runtime.simulator.validate_inputs", fake_inputs)
    # Fake agents write placeholders; real model execution lives in the e2e suite.
    monkeypatch.setattr("algorithms.export.bundle.inspect_model_files", lambda *_args: {})


def test_local_checkpoint_resolution_supports_ensemble_and_legacy_layout(tmp_path):
    current_root = tmp_path / "job" / "checkpoints"
    legacy_root = tmp_path / "job" / "logs" / "checkpoints"
    (legacy_root / "agent_0").mkdir(parents=True)
    (legacy_root / "agent_0" / "latest_checkpoint.pth").write_bytes(b"checkpoint")

    resolved = runner._resolve_local_checkpoint_path(
        checkpoint_artifact="latest_checkpoint.pth",
        checkpoints_dir=current_root,
    )

    assert resolved == legacy_root.resolve()


def test_resume_supports_explicit_local_checkpoint_root(tmp_path):
    checkpoint_root = tmp_path / "previous-job" / "checkpoints"
    checkpoint_root.mkdir(parents=True)
    agent = _DummyResumeAgent()

    resolved = runner._resume_agent_from_checkpoint(
        agent=agent,
        config={
            "checkpointing": {
                "resume_training": True,
                "checkpoint_local_path": str(checkpoint_root),
                "checkpoint_artifact": "latest_checkpoint.pth",
            }
        },
        tracking_uri="",
        checkpoints_dir=tmp_path / "new-job" / "checkpoints",
    )

    assert resolved == checkpoint_root.resolve()
    assert agent.loaded_checkpoint_paths == [str(checkpoint_root.resolve())]


def test_resume_supports_selected_pipeline_stage_checkpoint(tmp_path):
    checkpoint_root = tmp_path / "previous-leaf" / "checkpoints"
    checkpoint_root.mkdir(parents=True)
    manager = _DummyResumeAgent()
    leaf = _DummyResumeAgent()
    pipeline = Pipeline([manager, leaf])

    resolved = runner._resume_agent_from_checkpoint(
        agent=pipeline,
        config={
            "checkpointing": {
                "resume_training": True,
                "stage_checkpoint_local_paths": {1: str(checkpoint_root)},
            }
        },
        tracking_uri="",
        checkpoints_dir=tmp_path / "new-job" / "checkpoints",
    )

    assert resolved is None
    assert manager.loaded_checkpoint_paths == []
    assert leaf.loaded_checkpoint_paths == [str(checkpoint_root.resolve())]


def test_confirmation_resume_verifies_selected_checkpoint_hash(tmp_path):
    checkpoint = tmp_path / "selected.pth"
    checkpoint.write_bytes(b"selected-checkpoint")
    agent = _DummyResumeAgent()
    config = {
        "checkpointing": {
            "resume_training": True,
            "checkpoint_local_path": str(checkpoint),
            "checkpoint_artifact": "latest_checkpoint.pth",
        },
        "experiment_protocol": {
            "selected_checkpoint_sha256": file_sha256(checkpoint),
        },
    }

    runner._resume_agent_from_checkpoint(
        agent=agent,
        config=config,
        tracking_uri="",
        checkpoints_dir=tmp_path / "new-job" / "checkpoints",
    )

    assert agent.loaded_checkpoint_paths == [str(checkpoint.resolve())]


def test_confirmation_resume_rejects_wrong_checkpoint_hash(tmp_path):
    checkpoint = tmp_path / "wrong.pth"
    checkpoint.write_bytes(b"wrong-checkpoint")
    agent = _DummyResumeAgent()
    config = {
        "checkpointing": {
            "resume_training": True,
            "checkpoint_local_path": str(checkpoint),
            "checkpoint_artifact": "latest_checkpoint.pth",
        },
        "experiment_protocol": {"selected_checkpoint_sha256": "a" * 64},
    }

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        runner._resume_agent_from_checkpoint(
            agent=agent,
            config=config,
            tracking_uri="",
            checkpoints_dir=tmp_path / "new-job" / "checkpoints",
        )

    assert agent.loaded_checkpoint_paths == []


class _DummyConfigModel:
    def __init__(self, payload: dict):
        self._payload = payload

    def to_dict(self) -> dict:
        return self._payload


class _DummyKpiTable:
    def __init__(self):
        self.rows = [
            {
                "cost_function": "community_settled_cost_total_eur",
                "value": 10.0,
                "name": "District",
                "level": "district",
            },
            {
                "cost_function": "electrical_service_violation_total_kwh",
                "value": 2.5,
                "name": "District",
                "level": "district",
            },
            {
                "cost_function": "ev_departure_success_rate",
                "value": 0.97,
                "name": "District",
                "level": "district",
            },
        ]

    def pivot(self, **_kwargs):
        return self

    def round(self, *_args, **_kwargs):
        return self

    def dropna(self, **_kwargs):
        return self

    def stack(self, **_kwargs):
        return {("cost", "building"): 1.23}

    def to_dict(self, *args, **kwargs):
        if kwargs.get("orient") == "records":
            return list(self.rows)
        return {row["cost_function"]: row["value"] for row in self.rows}


class _DummyEnv:
    def evaluate(self):
        return _DummyKpiTable()


class _DummyWrapper:
    last_instance = None

    def __init__(self, env, config, job_id, progress_path):
        self.env = env
        self.config = config
        self.job_id = job_id
        self.progress_path = progress_path
        self.observation_dimension = [2]
        self.action_dimension = [1]
        self.action_space = [object()]
        self.local_metrics_logger = None
        self.learn_calls = []
        _DummyWrapper.last_instance = self

    def set_model(self, _agent):
        return None

    def learn(self, **kwargs):
        self.learn_calls.append(kwargs)
        return None

    def get_wrapper_reward_metadata(self):
        return {
            "enabled": False,
            "profile": "cost_limits_v1",
            "version": "cost_limits_v1.0.0",
            "clip_enabled": True,
            "clip_min": -10.0,
            "clip_max": 10.0,
            "squash": "none",
        }

    def describe_environment(self):
        return {
            "observation_names": [["feat_1", "feat_2"]],
            "encoders": [[{"type": "NoNormalization", "params": {}}, {"type": "NoNormalization", "params": {}}]],
            "action_bounds": [[{"low": [0.0], "high": [1.0]}]],
            "action_names": ["action_0"],
            "action_names_by_agent": {"0": ["action_0"]},
            "reward_function": {"name": "RewardFunction", "params": {}},
        }


class _DummyEncodedWrapper(_DummyWrapper):
    def __init__(self, env, config, job_id, progress_path):
        super().__init__(env, config, job_id, progress_path)
        self.observation_space = [type("Space", (), {"low": [0.0, 0.0]})()]
        self.observation_names = [["feat_1", "feat_2"]]

    def get_encoded_observations(self, index, observations):
        _ = index, observations
        return [0.0, 0.0, 0.0]


class _DummyWrapperWithLocalMetrics(_DummyWrapper):
    def __init__(self, env, config, job_id, progress_path):
        super().__init__(env, config, job_id, progress_path)
        self.local_metrics_logger = LocalMetricsLogger(config.get("runtime", {}).get("log_dir"))

    def learn(self, **kwargs):
        self.learn_calls.append(kwargs)
        if self.local_metrics_logger:
            self.local_metrics_logger.log({"sample_metric": 1.0}, 0)


class _FailingWrapper(_DummyWrapper):
    def learn(self, **kwargs):
        self.learn_calls.append(kwargs)
        raise RuntimeError("training exploded")


class _DummyDynamicWrapper(_DummyWrapper):
    def learn(self, **kwargs):
        self.learn_calls.append(kwargs)
        # Simulate topology growth during runtime (e.g., dynamic entity mode).
        self.observation_dimension = [2, 2]
        self.action_dimension = [1, 1]
        self.action_space = [object(), object()]

    def describe_environment(self):
        return {
            "observation_names": [["feat_1", "feat_2"], ["feat_1", "feat_2"]],
            "encoders": [
                [{"type": "NoNormalization", "params": {}}, {"type": "NoNormalization", "params": {}}],
                [{"type": "NoNormalization", "params": {}}, {"type": "NoNormalization", "params": {}}],
            ],
            "action_bounds": [
                {"low": [0.0], "high": [1.0]},
                {"low": [0.0], "high": [1.0]},
            ],
            "action_names": ["action_0"],
            "action_names_by_agent": {"0": ["action_0"], "1": ["action_0"]},
            "reward_function": {"name": "RewardFunction", "params": {}},
        }


class _DummyAgent:
    capabilities = AgentCapabilities(learning="replay", observations="encoded")
    def export_artifacts(self, output_dir: str, context: dict | None = None):
        _ = context
        output_path = Path(output_dir) / "onnx_models" / "agent_0.onnx"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"dummy")
        return {
            "format": "onnx",
            "artifacts": [
                {
                    "agent_index": 0,
                    "path": "onnx_models/agent_0.onnx",
                    "format": "onnx",
                    "observation_dimension": 2,
                    "action_dimension": 1,
                    "config": {},
                }
            ],
        }


class _BaseDefaultCheckpointAgent(BaseAgent):
    def predict(self, observations, deterministic=None, *, context=None):
        _ = deterministic, context
        return observations

    def update(
        self,
        observations,
        actions,
        rewards,
        next_observations,
        terminated,
        truncated,
        *,
        update_target_step,
        global_learning_step,
        update_step,
        initial_exploration_done,
    ):
        _ = (
            observations,
            actions,
            rewards,
            next_observations,
            terminated,
            truncated,
            update_target_step,
            global_learning_step,
            update_step,
            initial_exploration_done,
        )
        return None

    def export_artifacts(self, output_dir: str, context: dict | None = None):
        _ = output_dir, context
        return {"format": "none", "artifacts": []}


class _DummyDynamicAgent(_DummyAgent):
    def export_artifacts(self, output_dir: str, context: dict | None = None):
        _ = context
        output_root = Path(output_dir) / "onnx_models"
        output_root.mkdir(parents=True, exist_ok=True)
        artifacts = []
        for agent_index in (0, 1):
            output_path = output_root / f"agent_{agent_index}.onnx"
            output_path.write_bytes(b"dummy")
            artifacts.append(
                {
                    "agent_index": agent_index,
                    "path": f"onnx_models/agent_{agent_index}.onnx",
                    "format": "onnx",
                    "observation_dimension": 2,
                    "action_dimension": 1,
                    "config": {},
                }
            )
        return {"format": "onnx", "artifacts": artifacts}


class _DummyResumeAgent(_DummyAgent):
    def __init__(self):
        self.loaded_checkpoint_paths = []

    def load_checkpoint(self, checkpoint_path: str):
        self.loaded_checkpoint_paths.append(checkpoint_path)

    @staticmethod
    def get_best_checkpoint(experiment_name: str) -> str:
        _ = experiment_name
        return "best-run-id"


class _DummyRunInfo:
    def __init__(self, run_id: str, run_name: str, experiment_id: str):
        self.run_id = run_id
        self.run_name = run_name
        self.experiment_id = experiment_id


class _DummyRun:
    def __init__(self, run_id: str, run_name: str, experiment_id: str):
        self.info = _DummyRunInfo(run_id=run_id, run_name=run_name, experiment_id=experiment_id)


def _build_enabled_config(*, artifact_profile: str) -> dict:
    return {
        "metadata": {"experiment_name": "exp", "run_name": "run"},
        "runtime": {"log_dir": None, "mlflow_uri": "http://from-config:5000"},
        "tracking": {
            "mlflow_enabled": True,
            "log_level": "INFO",
            "log_frequency": 1,
            "mlflow_step_sample_interval": 10,
            "mlflow_artifacts_profile": artifact_profile,
        },
        "checkpointing": {"checkpoint_interval": None},
        "bundle": {"require_observations_envelope": False, "artifact_config": {}},
        "simulator": {
            "dataset_name": "dummy_dataset",
            "dataset_path": "dummy.json",
            "central_agent": False,
            "reward_function": "RewardFunction",
            "reward_function_kwargs": {},
            "episodes": 3,
            "simulation_start_time_step": None,
            "simulation_end_time_step": None,
            "episode_time_steps": None,
            "export": {
                "mode": "none",
                "export_kpis_on_episode_end": False,
                "session_name": None,
            },
            "wrapper_reward": {
                "enabled": False,
                "profile": "cost_limits_v1",
                "clip_enabled": True,
                "clip_min": -10.0,
                "clip_max": 10.0,
                "squash": "none",
            },
        },
        "training": {
            "seed": 1,
            "steps_between_training_updates": 1,
            "target_update_interval": 0,
        },
        "topology": {
            "num_agents": None,
            "observation_dimensions": None,
            "action_dimensions": None,
            "action_space": None,
        },
        "pipeline": [
            {
                "algorithm": "MADDPG",
                "count": 1,
                "hyperparameters": {"gamma": 0.99},
                "networks": {
                    "actor": {"class": "Actor", "layers": [8], "lr": 1e-4},
                    "critic": {"class": "Critic", "layers": [8], "lr": 1e-3},
                },
                "replay_buffer": {
                    "class": "MultiAgentReplayBuffer",
                    "capacity": 8,
                    "batch_size": 2,
                },
                "exploration": {
                    "strategy": "GaussianNoise",
                    "params": {
                        "bias": 0.0,
                        "sigma": 0.1,
                        "decay": 0.99,
                        "gamma": 0.99,
                        "tau": 0.001,
                    },
                },
            }
        ],
    }


def test_checkpoint_support_detection_rejects_baseagent_default_load_checkpoint():
    assert runner._agent_supports_checkpoint_loading(_BaseDefaultCheckpointAgent()) is False


def test_checkpoint_support_detection_accepts_pipeline_load_checkpoint_override():
    assert runner._agent_supports_checkpoint_loading(Pipeline([_BaseDefaultCheckpointAgent()])) is True


def test_run_experiment_mlflow_disabled_writes_stable_outputs(monkeypatch, tmp_path):
    config = {
        "metadata": {"experiment_name": "exp", "run_name": "run"},
        "runtime": {"log_dir": None, "mlflow_uri": None},
        "tracking": {"mlflow_enabled": False, "log_level": "INFO", "log_frequency": 1},
        "checkpointing": {"checkpoint_interval": None},
        "bundle": {"require_observations_envelope": False, "artifact_config": {}},
        "simulator": {
            "dataset_name": "dummy",
            "dataset_path": "dummy.json",
            "central_agent": False,
            "reward_function": "RewardFunction",
            "reward_function_kwargs": {},
            "episodes": 2,
            "simulation_start_time_step": 12,
            "simulation_end_time_step": 48,
            "episode_time_steps": 24,
            "export": {
                "mode": "end",
                "export_kpis_on_episode_end": True,
                "session_name": "job-session",
            },
            "wrapper_reward": {
                "enabled": False,
                "profile": "cost_limits_v1",
                "clip_enabled": True,
                "clip_min": -10.0,
                "clip_max": 10.0,
                "squash": "none",
            },
        },
        "training": {
            "seed": 1,
            "steps_between_training_updates": 1,
            "target_update_interval": 0,
        },
        "topology": {"num_agents": None, "observation_dimensions": None, "action_dimensions": None, "action_space": None},
        "pipeline": [
            {
                "algorithm": "MADDPG",
                "count": 1,
                "hyperparameters": {"gamma": 0.99},
                "networks": {
                    "actor": {"class": "Actor", "layers": [8], "lr": 1e-4},
                    "critic": {"class": "Critic", "layers": [8], "lr": 1e-3},
                },
                "replay_buffer": {"class": "MultiAgentReplayBuffer", "capacity": 8, "batch_size": 2},
                "exploration": {"strategy": "GaussianNoise", "params": {"bias": 0.0, "sigma": 0.1, "decay": 0.99, "gamma": 0.99, "tau": 0.001}},
            }
        ],
    }

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(runner, "validate_config", lambda raw: _DummyConfigModel(raw))
    monkeypatch.setattr(runner, "start_mlflow_run", lambda config: None)
    monkeypatch.setattr(runner, "end_mlflow_run", lambda: None)
    monkeypatch.setattr(runner.mlflow, "active_run", lambda: None)
    captured_env_kwargs = {}

    def _dummy_citylearn_env(**kwargs):
        captured_env_kwargs.update(kwargs)
        return _DummyEnv()

    monkeypatch.setattr(runner, "CityLearnEnv", _dummy_citylearn_env)
    monkeypatch.setattr(runner, "Wrapper", _DummyWrapper)
    monkeypatch.setattr(runner, "build_execution_unit", lambda config: _DummyAgent())

    runner.run_experiment(str(config_path), "job-mlflow-off", tmp_path)
    assert _DummyWrapper.last_instance is not None
    assert _DummyWrapper.last_instance.learn_calls[0] == {
        "episodes": 2,
        "deterministic_finish": False,
    }
    assert _DummyWrapper.last_instance.learn_calls == [
        {"episodes": 2, "deterministic_finish": False}
    ]

    job_root = tmp_path / "jobs" / "job-mlflow-off"
    bundle_root = job_root / "bundle"
    assert (job_root / "logs").exists()
    log_path = job_root / "logs" / "job-mlflow-off.log"
    assert log_path.exists()
    assert "Starting experiment" in log_path.read_text(encoding="utf-8")
    assert (job_root / "progress" / "progress.json").exists()
    assert (job_root / "results" / "result.json").exists()
    assert (bundle_root / "onnx_models" / "agent_0.onnx").exists()
    assert (bundle_root / "artifact_manifest.json").exists()
    assert not (bundle_root / "config.resolved.yaml").exists()
    assert (job_root / "job_info.json").exists()
    assert (job_root / "config.resolved.yaml").exists()
    assert (job_root / "results" / "summary.json").exists()

    job_info = json.loads((job_root / "job_info.json").read_text(encoding="utf-8"))
    assert job_info["mlflow_enabled"] is False
    assert job_info["run_id"] == "local-job-mlflow-off"
    assert job_info["mlflow_run_id"] is None
    assert job_info["mlflow_experiment_id"] is None

    resolved_config = yaml.safe_load((job_root / "config.resolved.yaml").read_text(encoding="utf-8"))
    runtime_cfg = resolved_config["runtime"]
    assert runtime_cfg["job_id"] == "job-mlflow-off"
    assert runtime_cfg["run_id"] == "local-job-mlflow-off"
    assert runtime_cfg["run_name"] == "run"
    assert runtime_cfg["job_dir"] == str(job_root)
    assert runtime_cfg["log_dir"] == str(job_root / "logs")
    assert runtime_cfg["mlflow_uri"] == f"file:{tmp_path / 'mlflow' / 'mlruns'}"
    assert runtime_cfg["tracking_uri"] == f"file:{tmp_path / 'mlflow' / 'mlruns'}"

    topology_cfg = resolved_config["topology"]
    assert topology_cfg["num_agents"] == 1
    assert topology_cfg["observation_dimensions"] == [2]
    assert topology_cfg["action_dimensions"] == [1]
    simulator_cfg = resolved_config["simulator"]
    assert simulator_cfg["export"]["mode"] == "end"
    assert simulator_cfg["export"]["export_kpis_on_episode_end"] is True
    assert simulator_cfg["export"]["session_name"] == "job-session"
    assert simulator_cfg["simulation_start_time_step"] == 12
    assert simulator_cfg["simulation_end_time_step"] == 48
    assert simulator_cfg["episode_time_steps"] == 24
    assert captured_env_kwargs["schema"] == "dummy.json"
    assert captured_env_kwargs["offline"] is True
    assert captured_env_kwargs["interface"] == "flat"
    assert captured_env_kwargs["topology_mode"] == "static"
    assert captured_env_kwargs["render_mode"] == "end"
    assert captured_env_kwargs["export_kpis_on_episode_end"] is True
    assert captured_env_kwargs["export_only_final_episode"] is True
    assert captured_env_kwargs["render_session_name"] == "job-session"
    assert captured_env_kwargs["simulation_start_time_step"] == 12
    assert captured_env_kwargs["simulation_end_time_step"] == 48
    assert captured_env_kwargs["episode_time_steps"] == 24
    assert captured_env_kwargs["render_directory"] == str(job_root / "results" / "simulation_data")
    result_payload = json.loads((job_root / "results" / "result.json").read_text(encoding="utf-8"))
    assert result_payload["status"] == "completed"
    manifest = json.loads((bundle_root / 'artifact_manifest.json').read_text())
    assert result_payload['provenance'] == manifest['provenance']
    assert result_payload['provenance']['job_id'] == 'job-mlflow-off'
    assert result_payload['manifest_sha256']
    assert result_payload["kpi_source"] == "simulator_export"
    assert result_payload["export_kpis_on_episode_end"] is True
    assert "reward_function" in result_payload
    assert result_payload["wrapper_reward_enabled"] is False
    assert result_payload["wrapper_reward_profile"] == "cost_limits_v1"
    assert result_payload["wrapper_reward_version"] == "cost_limits_v1.0.0"

    # Input config file must remain unchanged; resolved values are written separately.
    unchanged_input = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert unchanged_input == config


@pytest.mark.parametrize("algorithm_name", ["MADDPG", "MATD3", "MASAC", "IPPO", "MAPPO", "HAPPO"])
def test_run_experiment_uses_encoded_observation_dimensions_for_neural_agents(
    monkeypatch,
    tmp_path,
    algorithm_name,
):
    config = _build_enabled_config(artifact_profile="minimal")
    config["tracking"]["mlflow_enabled"] = False
    config["pipeline"][0]["algorithm"] = algorithm_name

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(runner, "validate_config", lambda raw: _DummyConfigModel(raw))
    monkeypatch.setattr(runner, "start_mlflow_run", lambda config: None)
    monkeypatch.setattr(runner, "end_mlflow_run", lambda: None)
    monkeypatch.setattr(runner.mlflow, "active_run", lambda: None)
    monkeypatch.setattr(runner, "CityLearnEnv", lambda **_kwargs: _DummyEnv())
    monkeypatch.setattr(runner, "Wrapper", _DummyEncodedWrapper)
    monkeypatch.setattr(runner, "build_execution_unit", lambda config: _DummyAgent())

    job_id = f"job-encoded-dims-{algorithm_name.lower()}"
    runner.run_experiment(str(config_path), job_id, tmp_path)

    resolved_config = yaml.safe_load(
        (tmp_path / "jobs" / job_id / "config.resolved.yaml").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (tmp_path / "jobs" / job_id / "bundle" / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    assert resolved_config["topology"]["observation_dimensions"] == [3]
    assert manifest["topology"]["observation_dimensions"] == [3]


def test_resolve_citylearn_schema_input_prefers_local_schema_directory(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    schema_path = dataset_dir / "schema.json"
    schema_path.write_text(
        json.dumps({"root_directory": "data/datasets/from-other-repo", "buildings": {}}),
        encoding="utf-8",
    )

    schema_input = runner._resolve_citylearn_schema_input(str(schema_path))

    assert schema_input["root_directory"] == str(dataset_dir.resolve())


def test_resolve_citylearn_schema_input_preserves_valid_relative_parent_root(tmp_path):
    dataset_dir = tmp_path / "dataset"
    schema_dir = dataset_dir / "schemas"
    timeseries_dir = dataset_dir / "timeseries"
    schema_dir.mkdir(parents=True)
    timeseries_dir.mkdir()
    (timeseries_dir / "Member_001.parquet").write_bytes(b"fixture")
    schema_path = schema_dir / "variant.json"
    schema_path.write_text(
        json.dumps(
            {
                "root_directory": "..",
                "buildings": {
                    "Member_001": {
                        "energy_simulation": "timeseries/Member_001.parquet"
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    schema_input = runner._resolve_citylearn_schema_input(str(schema_path))

    assert schema_input["root_directory"] == str(dataset_dir.resolve())


def test_resolve_citylearn_schema_input_applies_community_market_overlay(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    schema_path = dataset_dir / "schema.json"
    schema_path.write_text(
        json.dumps({"root_directory": "data/datasets/from-other-repo", "buildings": {}}),
        encoding="utf-8",
    )

    schema_input = runner._resolve_citylearn_schema_input(
        str(schema_path),
        {
            "community_market": {
                "enabled": True,
                "local_price_ratio_to_grid_import": 0.7,
                "grid_export_price": 0.0,
            }
        },
    )

    assert schema_input["community_market"]["enabled"] is True
    assert schema_input["community_market"]["local_price_ratio_to_grid_import"] == 0.7
    assert schema_input["community_market"]["intra_community_sell_ratio"] == 0.7


def test_resolve_citylearn_schema_input_applies_external_service_contract_and_subset(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    schema_path = dataset_dir / "schema.json"
    original = {
        "root_directory": "stale/path",
        "buildings": {
            "Building_1": {"include": True},
            "Building_2": {"include": True},
            "Building_15": {
                "include": True,
                "electrical_service": {
                    "mode": "three_phase",
                    "limits": {"total": {"import_kw": 12.0}},
                },
            },
        },
    }
    schema_path.write_text(json.dumps(original), encoding="utf-8")
    service = {
        "mode": "three_phase",
        "default_split": "balanced",
        "limits": {
            "total": {"import_kw": 15.0, "export_kw": 15.0},
            "per_phase": {
                phase: {"import_kw": 5.0, "export_kw": 5.0}
                for phase in ("L1", "L2", "L3")
            },
        },
    }
    overlay_path = tmp_path / "service-overrides.yaml"
    overlay_path.write_text(
        yaml.safe_dump(
            {
                "version": "electrical_service_overrides_v1",
                "buildings": {"Building_1": service, "Building_2": service},
            }
        ),
        encoding="utf-8",
    )

    schema_input = runner._resolve_citylearn_schema_input(
        str(schema_path),
        {
            "building_ids": ["Building_1", "Building_2", "Building_15"],
            "electrical_service_overrides_path": str(overlay_path),
        },
    )

    assert list(schema_input["buildings"]) == ["Building_1", "Building_2", "Building_15"]
    assert schema_input["buildings"]["Building_1"]["electrical_service"] == service
    assert schema_input["buildings"]["Building_2"]["electrical_service"] == service
    assert schema_input["buildings"]["Building_15"]["electrical_service"] == original["buildings"]["Building_15"]["electrical_service"]
    assert json.loads(schema_path.read_text(encoding="utf-8")) == original


def test_resolve_citylearn_schema_input_rejects_service_override_of_dataset_fact(tmp_path):
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(
        json.dumps(
            {
                "buildings": {
                    "Building_15": {
                        "electrical_service": {
                            "mode": "three_phase",
                            "limits": {"total": {"import_kw": 12.0}},
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    overlay_path = tmp_path / "service-overrides.yaml"
    overlay_path.write_text(
        yaml.safe_dump(
            {
                "version": "electrical_service_overrides_v1",
                "buildings": {
                    "Building_15": {
                        "mode": "three_phase",
                        "limits": {"total": {"import_kw": 99.0}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="refuses to replace dataset limits"):
        runner._resolve_citylearn_schema_input(
            str(schema_path),
            {"electrical_service_overrides_path": str(overlay_path)},
        )


def test_run_experiment_refreshes_topology_after_dynamic_changes(monkeypatch, tmp_path):
    config = _build_enabled_config(artifact_profile="minimal")
    config["tracking"]["mlflow_enabled"] = False
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(runner, "validate_config", lambda raw: _DummyConfigModel(raw))
    monkeypatch.setattr(runner, "start_mlflow_run", lambda config: None)
    monkeypatch.setattr(runner, "end_mlflow_run", lambda: None)
    monkeypatch.setattr(runner.mlflow, "active_run", lambda: None)
    monkeypatch.setattr(runner, "CityLearnEnv", lambda **_kwargs: _DummyEnv())
    monkeypatch.setattr(runner, "Wrapper", _DummyDynamicWrapper)
    monkeypatch.setattr(runner, "build_execution_unit", lambda config: _DummyDynamicAgent())

    runner.run_experiment(str(config_path), "job-dynamic-topology", tmp_path)

    manifest = json.loads(
        (tmp_path / "jobs" / "job-dynamic-topology" / "bundle" / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["topology"]["num_agents"] == 2
    assert len(manifest["agent"]["artifacts"]) == 2


@pytest.mark.parametrize("destination", ["job_file", "stderr"])
def test_run_experiment_mlflow_disabled_keeps_local_metrics_fallback(monkeypatch, tmp_path, capsys, destination):
    config = _build_enabled_config(artifact_profile="minimal")
    config["tracking"]["mlflow_enabled"] = False

    config["tracking"]["log_destination"] = destination
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(runner, "validate_config", lambda raw: _DummyConfigModel(raw))
    monkeypatch.setattr(runner, "start_mlflow_run", lambda config: None)
    monkeypatch.setattr(runner, "end_mlflow_run", lambda: None)
    monkeypatch.setattr(runner.mlflow, "active_run", lambda: None)
    monkeypatch.setattr(runner, "CityLearnEnv", lambda **_kwargs: _DummyEnv())
    monkeypatch.setattr(runner, "Wrapper", _DummyWrapperWithLocalMetrics)
    monkeypatch.setattr(runner, "build_execution_unit", lambda config: _DummyAgent())

    runner.run_experiment(str(config_path), "job-local-metrics", tmp_path)

    log_path = tmp_path / "jobs/job-local-metrics/logs/job-local-metrics.log"
    stream = capsys.readouterr().err
    message = "Job job-local-metrics completed"
    if destination == "job_file":
        assert message in log_path.read_text() and message not in stream
    else:
        assert message in stream and not log_path.exists()

    metrics_path = tmp_path / "jobs" / "job-local-metrics" / "logs" / "metrics.jsonl"
    assert metrics_path.exists()
    records = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any("sample_metric" in record.get("metrics", {}) for record in records)


def test_run_experiment_writes_not_collected_kpi_result_when_export_toggle_off(monkeypatch, tmp_path):
    config = _build_enabled_config(artifact_profile="minimal")
    config["tracking"]["mlflow_enabled"] = False
    config["simulator"]["export"]["export_kpis_on_episode_end"] = False
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(runner, "validate_config", lambda raw: _DummyConfigModel(raw))
    monkeypatch.setattr(runner, "start_mlflow_run", lambda config: None)
    monkeypatch.setattr(runner, "end_mlflow_run", lambda: None)
    monkeypatch.setattr(runner.mlflow, "active_run", lambda: None)
    monkeypatch.setattr(runner, "CityLearnEnv", lambda **_kwargs: _DummyEnv())
    monkeypatch.setattr(runner, "Wrapper", _DummyWrapper)
    monkeypatch.setattr(runner, "build_execution_unit", lambda config: _DummyAgent())

    runner.run_experiment(str(config_path), "job-kpi-disabled", tmp_path)
    assert _DummyWrapper.last_instance is not None
    assert _DummyWrapper.last_instance.learn_calls == [
        {"episodes": 3, "deterministic_finish": False}
    ]

    result_payload = json.loads(
        (tmp_path / "jobs" / "job-kpi-disabled" / "results" / "result.json").read_text(encoding="utf-8")
    )
    assert result_payload["status"] == "completed"
    assert result_payload["kpi_source"] == "not_collected"


def test_run_experiment_uses_env_tracking_uri_adds_mlflow_identity_and_curated_artifacts(monkeypatch, tmp_path):
    config = _build_enabled_config(artifact_profile="curated")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    dummy_run = _DummyRun(run_id="run-123", run_name="mlflow-run", experiment_id="42")
    logged_artifacts = []
    logged_tags = {}

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://env-mlflow:5000")
    monkeypatch.setenv("MLFLOW_UI_BASE_URL", "https://mlflow-ui.local")
    monkeypatch.setattr(runner, "validate_config", lambda raw: _DummyConfigModel(raw))
    monkeypatch.setattr(runner, "start_mlflow_run", lambda config: None)
    monkeypatch.setattr(runner, "end_mlflow_run", lambda: None)
    monkeypatch.setattr(runner.mlflow, "active_run", lambda: dummy_run)
    monkeypatch.setattr(runner.mlflow, "log_metric", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runner.mlflow,
        "set_tags",
        lambda tags: logged_tags.update(tags),
    )
    monkeypatch.setattr(
        runner.mlflow,
        "log_artifact",
        lambda file_path, artifact_path=None: logged_artifacts.append((Path(file_path).name, artifact_path)),
    )
    monkeypatch.setattr(runner, "CityLearnEnv", lambda **_kwargs: _DummyEnv())
    monkeypatch.setattr(runner, "Wrapper", _DummyWrapper)
    monkeypatch.setattr(runner, "build_execution_unit", lambda config: _DummyAgent())

    runner.run_experiment(str(config_path), "job-mlflow-on", tmp_path)

    job_root = tmp_path / "jobs" / "job-mlflow-on"
    job_info = json.loads((job_root / "job_info.json").read_text(encoding="utf-8"))
    resolved_config = yaml.safe_load((job_root / "config.resolved.yaml").read_text(encoding="utf-8"))

    assert job_info["tracking_uri"] == "http://env-mlflow:5000"
    assert job_info["mlflow_run_id"] == "run-123"
    assert job_info["mlflow_experiment_id"] == "42"
    assert job_info["mlflow_run_url"] == "https://mlflow-ui.local/#/experiments/42/runs/run-123"

    runtime_cfg = resolved_config["runtime"]
    assert runtime_cfg["mlflow_uri"] == "http://env-mlflow:5000"
    assert runtime_cfg["tracking_uri"] == "http://env-mlflow:5000"
    assert runtime_cfg["experiment_id"] == "42"
    assert runtime_cfg["mlflow_run_url"] == "https://mlflow-ui.local/#/experiments/42/runs/run-123"

    assert logged_tags["opeva.job_id"] == "job-mlflow-on"
    assert logged_tags["opeva.algorithm"] == "MADDPG"
    assert logged_tags["opeva.dataset"] == "dummy_dataset"
    assert logged_tags["opeva.run_name"] == "mlflow-run"
    assert len(logged_tags["opeva.config_hash"]) == 64

    artifact_names = [name for name, _ in logged_artifacts]
    assert "config.resolved.yaml" in artifact_names
    assert "artifact_manifest.json" in artifact_names
    assert "result.json" in artifact_names
    assert "summary.json" in artifact_names


def test_run_experiment_minimal_profile_skips_curated_artifacts(monkeypatch, tmp_path):
    config = _build_enabled_config(artifact_profile="minimal")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    dummy_run = _DummyRun(run_id="run-001", run_name="mlflow-run", experiment_id="7")
    logged_artifacts = []

    monkeypatch.setattr(runner, "validate_config", lambda raw: _DummyConfigModel(raw))
    monkeypatch.setattr(runner, "start_mlflow_run", lambda config: None)
    monkeypatch.setattr(runner, "end_mlflow_run", lambda: None)
    monkeypatch.setattr(runner.mlflow, "active_run", lambda: dummy_run)
    monkeypatch.setattr(runner.mlflow, "log_metric", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.mlflow, "set_tags", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        runner.mlflow,
        "log_artifact",
        lambda file_path, artifact_path=None: logged_artifacts.append((Path(file_path).name, artifact_path)),
    )
    monkeypatch.setattr(runner, "CityLearnEnv", lambda **_kwargs: _DummyEnv())
    monkeypatch.setattr(runner, "Wrapper", _DummyWrapper)
    monkeypatch.setattr(runner, "build_execution_unit", lambda config: _DummyAgent())

    runner.run_experiment(str(config_path), "job-mlflow-minimal", tmp_path)

    artifact_names = {name for name, _ in logged_artifacts}
    # minimal profile keeps model/checkpoint artifacts only (from agent/checkpoint manager)
    assert "config.resolved.yaml" not in artifact_names
    assert "artifact_manifest.json" not in artifact_names
    assert "result.json" not in artifact_names
    assert "summary.json" not in artifact_names


def test_build_checkpoint_artifact_candidates_has_fallback_order():
    candidates = runner._build_checkpoint_artifact_candidates("latest_checkpoint.pth")
    assert candidates == ["checkpoints/latest_checkpoint.pth", "latest_checkpoint.pth"]


def test_download_checkpoint_from_mlflow_uses_legacy_fallback_when_needed(monkeypatch, tmp_path):
    downloaded_from = []
    checkpoint_file = tmp_path / "downloaded" / "latest_checkpoint.pth"
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_file.write_text("checkpoint", encoding="utf-8")

    def _download_artifacts(**kwargs):
        downloaded_from.append(kwargs["artifact_path"])
        if kwargs["artifact_path"] == "latest_checkpoint.pth":
            return str(checkpoint_file)
        raise FileNotFoundError("new path missing")

    monkeypatch.setattr(runner.mlflow, "set_tracking_uri", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner.mlflow.artifacts, "download_artifacts", _download_artifacts)

    resolved_path = runner._download_checkpoint_from_mlflow(
        checkpoint_run_id="run-id",
        checkpoint_artifact="latest_checkpoint.pth",
        tracking_uri="http://mlflow.local",
        download_dir=tmp_path / "downloads",
    )

    assert downloaded_from == ["checkpoints/latest_checkpoint.pth", "latest_checkpoint.pth"]
    assert resolved_path == checkpoint_file


def test_run_experiment_resume_uses_mlflow_download_artifacts_and_load(monkeypatch, tmp_path):
    config = _build_enabled_config(artifact_profile="minimal")
    config["checkpointing"].update(
        {
            "resume_training": True,
            "checkpoint_run_id": "resume-run-id",
            "checkpoint_artifact": "latest_checkpoint.pth",
        }
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    dummy_run = _DummyRun(run_id="run-002", run_name="mlflow-run", experiment_id="9")
    resume_agent = _DummyResumeAgent()
    downloaded_from = []
    checkpoint_file = tmp_path / "downloaded" / "latest_checkpoint.pth"
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_file.write_text("checkpoint", encoding="utf-8")

    def _download_artifacts(**kwargs):
        downloaded_from.append(kwargs["artifact_path"])
        if kwargs["artifact_path"].startswith("checkpoints/"):
            return str(checkpoint_file)
        raise FileNotFoundError("legacy path not needed")

    monkeypatch.setattr(runner, "validate_config", lambda raw: _DummyConfigModel(raw))
    monkeypatch.setattr(runner, "start_mlflow_run", lambda config: None)
    monkeypatch.setattr(runner, "end_mlflow_run", lambda: None)
    monkeypatch.setattr(runner.mlflow, "active_run", lambda: dummy_run)
    monkeypatch.setattr(runner.mlflow, "set_tags", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner.mlflow, "log_artifact", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner.mlflow, "set_tracking_uri", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner.mlflow.artifacts, "download_artifacts", _download_artifacts)
    monkeypatch.setattr(runner, "CityLearnEnv", lambda **_kwargs: _DummyEnv())
    monkeypatch.setattr(runner, "Wrapper", _DummyWrapper)
    monkeypatch.setattr(runner, "build_execution_unit", lambda config: resume_agent)

    runner.run_experiment(str(config_path), "job-resume", tmp_path)

    assert downloaded_from == ["checkpoints/latest_checkpoint.pth"]
    assert resume_agent.loaded_checkpoint_paths == [str(checkpoint_file)]


def test_run_experiment_resume_fails_if_agent_does_not_implement_load(monkeypatch, tmp_path):
    config = _build_enabled_config(artifact_profile="minimal")
    config["checkpointing"]["resume_training"] = True
    config["tracking"]["mlflow_enabled"] = False
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(runner, "validate_config", lambda raw: _DummyConfigModel(raw))
    monkeypatch.setattr(runner, "start_mlflow_run", lambda config: None)
    monkeypatch.setattr(runner, "end_mlflow_run", lambda: None)
    monkeypatch.setattr(runner.mlflow, "active_run", lambda: None)
    monkeypatch.setattr(runner, "CityLearnEnv", lambda **_kwargs: _DummyEnv())
    monkeypatch.setattr(runner, "Wrapper", _DummyWrapper)
    monkeypatch.setattr(runner, "build_execution_unit", lambda config: _DummyAgent())

    with pytest.raises(RuntimeError, match="does not implement load_checkpoint"):
        runner.run_experiment(str(config_path), "job-resume-fail", tmp_path)


def test_run_experiment_marks_outputs_failed_when_training_raises(monkeypatch, tmp_path):
    config = _build_enabled_config(artifact_profile="minimal")
    config["tracking"]["mlflow_enabled"] = False
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(runner, "validate_config", lambda raw: _DummyConfigModel(raw))
    monkeypatch.setattr(runner, "start_mlflow_run", lambda config: None)
    monkeypatch.setattr(runner, "end_mlflow_run", lambda: None)
    monkeypatch.setattr(runner.mlflow, "active_run", lambda: None)
    monkeypatch.setattr(runner, "CityLearnEnv", lambda **_kwargs: _DummyEnv())
    monkeypatch.setattr(runner, "Wrapper", _FailingWrapper)
    monkeypatch.setattr(runner, "build_execution_unit", lambda config: _DummyAgent())

    with pytest.raises(RuntimeError, match="training exploded"):
        runner.run_experiment(str(config_path), "job-train-fail", tmp_path)

    job_root = tmp_path / "jobs" / "job-train-fail"
    result_payload = json.loads((job_root / "results" / "result.json").read_text(encoding="utf-8"))
    progress_payload = json.loads((job_root / "progress" / "progress.json").read_text(encoding="utf-8"))

    assert result_payload["status"] == "failed"
    assert result_payload["error_type"] == "RuntimeError"
    assert "training exploded" in result_payload["error"]
    assert progress_payload["status"] == "failed"
    assert progress_payload["error_type"] == "RuntimeError"


def test_run_experiment_fails_fast_for_placeholder_algorithm(tmp_path):
    config = _build_enabled_config(artifact_profile="minimal")
    config["pipeline"][0]["algorithm"] = "SingleAgentRL"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    # SingleAgentRL is rejected by pydantic at config-parse time, which
    # causes run_experiment to call SystemExit(1).
    with pytest.raises(SystemExit) as exc_info:
        runner.run_experiment(str(config_path), "job-placeholder", tmp_path)
    assert exc_info.value.code == 1


def test_selected_stage_loads_verified_artifact_from_previous_job(tmp_path):
    from algorithms.runtime.atomic import file_hash
    from algorithms.runtime.checkpoint_index import INDEX_VERSION

    prior = tmp_path / "previous-job"
    generation = prior / "checkpoints" / "step_3"
    generation.mkdir(parents=True)
    (generation / ".complete").touch()
    weights = generation / "cc_step_3.pt"
    weights.write_bytes(b"fixture")
    index = {"version": INDEX_VERSION, "latest": "3", "entries": [{
        "id": "3", "directory": "step_3", "artifact": weights.name,
        "files": [{"path": weights.name, "sha256": file_hash(weights)}],
    }]}
    (generation.parent / "index.json").write_text(json.dumps(index))
    manager, worker = _DummyResumeAgent(), _DummyResumeAgent()
    pipeline = Pipeline([manager, worker])
    pipeline.load_stage_checkpoint(0, str(prior))
    assert manager.loaded_checkpoint_paths == [str(weights)]
    assert worker.loaded_checkpoint_paths == []
    weights.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="integrity mismatch"):
        pipeline.load_stage_checkpoint(0, str(prior))
