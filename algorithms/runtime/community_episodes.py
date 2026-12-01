"""Open preassembled communities at episode boundaries for one shared learner."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from algorithms.runtime.atomic import atomic_json
from algorithms.runtime.simulator import SimulatorAdapter, create_environment


@dataclass(frozen=True)
class OpenCommunityEpisode:
    adapter: SimulatorAdapter
    index: int
    training: bool
    metadata: dict[str, Any]
    transitions: int | None
    bootstrap_on_end: bool

    def boundary(self, step: int, terminated: bool, truncated: bool) -> tuple[bool, bool]:
        if self.bootstrap_on_end and terminated and step + 1 == self.transitions:
            return False, True
        return terminated, truncated


class CommunityEpisodeSource:
    def __init__(self, config, simulation_data_dir, *, env_factory=None):
        self.config = config
        self.directory = simulation_data_dir
        self.env_factory = env_factory
        self.calendar = config["training"]["community_episodes"]
        self.inputs_by_episode: dict[int, dict[str, Any]] = {}

    def open(self, index: int, *, training: bool) -> OpenCommunityEpisode:
        simulator = dict(self.config["simulator"])
        runtime = dict(self.config.get("runtime", {}))
        case = self.calendar[index] if training else None
        forecast_path = self.config["pipeline"][0]["hyperparameters"].get("issued_forecasts_path")
        transitions = None
        bootstrap = False
        if case is not None:
            start = case["simulation_start_time_step"]
            end = case["simulation_end_time_step"]
            transitions = end - start
            bootstrap = case["bootstrap_on_end"]
            forecast_path = case["issued_forecasts_path"] or forecast_path
            simulator.update(
                dataset_name=case["community_id"],
                dataset_path=case["dataset_path"],
                data_contract_path=case["data_contract_path"],
                building_ids=None,
                electrical_service_overrides_path=None,
                simulation_start_time_step=start,
                simulation_end_time_step=end,
                episode_time_steps=transitions + 1,
                random_seed=case["random_seed"],
                terminal_observation_padding=False,
                topology_mode=case["topology_mode"] or simulator["topology_mode"],
            )
            simulator["export"] = {
                **simulator["export"],
                "session_name": f"training-community-{index + 1}",
            }
        if runtime.get("job_dir"):
            runtime["job_dir"] = str(Path(runtime["job_dir"]) / "community-inputs" / str(index + 1))
        case_config = {**self.config, "simulator": simulator, "runtime": runtime}
        if forecast_path and not Path(forecast_path).expanduser().is_file():
            raise FileNotFoundError(f"Community forecast archive does not exist: {forecast_path}")
        if forecast_path:
            stage = self.config["pipeline"][0]
            parameters = {**stage["hyperparameters"], "issued_forecasts_path": forecast_path}
            case_config["pipeline"] = [{**stage, "hyperparameters": parameters}]
        adapter = SimulatorAdapter(
            create_environment(case_config, self.directory, env_factory=self.env_factory)
        )
        try:
            if float(adapter.env.seconds_per_time_step) != 900.0:
                raise ValueError("The TI-MARL community calendar requires 15-minute datasets")
            metadata = {
                "calendar_episode": index,
                "community_id": simulator["dataset_name"],
                "dataset_path": simulator["dataset_path"],
                "input_identity": runtime.get("input_identity"),
                "issued_forecasts_path": forecast_path,
                "random_seed": simulator.get("random_seed"),
                "bootstrap_on_end": bootstrap,
                "topology_mode": simulator["topology_mode"],
            }
            self._record_inputs(index, metadata)
            return OpenCommunityEpisode(adapter, index, training, metadata, transitions, bootstrap)
        except BaseException:
            adapter.close_after_error()
            raise

    def _record_inputs(self, index: int, metadata: dict[str, Any]) -> None:
        runtime = self.config.setdefault("runtime", {})
        if not runtime.get("job_dir"):
            return
        relative = f"community-inputs/{index + 1}/inputs.json"
        self.inputs_by_episode[index] = {**metadata, "report": relative}
        report = {
            "version": "algorithms.community_inputs.v1",
            "episodes": [self.inputs_by_episode[key] for key in sorted(self.inputs_by_episode)],
        }
        digest = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
        atomic_json(Path(runtime["job_dir"]) / "inputs.json", {**report, "identity_sha256": digest})
        runtime["input_identity"] = digest

    def training_transitions(self) -> int:
        return sum(
            case["simulation_end_time_step"] - case["simulation_start_time_step"]
            for case in self.calendar
        )

    def total_transitions(self) -> int | None:
        training = self.training_transitions()
        simulator = self.config["simulator"]
        if not simulator["deterministic_finish"]:
            return training
        points = simulator["episode_time_steps"]
        if isinstance(points, int):
            return training + points - 1
        if isinstance(points, list) and len(points) == 1:
            return training + points[0][1] - points[0][0]
        return None
