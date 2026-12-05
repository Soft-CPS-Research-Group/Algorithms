"""Open preassembled communities at episode boundaries for one shared learner."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from algorithms.runtime.atomic import atomic_json, file_hash

if TYPE_CHECKING:
    from algorithms.runtime.simulator import SimulatorAdapter


def schema_topology(schema, requested_mode=None):
    """The assembled SoftCPS schema determines whether membership/equipment events exist."""
    events = schema.get("topology_events")
    # An empty event list supports either mode in older schemas with no declaration.
    implicit_mode = "dynamic" if events else (requested_mode or "static")
    mode = schema.get("topology_mode", implicit_mode)
    if (
        mode not in {"dynamic", "static"}
        or (events is not None and not isinstance(events, list))
        or (mode == "dynamic" and events is None)
        or (mode == "static" and events)
    ):
        raise ValueError("Community schema topology_mode disagrees with topology_events")
    return mode


@dataclass(frozen=True)
class OpenCommunityEpisode:
    adapter: SimulatorAdapter
    index: int
    training: bool
    metadata: dict[str, Any]
    transitions: int | None
    bootstrap_on_end: bool

    def boundary(self, step: int, terminated: bool, truncated: bool) -> tuple[bool, bool]:
        if self.transitions is not None:
            planned_end = step + 1 == self.transitions
            if bool(terminated or truncated) != planned_end or step + 1 > self.transitions:
                raise ValueError(
                    f"Community {self.index} stopped outside its planned training window"
                )
            if planned_end and self.bootstrap_on_end:
                return False, True
        return terminated, truncated


class CommunityEpisodeSource:
    def __init__(self, config, simulation_data_dir, *, env_factory=None):
        self.config = config
        self.directory = simulation_data_dir
        self.env_factory = env_factory
        self.calendar = config["training"]["community_episodes"]
        self.has_episode_interfaces = any(
            case.get("typed_interfaces_dir") for case in self.calendar
        )
        self.inputs_by_episode: dict[int, dict[str, Any]] = {}

    def open(self, index: int, *, training: bool) -> OpenCommunityEpisode:
        from algorithms.runtime.simulator import SimulatorAdapter, create_environment

        simulator = dict(self.config["simulator"])
        runtime = dict(self.config.get("runtime", {}))
        case = self.calendar[index] if training else None
        forecast_path = self.config["pipeline"][0]["hyperparameters"].get("issued_forecasts_path")
        transitions = None
        bootstrap = False
        preparation = None
        if case is not None:
            schema_path = Path(case["dataset_path"])
            mode = schema_topology(
                json.loads(schema_path.read_text(encoding="utf-8")), case["topology_mode"]
            )
            if case["topology_mode"] is not None and case["topology_mode"] != mode:
                raise ValueError(
                    f"Community topology differs from its assembled schema: {schema_path}"
                )
            if source := case.get("preparation_record_path"):
                preparation = json.loads(Path(source).read_text(encoding="utf-8"))
                if (
                    preparation["community_id"] != case["community_id"]
                    or preparation["simulation_window"]
                    != [case["simulation_start_time_step"], case["simulation_end_time_step"]]
                    or preparation["random_seed"] != case["random_seed"]
                    or preparation["bootstrap_on_end"] != case["bootstrap_on_end"]
                    or preparation.get("topology_mode", mode) != mode
                    or preparation["schema_sha256"] != file_hash(schema_path)
                ):
                    raise ValueError(
                        f"Community inputs differ from their preparation record: {source}"
                    )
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
                topology_mode=mode,
            )
            simulator["export"] = {
                **simulator["export"],
                "session_name": f"training-community-{index + 1}",
            }
        if runtime.get("job_dir"):
            runtime["job_dir"] = str(Path(runtime["job_dir"]) / "community-inputs" / str(index + 1))
        case_config = {**self.config, "simulator": simulator, "runtime": runtime}
        stage = self.config["pipeline"][0]
        calibration = (case or {}).get("native_forecast_calibration_path") or stage[
            "hyperparameters"
        ].get("native_forecast_calibration_path")
        interface_paths = {
            key: (case or {}).get(key) or stage["hyperparameters"].get(key)
            for key in ("typed_interfaces_dir", "simulator_bindings_path")
        }
        if forecast_path and not Path(forecast_path).expanduser().is_file():
            raise FileNotFoundError(f"Community forecast archive does not exist: {forecast_path}")
        if forecast_path or calibration or (case and case.get("typed_interfaces_dir")):
            overrides = {"issued_forecasts_path": forecast_path} if forecast_path else {}
            if calibration:
                overrides["native_forecast_calibration_path"] = calibration
            if case and case.get("typed_interfaces_dir"):
                overrides.update(interface_paths)
            parameters = {**stage["hyperparameters"], **overrides}
            case_config["pipeline"] = [{**stage, "hyperparameters": parameters}]
            tracking = self.config.get("tracking", {})
            if settings := tracking.get("action_audit"):
                case_config["tracking"] = {
                    **tracking,
                    "action_audit": {**settings, **overrides},
                }
        adapter = SimulatorAdapter(
            create_environment(case_config, self.directory, env_factory=self.env_factory)
        )
        try:
            if float(adapter.env.seconds_per_time_step) != 900.0:
                raise ValueError("The Chapter 7 community calendar requires 15-minute datasets")
            metadata = {
                "calendar_episode": index,
                "community_id": simulator["dataset_name"],
                "dataset_path": simulator["dataset_path"],
                "input_identity": runtime.get("input_identity"),
                "issued_forecasts_path": forecast_path,
                **({"native_forecast_calibration_path": calibration} if calibration else {}),
                **({"interface_paths": interface_paths} if self.has_episode_interfaces else {}),
                "random_seed": simulator.get("random_seed"),
                "window": [
                    simulator.get("simulation_start_time_step"),
                    simulator.get("simulation_end_time_step"),
                ],
                "bootstrap_on_end": bootstrap,
                "topology_mode": simulator["topology_mode"],
            }
            if preparation is not None:
                metadata["preparation"] = preparation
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
