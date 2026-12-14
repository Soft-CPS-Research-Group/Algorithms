"""Record the transitions of a deployed controller for offline training.

The recorder writes the vectors the runtime hands to a frozen entity policy, so a
policy fitted on these rows sees the same feature values and names at inference.
Physical evidence is captured while the simulator computes the reward, after the
action is applied and before the clock advances. Every episode end is recorded as
a time-limit truncation, so offline training bootstraps across the cut.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "algorithms.offline_transitions.v1"
_FLUSH_EVERY = 64


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _PhysicalCapture:
    """Delegate the reward and read the executed interval of every building."""

    def __init__(self, reward: Any, env: Any, duration_seconds: float):
        self.reward = reward
        self.env = env
        self.duration_seconds = float(duration_seconds)
        self.previous_power_kw: float | None = None
        self.calls = 0
        self.last: dict[str, Any] | None = None

    def __getattr__(self, name):
        return getattr(self.reward, name)

    def calculate(self, observations):
        energies = [
            float(building.net_electricity_consumption[building.time_step])
            for building in self.env.buildings
        ]
        result = self.reward.calculate(observations=observations)
        energy = math.fsum(energies)
        if not math.isfinite(energy):
            raise ValueError("Non-finite community energy in the executed interval")
        power = energy * 3600.0 / self.duration_seconds
        previous = self.previous_power_kw
        delta = 0.0 if previous is None else power - previous
        self.previous_power_kw = power
        components = None
        reader = getattr(self.reward, "get_last_components", None)
        if callable(reader):
            components = reader()
        self.last = {
            "community_net_energy_kwh": energy,
            "community_net_power_kw": power,
            "has_previous_executed_interval": int(previous is not None),
            "ramp_abs_kw": abs(delta),
            "ramp_up_kw": max(delta, 0.0),
            "duration_seconds": self.duration_seconds,
            "building_net_energy_kwh": energies,
            "components": components,
        }
        self.calls += 1
        return result


class OfflineTransitionRecorder:
    """Stream one deterministic episode to ``results/offline-transitions``."""

    def __init__(self, controller, settings: dict, episode: int):
        import pyarrow  # noqa: F401  (fail before the episode if the extra is missing)

        simulator = controller.config["simulator"]
        if simulator.get("interface") != "entity" or simulator.get("central_agent"):
            raise ValueError("Offline transitions require decentralised entity observations")
        if (simulator.get("entity_encoding") or {}).get("enabled", True):
            raise ValueError(
                "Offline transitions record raw entity features; set "
                "simulator.entity_encoding.enabled=false in the collection and the evaluation"
            )
        if simulator.get("topology_mode", "static") != "static":
            raise ValueError("Offline transitions require a static topology")
        self.controller = controller
        self.settings = dict(settings)
        self.data_seed = int(settings["data_seed"])
        self.episode_id = str(settings["episode_id"])
        self.split = str(settings["split"])
        self.episode = int(episode)
        self.behaviour_policy = str(controller.config["pipeline"][0]["algorithm"])
        self.origin = int(getattr(controller.episode_tracker, "episode_start_time_step", 0) or 0)
        folder = Path(controller.config["runtime"]["job_dir"]) / "results" / "offline-transitions"
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"seed_{self.data_seed}_{self.episode_id}"
        self.path = folder / f"{stem}.parquet"
        self.partial = folder / f"{stem}.partial.parquet"
        self.manifest_path = folder / f"{stem}.manifest.json"
        for path in (self.path, self.partial, self.manifest_path):
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite offline transitions: {path}")
        env = getattr(controller.env, "unwrapped", controller.env)
        self.env = env
        self.capture = _PhysicalCapture(env.reward_function, env, env.seconds_per_time_step)
        env.reward_function = self.capture
        self.rows: list[dict] = []
        self.writer = None
        self.schema = None
        self.count = 0
        self.names = None
        self.layouts: dict[str, Any] = {}

    def _bind_names(self):
        from algorithms.offline_rl.entity_layout import canonicalize_entity_names

        controller = self.controller
        buildings = controller._resolve_building_names() or []
        observation_names = [list(map(str, group)) for group in controller.observation_names]
        action_names = [list(map(str, group)) for group in controller.action_names]
        if len(buildings) != len(observation_names):
            raise ValueError("Every member needs a unique building name")
        canonical = [
            canonicalize_entity_names(obs, act)
            for obs, act in zip(observation_names, action_names, strict=True)
        ]
        self.names = {
            "buildings": [str(name) for name in buildings],
            "observations": [item[0] for item in canonical],
            "actions": [item[1] for item in canonical],
            "bindings": [
                {
                    "building": str(building),
                    "observations": dict(zip(raw_obs, item[0])),
                    "actions": dict(zip(raw_act, item[1])),
                }
                for building, raw_obs, raw_act, item in zip(
                    buildings, observation_names, action_names, canonical
                )
            ],
        }
        members: dict[str, list[str]] = {}
        for building, obs, act in zip(
            self.names["buildings"], self.names["observations"], self.names["actions"]
        ):
            key = f"obs{len(obs)}_act{len(act)}"
            layout = [sorted(obs), sorted(act)]
            if key in self.layouts and self.layouts[key] != layout:
                raise ValueError(f"Same dimensions have incompatible semantic layouts: {key}")
            self.layouts[key] = layout
            members.setdefault(key, []).append(building)
        self.members = members

    def _model_inputs(self, observations):
        # The entity path an offline entity policy receives, whatever the
        # behaviour controller asked for (some rules read raw rows).
        controller = self.controller
        if getattr(controller, "_entity_model_observations_direct", False):
            rows = observations
        else:
            rows = controller.get_all_encoded_observations(observations)
        return [np.nan_to_num(np.asarray(row, dtype=np.float64), nan=0.0) for row in rows]

    def append(self, time_step, observations, actions, rewards, next_observations, done):
        if self.controller._topology_changed_during_step:
            raise ValueError("Offline transitions require a static member layout")
        if self.capture.calls != self.count + 1:
            raise ValueError("Expected exactly one reward evaluation per transition")
        if self.names is None:
            self._bind_names()
        current = self._model_inputs(observations)
        successor = self._model_inputs(next_observations)
        physical = self.capture.last
        components = physical["components"] or {}
        per_agent = components.get("per_agent") if isinstance(components, dict) else None
        for i, building in enumerate(self.names["buildings"]):
            obs_names = self.names["observations"][i]
            act_names = self.names["actions"][i]
            action = np.asarray(actions[i], dtype=np.float64).reshape(-1)
            if len(current[i]) != len(obs_names) or len(successor[i]) != len(obs_names):
                raise ValueError("Recorded observation width differs from its names")
            if len(action) != len(act_names):
                raise ValueError("Recorded action width differs from its names")
            reward = float(np.asarray(rewards[i], dtype=np.float64).reshape(-1)[0])
            row = {
                "seed": self.data_seed,
                "episode": self.episode_id,
                "split": self.split,
                "behaviour_policy": self.behaviour_policy,
                "timestep": int(time_step),
                "source_step": self.origin + int(time_step),
                "agent_idx": i,
                "building_id": building,
                "obs_dim": len(obs_names),
                "action_dim": len(act_names),
                "reward": reward,
                "base_reward": reward,
                # Window cuts bootstrap: the recorded successor is a real state.
                "terminated": 0,
                "truncated": int(bool(done)),
                "community_net_energy_kwh": physical["community_net_energy_kwh"],
                "community_net_power_kw": physical["community_net_power_kw"],
                "has_previous_executed_interval": physical["has_previous_executed_interval"],
                "ramp_abs_kw": physical["ramp_abs_kw"],
                "ramp_up_kw": physical["ramp_up_kw"],
                "duration_seconds": physical["duration_seconds"],
                "building_net_energy_kwh": physical["building_net_energy_kwh"][i],
                "reward_components_json": json.dumps(
                    per_agent[i] if per_agent and i < len(per_agent) else None,
                    sort_keys=True,
                    default=float,
                ),
            }
            row.update({f"obs__{n}": float(v) for n, v in zip(obs_names, current[i])})
            row.update({f"next_obs__{n}": float(v) for n, v in zip(obs_names, successor[i])})
            row.update({f"action__{n}": float(v) for n, v in zip(act_names, action)})
            self.rows.append(row)
        self.count += 1
        if self.count % _FLUSH_EVERY == 0 or done:
            self._flush()

    def _flush(self):
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq

        if not self.rows:
            return
        table = pa.Table.from_pandas(pd.DataFrame(self.rows), preserve_index=False)
        if self.writer is None:
            self.schema = table.schema
            self.writer = pq.ParquetWriter(self.partial, self.schema, compression="zstd")
        elif table.schema != self.schema:
            table = table.cast(self.schema)
        self.writer.write_table(table)
        self.rows.clear()

    def finish(self):
        self._flush()
        if self.writer is None:
            raise ValueError("The episode produced no transitions")
        self.writer.close()
        self.writer = None
        self.env.reward_function = self.capture.reward
        self.partial.rename(self.path)
        config = self.controller.config
        schema_path = Path(config["simulator"]["dataset_path"])
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "complete": True,
            "file": self.path.name,
            "sha256": _sha256(self.path),
            "transitions": self.count,
            "rows": self.count * len(self.names["buildings"]),
            "data_seed": self.data_seed,
            "episode_id": self.episode_id,
            "split": self.split,
            "behaviour_policy": self.behaviour_policy,
            "source_window": [self.origin, self.origin + self.count],
            "seconds_per_time_step": float(self.env.seconds_per_time_step),
            "simulator_version": importlib.metadata.version("softcpsrecsimulator"),
            "dataset_name": config["simulator"].get("dataset_name"),
            "schema_sha256": _sha256(schema_path) if schema_path.is_file() else None,
            "reward_function": config["simulator"].get("reward_function"),
            "entity_encoding": config["simulator"].get("entity_encoding"),
            "groups": self.members,
            "layouts": self.layouts,
            "member_name_bindings": self.names["bindings"],
            "physical_alignment": "reward evaluation after the action, before the clock advances",
            "ramp_convention": "signed community net kW; first interval of the window excluded",
            "cut_convention": "terminated=0 everywhere; truncated=1 on the last transition",
            "settings": self.settings,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2))
        return manifest

    def abort(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        self.env.reward_function = self.capture.reward
