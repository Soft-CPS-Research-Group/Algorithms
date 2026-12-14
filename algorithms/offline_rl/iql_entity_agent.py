"""IQL inference agent for the entity-interface environment.

Loads one :class:`~algorithms.offline_rl.iql_networks.GaussianPolicy` per
agent group (identified by ``obs_dim × action_dim``) from a trained model
directory produced by :mod:`algorithms.offline_rl.iql_entity_trainer`.

At predict time the agent:

1. Receives a list of per-agent observation vectors (one per building).
2. Binds each active member by observation and action dimensions and named
   layout. Passive members receive empty actions.
3. Applies the group-specific ``ObservationStandardiser``.
4. Runs the trained policy's deterministic head
   (``tanh(mean)``) and returns the clamped action.

``update()`` is a no-op — this is a pure inference wrapper.

Configuration
-------------
The agent reads from ``config["algorithm"]["hyperparameters"]``:

``model_dir`` *(required)*
    Path to the output root written by ``train_iql_entity.py``.  Must
    contain one subdirectory per group (``obs<D>_act<A>/``) each with a
    ``multi_seed_summary.json`` file; the best seed (lowest
    ``best_val_policy_mse``) is loaded automatically.

    Alternatively, ``model_dir`` may point directly to a single group's
    *seed* directory (containing ``architecture.json``, ``policy.pt``,
    ``obs_standardiser.npz``).  In that case the agent loads exactly one
    group.

``device`` *(optional, default ``"cpu"``)*
    PyTorch device string.

Loading examples
----------------
Via config dict (runner path)::

    agent = IQLEntityAgent(config={
        "algorithm": {
            "hyperparameters": {
                "model_dir": "runs/offline_iql_entity/run-001",
                "device": "cpu",
            }
        }
    })

Direct instantiation::

    agent = IQLEntityAgent.from_model_dir(
        Path("runs/offline_iql_entity/run-001"),
        device="cpu",
    )
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import torch

from loguru import logger

from algorithms.agents.base_agent import BaseAgent
from algorithms.offline_rl.entity_schema import policy_directory
from algorithms.offline_rl.job_preparation import OfflineTrainingPreparation
from algorithms.offline_rl.bc_dataset import ObservationStandardiser
from algorithms.offline_rl.iql_networks import GaussianPolicy


PolicyKey = tuple[int, int] | tuple[int, int, str]


class IQLEntityAgent(OfflineTrainingPreparation, BaseAgent):
    """Offline IQL inference agent for the entity-interface environment.

    Dispatches each building's observation to the policy trained for that
    agent's ``(obs_dim, action_dim)`` group.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    artifact_type = "iql_entity_agent"
    supports_dynamic_topology = True

    def __init__(self, config: dict) -> None:
        super().__init__()
        if self._defer_offline_training(config):
            return
        hyp: Dict[str, Any] = (
            config.get("algorithm", {}).get("hyperparameters", {})
        )
        model_dir = Path(hyp["model_dir"])
        device: str = str(hyp.get("device", "cpu"))

        self._device = torch.device(device)
        self._policy_map: dict[PolicyKey, GaussianPolicy] = {}
        self._standardiser_map: dict[PolicyKey, ObservationStandardiser] = {}
        self._architectures: dict[PolicyKey, dict] = {}
        self._observation_orders: List[List[int]] = []
        self._action_orders: List[List[int]] = []

        self._load_model_dir(model_dir, device)
        scopes = {len(key) for key in self._policy_map}
        if len(scopes) != 1:
            raise ValueError("Model directory mixes shared and member-specific policies")
        self._member_specific = scopes == {3}

        # Populated by attach_environment if called
        self._member_groups: list[PolicyKey] | None = None
        # Members without a trained policy, served by an explicitly named rule.
        self._fallback_spec = hyp.get("fallback_policy")
        # Members held on the rule even when a policy of their type exists.
        self._rule_members = set(hyp.get("rule_members") or ())
        self._fallback_config = config
        self._fallback = None
        self._fallback_members: list[int] = []
        self._raw_observations = None
        self.requires_raw_observation_context = self._fallback_spec is not None
        # Keep learned battery commands inside the SoC range of the recorded controller.
        envelope = hyp.get("storage_soc_envelope")
        self._storage_envelope = (
            None if envelope is None else {"min_soc": 0.2, "max_soc": 0.9, "interval_hours": 0.25, **dict(envelope)}
        )
        self._storage_guard_index: dict[PolicyKey, tuple[int, int, int, int] | None] = {}
        self.storage_envelope_limited_steps = 0

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model_dir(self, model_dir: Path, device: str) -> None:
        """Auto-detect layout (multi-group root or single seed dir) and load."""
        if not model_dir.exists():
            raise FileNotFoundError(f"model_dir not found: {model_dir}")

        # Single-seed directory: has policy.pt or architecture.json directly.
        # Check policy.pt as well so we raise FileNotFoundError if architecture
        # is missing (rather than falling through to the multi-group search).
        if (model_dir / "policy.pt").exists() or (model_dir / "architecture.json").exists():
            self._load_seed_dir(model_dir, device)
            return

        # Multi-group root: each subdir is a group (obs<D>_act<A>/)
        loaded = 0
        for group_dir in sorted(model_dir.iterdir()):
            if not group_dir.is_dir():
                continue
            multi_path = group_dir / "multi_seed_summary.json"
            if (group_dir / "architecture.json").exists():
                self._load_seed_dir(group_dir, device)
                loaded += 1
            elif multi_path.exists():
                best_seed_dir = _pick_best_seed_dir(group_dir, multi_path)
                self._load_seed_dir(best_seed_dir, device)
                loaded += 1

        if loaded == 0:
            raise ValueError(
                f"No group directories with multi_seed_summary.json found "
                f"in {model_dir}. Expected layout: "
                "<model_dir>/<group_key>/multi_seed_summary.json"
            )

    @staticmethod
    def _build_policy(arch):
        return GaussianPolicy(
            obs_dim=int(arch["obs_dim"]),
            action_dim=int(arch["action_dim"]),
            hidden=list(arch["hidden_layers"]),
            dropout=float(arch.get("dropout", 0.0)),
            log_std_init=float(arch.get("log_std_init", 0.0)),
        )

    def _load_seed_dir(self, seed_dir: Path, device: str) -> None:
        arch_path = seed_dir / "architecture.json"
        policy_path = seed_dir / "policy.pt"
        std_path = seed_dir / "obs_standardiser.npz"
        for p in (arch_path, policy_path, std_path):
            if not p.exists():
                raise FileNotFoundError(f"missing required file: {p}")

        arch = json.loads(arch_path.read_text())
        obs_dim = int(arch["obs_dim"])
        action_dim = int(arch["action_dim"])

        policy = self._build_policy(arch)
        try:
            state = torch.load(policy_path, map_location="cpu", weights_only=True)
        except TypeError:  # older PyTorch
            state = torch.load(policy_path, map_location="cpu")
        policy.load_state_dict(state)
        policy.eval().to(torch.device(device))

        standardiser = ObservationStandardiser.load(std_path)

        member = arch.get("building_id")
        group: PolicyKey = (obs_dim, action_dim) if member is None else (obs_dim, action_dim, member)
        if group in self._policy_map:
            raise ValueError(f"Duplicate offline policy group {group}")
        if standardiser.mean.shape != (obs_dim,) or standardiser.std.shape != (obs_dim,):
            raise ValueError(f"Invalid standardiser dimensions for {group}")
        if arch.get("obs_names", arch.get("obs_feature_names", standardiser.feature_names)) != standardiser.feature_names:
            raise ValueError(f"Policy and standardiser observation order differ for {group}")
        self._architectures[group] = arch
        self._policy_map[group] = policy
        self._standardiser_map[group] = standardiser

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    def attach_environment(  # type: ignore[override]
        self,
        *,
        observation_names: List[List[str]],
        action_names: List[List[str]],
        action_space: List[Any],
        observation_space: List[Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Bind exact or typed-local feature layouts and preserve passive members."""
        dims = [(len(obs), len(actions)) for obs, actions in zip(observation_names, action_names, strict=True)]
        fallback_members: list[int] = []
        members = list((metadata or {}).get("building_names") or [])
        if self._rule_members and not self._rule_members.issubset(members):
            raise ValueError(f"Rule members are not in the community: {sorted(self._rule_members - set(members))}")
        groups: list[PolicyKey] = list(dims)
        if self._member_specific:
            if len(members) != len(dims) or len(set(members)) != len(members):
                raise ValueError("Member-specific policies require a unique building name per member")
            groups = [(obs, act, member) for (obs, act), member in zip(dims, members)]
        observation_orders, action_orders = [], []
        for i, group in enumerate(groups):
            if group[1] == 0:
                observation_orders.append([])
                action_orders.append([])
                continue
            member_name = members[i] if i < len(members) else None
            if self._fallback_spec is not None and (
                group not in self._policy_map or member_name in self._rule_members
            ):
                fallback_members.append(i)
                observation_orders.append([])
                action_orders.append([])
                continue
            if group not in self._policy_map:
                raise ValueError(
                    f"Agent {i}: no policy was loaded for observation/action dimensions {group}. "
                    f"Available groups: {sorted(self._policy_map)}"
                )
            trained_names = self._standardiser_map[group].feature_names
            current_names, current_actions = observation_names[i], action_names[i]
            if set(trained_names) != set(current_names):
                from algorithms.offline_rl.entity_layout import canonicalize_entity_names
                current_names, current_actions = canonicalize_entity_names(current_names, current_actions)
            if len(set(current_names)) != len(trained_names) or set(trained_names) != set(current_names):
                raise ValueError(f"Agent {i} observation names differ from its offline dataset")
            observation_orders.append([current_names.index(name) for name in trained_names])
            trained_actions = self._architectures[group].get("action_names") or self._architectures[group].get("action_feature_names") or action_names[i]
            if len(set(current_actions)) != len(trained_actions) or set(trained_actions) != set(current_actions):
                raise ValueError(f"Agent {i} action names differ from its offline dataset")
            action_orders.append([trained_actions.index(name) for name in current_actions])

        self._member_groups = groups
        self._observation_orders = observation_orders
        self._action_orders = action_orders
        self._fallback_members = fallback_members
        if fallback_members:
            self._attach_fallback(observation_names, action_names, action_space, observation_space, metadata)
            members = (metadata or {}).get("building_names") or []
            logger.info(
                "Offline policy fallback {} serves members without a policy: {}",
                self._fallback_spec["algorithm"],
                [members[i] if i < len(members) else i for i in fallback_members],
            )

    def _attach_fallback(self, observation_names, action_names, action_space, observation_space, metadata):
        from importlib import import_module

        from algorithms.catalogue import AGENT_SPECS

        spec = AGENT_SPECS[self._fallback_spec["algorithm"]]
        module, _, name = spec.implementation.partition(":")
        config = dict(self._fallback_config)
        config["algorithm"] = {
            "name": self._fallback_spec["algorithm"],
            "hyperparameters": dict(self._fallback_spec.get("hyperparameters") or {}),
        }
        self._fallback = getattr(import_module(module), name)(config=config)
        self._fallback.attach_environment(
            observation_names=observation_names,
            action_names=action_names,
            action_space=action_space,
            observation_space=observation_space,
            metadata=metadata,
        )

    def set_observation_context(self, *, raw_observations=None, encoded_observations=None):
        self._raw_observations = raw_observations

    @property
    def fallback_members(self) -> list[int]:
        return list(self._fallback_members)

    def snapshot_topology_state(self):
        # Rebinding replaces all three lists atomically and never mutates their contents.
        return self._member_groups, self._observation_orders, self._action_orders

    def restore_topology_state(self, snapshot):
        self._member_groups, self._observation_orders, self._action_orders = snapshot

    def predict(  # type: ignore[override]
        self,
        observations: List[npt.NDArray[np.float64]],
        deterministic: Optional[bool] = None,
        *,
        context: Any = None,
    ) -> List[List[float]]:
        """Return deterministic IQL actions for all agents."""
        del context  # offline inference agent ignores pipeline context
        actions: List[List[float]] = []
        if self._member_groups is not None and len(observations) != len(self._member_groups):
            raise ValueError("Observation count differs from the attached offline layout")
        fallback_actions = None
        if self._fallback_members:
            if self._raw_observations is None:
                raise RuntimeError("The fallback rule needs the raw observation context")
            fallback_actions = self._fallback.predict(self._raw_observations, deterministic=True)
        for i, obs_i in enumerate(observations):
            obs_arr = np.asarray(obs_i, dtype=np.float32).reshape(-1)
            if self._member_groups is None:
                if self._member_specific:
                    raise ValueError("Attach named members before using member-specific policies")
                candidates = [key for key in self._policy_map if key[0] == obs_arr.size]
                if len(candidates) != 1:
                    raise ValueError(f"Agent {i}: obs_dim={obs_arr.size} has no unique policy; attach the named layout")
                group = candidates[0]
            else:
                group = self._member_groups[i]
                if fallback_actions is not None and i in self._fallback_members:
                    actions.append([float(v) for v in fallback_actions[i]])
                    continue
                if obs_arr.size != group[0]:
                    raise ValueError(f"Agent {i} observation dimension differs from the attached layout")
                if group[1] == 0:
                    actions.append([])
                    continue

            # Fill NaN → 0 (consistent with EntityOfflineDataset loader)
            obs_arr = np.nan_to_num(obs_arr, nan=0.0)

            if self._observation_orders:
                obs_arr = obs_arr[self._observation_orders[i]]
            obs_std = self._standardiser_map[group].transform(obs_arr)
            with torch.no_grad():
                obs_t = torch.from_numpy(obs_std).to(self._device).unsqueeze(0)
                act_t = self._policy_map[group].predict_deterministic(obs_t)
                act_t = act_t.squeeze(0)
            action = act_t.cpu().numpy().astype(np.float64)
            if self._storage_envelope is not None:
                action = self._limit_storage_action(group, obs_arr, action)
            if self._action_orders:
                action = action[self._action_orders[i]]
            actions.append(action.tolist())

        return actions

    def _limit_storage_action(self, group: PolicyKey, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Limit the battery command so the next SoC stays inside the configured range.

        The command is a fraction of the nominal power held for one interval; the range
        is the one the recorded controller kept, so no state outside the records is reached.
        """
        if group not in self._storage_guard_index:
            names = list(self._standardiser_map[group].feature_names)
            actions = list(self._architectures[group].get("action_names") or [])
            wanted = ("electrical_storage_soc", "storage::slot_000::capacity_kwh", "storage::slot_000::nominal_power_kw")
            if "electrical_storage" in actions and all(name in names for name in wanted):
                self._storage_guard_index[group] = (actions.index("electrical_storage"), *(names.index(n) for n in wanted))
            elif "electrical_storage" in actions:
                raise ValueError(f"Policy {group} controls a battery but lacks {wanted} to apply storage_soc_envelope")
            else:
                self._storage_guard_index[group] = None
        index = self._storage_guard_index[group]
        if index is None:
            return action
        a, soc_i, cap_i, power_i = index
        envelope = self._storage_envelope
        soc, capacity, power = float(obs[soc_i]), float(obs[cap_i]), float(obs[power_i])
        if capacity <= 0.0 or power <= 0.0:
            return action
        per_unit = power * float(envelope["interval_hours"]) / capacity  # SoC change of a full command
        upper = max(0.0, (float(envelope["max_soc"]) - soc) / per_unit)
        lower = -max(0.0, (soc - float(envelope["min_soc"])) / per_unit)
        limited = float(np.clip(action[a], lower, upper))
        if limited != action[a]:
            self.storage_envelope_limited_steps += 1
            action = action.copy()
            action[a] = limited
        return action

    def update(  # type: ignore[override]
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """No-op: offline agent does not learn online."""
        return None

    def export_artifacts(  # type: ignore[override]
        self,
        output_dir: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Save policies and standardisers; return manifest metadata."""
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        groups_meta: Dict[str, Any] = {}
        for group, policy in self._policy_map.items():
            obs_dim, action_dim = group[:2]
            group_key = policy_directory(*group)
            group_dir = out_root / group_key
            group_dir.mkdir(exist_ok=True)

            policy_path = group_dir / "policy.pt"
            std_path = group_dir / "obs_standardiser.npz"
            torch.save(policy.state_dict(), policy_path)
            self._standardiser_map[group].save(std_path)
            (group_dir / "architecture.json").write_text(json.dumps(self._architectures[group], indent=2))

            groups_meta[group_key] = {
                "obs_dim": obs_dim,
                "action_dim": action_dim,
                "policy_path": str(policy_path),
                "standardiser_path": str(std_path),
                "architecture": policy.architecture_summary(),
            }

        artifacts = []
        for index, policy_key in enumerate(self._member_groups if self._member_groups is not None else sorted(self._policy_map)):
            if policy_key[1] == 0 or index in self._fallback_members:
                continue
            group = policy_directory(*policy_key)
            artifacts.append({
                "agent_index": index, "path": f"{group}/policy.pt",
                "format": "research_torch", "deployable": False,
                "config": {"loader": type(self).__name__ + ".from_model_dir",
                           "auxiliary_paths": [f"{group}/architecture.json", f"{group}/obs_standardiser.npz"]},
            })
        manifest = {
            "format": "research_torch", "deployable": False, "artifacts": artifacts,
            "artifact_type": self.artifact_type,
            "n_groups": len(groups_meta),
            "groups": groups_meta,
            "fallback_policy": (self._fallback_spec or {}).get("algorithm"),
            "fallback_members": list(self._fallback_members),
            "storage_soc_envelope": self._storage_envelope,
            "storage_envelope_limited_steps": self.storage_envelope_limited_steps,
            "masked_observation_features": {
                policy_directory(*group): std.masked_features
                for group, std in self._standardiser_map.items() if std.masked_features
            },
        }
        (out_root / "iql_entity_manifest.json").write_text(
            json.dumps(manifest, indent=2)
        )
        masked = any(std.masked_features for std in self._standardiser_map.values())
        if self._member_groups is not None and not self._fallback_members and self._storage_envelope is None and not masked:
            # A rule-served member has no ONNX policy, and the storage limit and the feature
            # mask run outside the network, so any of them keeps the bundle research-only.
            from algorithms.export.offline import export_entity_policies
            executable = export_entity_policies(self, output_dir)
            executable["artifact_type"] = self.artifact_type
            auxiliary = {item["agent_index"]: item["config"]["auxiliary_paths"] for item in artifacts}
            for artifact in executable["artifacts"]:
                artifact["config"]["auxiliary_paths"] = auxiliary.get(artifact["agent_index"], [])
            return executable
        return manifest

    # ------------------------------------------------------------------
    # Convenience classmethod
    # ------------------------------------------------------------------

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        *,
        device: str = "cpu",
    ) -> "IQLEntityAgent":
        """Load from a trained model directory without a full config dict."""
        return cls(
            config={
                "algorithm": {
                    "hyperparameters": {
                        "model_dir": str(model_dir),
                        "device": device,
                    }
                }
            }
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _pick_best_seed_dir(group_dir: Path, multi_path: Path) -> Path:
    """Return the seed dir with the lowest ``best_val_policy_mse``."""
    multi = json.loads(multi_path.read_text())
    per_seed = multi.get("per_seed", [])
    if not per_seed:
        raise ValueError(
            f"multi_seed_summary.json has no 'per_seed' entries in {group_dir}"
        )
    scored = [entry for entry in per_seed if math.isfinite(float(entry.get("best_val_policy_mse", float("inf"))))]
    if not scored:
        raise ValueError(f"No finite validation MSE in {multi_path}")
    best_entry = min(scored, key=lambda entry: (float(entry["best_val_policy_mse"]), int(entry["seed"])))
    # Prefer the mounted copy over stale paths recorded on the training host.
    seed_dir = group_dir / f"seed_{best_entry['seed']}"
    if not seed_dir.exists() and best_entry.get("output_dir"):
        seed_dir = Path(best_entry["output_dir"])
    if not seed_dir.exists():
        raise FileNotFoundError(
            f"Best seed dir not found: {seed_dir} (from {group_dir})"
        )
    return seed_dir
