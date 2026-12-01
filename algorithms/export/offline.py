"""Offline deterministic actors with feature order and learned standardisation embedded."""

from pathlib import Path

import torch

from algorithms.constants import DEFAULT_ONNX_OPSET


class StandardisedPolicy(torch.nn.Module):
    def __init__(self, policy, standardiser, observation_order, action_order):
        super().__init__()
        self.policy = policy
        self.register_buffer("mean", torch.as_tensor(standardiser.mean))
        self.register_buffer("std", torch.as_tensor(standardiser.std))
        self.observation_order = observation_order
        self.action_order = action_order

    def forward(self, observations):
        observations = torch.nan_to_num(observations, nan=0.0)
        standardized = (observations[:, self.observation_order] - self.mean) / self.std
        return self.policy.predict_deterministic(standardized)[:, self.action_order]


class EmptyActionPolicy(torch.nn.Module):
    """Preserve passive community members without inventing controllable assets."""

    def forward(self, observations):
        return observations[:, :0]


def export_entity_policies(unit, output_dir):
    root = Path(output_dir)
    directory = root / "onnx_models"
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for index, group in enumerate(unit._member_groups):
        dimension = group[0]
        order = unit._observation_orders[index]
        action_order = unit._action_orders[index]
        model = (
            StandardisedPolicy(
                unit._policy_map[group], unit._standardiser_map[group], order, action_order
            )
            if action_order
            else EmptyActionPolicy()
        )
        model = model.to(unit._device).eval()
        path = directory / f"agent_{index}.onnx"
        torch.onnx.export(
            model,
            torch.zeros(1, dimension, device=unit._device),
            str(path),
            opset_version=DEFAULT_ONNX_OPSET,
            input_names=["observations"],
            output_names=["actions"],
            dynamic_axes={"observations": {0: "batch"}, "actions": {0: "batch"}},
        )
        artifacts.append(
            {
                "agent_index": index,
                "path": path.relative_to(root).as_posix(),
                "format": "onnx",
                "observation_dimension": dimension,
                "action_dimension": len(action_order),
                "config": {"standardisation": "embedded", "feature_order": "embedded"},
            }
        )
    return {"format": "onnx", "artifacts": artifacts}


def export_flat_policy(unit, directory):
    """Export the target building's actor and the companion OfflineRBC for every other row."""
    from algorithms.export.policy_json import rule_implementation_digest
    from algorithms.runtime.atomic import atomic_json

    target = directory / "target.onnx"
    width = len(unit._standardiser.mean)

    class FlatPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = unit._policy
            self.register_buffer("mean", torch.as_tensor(unit._standardiser.mean))
            self.register_buffer("std", torch.as_tensor(unit._standardiser.std))

        def forward(self, observations):
            return self.actor.predict_deterministic((observations - self.mean) / self.std)

    model = FlatPolicy().to(unit._device).eval()
    torch.onnx.export(
        model,
        torch.zeros((1, width), device=unit._device),
        str(target),
        opset_version=DEFAULT_ONNX_OPSET,
        input_names=["observations"],
        output_names=["actions"],
    )
    atomic_json(
        directory / "policy.json",
        {
            "format": "offline_target_and_rbc_v1",
            "algorithm": unit.agent_name,
            "implementation_sha256": rule_implementation_digest(unit.agent_name),
            "target_index": unit._target_idx,
            "rule_state": unit._export_offline_rule,
        },
    )
    return {
        "format": "algorithms_policy",
        "artifacts": [
            {
                "path": "policy.json",
                "agent_index": 0,
                "format": "algorithms_policy",
                "config": {
                    "scope": "joint",
                    "target_actor_index": unit._target_idx,
                    "auxiliary_paths": [target.name],
                },
            }
        ],
    }


class FlatOfflinePolicy:
    def __init__(self, path, payload):
        from algorithms.export.policy_json import restore_rule_state, rule_implementation_digest
        from algorithms.export.portable import confined_path
        from algorithms.export.verification import onnx_session
        from algorithms.offline_rl.rbc import OfflineRBC

        name = payload["algorithm"]
        if name not in ("BCAgent", "IQLAgent") or payload[
            "implementation_sha256"
        ] != rule_implementation_digest(name):
            raise ValueError("Invalid offline policy or runtime revision")
        self.rule = restore_rule_state(OfflineRBC, payload["rule_state"])
        self.index = payload["target_index"]
        self.session = onnx_session(confined_path(Path(path).parent, "target.onnx"))[0]

    def predict(self, observations, deterministic=True, *, context=None):
        import numpy as np

        result = self.rule.predict(observations, deterministic=True)
        values = np.asarray(observations[self.index], dtype=np.float32).reshape(1, -1)
        result[self.index] = self.session.run(None, {"observations": values})[0][0].tolist()
        return result
