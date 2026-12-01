"""Frozen hierarchical coordinator, including its feature layout and decision interval."""

from pathlib import Path

import numpy as np
import torch

from algorithms.export.policy_json import rule_implementation_digest
from algorithms.export.portable import confined_path, decode, encode
from algorithms.export.support import COORDINATORS
from algorithms.registry import agent_spec, import_symbol
from algorithms.runtime.atomic import atomic_json

CLOCK = (
    "_step_in_interval",
    "_episode_step_context",
    "_cached_multiplier",
    "_cached_multipliers",
    "_cached_o1",
    "_prev_multiplier",
    "_prev_multipliers",
    "_protocol_episode_index",
    "_protocol_episode_mode",
    "_bc_pretrain_done",
)


def capture(unit):
    state = {k: getattr(unit, k) for k in CLOCK if hasattr(unit, k)}
    for key in ("_community_rms", "_building_rms"):
        if hasattr(unit, key):
            norm = getattr(unit, key)
            state[key] = {k: getattr(norm, k) for k in ("_n", "_mean", "_M2")}
    return encode(state)


def export(unit, root):
    name = unit.agent_name
    states = unit._export_coordinator
    torch.save(unit.state_dict(), root / "coordinator.pth")
    settings = dict(unit._export_constructor)
    # The trained deterministic policy is self-contained.
    settings.pop("bc_oracle_schedule_path", None)
    if settings.get("bc_teacher_mode") == "oracle_storage_schedule":
        settings.pop("bc_teacher_mode")
    atomic_json(
        root / "policy.json",
        {
            "format": "coordinator_v1",
            "algorithm": name,
            "implementation_sha256": rule_implementation_digest(name),
            "settings": settings,
            "state": states,
            "attachment": encode(unit._export_attachment),
        },
    )
    return {
        "format": "algorithms_policy",
        "artifacts": [
            {
                "path": "policy.json",
                "agent_index": 0,
                "format": "algorithms_policy",
                "config": {"scope": "joint", "auxiliary_paths": ["coordinator.pth"]},
            }
        ],
    }


class CoordinatorPolicy:
    def __init__(self, path, payload):
        name = payload["algorithm"]
        if name not in COORDINATORS:
            raise ValueError("Unsupported coordinator")
        if rule_implementation_digest(name) != payload["implementation_sha256"]:
            raise ValueError("Install the coordinator implementation used at export")
        settings = payload["settings"]
        if (
            settings.get("bc_teacher_mode") == "oracle_storage_schedule"
            or "bc_oracle_schedule_path" in settings
        ):
            raise ValueError("A frozen coordinator cannot read an external teacher")
        cls = import_symbol(agent_spec(name).implementation)
        unit = cls({"algorithm": {"hyperparameters": settings}})
        attach = decode(payload["attachment"])
        attach["observation_space"] = [None] * len(attach["observation_names"])
        attach["action_space"] = [None] * len(attach["action_names"])
        unit.attach_environment(**attach)
        unit.load_state_dict(
            torch.load(
                confined_path(Path(path).parent, "coordinator.pth"),
                map_location="cpu",
                weights_only=True,
            )
        )
        for k, value in decode(payload["state"]).items():
            if k in CLOCK:
                setattr(unit, k, value)
            elif k in {"_community_rms", "_building_rms"} and set(value) == {"_n", "_mean", "_M2"}:
                for attr, v in value.items():
                    setattr(getattr(unit, k), attr, v)
            else:
                raise ValueError("Unknown coordinator state")
        self.unit = unit.eval()
        self.unit.frozen = True
        self.unit._best_policy_restored = True

    def set_episode_context(self, **kw):
        hook = getattr(self.unit, "set_episode_context", None)
        if hook:
            hook(**kw)

    def set_observation_context(self, **kw):
        hook = getattr(self.unit, "set_observation_context", None)
        if hook:
            hook(**kw)

    def predict(self, observations, deterministic=True, *, context=None):
        with torch.no_grad():
            return self.unit.predict(
                [np.asarray(row) for row in observations], True, context=context
            )
