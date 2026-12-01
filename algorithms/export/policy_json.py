"""Executable JSON state for registered deterministic rule/signal policies.

No arbitrary imports, pickle, expression evaluation or unknown-policy fallback.
This format deliberately differs from the serving service's generic rule JSON.
"""

import hashlib
from pathlib import Path

import torch

from algorithms.export.portable import decode, encode, read_json
from algorithms.registry import agent_spec, import_symbol


def rule_implementation_digest(name):
    """Identify the installed policy implementation and its common numerical helpers."""
    import inspect

    cls = import_symbol(agent_spec(name).implementation)
    files = {
        Path(inspect.getfile(base)).resolve()
        for base in cls.__mro__
        if base.__module__.startswith("algorithms.")
    }
    if name in ("BCAgent", "IQLAgent"):
        from algorithms.offline_rl.rbc import OfflineRBC

        files.update(
            Path(inspect.getfile(base)).resolve()
            for base in OfflineRBC.__mro__
            if base.__module__.startswith("algorithms.")
        )
    files.add(Path(__file__).with_name("portable.py"))
    files.add(Path(__file__).parents[1] / "configuration" / "baseline_defaults.py")
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def policy_state(unit):
    excluded = set(vars(torch.nn.Module())) | {
        "_config",
        "config",
        "_dataset_path",
        "random_streams",
        "capabilities",
        "_training_progress_callback",
        "training_progress_callback",
    }
    state = encode(
        {
            key: value
            for key, value in vars(unit).items()
            if key not in excluded and not key.startswith("_export_")
        }
    )
    # Unsupported helper records must remain explicit research dependencies.
    try:
        decode(state)
    except (ValueError, KeyError, TypeError) as exc:
        raise TypeError(f"Unsupported executable policy state: {exc}") from exc
    return state


def load_policy(path):
    payload = read_json(path)
    if payload.get("format") == "coordinator_v1":
        from algorithms.export.coordinator import CoordinatorPolicy

        return CoordinatorPolicy(path, payload)
    if payload.get("format") == "offline_target_and_rbc_v1":
        from algorithms.export.offline import FlatOfflinePolicy

        return FlatOfflinePolicy(path, payload)
    if payload.get("format") != "algorithms_policy_v1":
        raise ValueError("Unsupported executable policy format")
    spec = agent_spec(payload["algorithm"])
    if spec.capabilities.learning != "none":
        raise ValueError("JSON policies only support registered non-learning implementations")
    expected = payload.get("implementation_sha256")
    if expected is not None and expected != rule_implementation_digest(spec.name):
        raise ValueError("Installed rule implementation differs from its exported code identity")
    cls = import_symbol(spec.implementation)
    return restore_rule_state(cls, payload["state"])


def restore_rule_state(cls, encoded_state):
    policy = cls.__new__(cls)
    torch.nn.Module.__init__(policy)
    state = decode(encoded_state)
    migrate = getattr(cls, "migrate_json_state", None)
    if migrate is not None:
        migrate(state)
    for key, value in state.items():
        if key.startswith("__") or callable(getattr(cls, key, None)):
            raise ValueError(f"Invalid policy state field: {key}")
        setattr(policy, key, value)
    policy._dataset_path = None
    policy._config = {}
    return policy
