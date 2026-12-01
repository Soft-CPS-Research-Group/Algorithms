"""Evaluation mode and an identity for the policy associated with reported KPIs."""

from __future__ import annotations

import dataclasses
import hashlib
from contextlib import contextmanager

import torch


def model_modules(unit):
    """Include legacy plain lists and per-building dataclasses, not only ModuleList."""
    visited, modules = set(), []

    def walk_attributes(owner):
        for name, child in vars(owner).items():
            # Export evidence is already encoded as JSON. It can contain an
            # entire community's observations for dozens of reference steps.
            if name not in ("_export_references", "_export_initial_state"):
                walk(child)

    def walk(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, torch.nn.Module):
            modules.append(value)
            walk_attributes(value)
        elif isinstance(value, dict):
            for child in value.values():
                walk(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                walk(child)
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                walk(getattr(value, field.name))

    walk(unit)
    # ExecutionUnit is not itself a torch Module: visit its stored networks.
    if not isinstance(unit, torch.nn.Module) and hasattr(unit, "__dict__"):
        walk_attributes(unit)
    for name in ("stages", "agents"):
        for child in getattr(unit, name, []):
            modules.extend(model_modules(child))
    return list({id(module): module for module in modules}.values())


@contextmanager
def evaluation_mode(unit):
    modules = model_modules(unit)
    modes = [(module, module.training) for module in modules]
    try:
        for module in modules:
            module.training = False
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


def policy_digest(unit):
    import json

    digest = hashlib.sha256()
    digest.update(type(unit).__name__.encode())
    from algorithms.pipeline import Ensemble, Pipeline

    if isinstance(unit, (Pipeline, Ensemble)):
        children = unit.stages if isinstance(unit, Pipeline) else unit.agents
        identities = [policy_digest(child) for child in children]
        if None in identities:
            return None
        digest.update(json.dumps(identities).encode())
        return digest.hexdigest()
    # Some inventory-dependent actors can load weights before their modules
    # exist. The supplied names, bindings and tensors must be identical after
    # the first observation materialises the selected policy.
    state_hook = getattr(unit, "evaluation_policy_state", None)
    if callable(state_hook):
        supplied = state_hook()
        if supplied is None:
            return None  # An untrained lazy policy will first materialise at prediction.
        identity, state = supplied
        digest.update(json.dumps(identity, sort_keys=True).encode())
        for name, tensor in sorted(state.items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()
    digest.update(
        json.dumps(
            getattr(unit, "config", getattr(unit, "_config", {})).get("algorithm", {}),
            sort_keys=True,
            default=str,
        ).encode()
    )
    schedule_hash = getattr(unit, "schedule_sha256", None)
    if schedule_hash:
        # A mounted oracle schedule can change without changing its path.
        digest.update(schedule_hash.encode())
    seen = set()
    for module in model_modules(unit):
        for name, tensor in list(module.named_parameters(recurse=False)) + list(
            module.named_buffers(recurse=False)
        ):
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            value = tensor.detach().cpu().contiguous()
            digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
