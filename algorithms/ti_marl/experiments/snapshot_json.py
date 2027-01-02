"""Prepare the canonical V5 snapshot digest without copying its input tree."""

import hashlib
import json
from dataclasses import fields

import numpy as np

from algorithms.ti_marl.contracts import enums, models
from algorithms.ti_marl.runtime.forecasts import OperatingSnapshot, SiteOutlook

_ROOTS = (models.InterfaceSnapshot, OperatingSnapshot)
_FIELDS = {
    cls: tuple(f.name for f in fields(cls))
    for cls in (
        *_ROOTS,
        SiteOutlook,
        models.ModuleInstance,
        models.EntityInstance,
        models.FaultEvidence,
        models.HealthAssessment,
        models.ObservationPart,
        models.ActionPortInstance,
        models.ActionGroupInstance,
        models.Dependency,
        models.LocalConstraint,
        models.SharedResource,
    )
}
_PLAIN = frozenset((type(None), bool, int, float, str))
_ENUMS = frozenset(
    (
        enums.AvailabilityState,
        enums.ConnectionState,
        enums.EventDomain,
        enums.HealthState,
        enums.QualityState,
    )
)
_NUMPY = frozenset(
    (
        np.bool_,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.float16,
        np.float32,
        np.float64,
        np.str_,
    )
)


class _UseCanonical(Exception):
    """Keep the original deepcopy and conversion semantics for extension types."""


def _value(value):
    kind = type(value)
    if kind in _PLAIN:
        return value
    if kind is tuple or kind is list:
        # Forecasts contain long sequences of ordinary Python numbers.
        return [v if type(v) in _PLAIN else _value(v) for v in value]
    if kind is dict:
        # The JSON encoder sorts keys. Stable ties after str() keep the same
        # last value as the original stable sort followed by a comprehension.
        result = {}
        for key, item in value.items():
            if type(key) not in _PLAIN and type(key) not in _ENUMS:
                raise _UseCanonical
            result[str(key)] = _value(item)
        return result
    names = _FIELDS.get(kind)
    if names is not None:
        # Exclude cached properties such as _groups_by_agent and snapshot_hash.
        return {name: _value(getattr(value, name)) for name in names}
    if kind in _ENUMS:
        return value.value
    if kind in _NUMPY or (kind is np.ndarray and value.dtype.type in _NUMPY):
        return value.tolist()
    raise _UseCanonical


def _snapshot_json(snapshot):
    try:
        tree = _value(snapshot)
    except (_UseCanonical, TypeError, ValueError, RecursionError, AttributeError):
        return models.canonical_json(snapshot)
    return json.dumps(
        tree, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def prepare_snapshot(snapshot):
    """Populate only the existing cached property on a standard immutable snapshot."""
    if type(snapshot) not in _ROOTS or "snapshot_hash" in vars(snapshot):
        return
    digest = hashlib.sha256(_snapshot_json(snapshot).encode("utf-8")).hexdigest()
    vars(snapshot).setdefault("snapshot_hash", digest)
