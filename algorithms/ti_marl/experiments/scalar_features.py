"""Prepare the V5 scalar observation matrix without per-row reductions."""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Sequence

import numpy as np

from algorithms.ti_marl.contracts.models import ObservationPart


def scalar_feature_batch(
    parts: Sequence[ObservationPart],
    width: int,
    encode: Callable[[ObservationPart], np.ndarray],
) -> np.ndarray:
    """Reuse only identical fields within this batch, in the original row order."""
    batch = np.empty((len(parts), width), dtype=np.float32)
    metadata = {}
    signed_values = {}
    for i, part in enumerate(parts):
        if (
            len(part.values) != 1
            or type(part.values[0]) is not float
            or type(part.age_seconds) is not float
            or not math.isfinite(part.values[0])
            or part.normalisation not in ("signed_log1p", "identity", "none")
        ):
            batch[i] = encode(part)
            continue

        # Columns after first/mean/min/max depend only on these fields.
        # Keep the exact age bits, including the sign of zero.
        key = (
            part.health,
            part.valid,
            part.estimated,
            struct.pack("d", part.age_seconds),
            part.criticality,
            part.semantic_type,
            part.channel_id,
            part.observation_id,
        )
        tail = metadata.get(key)
        if tail is None:
            tail = metadata[key] = encode(part)[4:]
        batch[i, 4:] = tail

        value = part.values[0]
        if part.normalisation == "signed_log1p":
            # Use the same one-element float32 ufuncs as the reference encoder.
            transformed = signed_values.get(value)
            if transformed is None:
                raw = np.asarray(part.values, dtype=np.float32)
                transformed = signed_values[value] = (np.sign(raw) * np.log1p(np.abs(raw)))[0]
            value = transformed
        else:
            value = np.float32(value)
        # A singleton mean adds the reduction's positive zero, unlike min/max.
        batch[i, :4] = (value, value or 0.0, value, value)
    return batch
