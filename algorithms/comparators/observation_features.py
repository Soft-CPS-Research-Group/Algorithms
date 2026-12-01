"""Numerical fields shared by the Chapter 7 policy views."""

import math

from algorithms.ti_marl.contracts.enums import HEALTH_SEVERITY, HealthState
from algorithms.ti_marl.runtime.forecasts import MISSING

# A missing slot carries no observation. A present but invalid reading retains
# its declared status, age and provenance with a zero numerical value.
EMPTY_READING = (0.0, 0.0, 0.0, 0.0, float(HEALTH_SEVERITY[HealthState.UNKNOWN]))
READING_WIDTH = len(EMPTY_READING)
FORECAST_WIDTH = 2


def reading_features(part, index=0):
    """Value, validity, estimated flag, log age in seconds, and declared health."""
    if part is None or not part.policy_input:
        return EMPTY_READING
    value = part.values[index]
    valid = part.valid and math.isfinite(value)
    if not valid:
        value = 0.0
    elif part.normalisation == "signed_log1p":
        value = math.copysign(math.log1p(abs(value)), value)
    elif part.normalisation not in {"identity", "none"}:
        raise ValueError(f"Unknown observation normalisation: {part.normalisation}")
    status = getattr(part, "health", HealthState.UNKNOWN)
    return (
        float(value),
        float(valid),
        float(getattr(part, "estimated", False)),
        math.log1p(max(0.0, getattr(part, "age_seconds", 0.0))),
        float(HEALTH_SEVERITY[status]),
    )


def forecast_features(value, quality):
    """Keep the supplied quality code, including published, estimated and persistence."""
    if quality == MISSING or not math.isfinite(value):
        return 0.0, float(MISSING)
    return math.asinh(value), float(quality)
