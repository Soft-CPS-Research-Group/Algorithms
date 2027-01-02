"""Isolate ObservationPart copying from b6b0483 in the V5 policy compiler."""

from dataclasses import fields, replace

from algorithms.ti_marl.contracts.models import ObservationPart
from algorithms.ti_marl.experiments.direct_observations import DirectObservations

_FIELDS = frozenset(f.name for f in fields(ObservationPart) if f.init)
_PLAIN_READING = "__dict__" in vars(ObservationPart) and not hasattr(
    ObservationPart, "__post_init__"
)


def _update_reading(part, **changes):
    """Shallow structural copy of one immutable scalar observation.

    ObservationPart is a plain frozen data record. All fields are constructor
    fields and its nested values are immutable. Copy the field dictionary in
    one operation, keeping the previous snapshot and any signed zeros intact.
    """
    if (
        not _PLAIN_READING
        or type(part) is not ObservationPart
        or _FIELDS != vars(part).keys()
        or not changes.keys() <= _FIELDS
    ):
        return replace(part, **changes)
    result = object.__new__(ObservationPart)
    object.__setattr__(result, "__dict__", vars(part) | changes)
    return result


class DirectFieldCompiler(DirectObservations):
    """Keep the original policy safety checks and the table invalidation hooks."""

    update_reading = staticmethod(_update_reading)
