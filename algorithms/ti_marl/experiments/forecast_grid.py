"""Aligned V5 forecast delivery from the comparator experiment at 0f6a5bb."""

import numpy as np

from algorithms.ti_marl.runtime.forecasts import (
    ESTIMATED,
    PUBLISHED,
    AlignedWindowInputs,
    ForecastInputs,
)
from algorithms.ti_marl.runtime.issued_forecasts import BLOCK_SECONDS, CHANNELS


class AlignedForecastInputs(AlignedWindowInputs):
    """Keep the original histories, provenance and calibration for each consumer."""

    @staticmethod
    def _overlay(record, now, block, physical, policy, *, visible=None, restricted=(), startup=0):
        # Only entity_deliveries supplies the visible-channel set. Its plain
        # records were validated together, before the simulator mask became
        # None entries. Archives, disturbed gaps (JoinedForecast), unaligned
        # clocks and partial subscriptions keep the general projection.
        def project():
            return ForecastInputs._overlay(
                record,
                now,
                block,
                physical,
                policy,
                visible=visible,
                restricted=restricted,
                startup=startup,
            )

        width = physical[0].shape[1]
        if (
            visible is None
            or width != 96
            or type(record) is not dict
            or record["interval_seconds"] != BLOCK_SECONDS
            or not (
                record["valid_from_seconds"]
                == record["issued_at_seconds"]
                == record["received_at_seconds"]
                == now
                == block * BLOCK_SECONDS
            )
            or any(
                type(record.get(key)) is not list or len(record[key]) != width
                for key in (*CHANNELS, "published_price")
            )
        ):
            return project()

        # A missing delivery keeps its native fallback, including its origin.
        # Apply the same coverage to values and quality, then narrow it for
        # the policy. A hidden channel must not acquire a delivery source ID.
        values = np.asarray([record[key] for key in CHANNELS], dtype=float)
        covered = np.isfinite(values)
        # Direct users of the forecast class can also supply hand-built
        # records. Only None means missing; the scalar path rejects NaN.
        if (values[1:] < 0).any() or (
            not covered.all()
            and np.count_nonzero(~covered) != sum(record[key].count(None) for key in CHANNELS)
        ):
            return project()
        published = np.asarray(record["published_price"])
        if published.dtype != np.bool_ or any(
            type(flag) is not bool for flag in record["published_price"]
        ):
            return project()
        covered[1, :startup] = False
        quality = np.full(values.shape, ESTIMATED, dtype=np.int8)
        quality[0, published] = PUBLISHED
        for is_policy, (data, flags, native) in enumerate((physical, policy)):
            if is_policy:
                for channel in range(len(CHANNELS)):
                    if channel not in visible:
                        covered[channel] = False
                for channel, slot in restricted:
                    covered[channel, slot] = False
            np.copyto(data, values, where=covered)
            np.copyto(flags, quality, where=covered)
            for key in tuple(native):
                if covered[key]:
                    del native[key]
        return ((float(now), float(now), float(BLOCK_SECONDS)),), covered.astype(np.int32)
