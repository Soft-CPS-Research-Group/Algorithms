"""Use the simulator's aligned delivery grid directly in comparator forecasts."""

from functools import lru_cache
from itertools import chain

import numpy as np

from algorithms.runtime.entity_forecasts import AlignedDelivery
from algorithms.ti_marl.runtime.forecasts import (
    AlignedWindowInputs,
    ForecastInputs,
    SiteOutlook,
    policy_forecast_series,
)
from algorithms.ti_marl.runtime.issued_forecasts import BLOCK_SECONDS, CHANNELS, HORIZON


@lru_cache(maxsize=128)
def _quality_array(flags):
    # Many sites have the same coverage and publication flags. Keep the
    # cached matrix immutable even if a caller requests a writeable view.
    codes = np.asarray(flags)
    return np.frombuffer(codes.tobytes(), dtype=codes.dtype).reshape(codes.shape)


def policy_arrays(curve):
    """Unpack the immutable policy rows without inferring a dtype per sample."""
    values, quality = policy_forecast_series(curve)
    if (
        type(curve) is SiteOutlook
        and type(values) is tuple
        and type(quality) is tuple
        and len(values) == len(quality) == len(CHANNELS)
        and all(type(row) is tuple and len(row) == HORIZON for row in (*values, *quality))
    ):
        data = np.fromiter(chain.from_iterable(values), dtype=float, count=len(CHANNELS) * HORIZON)
        return data.reshape(len(CHANNELS), HORIZON), _quality_array(quality)
    return np.asarray(values), np.asarray(quality)


class ComparatorForecastInputs(AlignedWindowInputs):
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
        if published.dtype != np.bool_:
            return project()
        return ForecastInputs._apply_delivery(
            AlignedDelivery(now, values, covered, published),
            now,
            block,
            physical,
            policy,
            visible=visible,
            restricted=restricted,
            startup=startup,
        )
