"""Use the simulator's aligned delivery grid directly in comparator forecasts."""

from functools import lru_cache
from itertools import chain

import numpy as np

from algorithms.runtime.entity_forecasts import AlignedDelivery
from algorithms.ti_marl.runtime.forecasts import (
    ESTIMATED,
    MISSING,
    PUBLISHED,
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


class ComparatorForecastInputs(ForecastInputs):
    """Keep the original histories, provenance and calibration for each consumer."""

    aligned_entity_arrays = True

    def _complete_window(self, window, now, observed, admitted):
        # If the actor lacks a channel, it may still have a native forecast
        # or a historical point. Only suppress PV when neither exists.
        if not (
            window.now == now
            and now % BLOCK_SECONDS == 0
            and self.step_seconds == BLOCK_SECONDS
            and window.values.shape == window.valid.shape == (len(CHANNELS), HORIZON)
            and window.published.shape == (HORIZON,)
            and window.values.dtype == np.float64
            and window.valid.dtype == window.published.dtype == np.bool_
            and observed.keys() == admitted.keys()
            and "electricity_pricing" in admitted
            and "non_shiftable_load" in admitted
            and ("pv_power_kw" in admitted or (len(admitted) == 2 and not self.policy_pv_history))
            and window.valid.all()
        ):
            return None
        values = window.values
        quality = np.full(values.shape, ESTIMATED, dtype=np.int8)
        quality[0, window.published] = PUBLISHED
        sources = window.valid.astype(np.int32)
        if "pv_power_kw" in admitted:
            return values, quality, values, quality, sources
        visible = values.copy()
        flags = quality.copy()
        visible[2] = 0.0
        flags[2] = MISSING
        sources[2] = 0
        return values, quality, visible, flags, sources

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
