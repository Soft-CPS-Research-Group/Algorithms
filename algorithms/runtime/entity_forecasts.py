"""Route a bounded entity window to the agents which requested it."""

from dataclasses import dataclass
from math import isclose

import numpy as np


def steps_for(hours, seconds):
    steps = hours * 3600 / seconds
    if round(steps) < 1 or not isclose(steps, round(steps), rel_tol=0, abs_tol=1e-8):
        raise ValueError("forecast_observations.hours must span whole simulation steps")
    return round(steps)


def with_published_prices(payload, buildings, board):
    """Use only the delivered public part of the existing native tariff board."""
    forecasts = payload.get("forecasts")
    if not forecasts or "price_per_kwh" not in forecasts:
        return payload
    price = forecasts["price_per_kwh"].copy()
    valid = forecasts["valid"]["price_per_kwh"].copy()
    published = forecasts["published_price"].copy()
    for row, building in enumerate(buildings):
        if building.name not in board:
            continue
        prices, public = board[building.name]
        n = price.shape[1]
        values = np.asarray(prices[:n], dtype=price.dtype)
        mask = np.asarray(public[:n], dtype=bool) & np.isfinite(values)
        price[row, mask] = values[mask]
        valid[row, mask] = 1
        published[row, mask] = 1
    return {
        **payload,
        "forecasts": {
            **forecasts,
            "price_per_kwh": price,
            "valid": {**forecasts["valid"], "price_per_kwh": valid},
            "published_price": published,
        },
    }


def agent_payload(payload, request, member=None):
    """Copy the selected rows and deliveries. A view would retain the whole shared buffer."""
    if payload is None or "forecasts" not in payload:
        raise RuntimeError("Missing entity forecasts. Install the matching Simulator checkout.")
    source = payload["forecasts"]
    n = steps_for(request.hours, payload["meta"]["seconds_per_time_step"])
    rows = slice(None) if member is None else slice(member, member + 1)

    def select(array):
        if array.shape[1] < n:
            raise ValueError("Entity forecast is shorter than the agent request")
        return array[rows, :n].copy()

    data = {key: select(source[key]) for key in request.signals}
    data["valid"] = {key: select(source["valid"][key]) for key in request.signals}
    if "price_per_kwh" in data:
        data["published_price"] = select(source["published_price"])
    # The published prices were already merged into the bounded price window.
    # Do not deliver a second, community-wide 96-step board through metadata.
    meta = dict(payload["meta"])
    meta.pop("algorithms_day_ahead_tariff", None)
    description = meta.get("forecast_observations", {})
    if description.get("method") != request.method:
        raise ValueError("Simulator forecast method differs from the requested information set")
    meta["forecast_observations"] = {
        **description,
        "signals": list(request.signals),
        "hours": request.hours,
        "steps": n,
    }
    return {**payload, "forecasts": data, "meta": meta}


def deliver_forecasts(model, requests, current, info, *, successor=None):
    """Keep scalar model inputs unchanged. Route current and successor windows separately."""
    from algorithms.pipeline import Ensemble, Pipeline

    stages = model.stages if isinstance(model, Pipeline) else [model]
    for (index, member), request in requests.items():
        stage = stages[index]
        if isinstance(stage, Ensemble):
            agent, row = stage.agents[member], member
        else:
            agent, row = stage, None
        observation = agent_payload(current, request, row)
        agent.forecast_observations = observation["forecasts"]
        agent.next_forecast_observations = None
        if successor is None:
            hook = getattr(agent, "set_entity_observation_context", None)
            if callable(hook):
                hook(observation_payload=observation, info=info)
        else:
            following = agent_payload(successor, request, row)
            agent.next_forecast_observations = following["forecasts"]
            hook = getattr(agent, "set_entity_transition_context", None)
            if callable(hook):
                hook(observation_payload=observation, next_observation_payload=following, info=info)


@dataclass(frozen=True, slots=True)
class AlignedDelivery:
    """A validated, detached day of prices, demand and PV in delivery order."""

    now: float
    values: np.ndarray
    valid: np.ndarray
    published: np.ndarray


def entity_deliveries(
    payload, names, now, step_seconds, *, method="daily_persistence", aligned=False
):
    """Read one entity observation in the order of its attached building table.

    The simulator uses zero padding and a separate mask. The controllers consume
    kW, currency/kWh and nullable samples on the absolute episode clock.
    """
    series = payload.get("forecasts")
    if series is None:
        return {}
    meta = payload["meta"]
    desc = meta["forecast_observations"]
    if desc["method"] != method:
        raise ValueError(f"Expected {method} entity forecasts")
    if meta["seconds_per_time_step"] != step_seconds or desc["first_delivery"] != "current_step":
        raise ValueError("Entity forecast clock does not match the decision clock")
    count = steps_for(desc["hours"], step_seconds)
    if count != desc["steps"] or not 0 < desc["hours"] <= 24 or len(set(names)) != len(names):
        raise ValueError("Invalid entity forecast horizon or building identities")
    shape = (len(names), count)
    # Only the internal observation consumer accepts arrays. Keep partial
    # subscriptions, explicit outages and other grids on the general path.
    order = ("price_per_kwh", "non_shiftable_kw", "solar_kw")
    direct = (
        aligned
        and step_seconds == 900
        and now % 900 == 0
        and count == 96
        and desc.get("disturbances_applied") is not True
        and len(desc["signals"]) == len(order)
        and set(desc["signals"]) == set(order)
        and all(np.asarray(series[k]).dtype in (np.float32, np.float64) for k in order)
    )
    if direct:
        data = np.empty((len(names), len(order), count))
        coverage = np.empty(data.shape, dtype=bool)
    records = (
        {}
        if direct
        else {
            site: {
                "site": site,
                "issued_at_seconds": now,
                "received_at_seconds": now,
                "valid_from_seconds": now,
                "interval_seconds": step_seconds,
            }
            for site in names
        }
    )
    gaps = set()
    for signal in desc["signals"]:
        key = "price_eur_per_kwh" if signal == "price_per_kwh" else signal
        values = np.asarray(series[signal])
        valid = np.asarray(series["valid"][signal], dtype=bool)
        if values.shape != shape or valid.shape != shape:
            raise ValueError(f"{signal} does not match the active buildings and horizon")
        if not np.isfinite(values[valid]).all() or (
            signal != "price_per_kwh" and (values[valid] < 0).any()
        ):
            raise ValueError(f"Invalid {signal} in entity forecasts")
        if signal == "price_per_kwh":
            published = np.asarray(series["published_price"], dtype=bool)
            if published.shape != shape:
                raise ValueError("Invalid published price mask")
            public = valid & published
        if direct:
            channel = order.index(signal)
            data[:, channel] = values
            coverage[:, channel] = valid
            continue
        if signal == "price_per_kwh":
            published_rows = public.tolist()
        rows = values.tolist()
        disturbed = desc.get("disturbances_applied") is True
        for i, j in zip(*np.nonzero(~valid)):
            rows[i][j] = None
            if disturbed:
                gaps.add(names[i])
        for i, site in enumerate(names):
            records[site][key] = rows[i]
            if signal == "price_per_kwh":
                records[site]["published_price"] = published_rows[i]
    if direct:
        data[~coverage] = 0.0
        data.flags.writeable = coverage.flags.writeable = public.flags.writeable = False
        return {
            site: AlignedDelivery(now, data[i], coverage[i], public[i])
            for i, site in enumerate(names)
        }
    for site in gaps:
        records[site] = _received_with_gaps(records[site], now)
    return records


def _received_with_gaps(row, now):
    """Prevent scalar fallback from filling an explicitly unavailable delivery."""
    from algorithms.ti_marl.runtime.issued_forecasts import (
        BLOCK_SECONDS,
        CHANNELS,
        HORIZON,
        JoinedForecast,
        project_single,
    )

    projected = project_single(row, now)
    size = HORIZON + int(now % BLOCK_SECONDS != 0)
    targets = (now // BLOCK_SECONDS + np.arange(size)) * BLOCK_SECONDS
    targets[0] = now
    indices = ((targets - now) // row["interval_seconds"]).astype(int)
    if not isinstance(projected, JoinedForecast):
        # Aligned intervals normally take the fast path without a coverage mask.
        values = []
        for key in CHANNELS:
            samples = row.get(key, ())
            values.append([samples[i] if i < len(samples) else None for i in indices])
        flags = row.get("published_price", ())
        published = [i < len(flags) and flags[i] for i in indices]
        sources = np.array([[int(v is not None) for v in curve] for curve in values])
        projected = JoinedForecast(row, targets, values, published, [row], sources)
    if projected.partial is None:
        projected.partial = np.zeros((len(CHANNELS), size), dtype=bool)
    for channel, key in enumerate(CHANNELS):
        # Leave unrequested signals and slots beyond the subscription alone.
        covered = indices < len(row.get(key, ()))
        projected.partial[channel] |= covered & (projected.source_ids[channel] == 0)
    return projected
