"""Route a bounded entity window to the agents which requested it."""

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
