"""Per-stage entity series requests. Keep recipe validation free of numerical imports."""

from typing import Literal

from pydantic import Field, field_validator

from algorithms.configuration.model import StrictModel


class ForecastRequest(StrictModel):
    signals: list[Literal["non_shiftable_kw", "solar_kw", "price_per_kwh"]] = Field(min_length=1)
    hours: float = Field(default=24.0, gt=0, le=24, strict=True, allow_inf_nan=False)
    method: Literal["daily_persistence", "actual_future"] = "daily_persistence"

    @field_validator("signals")
    @classmethod
    def unique_signals(cls, signals):
        if len(set(signals)) != len(signals):
            raise ValueError("forecast_observations.signals must be distinct")
        return signals


class AgentStage(StrictModel):
    # A single request broadcasts to every member. A list follows member order.
    forecast_observations: ForecastRequest | list[ForecastRequest | None] | None = None


def forecast_requests(pipeline):
    """Expand only subscribed members. Keys follow the registry's stage/member identity."""
    requests = {}
    for index, stage in enumerate(pipeline):
        if isinstance(stage, dict):
            selected = stage.get("forecast_observations")
            count = stage.get("count", 1)
        else:
            selected = getattr(stage, "forecast_observations", None)
            count = getattr(stage, "count", 1)
        if selected is None:
            continue
        if isinstance(selected, list):
            if len(selected) != count:
                raise ValueError(
                    f"pipeline[{index}].forecast_observations needs one entry per member"
                )
        else:
            selected = [selected] * count
        for member, options in enumerate(selected):
            if options is not None:
                requests[index, member] = ForecastRequest.model_validate(options)
    return requests


def simulator_forecasts(pipeline, interface):
    requests = forecast_requests(pipeline)
    if not requests:
        return None
    if interface != "entity":
        raise ValueError("forecast_observations requires simulator.interface='entity'")
    methods = {item.method for item in requests.values()}
    if len(methods) != 1:
        raise ValueError("Use the same forecast method for agents sharing one environment")
    return {
        "signals": sorted({signal for item in requests.values() for signal in item.signals}),
        "hours": max(item.hours for item in requests.values()),
        "method": methods.pop(),
    }
