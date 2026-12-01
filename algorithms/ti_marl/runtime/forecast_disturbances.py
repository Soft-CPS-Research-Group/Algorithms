"""Replay SoftCPS forecast disturbances on the selected operating outlook."""

import hashlib
import math
import re

import numpy as np

from algorithms.ti_marl.runtime.forecasts import BLOCK_SECONDS, MISSING, PERSISTENCE, causal_native_forecast


_POINT = re.compile(r"forecast_(price|load|pv)_next_(\d+)(m|h)(?:_kw)?")
_TARIFF_COLUMN = re.compile(r"electricity_pricing_predicted_([123])")
_DISTRICT_ALIASES = {"district", "District", "district_0"}
_CHANNELS = {"price": 0, "load": 1, "pv": 2}


def native_baselines(entity_service, tables, config):
    """Keep causal, same-frame source values for one replay at the forecast boundary."""
    data = {}
    for kind in ("building", "district"):
        table = tables.get(kind, {})
        values = getattr(entity_service, f"_{kind}_obs", None)
        if not isinstance(values, np.ndarray) or values.ndim != 2:
            continue
        columns = {}
        for column, feature in enumerate(table.get("features", ())):
            point = _POINT.fullmatch(feature)
            if point is not None and causal_native_forecast(point[1], config):
                columns[column] = feature
        for index, entity in enumerate(table.get("ids", ())):
            if index >= len(values):
                break
            data[f"{kind}:{entity}"] = {
                feature: float(values[index, column])
                for column, feature in columns.items()
                if column < values.shape[1] and np.isfinite(values[index, column])
            }
    return data


def _event_key(event):
    cause = event.get("cause_id")
    if cause:
        # A common cause may project onto several alternate fields, and can
        # also contain distinct operations on one field.
        return "cause", cause, *(event.get(key) for key in ("mode", "value", "std", "min_value", "max_value"))
    return "event", event["event_id"]


class ForecastDisturbances:
    def __init__(self):
        self.stuck = {}

    def begin(self, context):
        active = {_event_key(event) for event in context.get("events", ())}
        self.stuck = {key: value for key, value in self.stuck.items() if key[0] in active}

    def apply(self, context, site, now, step_seconds, series, native, *, policy):
        values, quality = series
        district = context.get("district_id", "district_0")
        planned = {}
        for event in context.get("events", ()):
            kind, target = event["target_type"], event["target_id"]
            feature = event["target_feature"]
            if kind == "district" and target in _DISTRICT_ALIASES | {district, "*"}:
                entity = district
                channels = {"price": 0}
            elif kind == "building" and target in {site, "*"}:
                entity = site
                channels = _CHANNELS
            else:
                continue
            if feature in ("", "*"):
                points = (
                    (channel, slot, slot * BLOCK_SECONDS, self._feature_name(name, slot))
                    for name, channel in channels.items() for slot in range(values.shape[1])
                    if kind == "district" or name != "price" or context.get("building_price_forecast")
                    # Preserve the current meter used as a fallback for slot zero.
                    if slot or quality[channel, 0] != PERSISTENCE or (channel, slot) in native
                )
            else:
                location = self._point(feature, context, now, step_seconds, channels)
                points = ((*location, feature),) if location is not None and location[1] < values.shape[1] else ()
            for channel, slot, lead, name in points:
                location = channel, slot
                effects = planned.setdefault(location, {})
                key = _event_key(event)
                origin = native.get(location)
                same_source = origin is not None and origin[:2] == (kind, entity) and (
                    feature in ("", "*") or origin[2] == feature
                )
                if key not in effects or (same_source and not effects[key][2]):
                    effects[key] = (event, f"{kind}:{entity}:{origin[2] if same_source else name}", same_source, lead)

        baselines = context.get("native_baselines", {})
        for (channel, slot), effects in planned.items():
            native_value = None
            origin = native.get((channel, slot))
            if origin is not None:
                kind, entity, source_feature = origin
                native_value = baselines.get(f"{kind}:{entity}", {}).get(source_feature)
            if native_value is not None:
                values[channel, slot] = native_value
            for key, (event, target_key, same_source, lead) in effects.items():
                mode = event["mode"]
                if mode == "missing":
                    values[channel, slot] = 0.0
                    quality[channel, slot] = MISSING
                    continue
                if not quality[channel, slot]:
                    continue
                if same_source and native_value is None:
                    continue
                if mode == "stuck":
                    # District tariffs may differ by site. The reservation and
                    # the policy can also have different authorised fallbacks.
                    cache_key = (key, site, policy, channel, lead)
                    values[channel, slot] = self.stuck.setdefault(cache_key, values[channel, slot])
                else:
                    values[channel, slot] = self._change(
                        values[channel, slot], event, context, target_key,
                    )

    @staticmethod
    def _feature_name(name, slot):
        minutes = slot * BLOCK_SECONDS // 60
        lead = f"{minutes // 60}h" if minutes and minutes % 60 == 0 else f"{minutes}m"
        suffix = "" if name == "price" else "_kw"
        return f"forecast_{name}_next_{lead}{suffix}"

    @staticmethod
    def _point(feature, context, now, step_seconds, channels):
        point = _POINT.fullmatch(feature)
        if point is not None:
            name, number, unit = point.groups()
            lead = int(number) * (60 if unit == "m" else 3600)
        else:
            tariff = _TARIFF_COLUMN.fullmatch(feature)
            if tariff is None:
                return None
            horizons = context.get("price_horizon_steps", (1, 2, 3))
            name, lead = "price", horizons[int(tariff[1]) - 1] * step_seconds
        if name in channels:
            slot = math.floor((now + lead) / BLOCK_SECONDS) - math.floor(now / BLOCK_SECONDS)
            return channels[name], slot, lead

    @staticmethod
    def _change(value, event, context, target_key):
        mode = event["mode"]
        if mode == "bias":
            return value + (event.get("value") or 0.0)
        if mode == "noise":
            std = event.get("std") or 0.0
            if std:
                # The same seeded draw that SoftCPS uses for this target.
                material = f'{context["seed"]}:{event["event_id"]}:{context["time_step"]}:{target_key}'
                seed = int.from_bytes(hashlib.sha256(material.encode()).digest()[:4], "little")
                return value + np.random.RandomState(seed).normal(0, std)
        if mode == "clip":
            low, high = event.get("min_value"), event.get("max_value")
            return float(np.clip(value, low if low is not None else -np.inf, high if high is not None else np.inf))
        return value
