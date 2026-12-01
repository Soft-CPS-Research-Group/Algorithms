"""Reproduce the published district scalar tariff channels at their observation time.

SoftCPS applies the ledger to the finished entity table. The derived 15-minute
and three-hour channels therefore take their corruption at this observation,
independently of the older native forecast used to compute their clean value.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.runtime.forecast_publication import enabled

HORIZONS = (4, 24, 96)
COLUMNS = tuple(f"electricity_pricing_predicted_{i}" for i in (1, 2, 3))
DERIVED = {1: "15m", 4: "1h", 12: "3h", 24: "6h", 96: "24h"}


def tariff_events(schema, root):
    config = schema.get("robustness") or {}
    if not enabled(config.get("enabled", False)):
        return []
    path = Path(root) / config["events_file"]
    rows = pd.read_parquet(path) if path.suffix in {".pq", ".parquet"} else pd.read_csv(path)
    modules = config.get("modules") or {}
    selected = rows.target_type.eq("district") & rows.target_id.fillna("*").isin(
        ("district", "District", "district_0", "*")
    )
    selected &= rows.target_feature.isin(
        (
            "*",
            "electricity_pricing",
            *COLUMNS,
            *(f"forecast_price_next_{h}" for h in DERIVED.values()),
        )
    )
    selected &= rows.module.isin(
        m for m in ("forecast", "observation") if enabled(modules.get(m + "s", True))
    )
    return rows[selected].to_dict("records")


class TariffPoints:
    def __init__(self, schema, prices, events, *, verifying=False):
        self.seed = (schema.get("robustness") or {}).get("random_seed")
        self.verifying = verifying
        self.raw = prices
        self.points = {}
        self.derived = {}
        self.now = self.transform(
            "electricity_pricing", prices["electricity_pricing"].to_numpy(), events
        )
        for lead, column in zip(HORIZONS, COLUMNS):
            self.points[lead] = self.transform(column, prices[column].to_numpy(), events)
        if not (schema.get("observation_bundles") or {}).get("entity_forecasts_derived"):
            return
        cfg = schema.get("derived_forecasts") or {}
        if (
            cfg.get("price_source") != "publication_aware_day_ahead_market_input"
            or tuple(cfg.get("price_horizon_steps", ())) != HORIZONS
            or cfg.get("persistence_period_seconds", 86400) != 86400
        ):
            if verifying:
                return
            raise ValueError(
                "Unsupported native tariff convention: import received Predictor deliveries"
            )
        t = np.arange(len(prices))
        for lead, label in DERIVED.items():
            feature = f"forecast_price_next_{label}"
            # Native SoftCPS cold start tries all longer horizons before daily persistence.
            target = np.minimum(t + lead, len(prices) - 1)
            back = target - 96
            raw = (
                prices["electricity_pricing"]
                .to_numpy()[np.where((back >= 0) & (back <= t), back, t)]
                .copy()
            )
            for h, column in reversed(tuple(zip(HORIZONS, COLUMNS))):
                if h >= lead:
                    valid = t >= h - lead
                    raw[valid] = prices[column].to_numpy()[t[valid] - (h - lead)]
            self.derived[lead] = self.transform(feature, raw, events)

    def transform(self, feature, original, events):
        # The SoftCPS entity observation table stores float32, including after each transform.
        data = np.array(original, dtype=np.float32, copy=True)
        changed = np.zeros(len(data), dtype=bool)
        uncertain = np.zeros(len(data), dtype=bool)
        for e in events:
            if e["target_feature"] not in (feature, "*") or (
                (e["module"] == "forecast") != (feature != "electricity_pricing")
            ):
                continue
            begin, end = int(e["start_time_step"]), int(e["end_time_step"]) + 1
            if begin < 0 or end <= begin:
                raise ValueError("Invalid native tariff event interval")
            if begin >= len(data):
                continue
            changed[begin:end] = True
            span = data[begin:end]
            mode = e["mode"]
            if mode == "bias":
                span += e["value"] if pd.notna(e.get("value")) else 0
            elif mode == "clip":
                low = e["min_value"] if pd.notna(e.get("min_value")) else -np.inf
                high = e["max_value"] if pd.notna(e.get("max_value")) else np.inf
                np.clip(span, low, high, out=span)
            elif mode == "missing":
                span[:] = np.nan
            elif mode == "stuck":
                span[:] = span[0]
                # During a partial replay the first observed value of an already
                # active event need not equal its first value in a continuous year.
                uncertain[begin:end] = self.verifying
            elif mode == "noise" and self.seed is not None:
                std = e["std"] if pd.notna(e.get("std")) else 0
                for index in range(len(span)):
                    payload = f"{self.seed}:{e['event_id']}:{begin + index}:district:district_0:{feature}".encode()
                    seed = int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")
                    span[index] += np.random.RandomState(seed).normal(0, std)
            elif self.verifying:
                uncertain[begin:end] = True
            else:
                raise ValueError(
                    f"Native tariff {feature}: need public captured points for {mode!r}"
                )
        return data, changed & ~uncertain

    @lru_cache(maxsize=4)
    def development_curve(self, issue, previous=None):
        slots = []
        for lead in range(96):
            if lead == 0:
                value = self.now[0][issue]
            elif lead in self.derived:
                value = self.derived[lead][0][issue]
            else:
                value = np.nan
                for h in HORIZONS:
                    t = issue + lead - h
                    if t > issue:
                        continue
                    if t >= 0:
                        value = self.points[h][0][t]
                        break
                    if previous is not None and t >= -len(previous.raw):
                        value = previous.points[h][0][t]
                        break
            slots.append(float(value) if np.isfinite(value) else None)
        return slots

    def check_native_changes(self, row, first_issue=0):
        t = row["issued_at_seconds"] // 900
        origin = row["valid_from_seconds"] // 900
        for lead, (values, changed) in {0: self.now, **self.points, **self.derived}.items():
            if lead in (1, 12) and t - first_issue < (3 if lead == 1 else 12):
                # A partial-window receiver can start without the previous issued point.
                continue
            slot = t + lead - origin
            if not 0 <= slot < 96 or not changed[t]:
                continue
            received = row["price_eur_per_kwh"][slot]
            expected = values[t]
            if received is None:
                continue
            if not np.isclose(received, expected, rtol=2e-6, atol=1e-7):
                raise ValueError(
                    f"Released tariff disagrees with the perturbed native +{lead} at step {t}"
                )
