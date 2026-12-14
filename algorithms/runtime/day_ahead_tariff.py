"""Issue the native market tariff on its publication clock, one quarter per delivery."""

from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.comparators.mpc_data import INTERVAL, calendar_origin


def publication_steps(schema, total, origin):
    settings = schema.get("derived_forecasts") or {}
    clock = settings.get("price_publication_time_local")
    zone = schema.get("timezone")
    if (
        settings.get("price_source") != "publication_aware_day_ahead_market_input"
        or not clock
        or not zone
    ):
        return None
    hours, minutes = map(int, clock.split(":"))
    if not (0 <= hours < 24 and 0 <= minutes < 60):
        raise ValueError("Invalid local day-ahead publication time")
    delivery = pd.date_range(origin, periods=total, freq=INTERVAL)
    version = str(schema.get("dataset_contract_version", ""))
    market_zone = (
        "Europe/Madrid"
        if version.startswith(("pt-site-library-", "portugal-native-", "2023-q15-"))
        else zone
    )
    market_days = delivery.tz_convert(market_zone).tz_localize(None).normalize()
    releases = (
        market_days - pd.Timedelta(days=1) + pd.Timedelta(hours=hours, minutes=minutes)
    ).tz_localize(zone)
    return ((releases - origin) / INTERVAL).to_numpy()


def market_curve(price, releases, issue, period, *, prefix=0, steps=96):
    """The delivery price becomes observable at release, estimates use past metering."""
    targets = np.arange(issue, issue + steps)
    covered = targets < min(len(price) - prefix, len(releases))
    delivery = targets[covered]
    published = releases[delivery] <= issue
    prior = delivery - period
    history = np.where((prior >= -prefix) & (prior <= issue), prior, issue)
    # Index a future price only if the corresponding market release has arrived.
    sources = np.where(published, delivery, history)
    values = np.full(steps, np.nan)
    values[covered] = price[prefix + sources]
    flags = np.zeros(steps, dtype=bool)
    flags[covered] = published & np.isfinite(values[covered])
    return [float(v) if np.isfinite(v) else None for v in values], flags.tolist()


class DayAheadTariff:
    """Prices in the native published-market contract, on the full dataset clock."""

    def __init__(self, schema, root):
        self.by_site = {
            site: building["pricing"]
            for site, building in schema["buildings"].items()
            if isinstance(building.get("pricing"), str)
        }
        self.prices = {}
        for name in set(self.by_site.values()):
            path = Path(root) / name
            column = "electricity_pricing"
            if path.suffix.lower() in {".parquet", ".pq"}:
                frame = pd.read_parquet(path, columns=[column])
            else:
                frame = pd.read_csv(path, usecols=[column])
            self.prices[name] = frame[column].to_numpy(dtype=float)
        self.releases = publication_steps(
            schema,
            max(map(len, self.prices.values()), default=0),
            calendar_origin(schema, Path(root)),
        )
        self.period = max(
            1, round(schema["derived_forecasts"].get("persistence_period_seconds", 86400) / 900)
        )

    def at(self, issue, sites, *, steps=96):
        curves = {}
        rows = {}
        for site in sites:
            name = self.by_site.get(site)
            if name is None:
                continue
            if name not in curves:
                curves[name] = market_curve(
                    self.prices[name], self.releases, issue, self.period, steps=steps
                )
            rows[site] = curves[name]
        return rows
