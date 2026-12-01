"""Historical load/PV candidates for the Chapter 7 site MPC."""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

SLOTS = 96


def calendar_class(day: date):
    weekday = day.weekday()
    return 0 if weekday < 5 else weekday - 4


@dataclass(frozen=True)
class SiteHistory:
    """Past interval load and production in kW, with measured solar irradiance."""

    load_kw: np.ndarray
    solar_kw: np.ndarray
    irradiance: np.ndarray
    first_day: date
    first_slot: int = 0

    def forecast(self, issue, candidate, *, irradiance=None, arrivals=None):
        load, solar, expected = self.forecast_components(
            issue, candidate, irradiance=irradiance, arrivals=arrivals
        )
        return (load if expected is None else load + expected), solar

    def forecast_components(self, issue, candidate, *, irradiance=None, arrivals=None):
        """Return passive demand, PV and any separately issued future EV demand, in kW."""
        if not 0 <= issue < len(self.load_kw):
            raise ValueError("MPC issue is outside the measured archive")
        if candidate == "previous_day":
            first = issue - SLOTS
            if first < 0:
                raise ValueError("Prior-day forecast needs 96 earlier readings")
            return self.load_kw[first:issue].copy(), self.solar_kw[first:issue].copy(), None
        if candidate not in {"four_matching_days", "four_matching_days_with_ev"}:
            raise ValueError(f"Unknown LocalMPC forecast candidate: {candidate}")

        irradiance = np.asarray(irradiance, dtype=float)
        if (
            irradiance.shape != (SLOTS,)
            or not np.isfinite(irradiance).all()
            or (irradiance < 0).any()
        ):
            raise ValueError("The received solar irradiance forecast must cover all 96 intervals")
        loads, solar = np.empty(SLOTS), np.empty(SLOTS)
        complete_before = (issue + self.first_slot) // SLOTS
        cache = {}
        for lead, t in enumerate(range(issue + self.first_slot, issue + self.first_slot + SLOTS)):
            day, quarter = divmod(t, SLOTS)
            kind = calendar_class(self.first_day + timedelta(days=day))
            if kind not in cache:
                past = []
                for prior in range(complete_before - 1, 0 if self.first_slot else -1, -1):
                    if calendar_class(self.first_day + timedelta(days=prior)) == kind:
                        past.append(prior * SLOTS - self.first_slot)
                        if len(past) == 4:
                            break
                if len(past) != 4:
                    raise ValueError(
                        "MPC needs four completed historical days of the delivery day type"
                    )
                cache[kind] = np.asarray(past)
            reference = cache[kind] + quarter
            loads[lead] = self.load_kw[reference].mean()
            reference_irradiance = self.irradiance[reference].mean()
            solar[lead] = (
                self.solar_kw[reference].mean() * irradiance[lead] / reference_irradiance
                if reference_irradiance > 1e-9
                else 0.0
            )
        if candidate == "four_matching_days_with_ev":
            if arrivals is None:
                raise ValueError(
                    "The EV-augmented candidate requires a training-only arrivals model"
                )
            return loads, solar, arrivals.forecast(issue + self.first_slot, self.first_day)
        return loads, solar, None


class ExpectedArrivals:
    """Average charging started by new arrivals, indexed by day type, slot and age."""

    def __init__(self, *, first_day, training_days, sessions):
        if any(type(t) is not int or t < 0 for t in training_days):
            raise ValueError("Training days must be nonnegative integer day offsets")
        accepted = set(training_days)
        day_counts = np.zeros(3, dtype=int)
        for t in accepted:
            day = first_day + timedelta(days=t)
            if day.year not in (2023, 2024) or (day.month in (2, 5, 8, 11) and day.day <= 15):
                raise ValueError(
                    f"{day} is outside the training partition (validation and guard days excluded)"
                )
            day_counts[calendar_class(day)] += 1
        if np.any(day_counts == 0):
            raise ValueError(
                "Expected-arrival preparation requires each day type in the training partition"
            )
        load = np.zeros((3, SLOTS, SLOTS))
        for start, end, energy_kwh, max_kw in sessions:
            if (
                type(start) is not int
                or type(end) is not int
                or start < 0
                or end <= start
                or not np.isfinite([energy_kwh, max_kw]).all()
                or max_kw <= 0
                or energy_kwh < 0
            ):
                raise ValueError("Invalid training EV arrival")
            day, slot = divmod(start, SLOTS)
            if day not in accepted or any(
                t not in accepted for t in range(day, (end - 1) // SLOTS + 1)
            ):
                continue
            kind = calendar_class(first_day + timedelta(days=day))
            for age in range(min(SLOTS, end - start)):
                load[kind, slot, age] += min(max_kw, max(0.0, 4 * energy_kwh - age * max_kw))
        self.kw = load / day_counts[:, None, None]

    def forecast(self, issue, first_day):
        result = np.zeros(SLOTS)
        # Arrival after the observation. The optimiser represents any
        # currently connected EV as a separate observed service commitment.
        for arrival in range(1, SLOTS):
            day, slot = divmod(issue + arrival, SLOTS)
            kind = calendar_class(first_day + timedelta(days=day))
            result[arrival:] += self.kw[kind, slot, : SLOTS - arrival]
        return result
