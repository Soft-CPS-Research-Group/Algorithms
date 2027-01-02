"""Conditional construction of a local action (TI-MARL §6.6).

The MILP proves feasibility of mode prefixes. The power pass freezes a
canonical integer witness, and optimises two linear objectives per parameter.
State and solver ownership are local to one physical site and decision.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import accumulate
from time import monotonic

import numpy as np

from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle
from algorithms.ti_marl.contracts.profile_registry import ACTION_PROFILES

from .reservation_inputs import SiteInputs, read_site_inputs
from .reservation_solver import LinearModel, ReservationInfeasible, ReservationUnavailable

_EV_PACING_MARGIN_SECONDS = 45 * 60
# Experimental tolerance for proportional clipping between metering and dispatch.
_SHARED_EV_CLIPPING_FRACTION = 0.02


def _shared_charge_excluded(capacities, minimum_a, minimum_b, required_a, required_b):
    """Prove that no pair of minimum-power schedules fits this prefix.

    All quantities are connector-side kWh per interval or summed kWh. For
    each possible count of intervals in which B charges, some are exclusive
    to B and the rest are shared with A. For an optimistic bound, let A lose
    the smallest capacities when B charges alone, while B can use the largest
    capacities. The two optimistic choices need not be jointly achievable.
    """
    if required_b <= 0:
        return False
    ordered = sorted(capacities)
    smallest = list(accumulate(ordered, initial=0.0))
    total = smallest[-1]
    spare = total - required_a
    for slots in range(1, len(ordered) + 1):
        if slots * minimum_b > spare:
            break
        largest = total - smallest[len(ordered) - slots]
        if largest < required_b:
            continue
        for shared in range(slots + 1):
            if largest - shared * minimum_a < required_b:
                break
            if smallest[slots - shared] + shared * minimum_b <= spare:
                return False
    return True


def _mode_index(name):
    for profile in ACTION_PROFILES.values():
        modes = profile["modes"]
        if name in modes:
            return modes.index(name)
    raise ReservationUnavailable(f"Unknown typed action mode {name}")


def group_order_for(snapshot, agent_id, order_seed=0):
    """Stable-key permutation; independent of Python hash and input row order."""

    def key(group):
        material = f"{order_seed}\0{snapshot.time_step}\0{group.group_id}".encode()
        return sha256(material).digest(), group.group_id

    return tuple(g.group_id for g in sorted(snapshot.groups_for(agent_id), key=key))


def _sum_terms(target, terms, factor=1.0):
    for col, coefficient in terms.items():
        target[col] = target.get(col, 0.0) + factor * coefficient


def _with_measured_running_tails(inputs):
    """Tighten only the upper envelope of a running load with fresh energy readings."""
    units = []
    notes = []
    for unit in inputs.equipment:
        cap = unit.running_tail_max_kw
        if (
            unit.running
            and cap is not None
            and len(unit.programme_kw) > 1
            and unit.programme_min_kw is not None
            and len(unit.programme_min_kw) == len(unit.programme_kw)
        ):
            upper = (unit.programme_kw[0],) + tuple(min(kw, cap) for kw in unit.programme_kw[1:])
            if upper != unit.programme_kw and all(
                lo <= hi for lo, hi in zip(unit.programme_min_kw, upper)
            ):
                unit = replace(unit, programme_kw=upper, running_tail_max_kw=None)
                notes.append(f"{unit.key}:measured_running_energy_envelope")
        units.append(unit)
    if notes:
        return replace(
            inputs, equipment=tuple(units), diagnostics=inputs.diagnostics + tuple(notes)
        )
    return None


class _UnavoidableForecastFlow(ReservationInfeasible):
    """The forecast passive flow cannot be offset by any feasible joint schedule."""

    def __init__(self, at_seconds, limit_key, direction):
        super().__init__(f"Unavoidable forecast {direction} at {limit_key}")
        self.at_seconds = at_seconds
        self.limit_key = limit_key
        self.direction = direction


class SiteReservation:
    model_type = LinearModel

    @classmethod
    def from_snapshot(
        cls,
        snapshot,
        agent_id,
        *,
        step_seconds=900.0,
        order_seed=0,
        tolerance_soc=0.05,
        departure_margin_seconds=0.0,
        reserve_programmes_in_certified_window=False,
        rolling_service_reserve=False,
        shared_ev_charge_margin=False,
        budget_seconds=5.0,
        envelopes=None,
        allow_partial_forecast_horizon=True,
        charging_rule_decisions=None,
        audit_commands=None,
    ):
        deadline = monotonic() + budget_seconds
        inputs = read_site_inputs(snapshot, agent_id, step_seconds, tolerance_soc, envelopes)
        if rolling_service_reserve:
            # An elapsed estimate does not unplug a car. Only the current held
            # command is certain while the meter still confirms unmet service.
            inputs = replace(inputs, equipment=tuple(
                replace(u, deadline_seconds=step_seconds)
                if u.deadline_seconds == 0 and u.battery and u.target_kwh is not None
                and u.target_kwh > u.battery.energy_kwh and not u.unconfirmed_service else u
                for u in inputs.equipment
            ))
        order = group_order_for(snapshot, agent_id, order_seed)
        if charging_rule_decisions:
            order = tuple(sorted(order, key=lambda group: group not in charging_rule_decisions))
        remaining = deadline - monotonic()
        if remaining <= 0.0:
            raise ReservationUnavailable("Site reservation time budget expired")
        return cls.plan(
            inputs,
            step_seconds=step_seconds,
            departure_margin_seconds=departure_margin_seconds,
            reserve_programmes_in_certified_window=reserve_programmes_in_certified_window,
            rolling_service_reserve=rolling_service_reserve,
            shared_ev_charge_margin=shared_ev_charge_margin,
            group_order=order,
            budget_seconds=remaining,
            allow_partial_forecast_horizon=allow_partial_forecast_horizon,
            charging_rule_decisions=charging_rule_decisions,
            audit_commands=audit_commands,
            block_offset_seconds=getattr(snapshot, "clock_seconds", snapshot.timestamp_seconds)
            % 3600.0,
        )

    @classmethod
    def plan(cls, inputs, *, budget_seconds=5.0, allow_partial_forecast_horizon=True, **options):
        """Prefer a full witness. Reassess before an unavoidable forecast overload.

        Every retained row keeps its original physical bound. A new programme
        must finish inside the certified window. A held command or running
        programme may never be truncated to obtain a witness.
        """
        end_time = monotonic() + budget_seconds
        alert = None
        remaining = budget_seconds
        while True:
            try:
                return cls(inputs, budget_seconds=remaining, _forecast_alert=alert, **options)
            except _UnavoidableForecastFlow as conflict:
                if not allow_partial_forecast_horizon:
                    refined = _with_measured_running_tails(inputs)
                    if refined is None:
                        raise
                    inputs = refined
                else:
                    # Each retry ends before a conflict strictly inside the last horizon.
                    alert = conflict
            except ReservationInfeasible:
                refined = _with_measured_running_tails(inputs)
                if refined is None:
                    raise
                # Retry the full horizon. Current power, the complete running
                # duration, import/export ratings and lower envelopes are unchanged.
                inputs = refined
                alert = None
            remaining = end_time - monotonic()
            if remaining <= 0:
                raise ReservationUnavailable("Site reservation time budget expired")

    def __init__(
        self,
        inputs: SiteInputs,
        *,
        step_seconds=900.0,
        group_order=None,
        budget_seconds=5.0,
        block_offset_seconds=0.0,
        departure_margin_seconds=0.0,
        reserve_programmes_in_certified_window=False,
        rolling_service_reserve=False,
        shared_ev_charge_margin=False,
        declared_modes=None,
        charging_rule_decisions=None,
        audit_commands=None,
        _forecast_alert=None,
    ):
        if not 0 < step_seconds <= 86400 or not math.isfinite(step_seconds):
            raise ValueError("Invalid physical control interval")
        self.units = {g.key: g for g in inputs.equipment}
        self.group_order = tuple(sorted(self.units) if group_order is None else group_order)
        if len(self.group_order) != len(self.units) or set(self.group_order) != self.units.keys():
            raise ValueError("Invalid site construction order")
        self.limits = inputs.limits
        self.notes = inputs.diagnostics
        self._certified_request = None
        if audit_commands is not None and self.model_type is LinearModel:
            self.model = self.model_type(budget_seconds, defer_solver=True)
        else:
            self.model = self.model_type(budget_seconds)
        self.modes = {}
        self.controls = {}
        self.binary = {}
        self.energy = {}
        self.starts = {}
        self.coverage = {}
        self.protected = {}
        self.early = {}
        self.deviation = {}
        self.fixed_modes = {}
        self.fixed_fractions = {}
        self.mode_cache = {}
        self.mode_witnesses = {}
        self.interval_cache = {}
        self.witness = None
        self.ledger = {}
        self.service_status = {}
        self.calendar = ()
        self.flow = defaultdict(dict)
        self.programmes = defaultdict(dict)
        self.block_offset = float(block_offset_seconds) % 900.0
        self.next_hour = max(step_seconds, 3600.0 - float(block_offset_seconds) % 3600.0)
        self.dt = step_seconds
        if (
            not math.isfinite(departure_margin_seconds)
            or not 0 <= departure_margin_seconds <= 86400
        ):
            raise ValueError("Experimental EV departure margin must be in [0, 86400] seconds")
        self.departure_margin = departure_margin_seconds
        self.early_reserve = {}
        self.rolling_reserve = {}
        self.rolling_service_reserve = rolling_service_reserve
        self.shared_ev_charge_margin = shared_ev_charge_margin
        self.edges = self._edges(step_seconds)
        self.forecast_alert = _forecast_alert
        self.reserve_programmes_in_certified_window = reserve_programmes_in_certified_window
        if _forecast_alert is not None:
            cut = _forecast_alert.at_seconds
            held = max(
                [self.dt]
                + [
                    len(u.programme_kw) * u.programme_step_seconds
                    for u in inputs.equipment
                    if u.running
                ]
            )
            if cut < held or cut not in self.edges[:-1]:
                raise ReservationInfeasible("Forecast conflict within a committed interval")
            self.edges = self.edges[: self.edges.index(cut) + 1]
        self.n = len(self.edges) - 1
        self.model.try_relaxation = self.n >= 8 and any(
            u.battery and u.target_kwh is not None for u in inputs.equipment
        ) and any(u.battery and u.target_kwh is None for u in inputs.equipment)
        self.charging_rule_decisions = charging_rule_decisions
        for unit in inputs.equipment:
            self._build_equipment(unit)
        forecast_rows = {}
        for limit in inputs.limits:
            self._build_limit(limit, forecast_rows)
        self.declared_modes = {}
        if declared_modes is not None:
            for key, requested in declared_modes.items():
                self.declared_modes[key] = (
                    requested if requested in self.equipment_modes(key) else "IDLE"
                )
                self._constrain_mode(key, self.declared_modes[key])
            for (key, interval, mode), bit in self.binary.items():
                if interval > 0 and mode != declared_modes[key]:
                    self.model.row({bit: 1.0}, 0.0, 0.0)
        if charging_rule_decisions is not None:
            self._constrain_charging_dispatch(charging_rule_decisions)
        # Service optimisation fixes additional bounds. The diagnostic must
        # start from the original physical problem, before those priorities.
        initial_bounds = tuple(self.model.bounds) if forecast_rows else ()
        initial_rows = len(self.model.rows)
        try:
            if audit_commands is None or not self._certify_storage_request(audit_commands):
                self._prioritise()
        except ReservationInfeasible:
            if forecast_rows and self._forecast_causes_conflict(
                forecast_rows, initial_bounds, initial_rows
            ):
                raise _UnavoidableForecastFlow(*min(forecast_rows.values()))
            raise
        if self._certified_request is None:
            self._original_problem = self.model.verification_problem()
        self._initial_witness = self.witness.copy()

    def verified_fallback(self, agent_id, *, cause=None):
        """Complete action certified before sampling, independent of the failed prefix."""
        x = self._initial_witness
        if not self._original_problem.verify(x):
            raise ReservationUnavailable("Original complete witness no longer verifies")
        decisions = []
        for key in self.group_order:
            name = self._witness_mode(x, key, 0)
            col = self.controls.get((key, 0, name))
            fraction = (
                float(name == "START")
                if col is None
                else float(x[col]) / self.power_scale_kw(key, name)
            )
            decisions.append(ActionDecision(key, name, fraction, _mode_index(name)))
        intervention = {"reason": "reservation_supervised_fallback", "verified": True}
        if cause is not None:
            intervention["cause"] = str(cause)
        return LocalActionBundle(agent_id, tuple(decisions), (intervention,))

    def _witness_mode(self, x, key, interval):
        for name in self.modes[key]:
            bit = self.binary.get((key, interval, name))
            if bit is not None and x[bit] > 0.5:
                return name
        return "IDLE"

    def _edges(self, step):
        # Retain a short first decision and every known deadline. Future
        # planning remains on quarter-hour blocks, even at a 15-second cadence.
        horizon = step
        extra = set()
        for u in self.units.values():
            deadline = u.deadline_seconds
            if (self.rolling_service_reserve and u.target_kwh is not None
                    and deadline is not None and deadline > 86400):
                # Reassess a distant departure every command. This short window
                # does not assume a day of unobserved charger availability.
                horizon = max(horizon, 3600.0)
            if deadline is not None and 0 < deadline <= 86400:
                horizon = max(horizon, deadline)
                if deadline >= step:
                    extra.add(deadline)
                    if u.target_kwh is not None and self.departure_margin:
                        early = deadline - self.departure_margin
                        if early > step:
                            extra.add(early)
            duration = len(u.programme_kw) * u.programme_step_seconds
            if duration and u.earliest_seconds <= step:
                horizon = max(horizon, min(86400.0, duration))
        return sorted(
            {0.0, step, horizon}
            | extra
            | {
                t - self.block_offset
                for t in range(900, math.ceil(horizon + self.block_offset), 900)
                if step < t - self.block_offset < horizon
            }
        )

    def _build_equipment(self, unit):
        key = unit.key
        m = self.model
        modes = {mode.name: mode for mode in unit.modes}
        if "IDLE" not in modes:
            raise ReservationUnavailable(f"{key}: missing IDLE mode")
        self.modes[key] = modes
        self.deviation[key] = m.var(0.0, 2.0)
        if unit.battery:
            b = unit.battery
            if not (
                b.capacity_kwh > 0
                and 0 <= b.energy_kwh <= b.capacity_kwh + 1e-6
                and 0 < b.charge_efficiency <= 1
                and 0 < b.discharge_efficiency <= 1
                and 0 <= b.hourly_loss < 1
            ):
                raise ReservationUnavailable(f"{key}: invalid battery profile")
            energy = min(b.energy_kwh, b.capacity_kwh)
            self.energy[key, 0] = m.var(energy, energy)
        starts = []
        for t in range(self.n):
            lo, hi = self.edges[t : t + 2]
            switches = {}
            charge, discharge = {}, {}
            for name, mode in modes.items():
                if name == "IDLE":
                    continue
                if t and self.charging_rule_decisions and key in self.charging_rule_decisions:
                    continue
                now_ok = mode.available_later if t else mode.available_now
                if name == "START":
                    duration = len(unit.programme_kw) * unit.programme_step_seconds
                    allowed = (
                        now_ok
                        and not unit.running
                        and bool(unit.programme_kw)
                        and lo >= unit.earliest_seconds
                        and lo + duration
                        <= min(unit.deadline_seconds or 0.0, self.edges[-1]) + 1e-8
                    )
                    if not allowed:
                        continue
                    bit = m.var(binary=True)
                    self.starts[key, t] = bit
                    starts.append(bit)
                    self._add_programme(unit, lo, bit)
                elif mode.direction:
                    local = unit.local_charge_max_kw if t == 0 and name == "CHARGE_EV" else None
                    if (not unit.battery and local is None) or not now_ok:
                        continue
                    if unit.deadline_seconds is not None and hi > unit.deadline_seconds + 1e-8:
                        continue
                    upper = mode.current_max_kw if t == 0 else mode.rating_kw
                    if local is not None:
                        upper = min(upper, local)
                    lower = mode.min_kw
                    if t == 0 and mode.forced_fraction is not None:
                        lower = upper = mode.forced_fraction * mode.current_max_kw
                    if upper <= 0.0 or upper + 1e-9 < lower:
                        continue
                    bit = m.var(binary=True)
                    power = m.var(0.0, upper)
                    m.row({power: 1.0, bit: -upper}, hi=0.0)
                    m.row({power: 1.0, bit: -lower}, lo=0.0)
                    self.model.mode_powers[bit] = power
                    self.controls[key, t, name] = power
                    self.flow[key, t][power] = float(mode.direction)
                    if mode.direction == 1:
                        charge[power] = 1.0
                    else:
                        discharge[power] = 1.0
                else:
                    raise ReservationUnavailable(f"{key}: unknown mode {name}")
                self.binary[key, t, name] = bit
                switches[bit] = 1.0
            m.row(switches, lo=1 if t == 0 and not modes["IDLE"].available_now else 0, hi=1.0)
            if unit.battery:
                self._energy_balance(unit, t, (hi - lo) / 3600.0, charge, discharge)
        if starts:
            m.row(dict.fromkeys(starts, 1.0), hi=1.0)
        if unit.running:
            self._add_programme(unit, 0.0, None)
        self._service(unit)

    def _add_programme(self, unit, start, bit):
        # Import needs a peak, export needs a guaranteed minimum. A block
        # that overlaps only part of a cycle has zero guaranteed absorption.
        upper = unit.programme_kw
        # The live start preview certifies a command issued in this interval.
        # A hypothetical later start must still have room for the peak envelope.
        if start == 0.0 and bit is not None and unit.start_now_upper_kw is not None:
            upper = unit.start_now_upper_kw
        lower = unit.programme_kw if unit.programme_min_kw is None else unit.programme_min_kw
        if start == 0.0 and bit is not None and unit.start_now_lower_kw is not None:
            lower = unit.start_now_lower_kw
        if len(lower) != len(upper) or any(not 0 <= lo <= hi for lo, hi in zip(lower, upper)):
            raise ReservationUnavailable(f"{unit.key}: invalid programme power envelope")
        end = start + len(lower) * unit.programme_step_seconds
        # Only intersecting intervals can change either envelope. A running
        # programme already contributes to the current measured power.
        begin = max(int(bit is None), bisect_right(self.edges, start) - 1)
        finish = min(self.n, bisect_left(self.edges, end))
        for t in range(begin, finish):
            lo, hi = self.edges[t], self.edges[t + 1]
            first = max(0, math.floor((lo - start) / unit.programme_step_seconds))
            stop = min(len(lower), math.ceil((hi - start) / unit.programme_step_seconds))
            self.programmes["import", unit.key, t][bit] = max(upper[first:stop])
            self.programmes["export", unit.key, t][bit] = (
                min(lower[first:stop]) if start <= lo and hi <= end else 0.0
            )

    def _energy_balance(self, unit, t, hours, charge, discharge):
        key, b = unit.key, unit.battery
        before = self.energy[key, t]
        keep = (1.0 - b.hourly_loss) ** hours
        max_power = max((self.model.bounds[col][1] for col in charge), default=0.0)
        reachable = self.model.bounds[before][1] + hours * b.charge_efficiency * max_power
        guaranteed = self.model.bounds[before][0]
        if discharge:
            guaranteed = min(guaranteed, b.discharge_reserve_kwh)
        after = self.model.var(keep * guaranteed, keep * min(b.capacity_kwh, reachable))
        self.energy[key, t + 1] = after
        balance = {after: 1.0, before: -keep}
        if charge:
            _sum_terms(balance, charge, -keep * hours * b.charge_efficiency)
        if discharge:
            _sum_terms(balance, discharge, keep * hours / b.discharge_efficiency)
        self.model.row(balance, lo=0.0, hi=0.0)
        if b.discharge_reserve_kwh > 0 and discharge:
            # Even an idle battery retains its previously guaranteed energy
            # after standing loss. Include that floor in the discharge disjunction.
            reserve = {after: 1.0}
            for mode in unit.modes:
                bit = self.binary.get((key, t, mode.name))
                if bit is not None and mode.direction == -1:
                    reserve[bit] = -keep * (b.discharge_reserve_kwh - guaranteed)
            self.model.row(reserve, lo=keep * guaranteed)
        if b.taper_rating_kw is not None and charge:
            rate = b.taper_rating_kw
            self.model.row(charge, hi=rate)
            slope = (1.0 - b.taper_at_full) / (1.0 - b.taper_start_soc)
            self.model.row(
                {**charge, before: slope * rate / b.capacity_kwh},
                hi=(1.0 + slope * b.taper_start_soc) * rate,
            )

    def _service(self, unit):
        deadline = unit.deadline_seconds
        if unit.unconfirmed_service:
            # Preserve measured obligation when available. Missing telemetry
            # leaves its quantity unknown, without declaring a service deficit.
            self.service_status[unit.key] = unit.unconfirmed_service_reason
            self.ledger[unit.key] = unit.measured_request
            return
        if unit.running:
            self.service_status[unit.key] = "running_programme"
            self.ledger[unit.key] = 1.0
            return
        if deadline is None:
            return
        if unit.battery is not None and unit.target_kwh is not None:
            requested = max(0.0, unit.target_kwh - unit.battery.energy_kwh)
        elif unit.programme_kw:
            requested = 1.0
        else:
            return
        self.ledger[unit.key] = requested
        service_status = "in_reservation"
        if deadline > self.edges[-1]:
            if self.rolling_service_reserve and unit.target_kwh is not None:
                # Its real deadline is outside the proof. Only the hourly
                # progress target below can be certified on this prefix.
                self.service_status[unit.key] = "rolling_ev_window"
                return
            elif not (
                self.reserve_programmes_in_certified_window
                and self.forecast_alert is not None
                and unit.programme_kw
                and any(key == unit.key for key, _ in self.starts)
            ):
                self.service_status[unit.key] = "beyond_reservation_horizon"
                return
            # Consider only complete starts constructed inside the certified horizon.
            # The original user deadline still governs priority between devices.
            service_status = "in_certified_window"
        if deadline < self.dt - 1e-8:
            # A single setpoint must be executable throughout its control
            # interval. No part of a later interval counts towards this service.
            self.service_status[unit.key] = "deadline_before_next_command"
            if requested > 0.0:
                self.protected[unit.key] = 0.0
            return
        self.service_status[unit.key] = service_status
        if unit.battery and unit.target_kwh is not None:
            end = self.edges.index(deadline)
            initial = min(unit.battery.energy_kwh, unit.target_kwh)
            deficit = max(0.0, unit.target_kwh - unit.battery.energy_kwh)
            if deficit < 1e-9:
                self.model.row({self.energy[unit.key, end]: 1.0}, lo=unit.target_kwh)
                return
            frac = self.model.var()
            self.model.row({self.energy[unit.key, end]: 1.0, frac: -deficit}, lo=initial)
        elif unit.programme_kw:
            frac = self.model.var(binary=True)
            bits = {bit: 1.0 for (key, _), bit in self.starts.items() if key == unit.key}
            self.model.row({**bits, frac: -1.0}, lo=0.0, hi=0.0)
        else:
            return
        self.coverage[unit.key] = frac

    def _build_limit(self, limit, forecast_rows):
        if limit.direction not in {"import", "export"}:
            raise ReservationUnavailable(f"Unknown limit direction {limit.direction}")
        sign = 1.0 if limit.direction == "import" else -1.0
        # Bind immutable coefficients once per electrical limit. Keep the
        # original summation order for every interval, including running loads.
        members = []
        for key, factor in limit.coefficients.items():
            if key not in self.units:
                raise ReservationUnavailable(f"Unknown member {key} of {limit.key}")
            unit = self.units[key]
            unknown = unit.unconfirmed_import_kw if sign > 0 else unit.unconfirmed_export_kw
            fixed = self.charging_rule_decisions and key in self.charging_rule_decisions
            members.append((key, factor, sign * factor, factor * unknown, unit if fixed else None))
        for t in range(self.n):
            terms = {}
            operating = 0.0
            for key, factor, scale, unknown_kw, fixed_unit in members:
                flow = self.flow.get((key, t))
                if flow:
                    _sum_terms(terms, flow, scale)
                operating += unknown_kw
                if t and fixed_unit is not None:
                    operating += factor * self._rule_future_adverse_kw(fixed_unit, t, sign)
                programme = self.programmes.get((limit.direction, key, t))
                if programme:
                    for bit, power in programme.items():
                        if bit is None:
                            operating += scale * power
                        else:
                            terms[bit] = terms.get(bit, 0.0) + scale * power
            lo, hi = self.edges[t], self.edges[t + 1]
            bound = limit.at(lo, self.block_offset)
            if t == 0 and not limit.constant:
                # A held command can span a civil quarter even at subminute
                # cadence. It must fit every quarter over which it is applied.
                for boundary in range(900, math.ceil(hi + self.block_offset), 900):
                    bound = min(bound, limit.at(boundary - self.block_offset, self.block_offset))
            upper = bound - operating
            if (t and self.rolling_service_reserve and bound < 0 and not limit.constant
                    and limit.scope in {"site", "phase"}):
                # This relaxation ignores all coupling between devices. Even
                # its minimum exceeding the bound proves this quarter unusable.
                minimum = sum(c * self.model.bounds[j][int(c < 0)] for j, c in terms.items())
                if minimum > upper + 1e-6:
                    raise _UnavoidableForecastFlow(lo, limit.key, limit.direction)
            self.model.row(terms, hi=upper)
            if (t == 0 and self.rolling_service_reserve and sign > 0
                    and limit.scope in {"site", "phase"} and self.dt == 900):
                self._reserve_last_start_headroom(limit, terms, upper)
            if (
                t > 0
                and bound < 0.0
                and limit.direction in {"export", "import"}
                and not limit.constant
                and limit.scope in {"site", "phase"}
            ):
                forecast_rows[len(self.model.rows) - 1] = (lo, limit.key, limit.direction)

    def _reserve_last_start_headroom(self, limit, terms, upper):
        """Leave room in this meter reading for a start due next quarter."""
        for key, factor in limit.coefficients.items():
            bit = self.starts.get((key, 1))
            if bit is None or factor <= 0:
                continue
            unit = self.units[key]
            duration = len(unit.programme_kw) * unit.programme_step_seconds
            if unit.deadline_seconds >= duration + 2 * self.dt - 1e-8:
                continue
            # SoftCPS checks each pending start against the most recent settled
            # import. The next interval still has its own joint physical limit.
            # Use the same first-slot upper bound as the future schedule.
            # A blocked appliance can lack a valid first sample, so its
            # conservative programme envelope then supplies the peak.
            first = unit.programme_kw[0]
            if first > 0:
                # The last measured surplus can disappear before this quarter
                # settles. Discount it only for the chosen last-start witness.
                # It is already in meter units, including the phase split.
                needed = factor * first + limit.previous_surplus_kw
                self.model.row({**terms, bit: needed}, hi=upper)

    def _rule_future_adverse_kw(self, unit, interval, sign):
        """Bound later independent rule actions without crediting them as controllable."""
        mode = self.charging_rule_decisions[unit.key].mode
        if unit.running or mode == "START":
            # Running and just-started programmes already occupy their verified rows.
            return 0.0
        adverse = max(
            (m.rating_kw for m in unit.modes if m.direction == sign),
            default=0.0,
        )
        if sign < 0 or not unit.programme_kw:
            return adverse
        begin, end = self.edges[interval : interval + 2]
        latest_end = unit.deadline_seconds or 0.0
        duration = len(unit.programme_kw) * unit.programme_step_seconds
        future_starts = (
            start for start in self.edges[1:-1]
            if start < end and start + duration > begin
            and start >= unit.earliest_seconds and start + duration <= latest_end
        )
        return max(adverse, max(unit.programme_kw)) if any(True for _ in future_starts) else adverse

    def _forecast_causes_conflict(self, forecast_rows, initial_bounds, initial_rows):
        """Isolate the cause; no command from this diagnostic model is dispatched."""
        probe = LinearModel(self.model.remaining_seconds())
        integers = set(self.model.integer)
        for col, (lower, upper) in enumerate(initial_bounds):
            probe.var(lower, upper, binary=col in integers)
        for row in range(initial_rows):
            if row not in forecast_rows:
                probe.row(self.model.rows[row], *self.model.limits[row])
        try:
            probe.solve()
        except ReservationInfeasible:
            return False
        # Reinstating exactly these original rows must prove the full physical
        # problem infeasible, independent of the service optimisation. This
        # also detects consecutive solar slots competing for a single start.
        for row in forecast_rows:
            probe.row(self.model.rows[row], *self.model.limits[row])
        try:
            probe.solve()
        except ReservationInfeasible:
            return True
        return False

    def _fair_service_groups(self, fractions):
        cohorts = defaultdict(list)
        for key in sorted(fractions):
            cohorts[self.units[key].deadline_seconds].append(key)
        groups = []
        for _, cohort in sorted(cohorts.items()):
            fair = self.model.var()
            for key in cohort:
                self.model.row({fractions[key]: 1.0, fair: -1.0}, lo=0.0)
            groups.append((cohort, fair))
        return groups

    def _reserve_shared_charge(self, first, later):
        """Protect the earlier EV's last small charge against proportional clipping."""
        early, late = self.units[first], self.units[later]
        if (not self.rolling_service_reserve or self.charging_rule_decisions
                or not early.battery or not late.battery
                or early.deadline_seconds > _EV_PACING_MARGIN_SECONDS):
            return
        keys = (first, later)
        columns = [self.controls.get((key, 0, "CHARGE_EV")) for key in keys]
        if None in columns:
            return
        modes = [self.modes[key]["CHARGE_EV"] for key in keys]
        if any(m.min_kw <= 0 or m.forced_fraction is not None for m in modes):
            return
        # The later EV must be short even if it charged at full power until
        # departure. Never trade away an achievable second departure.
        last_packet = modes[0].min_kw * early.battery.charge_efficiency * self.dt / 3600
        peak_kw = max(modes[1].rating_kw, modes[1].current_max_kw)
        best_case = peak_kw * late.battery.charge_efficiency * late.deadline_seconds / 3600
        if self.ledger[first] > last_packet or self.ledger[later] <= best_case:
            return
        shared = [
            limit.current_kw for limit in self.limits
            if limit.direction == "import" and limit.scope == "phase"
            and all(limit.coefficients.get(key) == 1.0 for key in keys)
        ]
        if not shared:
            return
        # Equal relative margins maximise the common reduction both can
        # survive. Keep these bounds only if all other commitments still fit.
        ratio = min(shared) / sum(m.min_kw for m in modes)
        bounds = [self.model.bounds[col] for col in columns]
        if ratio <= 1 or any(ratio * m.min_kw > hi for m, (_, hi) in zip(modes, bounds)):
            return
        for col, mode, (lo, hi) in zip(columns, modes, bounds):
            self.model.bound(col, max(lo, ratio * mode.min_kw), hi)
        try:
            self.model.solve()
        except ReservationInfeasible:
            for col, old in zip(columns, bounds):
                self.model.bound(col, *old)
        else:
            self.notes += (f"{first}:{later}:shared_phase_charge_reserve",)

    def _protect_simultaneous_charge(self):
        """Avoid dropping a charger to zero after a small shared-phase derating."""
        if (self.dt != 900 or not self.rolling_service_reserve or self.charging_rule_decisions
                or self.declared_modes or len(self.coverage) != 2):
            return
        keys = sorted(self.coverage, key=lambda k: self.units[k].deadline_seconds)
        first, later = keys
        if (self.units[first].deadline_seconds == self.units[later].deadline_seconds
                or self.protected[first] < 1 - 1e-8
                or not 1e-8 < self.protected[later] < 1 - 1e-8):
            return
        shared = [
            limit.current_kw for limit in self.limits
            if limit.direction == "import" and limit.scope == "phase"
            and limit.coefficients == dict.fromkeys(keys, 1.0)
        ]
        if not shared or any(k in keys and mode != "CHARGE_EV" for k, _, mode in self.controls):
            return
        ports = [(key, 0, "CHARGE_EV") for key in keys]
        if any(port not in self.controls for port in ports):
            return
        modes = [self.modes[key]["CHARGE_EV"] for key in keys]
        if any(m.min_kw <= 0 or m.forced_fraction is not None for m in modes):
            return
        targets = [m.min_kw / (1 - _SHARED_EV_CLIPPING_FRACTION) for m in modes]
        cols = [self.controls[p] for p in ports]
        bounds = [self.model.bounds[c] for c in cols]
        if (sum(targets) > min(shared)
                or any(t > hi for t, (_, hi) in zip(targets, bounds))
                or all(lo >= t for t, (lo, _) in zip(targets, bounds))):
            return
        bits = [self.binary[p] for p in ports]
        # Both departure optima are already fixed. Keep a feasible certificate
        # before adding rows, including when a single charger is preferable.
        if (all(self.witness[b] > 0.5 for b in bits)
                and any(self.witness[c] < t for c, t in zip(cols, targets))):
            try:
                for c, t, (lo, hi) in zip(cols, targets, bounds):
                    self.model.bound(c, max(lo, t), hi)
                self.witness = self.model.solve()
            except ReservationInfeasible:
                return
            finally:
                for c, old in zip(cols, bounds):
                    self.model.bound(c, *old)
        # The extra margin is zero when either port is idle. No mode is forced.
        for i, (c, t) in enumerate(zip(cols, targets)):
            extra = t - modes[i].min_kw
            self.model.row({c: 1.0, bits[i]: -t, bits[1 - i]: -extra}, lo=-extra)
        self.notes += (f"{first}:{later}:simultaneous_charge_margin",)

    def _maximise_levels(self, fractions, groups):
        for col in fractions.values():
            self.model.bound(col, 1.0, 1.0)
        try:
            self.witness = self.model.solve()
            return dict.fromkeys(fractions, 1.0)
        except ReservationInfeasible:
            if not fractions:
                raise
        for col in fractions.values():
            self.model.bound(col, 0.0, 1.0)
        result = {}
        for cohort, fair in groups:
            if len(cohort) == 1:
                key = cohort[0]
                col = fractions[key]
                x = self.model.solve({col: -1.0})
                level = float(np.clip(x[col], 0.0, 1.0))
                if col in self.model.integer:
                    level = round(level)
                result[key] = level
                self.model.bound(col, level, level)
                if (fractions is self.coverage and level >= 1.0 - 1e-8
                        and len(fractions) == 2 and len(result) == 1):
                    later, = fractions.keys() - {key}
                    self._reserve_shared_charge(key, later)
                continue
            x = self.model.solve({fair: -1.0})
            self.model.bound(fair, max(0.0, x[fair] - 1e-9), 1.0)
            cost = {fractions[key]: -1.0 for key in cohort}
            x = self.model.solve(cost, known_feasible=x)
            self.model.row(dict.fromkeys(cost, 1.0), lo=sum(x[col] for col in cost) - 1e-9)
            for key in cohort:
                col = fractions[key]
                x = self.model.solve({col: -1.0}, known_feasible=x)
                level = float(np.clip(x[col], 0.0, 1.0))
                if col in self.model.integer:
                    level = round(level)
                result[key] = level
                self.model.bound(col, level, level)
        self.witness = x if self.model.verify(x) else self.model.solve()
        return result

    def _energy_at(self, unit, seconds):
        left = bisect_right(self.edges, seconds) - 1
        if seconds == self.edges[left]:
            return {self.energy[unit.key, left]: 1.0}
        # Between two boundaries the command is held constant. Apply the
        # same transfer-then-standing-loss convention as the full interval.
        duration = self.edges[left + 1] - self.edges[left]
        elapsed = seconds - self.edges[left]
        ratio = elapsed / duration
        keep = 1.0 - unit.battery.hourly_loss
        return {
            self.energy[unit.key, left]: (1.0 - ratio) * keep ** (elapsed / 3600),
            self.energy[unit.key, left + 1]: ratio * keep ** ((elapsed - duration) / 3600),
        }

    def _prioritise(self):
        eligible = {
            key: self.model.var()
            for key, unit in self.units.items()
            if self.departure_margin
            and unit.battery is not None
            and unit.target_kwh is not None
            and self.service_status.get(key) == "in_reservation"
        }
        paced = {
            key: self.model.var()
            for key, unit in self.units.items()
            if self.rolling_service_reserve
            and self.service_status.get(key) in {"rolling_ev_window", "in_reservation"}
            and unit.battery and unit.target_kwh is not None and self.ledger[key] > 0
        }
        pace_groups = self._fair_service_groups(paced)
        nominal_groups = self._fair_service_groups(self.coverage)
        buffer_groups = self._fair_service_groups(eligible)
        self.protected.update(self._maximise_levels(self.coverage, nominal_groups))
        if self.shared_ev_charge_margin:
            self._protect_simultaneous_charge()
        # Secure an hour's share by the next clock hour, or earlier if the
        # verified window ends. The actor can wait when later slots suffice.
        # Site/phase power, efficiency, taper and other protected commitments
        # already constrain this optimum; never force an unverified setpoint.
        for key, col in paced.items():
            unit = self.units[key]
            slack = max(self.dt, unit.deadline_seconds - max(_EV_PACING_MARGIN_SECONDS, self.departure_margin))
            at = min(self.next_hour, self.edges[-1], slack)
            # Deadline priorities already protect the contractual SOC floor. Pace
            # the connected EV toward its announced setpoint while it is below
            # that floor. This allows for the last command being curtailed.
            departure_goal = unit.requested_departure_kwh
            if departure_goal is None:
                departure_goal = unit.target_kwh
            deficit = max(0.0, departure_goal - unit.battery.energy_kwh)
            goal = unit.battery.energy_kwh + deficit * min(1.0, at / slack)
            row = self._energy_at(unit, at)
            row[col] = -goal
            self.model.row(row, lo=0.0)
            self.rolling_reserve[key] = {"at_seconds": at, "target_kwh": goal}
        if paced:
            levels = self._maximise_levels(paced, pace_groups)
            for key, level in levels.items():
                record = self.rolling_reserve[key]
                record["protected_kwh"] = level * record["target_kwh"]
        if not eligible:
            return
        # All real deadline protections are now fixed. Within that same set,
        # maximise the fraction of the protected departure energy already
        # present at D - margin. Zero early energy is always physically legal.
        for key, col in eligible.items():
            unit = self.units[key]
            target = min(unit.target_kwh, unit.battery.energy_kwh) + self.ledger[
                key
            ] * self.protected.get(key, 1.0)
            early = max(0.0, unit.deadline_seconds - self.departure_margin)
            row = self._energy_at(unit, early)
            row[col] = -target
            self.model.row(row, lo=0.0)
            self.early_reserve[key] = {"at_seconds": early, "target_kwh": target}
        levels = self._maximise_levels(eligible, buffer_groups)
        for key, level in levels.items():
            record = self.early_reserve[key]
            record["protected_kwh"] = record["target_kwh"] * level
            record["shortfall_at_margin_kwh"] = record["target_kwh"] * (1.0 - level)

    def _fix_mode(self, key, name):
        old = {}
        for other in self.modes[key]:
            bit = self.binary.get((key, 0, other))
            if bit is None:
                continue
            old[bit] = self.model.bounds[bit]
            value = float(other == name)
            self.model.bound(bit, value, value)
        return old

    def equipment_fraction_bounds(self, key, name):
        """V0's individual port limits, before any multi-device reconciliation."""
        mode = self.modes[key][name]
        if name in {"IDLE", "START"}:
            return (0.0, 0.0) if name == "IDLE" else (1.0, 1.0)
        unit = self.units[key]
        if not mode.available_now or mode.current_max_kw <= 0:
            return (1.0, 0.0)
        if unit.battery is None:
            local = unit.local_charge_max_kw if name == "CHARGE_EV" else None
            if local is None:
                return (1.0, 0.0)
            return mode.min_kw / mode.current_max_kw, local / mode.current_max_kw
        b = unit.battery
        upper_kw = mode.current_max_kw
        if mode.direction == 1:
            upper_kw = min(
                upper_kw, (b.capacity_kwh - b.energy_kwh) * 3600.0 / (self.dt * b.charge_efficiency)
            )
            if b.taper_rating_kw is not None:
                taper = 1.0 - (1.0 - b.taper_at_full) * max(
                    b.energy_kwh / b.capacity_kwh - b.taper_start_soc, 0.0
                ) / (1.0 - b.taper_start_soc)
                upper_kw = min(upper_kw, b.taper_rating_kw * taper)
        else:
            upper_kw = min(
                upper_kw,
                max(0.0, b.energy_kwh - b.discharge_reserve_kwh)
                * 3600.0
                * b.discharge_efficiency
                / self.dt,
            )
        lower = mode.min_kw / mode.current_max_kw
        upper = upper_kw / mode.current_max_kw
        if mode.forced_fraction is not None:
            lower, upper = max(lower, mode.forced_fraction), min(upper, mode.forced_fraction)
        return lower, upper

    def equipment_modes(self, key):
        allowed = []
        for name, mode in self.modes[key].items():
            if not mode.available_now:
                continue
            if name == "IDLE":
                allowed.append(name)
            elif (key, 0, name) in self.binary:
                lo, hi = self.equipment_fraction_bounds(key, name)
                if hi > 0 and lo <= hi:
                    allowed.append(name)
        return tuple(allowed)

    def admissible_modes(self, key):
        self.model.remaining_seconds()
        if key in self.mode_cache:
            return self.mode_cache[key]
        if key != self.group_order[len(self.fixed_modes)]:
            raise ValueError("Modes must follow the site decision order")
        known = self.declared_modes.get(key)
        if self.charging_rule_decisions is not None and key in self.charging_rule_decisions:
            known = self.charging_rule_decisions[key].mode
        if known is not None:
            self.mode_cache[key] = (known,)
            return self.mode_cache[key]
        allowed = []
        for name, mode in self.modes[key].items():
            if self.charging_rule_decisions is not None and name == "DISCHARGE_EV":
                continue
            if not mode.available_now or (name != "IDLE" and (key, 0, name) not in self.binary):
                continue
            old = self._fix_mode(key, name)
            try:
                if not self.model.verify(self.witness):
                    self.witness = self.model.solve()
                allowed.append(name)
                self.mode_witnesses[key, name] = self.witness
            except ReservationInfeasible:
                pass
            finally:
                for col, (lo, hi) in old.items():
                    self.model.bound(col, lo, hi)
        if not allowed:
            raise ReservationUnavailable(f"{key}: no independently verified feasible mode")
        self.mode_cache[key] = tuple(allowed)
        return self.mode_cache[key]

    def select_mode(self, key, mode):
        if key in self.fixed_modes or mode not in self.admissible_modes(key):
            raise ValueError(f"Invalid mode {key}:{mode}")
        self.fixed_modes[key] = mode
        self._fix_mode(key, mode)
        self.witness = self.mode_witnesses.get((key, mode), self.witness)
        if len(self.fixed_modes) == len(self.units):
            self._fix_witness()

    def _fix_witness(self):
        # Earliest programme completion uses its start index. A connected
        # unidirectional EV has monotone stored energy until departure, making
        # binary search on the completion boundary exact.
        completion_bounds = {}
        for key in sorted(self.coverage, key=lambda k: (self.units[k].deadline_seconds, k)):
            if self.protected[key] <= 1e-8:
                continue
            u = self.units[key]
            if u.programme_kw:
                costs = {bit: float(t) for (g, t), bit in self.starts.items() if g == key}
                self.witness = self.model.solve(costs)
                for (group, t), bit in self.starts.items():
                    if group != key:
                        continue
                    value = round(self.witness[bit])
                    self.model.bound(bit, value, value)
                    if value:
                        self.early[key] = (
                            self.edges[t] + len(u.programme_kw) * u.programme_step_seconds
                        )
            else:
                col, bounds = self._fix_earliest_energy(key)
                completion_bounds[col] = bounds
        # Each digit belongs to one equipment in one future interval.
        groups = []
        for t in range(1, self.n):
            for key in sorted(self.units):
                ranks = {}
                for name, mode in self.modes[key].items():
                    bit = self.binary.get((key, t, name))
                    if bit is not None:
                        ranks[bit] = 2 if mode.direction == -1 else 1
                if ranks:
                    groups.append(ranks)
        # The largest place value caps the numerical range. A two-mode port
        # consumes a base-2 digit, so long coupled EV/storage windows need
        # fewer integer solves without changing their lexicographic order.
        max_weight = 2_000_000 if self.model.try_relaxation else 3**7
        start = 0
        while start < len(groups):
            end = start + 1
            weight = 1
            while end < len(groups):
                radix = 1 + max(groups[end].values())
                if weight * radix > max_weight:
                    break
                weight *= radix
                end += 1
            costs = {}
            weight = 1
            for ranks in reversed(groups[start:end]):
                costs.update({bit: rank * weight for bit, rank in ranks.items()})
                weight *= 1 + max(ranks.values())
            if not self.model.verify(self.witness) or any(self.witness[j] > 0.5 for j in costs):
                self.witness = self.model.solve(costs, known_feasible=self.witness)
            for bit in costs:
                value = round(self.witness[bit])
                self.model.bound(bit, value, value)
            start = end
        if not self.model.verify(self.witness):
            self.witness = self.model.solve()
        # Earliest-completion restrictions select a discrete calendar. After
        # fixing that calendar, power can move within its whole service polytope.
        for col, (lo, hi) in completion_bounds.items():
            self.model.bound(col, lo, hi)
        # All discrete modes have now been fixed; the power pass is a true LP.
        self.model.relax_fixed_integers()
        # The sparse calendar determines all future modes. Interval indices
        # refer to the recorded physical boundaries; omitted modes are IDLE.
        self.calendar = tuple(
            (key, t, name)
            for (key, t, name), bit in self.binary.items()
            if t > 0 and self.witness[bit] > 0.5
        )

    def _shared_ev_bound(self, key):
        """Relax two unidirectional EVs on one phase to a slot-count test."""
        if self.dt != 900 or len(self.coverage) != 2:
            return None
        (other,) = self.coverage.keys() - {key}
        pair = (key, other)
        if any(self.edges[i + 1] - self.edges[i] != self.dt for i in range(self.n)):
            return None
        phase = next((
            limit for limit in self.limits
            if limit.direction == "import" and limit.scope == "phase"
            and limit.coefficients == dict.fromkeys(pair, 1.0)
        ), None)
        if phase is None:
            return None
        minimum, required = [], []
        for name in pair:
            unit = self.units[name]
            mode = self.modes[name].get("CHARGE_EV")
            if (not unit.battery or unit.target_kwh is None or unit.programme_kw
                    or mode is None or mode.direction != 1 or mode.min_kw <= 0
                    or mode.forced_fraction is not None or unit.battery.hourly_loss
                    or any(group == name and m != "CHARGE_EV" for group, _, m in self.controls)):
                return None
            minimum.append(mode.min_kw * self.dt / 3600)
            # Relax accumulated row tolerances before ruling out a prefix.
            energy = self.ledger[name] * self.protected[name]
            required.append((energy - 1e-5 * (self.n + 1)) / unit.battery.charge_efficiency)
        capacity = [
            max(0.0, phase.at(t, self.block_offset)) * self.dt / 3600 for t in self.edges[:-1]
        ]
        # Even if the other EV receives the whole phase after i, its
        # remaining protected energy must fit before i alongside this EV.
        def excluded(i):
            return _shared_charge_excluded(
                capacity[:i], *minimum, required[0], required[1] - sum(capacity[i:])
            )

        return excluded

    def _fix_earliest_energy(self, key):
        unit = self.units[key]
        target = unit.battery.energy_kwh + self.ledger[key] * self.protected[key]
        end = self.edges.index(unit.deadline_seconds)
        excluded = self._shared_ev_bound(key)

        def possible(idx):
            col = self.energy[key, idx]
            lo, hi = self.model.bounds[col]
            if target > hi + 1e-8:
                return False
            required = max(lo, min(target, hi))
            self.model.bound(col, required, hi)
            try:
                # The generic witness check allows 1e-6. A smaller real EV
                # deficit can still invalidate this earlier deadline when the
                # calendar is solved at the stricter MIP tolerance.
                if self.witness[col] < required - 1e-8 or not self.model.verify(self.witness):
                    if excluded is not None and excluded(idx):
                        return False
                    self.witness = self.model.solve()
                return True
            except ReservationInfeasible:
                return False
            finally:
                self.model.bound(col, lo, hi)

        can_discharge = any(
            group == key and self.modes[key][mode].direction < 0
            for group, _, mode in self.controls
        )
        if unit.battery.hourly_loss or can_discharge:
            first = next((t for t in range(1, end + 1) if possible(t)), None)
            if first is None:
                raise ReservationUnavailable("Earliest completion could not be verified")
        else:
            lo, hi = 1, end
            while lo < hi:
                mid = (lo + hi) // 2
                if possible(mid):
                    hi = mid
                else:
                    lo = mid + 1
            first = lo
        col = self.energy[key, first]
        lower, upper = self.model.bounds[col]
        self.model.bound(col, max(lower, min(upper, target)), upper)
        self.early[key] = self.edges[first]
        return col, (lower, upper)

    def remaining_margin_kw(self, key):
        """Site and tightest downstream import margins in the group's kW.

        Includes selected powers and fixed programme starts. Unknown limits
        have no numeric feature; they are represented by None in the policy.
        """
        full_site, downstream = [], []
        for limit in self.limits:
            factor = limit.coefficients.get(key, 0.0)
            if limit.direction != "import" or factor <= 0.0:
                continue
            used = 0.0
            for member, weight in limit.coefficients.items():
                mode = self.fixed_modes.get(member)
                unit = self.units[member]
                used += weight * unit.unconfirmed_import_kw
                if mode == "START" and unit.programme_kw:
                    used += weight * unit.programme_kw[0]
                elif mode and member in self.fixed_fractions:
                    profile = self.modes[member][mode]
                    used += (
                        weight
                        * profile.direction
                        * profile.current_max_kw
                        * self.fixed_fractions[member]
                    )
            bucket = (
                full_site
                if limit.scope == "site"
                or (
                    limit.scope is None
                    and set(limit.coefficients) == set(self.units)
                    and all(weight == 1 for weight in limit.coefficients.values())
                )
                else downstream
            )
            bucket.append((limit.current_kw - used) / factor)
        return min(full_site, default=None), min(downstream, default=None)

    def power_scale_kw(self, key, mode):
        return self.modes[key][mode].current_max_kw

    def fraction_bounds(self, key):
        self.model.remaining_seconds()
        if len(self.fixed_modes) != len(self.units):
            raise ValueError("Select every mode before constructing continuous parameters")
        if key in self.interval_cache:
            return self.interval_cache[key]
        mode = self.fixed_modes[key]
        if mode in {"START", "IDLE"}:
            value = float(mode == "START")
            return value, value
        power = self.controls[key, 0, mode]
        scale = self.power_scale_kw(key, mode)
        lower = float(self.model.solve({power: 1.0})[power]) / scale
        self.witness = self.model.solve({power: -1.0})
        upper = float(self.witness[power]) / scale
        if lower > upper + 1e-7:
            raise ReservationUnavailable("Inconsistent continuous domain")
        interval = float(np.clip(min(lower, upper), 0.0, 1.0)), float(np.clip(upper, 0.0, 1.0))
        if (interval[1] - interval[0]) * scale <= 1e-7:
            midpoint = sum(interval) / 2.0
            interval = midpoint, midpoint
        self.interval_cache[key] = interval
        return interval

    def select_fraction(self, key, fraction):
        if key in self.fixed_fractions:
            raise ValueError(f"Duplicate parameter for {key}")
        lo, hi = self.fraction_bounds(key)
        if not math.isfinite(fraction) or fraction < lo - 1e-8 or fraction > hi + 1e-8:
            raise ValueError(f"Fraction {fraction} outside the domain {lo, hi}")
        mode = self.fixed_modes[key]
        if mode not in {"IDLE", "START"}:
            col = self.controls[key, 0, mode]
            p = min(hi, max(lo, fraction)) * self.power_scale_kw(key, mode)
            self.model.bound(col, p, p)
        self.fixed_fractions[key] = fraction
        self.interval_cache.clear()
        if len(self.fixed_fractions) == len(self.units) and not self.model.verify(self.witness):
            self.witness = self.model.solve()
        self.model.remaining_seconds()

    @property
    def diagnostics(self):
        alert = self.forecast_alert
        alert_record = {"at_seconds": alert.at_seconds, "limit": alert.limit_key} if alert else None
        return {
            "reservation_notes": self.notes,
            "forecast_export_alert": alert_record
            if alert and alert.direction == "export"
            else None,
            "forecast_import_alert": alert_record
            if alert and alert.direction == "import"
            else None,
            "requested_service": dict(self.ledger),
            "protected_fractions": dict(self.protected),
            "departure_margin_seconds": self.departure_margin,
            "rolling_ev_reserve": self.rolling_reserve,
            "ev_early_reserve": self.early_reserve,
            "service_status": dict(self.service_status),
            "witness_calendar": self.calendar,
            "witness_setpoints_kw": tuple(
                (group, t, mode, float(self.witness[col]))
                for (group, t, mode), col in self.controls.items()
                if self.witness is not None and self.witness[col] > 1e-8
            ),
            "interval_boundaries_seconds": tuple(self.edges),
            "earliest_completion_seconds": dict(self.early),
            "solves": self.model.solves,
            "verified": self.witness is not None and self.model.verify(self.witness),
            "horizon_seconds": self.edges[-1],
        }

    def _certify_storage_request(self, commands):
        """Prove a single-interval storage request against the independent model.

        Without service objectives, a feasible requested point also witnesses
        feasibility before fixing the commands. Never infer feasibility from
        the energy calculation alone or change any bounds to obtain it.
        """
        model = self.model
        if (
            self.n != 1 or not self.units or commands.keys() != self.units.keys()
            or self.coverage or self.service_status or self.forecast_alert is not None
            or self.rolling_service_reserve or self.shared_ev_charge_margin
            or self.departure_margin or self.declared_modes or self.charging_rule_decisions
            or model.loaded or self.model_type is not LinearModel
        ):
            return False
        x = np.zeros(len(model.bounds))
        hours = self.dt / 3600.0
        for key, unit in self.units.items():
            battery = unit.battery
            if (battery is None or unit.deadline_seconds is not None or unit.target_kwh is not None
                    or unit.programme_kw or not self.modes[key].keys() <= {
                        "IDLE", "CHARGE_STATIONARY", "DISCHARGE_STATIONARY"
                    }):
                return False
            mode, signed_kw = commands[key]
            initial = self.energy[key, 0]
            x[initial] = model.bounds[initial][0]
            keep = (1.0 - battery.hourly_loss) ** hours
            after = keep * x[initial]
            if mode != "IDLE":
                slot = key, 0, mode
                if slot not in self.controls or not math.isfinite(signed_kw):
                    return False
                power = abs(signed_kw)
                x[self.binary[slot]] = 1.0
                x[self.controls[slot]] = power
                if mode == "CHARGE_STATIONARY":
                    after += keep * hours * battery.charge_efficiency * power
                else:
                    after -= keep * hours / battery.discharge_efficiency * power
            elif signed_kw != 0.0:
                return False
            x[self.energy[key, 1]] = after
        start = len(model.rows)
        try:
            self._constrain_request(commands)
            problem = model.storage_request_problem()
            if not problem.verify(x, strict=True):
                return False
            model.remaining_seconds()
            self.witness = x
            self._original_problem = problem
            self._certified_request = dict(commands)
            return True
        except ReservationUnavailable:
            return False
        finally:
            # A failed candidate must leave the *unconstrained* problem for
            # the ordinary feasibility solve and its conflict diagnostics.
            if self._certified_request is None:
                del model.rows[start:]
                del model.limits[start:]
                model.matrix = None

    def check_request(self, commands):
        """Check the exact first action with all future discrete choices still free.

        The model is private to this audit. Add equalities, preserving every
        existing bound, including the protected service and forced-mode rows.
        """
        if self._certified_request is not None:
            if commands != self._certified_request:
                raise ReservationUnavailable("Request changed after independent verification")
            self.model.remaining_seconds()
            return
        if commands.keys() != self.units.keys():
            raise ReservationUnavailable("Requested actions do not cover the site's equipment")
        self._constrain_request(commands)
        self.witness = self.model.solve()

    def _constrain_charging_dispatch(self, rule_decisions):
        """Fix the rule's current commands and leave only EV charging choices open."""
        commands = {}
        for key in self.units:
            if key in rule_decisions:
                decision = rule_decisions[key]
                mode = decision.mode
                power = (
                    decision.fraction * self.power_scale_kw(key, mode)
                    if (key, 0, mode) in self.controls else 0.0
                )
                commands[key] = mode, power
        for (key, _, mode), bit in self.binary.items():
            if key not in rule_decisions and mode == "DISCHARGE_EV":
                self.model.row({bit: 1.0}, 0.0, 0.0)
        self._constrain_request(commands)

    def _constrain_mode(self, key, mode):
        for candidate in self.modes[key]:
            bit = self.binary.get((key, 0, candidate))
            if bit is not None:
                selected = float(candidate == mode)
                self.model.row({bit: 1.0}, selected, selected)

    def _constrain_request(self, commands):
        for key, (mode, signed_kw) in commands.items():
            self._require_first_command(key, mode, abs(signed_kw))

    def _require_first_command(self, key, mode, power):
        if not math.isfinite(power):
            raise ReservationUnavailable(f"{key}: unknown requested power")
        if mode not in self.equipment_modes(key):
            raise ReservationInfeasible(f"{key}: requested mode is unavailable")
        self._constrain_mode(key, mode)
        col = self.controls.get((key, 0, mode))
        if col is not None:
            self.model.row({col: 1.0}, power, power)

    def reconcile(self, raw, *, fixed_group_ids=()):
        """Minimum altered modes, then minimum normalised power change (V0)."""
        if self.fixed_modes:
            raise ValueError("Reconciliation requires an empty site prefix")
        by_key = {decision.group_id: decision for decision in raw.decisions}
        if by_key.keys() != self.units.keys():
            raise ValueError("Missing or extraneous action groups in site proposal")
        # Equipment added after fixed-inventory training is operated by BAU.
        # Its command is an exogenous load in both optimisation stages.
        fixed = set(fixed_group_ids)
        if fixed - by_key.keys():
            raise ValueError("Unknown exogenous groups in site proposal")
        for key in fixed:
            proposal = by_key[key]
            power = proposal.fraction * self.power_scale_kw(key, proposal.mode) if proposal.mode in self.modes[key] else 0.0
            self._require_first_command(key, proposal.mode, power)
        change_cost = {}
        distance = {}
        for key, proposal in by_key.items():
            if proposal.mode == "IDLE":
                change_cost.update(
                    {bit: 1.0 for (g, t, _), bit in self.binary.items() if g == key and t == 0}
                )
            elif (key, 0, proposal.mode) in self.binary:
                change_cost[self.binary[key, 0, proposal.mode]] = -1.0
            dev = self.deviation[key]
            command = {}
            for name, m in self.modes[key].items():
                col = self.controls.get((key, 0, name))
                if col is not None:
                    command[col] = m.direction / m.rating_kw
                if name == "START" and (key, 0, name) in self.binary:
                    command[self.binary[key, 0, name]] = 1.0
            m = self.modes[key].get(proposal.mode)
            target = (
                proposal.fraction * m.direction * m.current_max_kw / m.rating_kw
                if m and m.direction and m.rating_kw > 0
                else float(proposal.mode == "START")
            )
            self.model.row({**command, dev: -1.0}, hi=target)
            self.model.row({**command, dev: 1.0}, lo=target)
            distance[dev] = 1.0
        x = self.model.solve(change_cost)
        optimum = round(sum(x[j] * v for j, v in change_cost.items()))
        self.model.row(change_cost, lo=optimum, hi=optimum)
        x = self.model.solve(distance)
        self.model.row(distance, hi=sum(x[col] for col in distance) + 1e-9)
        decisions = []
        for key in sorted(self.units):
            # Resolve equivalent repairs by operational key and mode order.
            candidates = self.modes[key]
            ranking = {
                self.binary[key, 0, n]: rank
                for rank, n in enumerate(candidates, 1)
                if (key, 0, n) in self.binary
            }
            x = self.model.solve(ranking)
            name = next(
                (
                    n
                    for n in candidates
                    if (key, 0, n) in self.binary and x[self.binary[key, 0, n]] > 0.5
                ),
                "IDLE",
            )
            self._fix_mode(key, name)
            self.fixed_modes[key] = name
            if name in {"IDLE", "START"}:
                fraction = float(name == "START")
            else:
                col = self.controls[key, 0, name]
                x = self.model.solve({col: 1.0})
                fraction = float(x[col]) / self.power_scale_kw(key, name)
                self.model.bound(col, x[col], x[col])
            old = by_key[key]
            # mode_index is the actor's categorical vocabulary index. A
            # reconciled bundle is an applied command, never a PPO sample.
            decisions.append(
                replace(
                    old,
                    mode=name,
                    fraction=fraction,
                    mode_index=old.mode_index if old.mode == name else _mode_index(name),
                )
            )
        self.witness = self.model.solve()
        self.model.remaining_seconds()
        return replace(raw, decisions=tuple(decisions))
