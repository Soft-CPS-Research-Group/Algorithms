"""Authorised post-action physical evidence for the SoftCPS adapter.

No values collected here enter observations. Unknowns are omitted so a strict
reward cannot turn a skipped, corrupted or uninstrumented outcome into zero.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

_MISSING = object()


@dataclass(frozen=True)
class _PendingEVService:
    due_step: int
    requested_kwh: float
    protected_kwh: float


def merge_reward_evidence(reported, measured):
    """Keep published interval facts; overlapping physical measurements must agree."""
    if not isinstance(reported, Mapping) or not isinstance(measured, Mapping):
        raise ValueError("Expected mappings of physical reward terms")
    combined = dict(reported)
    for key, value in measured.items():
        if value is None:
            continue
        if combined.get(key) is None:
            combined[key] = value
        elif not math.isclose(float(combined[key]), float(value), rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"Native and replayed reward evidence disagree for {key}")
    return combined


def _settlement_rows(env, step):
    history = getattr(env, "_community_market_settlement_history", None)
    return history[step] if history and step < len(history) else ()


def _settled_cost(env, step):
    rows = _settlement_rows(env, step)
    if not rows or any(row.get("settled_cost_eur") is None for row in rows):
        return None
    return math.fsum(row["settled_cost_eur"] for row in rows)


def _demand_response(env, step):
    service = getattr(env, "_demand_response_service", None)
    if service is None:
        return None
    if not service.enabled:
        return 0.0
    # Settlement runs on the action interval before the simulator increments t.
    row = service._settlement_by_time_step.get(step)
    if row is not None:
        if (
            row.get("baseline_valid") is not True
            or row.get("penalty_eur") is None
            or row.get("revenue_eur") is None
        ):
            return None
        return float(row["penalty_eur"]) - float(row["revenue_eur"])
    absolute_step = env.episode_tracker.episode_start_time_step + step
    if any(r.start_time_step <= absolute_step <= r.end_time_step for r in service.requests):
        return None
    return 0.0


def _interval_buildings(env, step):
    """Device lists on env.buildings already describe the following interval."""
    if getattr(env, "topology_mode", None) == "static":
        return env.buildings
    topology = getattr(env, "_topology_service", None)
    if topology is None:
        return None
    members = topology.active_member_ids_at(step)
    if any(site not in topology.member_pool for site in members):
        return None
    return [topology.member_pool[site] for site in members]


def _stationary_throughput(env, step):
    buildings = _interval_buildings(env, step)
    if buildings is None:
        return None
    throughput = 0.0
    for building in buildings:
        if env.topology_mode == "dynamic":
            battery = env._topology_service.active_storage_at(step, building.name)
        else:
            if not hasattr(building, "electrical_storage"):
                return None
            battery = building.electrical_storage
        if battery is None:
            continue
        capacity = getattr(battery, "capacity", None)
        if capacity is None or not math.isfinite(capacity) or capacity < 0:
            return None
        if capacity == 0:
            continue
        for field in ("gross_energy_charge", "gross_energy_discharge"):
            series = getattr(battery, field, None)
            if series is None or step >= len(series):
                return None
            value = series[step]
            if value is None or not math.isfinite(value) or value < 0:
                return None
            throughput += float(value)
    return throughput


def _interval_value(owner, field, step, default=None):
    history = getattr(owner, field, None)
    return history[step] if history is not None and 0 <= step < len(history) else default


def _identifier(audit, schedule, field, step):
    value = _interval_value(schedule, field, step)
    return audit._normal_ev_id(value) if value is not None else None


def _service_due_step(step, countdown):
    if countdown is not None and math.isfinite(countdown) and countdown >= 0:
        return step + max(0, math.ceil(countdown - 1e-6) - 1)


def _service_identity(session, due_step, target):
    if session is not None:
        return session
    if due_step is not None and target is not None and math.isfinite(target) and 0 <= target <= 1:
        return due_step, round(target, 6)


def _connected_service(audit, port, step):
    schedule = port.charger_simulation
    session = _identifier(audit, schedule, "electric_vehicle_session_id", step)
    if session is not None:
        return session
    countdown = _interval_value(schedule, "electric_vehicle_departure_time", step)
    raw_target = _interval_value(schedule, "electric_vehicle_required_soc_departure", step)
    target = audit._normalize_soc_target(raw_target) if raw_target is not None else None
    return _service_identity(None, _service_due_step(step, countdown), target)


def _scheduled_departure(audit, schedule, step, countdown, session_id, ev_id):
    """Use the native session boundary and a legacy countdown reset when identifiable."""
    states = schedule.electric_vehicle_charger_state
    epsilon = getattr(audit, "EV_DEPARTURE_EPS", 1e-6)
    if step + 1 == len(states):
        return math.isfinite(countdown) and 0 <= countdown <= 1 + epsilon
    next_state = states[step + 1]
    if next_state is None or not math.isfinite(next_state):
        return None
    if next_state != 1:
        return True
    next_sid = _identifier(audit, schedule, "electric_vehicle_session_id", step + 1)
    next_ev = _identifier(audit, schedule, "electric_vehicle_id", step + 1)
    sessions_known = session_id is not None and next_sid is not None
    vehicles_known = ev_id is not None and next_ev is not None
    if not (sessions_known or vehicles_known):
        return None
    if (sessions_known and session_id != next_sid) or (vehicles_known and ev_id != next_ev):
        return True
    if session_id is None and next_sid is None and 0 <= countdown <= 1 + epsilon:
        remaining = _interval_value(schedule, "electric_vehicle_departure_time", step + 1)
        if remaining is None or not math.isfinite(remaining):
            return None
        return remaining > countdown + epsilon
    return False


def _fixed_service(env, step):
    audit = getattr(env, "_kpi_service", None)
    if audit is None or not hasattr(audit, "_service_energy"):
        return None
    buildings = _interval_buildings(env, step)
    if buildings is None:
        return None
    deficits = []
    for building in buildings:
        # The native audit selects completed active rows and converts durations.
        # Columns are cooling, heating, DHW and base load; no EV or battery load.
        expected, served = audit._service_energy(building, step, step)
        if expected.shape != (1, 4) or served.shape != expected.shape:
            return None
        if not np.isfinite(expected).all() or not np.isfinite(served).all():
            return None
        if (expected < 0).any() or (served < 0).any():
            return None
        deficits.append(float(np.maximum(expected - served, 0.0).sum()))
    return math.fsum(deficits)


class SoftCPSRewardFeedback:
    """Resolve one-step simulator ledger increments, resetting at each episode."""

    def __init__(self, *, measure_ev_excess=False, measure_terminal_stock=False):
        self.measure_terminal_stock = measure_terminal_stock
        self.measure_ev_excess = measure_ev_excess
        self._programmes = {}
        self._resolved_programmes = set()
        self._ev_recognised = {}
        self._ev_pending = {}
        self._closed_ev_pending = set()
        self._previous_step = None
        self._previous_terms = {}

    def transition_info(self, env, step, info):
        reported = info.get("thesis_reward_terms", {})
        measured = self(env, step, calendar_truncation=info.get("algorithms_calendar_truncation", False))
        result = {"thesis_reward_terms": merge_reward_evidence(reported, measured)}
        rows = _settlement_rows(env, step)
        if rows and all(
            row.get("building") is not None
            and all(row.get(key) is not None for key in ("settled_cost_eur", "grid_import_kwh", "grid_export_kwh"))
            for row in rows
        ):
            settled = {
                str(row["building"]): {
                    key: float(row[key]) for key in ("settled_cost_eur", "grid_import_kwh", "grid_export_kwh")
                }
                for row in rows
            }
            if len(settled) != len(rows):
                raise ValueError("Duplicate members in interval market settlement")
            result["thesis_market_settlement"] = settled
        return result

    def __call__(self, env, step, *, calendar_truncation=False):
        if int(env.time_step) != step + 1:
            raise ValueError("Operating reward needs the just-completed simulator step")
        if step != 0 and self._previous_step == step:
            return self._previous_terms.copy()
        if step == 0:
            self._programmes.clear()
            self._resolved_programmes.clear()
            self._ev_recognised.clear()
            self._ev_pending.clear()
            self._closed_ev_pending.clear()
        elif self._previous_step != step - 1:
            raise ValueError("Operating reward missed a physical transition")

        evidence = {
            "energy_cost_eur": _settled_cost(env, step),
            "dr_cost_eur": _demand_response(env, step),
            "fixed_deficit_kwh": _fixed_service(env, step),
            "programme_deficit_kwh": self._programme_deficit(env, step),
            "stationary_throughput_kwh": _stationary_throughput(env, step),
        }
        if self.measure_terminal_stock:
            evidence["stationary_terminal_deficit_kwh"] = (
                0.0 if calendar_truncation else self._terminal_stock_deficit(env, step)
            )
        evidence.update(self._ev_deficits(env, step))
        terms = {name: value for name, value in evidence.items() if value is not None}
        self._previous_step, self._previous_terms = step, terms
        return terms.copy()

    @staticmethod
    def _terminal_stock_deficit(env, step):
        """Stored kWh needed to restore initial inventory in a static, finite episode."""
        if getattr(env, "topology_mode", None) != "static":
            return None
        if not env.terminated and not env.truncated:
            return 0.0
        missing = []
        for building in env.buildings:
            battery = building.electrical_storage
            if battery is None or battery.nominal_power == 0:
                continue
            initial = float(battery.initial_soc) * float(battery.capacity)
            final = float(battery.soc[step]) * float(battery.capacity)
            if not (math.isfinite(initial) and math.isfinite(final)):
                return None
            missing.append(max(0.0, initial - final))
        return math.fsum(missing)

    def _ev_deficits(self, env, step):
        """Charge each protected kWh once, including at a recorded departure.

        A positive shortfall after granting all remaining intervals at the
        charger's absolute rating and perfect efficiency is already physically
        unavoidable. A missing forecast or tighter forecast headroom cannot
        create such a certificate. At departure the measured battery state
        resolves the remaining shortfall and the separate tolerance band.
        """
        audit = getattr(env, "_kpi_service", None)
        buildings = _interval_buildings(env, step)
        if buildings is None or audit is None:
            return {}
        due, tolerance_band, excess = 0.0, 0.0, 0.0
        recognised = self._ev_recognised.copy()
        pending = self._ev_pending.copy()
        closed = self._closed_ev_pending.copy()
        dynamic = env.topology_mode == "dynamic"
        if dynamic:
            topology = env._topology_service
            vehicle_ids = set(topology.active_ev_ids_at(step))
            actual_sessions = set()
            for site in buildings:
                for port in topology.active_chargers_at(step, site.name).values():
                    car = _interval_value(port, "past_connected_evs", step)
                    if car is not None:
                        session = _connected_service(audit, port, step)
                        if session is not None:
                            actual_sessions.add((car.name, session))
            next_vehicle_ids = set(topology.active_ev_ids_at(step + 1))
            next_ports = {
                (site, name): port
                for site in topology.active_member_ids_at(step + 1)
                for name, port in topology.active_chargers_at(step + 1, site).items()
            }
        else:
            next_ports = {
                (site.name, port.charger_id): port
                for site in buildings for port in site.electric_vehicle_chargers
            }
            # A fixed inventory also permits a transfer. Any installed
            # connector gives an optimistic bound until the next action.
            static_ratings = [getattr(port, "max_charging_power", None) for port in next_ports.values()]
            static_maximum = (
                max(static_ratings, default=0.0)
                if all(p is not None and math.isfinite(p) and p >= 0 for p in static_ratings)
                else None
            )
        next_connections = {}
        for port in next_ports.values():
            occupant = getattr(port, "connected_electric_vehicle", None)
            if occupant is not None:
                vehicle = getattr(occupant, "name", None) or _identifier(
                    audit, port.charger_simulation, "electric_vehicle_id", step + 1,
                )
                if vehicle in next_connections:
                    return {}  # Contradictory physical connections cannot certify a handover.
                next_connections[vehicle] = port
        for building in buildings:
            chargers = (
                topology.active_chargers_at(step, building.name).values()
                if dynamic
                else building.electric_vehicle_chargers
            )
            for charger in chargers:
                schedule = getattr(charger, "charger_simulation", None)
                state = _interval_value(schedule, "electric_vehicle_charger_state", step)
                ev = _interval_value(charger, "past_connected_evs", step, _MISSING)
                current_ev = _identifier(audit, schedule, "electric_vehicle_id", step)
                if state is None or not math.isfinite(state):
                    if ev is None and current_ev is None:
                        continue  # The executed port was empty, without an outstanding request.
                    return {}
                if state != 1:
                    continue
                sid = _identifier(audit, schedule, "electric_vehicle_session_id", step)
                if dynamic and ev is None and current_ev is not None:
                    # A cloned connector repeats its source schedule even when
                    # the runtime connects the same session only on the source.
                    actual_key = current_ev, _connected_service(audit, charger, step)
                    if current_ev not in vehicle_ids or actual_key in actual_sessions:
                        continue
                raw_target = _interval_value(
                    schedule, "electric_vehicle_required_soc_departure", step
                )
                target = audit._normalize_soc_target(raw_target) if raw_target is not None else None
                if (
                    ev is _MISSING
                    or ev is None
                    or target is None
                    or (sid is None and current_ev is None)
                ):
                    return {}
                battery = getattr(ev, "battery", None)
                reading = _interval_value(battery, "soc", step)
                capacity = getattr(battery, "capacity", None)
                if reading is None or capacity is None:
                    return {}
                soc = float(reading)
                capacity = float(capacity)
                if (
                    not math.isfinite(soc)
                    or not 0.0 <= soc <= 1.0
                    or not capacity > 0.0
                    or not math.isfinite(capacity)
                ):
                    return {}
                if self.measure_ev_excess:
                    # The AC charger reading includes losses. The battery terminal
                    # ledger measures energy actually accepted in this interval.
                    charge = _interval_value(battery, "gross_energy_charge", step)
                    efficiency = getattr(battery, "one_way_efficiency", None)
                    if efficiency is None:
                        efficiency = getattr(battery, "round_trip_efficiency", None)
                    if charge is None or efficiency is None or not 0 < efficiency <= 1:
                        return {}
                    accepted_kwh = float(charge) * float(efficiency)
                    if not math.isfinite(accepted_kwh) or accepted_kwh < 0:
                        return {}
                    excess += min(accepted_kwh, max(0.0, (soc - target) * capacity))
                requested_kwh = max(target - soc, 0.0) * capacity
                accepted = max(target - audit._ev_departure_service_tolerance(), 0.0)
                protected_kwh = max(accepted - soc, 0.0) * capacity
                # Current and next connection identities are both physically
                # known after env.step; a truncated episode is not a departure.
                remaining_steps = _interval_value(schedule, "electric_vehicle_departure_time", step)
                countdown = float(remaining_steps) if remaining_steps is not None else math.nan
                departing = _scheduled_departure(audit, schedule, step, countdown, sid, current_ev)
                due_step = _service_due_step(step, countdown)
                vehicle = getattr(ev, "name", None) or current_ev
                identity = _service_identity(sid, due_step, target)
                if vehicle is None or identity is None:
                    return {}
                key = (vehicle, identity)
                if key in closed:
                    continue
                pending.pop(key, None)  # The same service is observable again.
                successor = next_connections.get(vehicle)
                changed_port = successor is not None and successor is not charger
                retired = dynamic and (
                    next_ports.get((building.name, charger.charger_id)) is not charger
                    or vehicle not in next_vehicle_ids
                )
                if changed_port:
                    successor_identity = _connected_service(audit, successor, step + 1)
                    if successor_identity is None:
                        return {}
                    departing = successor_identity != identity
                if retired and (not changed_port or departing):
                    if requested_kwh > 0 and (departing is not True or due_step is not None and due_step > step):
                        if due_step is None:
                            return {}
                        # Removing a connector alone cannot settle its service.
                        pending[key] = _PendingEVService(due_step, requested_kwh, protected_kwh)
                        continue
                    departing = True
                if departing is None:
                    return {}
                previous = recognised.get(key, 0.0)
                if departing:
                    irrevocable = protected_kwh
                    tolerance_band += requested_kwh - protected_kwh
                    recognised.pop(key, None)
                elif countdown == -1:
                    # SoftCPS marks an unannounced departure with -1. No additional
                    # shortfall is provable while this identified service continues.
                    # Metered charging above target was already accounted for above.
                    continue
                else:
                    # Future connectors can change; only use a physical upper bound
                    # on what this vehicle could receive by its deadline.
                    maximum = getattr(ev.battery, "nominal_power", None)
                    if not dynamic and static_maximum is not None:
                        maximum = min(maximum, static_maximum) if maximum is not None else static_maximum
                    if maximum is None:
                        return {}
                    rating = float(maximum)
                    if (
                        not math.isfinite(rating)
                        or rating < 0
                        or not math.isfinite(countdown)
                        or countdown < 1
                    ):
                        return {}
                    optimistic_kwh = (
                        (countdown - 1.0) * float(env.seconds_per_time_step) / 3600.0 * rating
                    )
                    irrevocable = max(0.0, protected_kwh - optimistic_kwh)
                    recognised[key] = max(previous, irrevocable)
                due += max(0.0, irrevocable - previous)
        for key, service in tuple(pending.items()):
            if step >= service.due_step:
                due += max(0.0, service.protected_kwh - recognised.pop(key, 0.0))
                tolerance_band += service.requested_kwh - service.protected_kwh
                del pending[key]
                closed.add(key)
        self._ev_pending = pending
        self._closed_ev_pending = closed
        self._ev_recognised = recognised
        terms = {"ev_deficit_kwh": due, "ev_tolerance_kwh": tolerance_band}
        if self.measure_ev_excess:
            terms["ev_excess_kwh"] = excess
        return terms

    def _programme_deficit(self, env, step=None):
        dynamic = getattr(env, "topology_mode", None) == "dynamic"
        if step is None and dynamic:
            step = env.time_step - 1
        buildings = _interval_buildings(env, step)
        if buildings is None:
            return None
        missing = 0.0
        for building in buildings:
            appliances = (
                env._topology_service.active_deferrable_appliances_at(step, building.name).values()
                if dynamic
                else building.deferrable_appliances
            )
            for appliance in appliances:
                ledger = getattr(appliance, "_service_ledger", None)
                if ledger is None or ledger.last_step is None:
                    return None
                if (
                    dynamic
                    and ledger.last_step != env.episode_tracker.episode_start_time_step + step
                ):
                    return None
                # Index only once per episode. In operation look at last-start,
                # deadline and just-finished intervals, never scan an annual
                # calendar in full for each high-frequency control decision.
                if appliance not in self._programmes:
                    calendar = appliance.deferrable_appliance_simulation.flexibility_schedule
                    by_step = defaultdict(set)
                    by_id = {}
                    for cycle in calendar:
                        cid = cycle["cycle_id"]
                        by_id[cid] = cycle
                        by_step[int(cycle["latest_start_time_step"])].add(cid)
                        by_step[int(cycle["deadline_time_step"])].add(cid)
                    self._programmes[appliance] = by_step, by_id, set(), set()
                by_step, by_id, known_finished, charged = self._programmes[appliance]
                finished = ledger.finished - known_finished
                known_finished.update(finished)
                due = by_step.get(ledger.last_step, set()).union(finished) - charged
                if ledger.exit_step is not None:
                    # Only inspect all requests on this instance's exit. The
                    # native ledger excludes unoffered and previously settled
                    # cycles and gives an explicit final deficit on cancellation.
                    due = set(by_id) - charged
                for row in ledger.records([by_id[cid] for cid in due]):
                    if row["included"] and row["state"] in {"missed", "cancelled"}:
                        cid = row["cycle_id"]
                        key = (building.name, appliance.name, cid) if dynamic else (appliance, cid)
                        if key not in self._resolved_programmes:
                            value = row.get("final_unserved_energy_kwh")
                            if value is None or not math.isfinite(value) or value < 0:
                                return None
                            missing += float(value)
                            self._resolved_programmes.add(key)
                        charged.add(cid)
        return missing
