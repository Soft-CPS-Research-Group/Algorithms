"""Departure outcomes for sessions touching the scored week, followed for one extra day."""

import math

import numpy as np
from citylearn.internal import ev_departure_audit


def is_departure(audit, schedule, step):
    """Mirror SoftCPS 2.2.0's scheduled departure and legacy countdown boundaries."""
    states = schedule.electric_vehicle_charger_state
    read = audit._safe_sequence_value
    countdowns = getattr(schedule, "electric_vehicle_departure_time", None)
    countdown = audit._to_scalar(read(countdowns, step), np.nan)
    due = math.isfinite(countdown) and 0 <= countdown <= 1 + audit.EV_DEPARTURE_EPS
    if step + 1 == len(states):
        return due
    if states[step + 1] != 1:
        return True
    sessions = getattr(schedule, "electric_vehicle_session_id", None)
    sid, following = (audit._normal_ev_id(read(sessions, t)) for t in (step, step + 1))
    if sid is not None and following is not None and sid != following:
        return True
    vehicles = getattr(schedule, "electric_vehicle_id", None)
    ev, successor = (audit._normal_ev_id(read(vehicles, t)) for t in (step, step + 1))
    if ev is not None and successor is not None and ev != successor:
        return True
    later = audit._to_scalar(read(countdowns, step + 1), np.nan)
    return (
        sid is None
        and following is None
        and due
        and math.isfinite(later)
        and later > countdown + audit.EV_DEPARTURE_EPS
    )


def session_key(row):
    return row["site"], row["charger"], row["arrival_step"], row["session"], row["vehicle"]


def delivery_totals(sessions):
    return {
        field: math.fsum(row[field] for row in sessions)
        for field in ("requested_kwh", "net_delivery_kwh", "deficit_kwh")
    }


class WeeklyEVService:
    def __init__(self):
        self.open = {}
        self.sessions = []
        self.counts = ev_departure_audit.empty_counts()
        self.boundary_soc = {}

    def begin(self, env):
        self.start = env.time_step
        # Capture physical energy before the first scored decision. An EV can
        # already have received hours of BAU charge since its scheduled arrival.
        for building in env.buildings:
            for charger in getattr(building, "electric_vehicle_chargers", ()):
                ev = charger.connected_electric_vehicle
                battery = getattr(ev, "battery", None)
                scalar = env._kpi_service._to_scalar
                capacity = scalar(getattr(battery, "capacity", None), np.nan)
                if 0 < capacity < math.inf:
                    soc = scalar(getattr(battery, "energy_init", None), np.nan) / capacity
                    if 0 <= soc <= 1:
                        self.boundary_soc[building.name, charger.charger_id] = (ev, float(soc))

    def record(self, env, step, *, enrol):
        for building in env.buildings:
            for charger in getattr(building, "electric_vehicle_chargers", ()):
                port = (building.name, charger.charger_id)
                schedule = charger.charger_simulation
                states = schedule.electric_vehicle_charger_state
                if states[step] != 1 or (not enrol and port not in self.open):
                    continue
                audit = env._kpi_service
                read = audit._safe_sequence_value
                ev = read(charger.past_connected_evs, step)
                battery = getattr(ev, "battery", None)
                if port not in self.open:
                    arrival = ev_departure_audit.connected_start(
                        audit, charger, schedule, ev, states, step
                    )
                    boundary = self.boundary_soc.get(port)
                    if step == self.start and boundary is not None and boundary[0] is ev:
                        initial = boundary[1]
                    elif arrival < self.start:
                        initial = None
                    else:
                        initial = getattr(charger, "_topology_connection_soc", {}).get(arrival)
                        if initial is None:
                            initial = ev_departure_audit.arrival_soc(
                                audit, schedule, battery, states, arrival
                            )
                    row = {
                        "site": building.name,
                        "charger": charger.charger_id,
                        "session": audit._normal_ev_id(
                            read(getattr(schedule, "electric_vehicle_session_id", None), step)
                        ),
                        "vehicle": audit._normal_ev_id(
                            read(getattr(schedule, "electric_vehicle_id", None), step)
                        ),
                        "arrival_step": arrival,
                        "observed_start_step": step,
                        "initial_soc": float(initial)
                        if initial is not None and 0 <= initial <= 1
                        else None,
                        "departure_step": None,
                    }
                    self.open[port] = row
                    self.sessions.append(row)
                row = self.open[port]
                target = audit._normalize_soc_target(
                    read(schedule.electric_vehicle_required_soc_departure, step)
                )
                row["target_soc"] = target
                if not is_departure(audit, schedule, step):
                    continue
                del self.open[port]
                row["departure_step"] = step
                counts = ev_departure_audit.empty_counts()
                ev_departure_audit.record_departure(
                    audit, counts, building, charger, schedule, ev, states, step, target
                )
                self.counts.update(counts)
                row["minimum_feasible"] = (
                    True
                    if counts["min_acceptable_feasible_count"]
                    else False
                    if counts["min_acceptable_infeasible_count"]
                    else None
                )
                row["minimum_met"] = (
                    bool(counts["min_acceptable_service_met_count"])
                    if counts["service_observed_count"]
                    else None
                )
                actual = audit._to_scalar(read(getattr(battery, "soc", None), step), np.nan)
                capacity = audit._to_scalar(getattr(battery, "capacity", None), np.nan)
                if target is None or not 0 <= actual <= 1 or not 0 < capacity < math.inf:
                    continue
                row["departure_soc"] = actual
                row["capacity_kwh"] = capacity
                row["deficit_kwh"] = capacity * max(target - actual, 0.0)
                initial = row["initial_soc"]
                if initial is not None:
                    row["requested_kwh"] = capacity * max(target - initial, 0.0)
                    row["net_delivery_kwh"] = capacity * (actual - initial)
                first = row["observed_start_step"]
                tariffs = getattr(getattr(building, "pricing", None), "electricity_pricing", None)
                if tariffs is not None:
                    prices = tariffs[first : step + 1]
                    if len(prices) == step - first + 1 and np.isfinite(prices).all():
                        row["mean_grid_price_eur_per_kwh"] = float(np.mean(prices, dtype=float))
                        row["deficit_cost_eur"] = (
                            row["deficit_kwh"] * row["mean_grid_price_eur_per_kwh"]
                        )

    def summary(self):
        departed = [row for row in self.sessions if row["departure_step"] is not None]
        observed = [row for row in departed if "requested_kwh" in row]
        positive = [row for row in observed if row["requested_kwh"] > 0]
        priced = [row["deficit_cost_eur"] for row in departed if "deficit_cost_eur" in row]
        return {
            "session_count": len(self.sessions),
            "pending_count": len(self.open),
            **ev_departure_audit.metrics(self.counts),
            "positive_request_completed_count": len(positive),
            "at_or_above_target_start_count": len(observed) - len(positive),
            "missing_delivery_evidence_count": len(departed) - len(observed),
            **delivery_totals(positive),
            "deficit_cost_eur_observed_count": len(priced),
            "deficit_cost_eur": math.fsum(priced) if len(priced) == len(departed) else None,
        }


def paired_ev_service(sessions, reference):
    """Report energy and service on the same eligible, observed, completed identities."""

    def index(rows):
        result = {session_key(row): row for row in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate session in weekly EV comparison")
        return result

    current, bau = index(sessions), index(reference)
    if current.keys() != bau.keys():
        raise ValueError("The EV service cohort differs from the paired BAU week")
    pairs = []
    confirmed = []
    priced = []
    for key, row in current.items():
        other = bau[key]
        if (row["departure_step"], row["target_soc"]) != (
            other["departure_step"],
            other["target_soc"],
        ):
            raise ValueError("EV departure or request differs from the paired BAU week")
        if row.get("requested_kwh", 0) > 0 and other.get("requested_kwh", 0) > 0:
            pairs.append((row, other))
        if "deficit_cost_eur" in row and "deficit_cost_eur" in other:
            priced.append((row, other))
        if all(
            r.get("minimum_feasible") is True and r.get("minimum_met") is not None
            for r in (row, other)
        ):
            confirmed.append((row, other))
    result = {
        "enrolled_count": len(current),
        "matched_positive_request_count": len(pairs),
        "excluded_delivery_count": len(current) - len(pairs),
        "matched_priced_departure_count": len(priced),
        "matched_feasible_observed_count": len(confirmed),
        "excluded_minimum_service_count": len(current) - len(confirmed),
    }
    for i, name in enumerate(("controller", "bau")):
        result[name] = delivery_totals([pair[i] for pair in pairs])
        result[name]["minimum_service_met_count"] = sum(
            pair[i]["minimum_met"] for pair in confirmed
        )
        result[name]["minimum_service_met_ratio"] = (
            result[name]["minimum_service_met_count"] / len(confirmed) if confirmed else None
        )
        result[name]["deficit_cost_eur_on_matched_departures"] = math.fsum(
            pair[i]["deficit_cost_eur"] for pair in priced
        )
    return result
