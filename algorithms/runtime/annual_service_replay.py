"""Reconcile a site's annual service minimum with measured SoftCPS execution."""

import math
from numbers import Real

from algorithms.runtime.action_audit import TOLERANCE_KW
from algorithms.runtime.weekly_ev_service import is_departure

# Absolute energy reconciliation tolerance, also used by the weekly replay audit.
ENERGY_TOLERANCE_KWH = 1e-4


def finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


class AnnualServiceReplay:
    def __init__(self, problem, censored, running, resolved, chargers):
        self.horizon = problem.horizon
        self.service = problem.electrical_services[0]
        self.chargers = set(chargers)
        vehicles = problem.metadata["ev_identity_by_session"]
        self.departures = {
            (s.action_name.removeprefix("electric_vehicle_storage_"), s.end_time_step): (
                vehicles[s.session_id],
                s.start_time_step,
                s.required_final_energy_kwh,
                s.capacity_kwh,
            )
            for s in problem.ev_sessions
            if s.session_id not in censored
        }
        self.programmes = {
            c.cycle_id: math.fsum(c.load_profile_kwh)
            for c in problem.deferrable_cycles
            if c.must_run
        }
        self.durations = {
            c.cycle_id: len(c.load_profile_kwh) for c in problem.deferrable_cycles if c.must_run
        }
        self.known_cycles = {c.cycle_id for c in problem.deferrable_cycles} | resolved
        self.running = running
        self.planned_starts = None
        self.intervals = self.metered = self.violated = 0
        self.contiguous = True
        self.ratings = {
            "matching_intervals": 0,
            "missing_or_ambiguous_intervals": 0,
            "mismatching_intervals": 0,
            "first_mismatch": None,
        }

    def observe(self, step, env_step, check):
        self.contiguous &= step == self.intervals and env_step == step + 1
        self.intervals += 1
        if not 0 <= step < self.horizon:
            return
        applied = check.get("applied_electrical", {})
        cap = self.service.total_import_kw
        if self.service.available_grid_power_kw:
            rating = self.service.available_grid_power_kw[step]
            cap = rating if cap is None else min(cap, rating)
        limits = [("site", applied.get("site", {}), cap, self.service.total_export_kw)]
        for phase in ("L1", "L2", "L3"):
            limits.append(
                (
                    phase,
                    applied.get("phases", {}).get(phase, {}),
                    self.service.phase_import_kw.get(phase),
                    self.service.phase_export_kw.get(phase),
                )
            )
        complete, violation = True, False
        ratings_known, ratings_match = bool(applied.get("site")), True
        for scope, measurement, imp, exp in limits:
            for kind, expected in (("import_kw", imp), ("export_kw", exp)):
                observed = measurement.get(kind)
                if observed is None and expected is None:
                    continue
                if not finite(observed):
                    ratings_known = False
                elif expected is None or abs(expected - observed) > TOLERANCE_KW:
                    ratings_match = False
                    if self.ratings["first_mismatch"] is None:
                        self.ratings["first_mismatch"] = {
                            "step": step,
                            "scope": scope,
                            "rating": kind,
                            "model_kw": expected,
                            "observed_kw": observed,
                        }
            if imp is None and exp is None:
                continue
            power = measurement.get("power_kw")
            if not finite(power):
                complete = False
                continue
            violation |= (imp is not None and power > imp + TOLERANCE_KW) or (
                exp is not None and -power > exp + TOLERANCE_KW
            )
        self.metered += int(complete)
        self.violated += int(violation)
        if not ratings_match:
            self.ratings["mismatching_intervals"] += 1
        elif ratings_known:
            self.ratings["matching_intervals"] += 1
        else:
            self.ratings["missing_or_ambiguous_intervals"] += 1

    def ev_shortfall(self, building, audit, executed):
        """Only departures due inside the year count, including on the last transition."""
        measured, unexpected = {}, 0
        read = audit._safe_sequence_value
        inspected = set()
        for charger in getattr(building, "electric_vehicle_chargers", ()) or ():
            sim = getattr(charger, "charger_simulation", None)
            states = getattr(sim, "electric_vehicle_charger_state", None)
            if states is None or len(states) < self.horizon:
                continue
            inspected.add(charger.charger_id)
            arrival = None
            for step in range(min(executed, len(states), self.horizon)):
                if states[step] != 1:
                    arrival = None
                    continue
                if arrival is None:
                    arrival = step
                if not is_departure(audit, sim, step):
                    continue
                observed_start, arrival = arrival, None
                key = charger.charger_id, step
                if key not in self.departures or key in measured:
                    unexpected += 1
                    continue
                vehicle, start, target_kwh, model_capacity = self.departures[key]
                ev = read(getattr(charger, "past_connected_evs", None), step)
                if getattr(ev, "name", None) != vehicle or observed_start != start:
                    continue
                battery = getattr(ev, "battery", None)
                actual = read(getattr(battery, "soc", None), step)
                capacity = getattr(battery, "capacity", None)
                target = audit._normalize_soc_target(
                    read(getattr(sim, "electric_vehicle_required_soc_departure", None), step)
                )
                if not (
                    finite(actual)
                    and 0 <= actual <= 1
                    and finite(capacity)
                    and capacity > 0
                    and target is not None
                    and 0 <= target <= 1
                    and abs(model_capacity - capacity) <= ENERGY_TOLERANCE_KWH
                    and abs(target_kwh - capacity * target) <= ENERGY_TOLERANCE_KWH
                ):
                    continue
                measured[key] = capacity * max(target - actual, 0)
        complete = (
            inspected == self.chargers and not unexpected and len(measured) == len(self.departures)
        )
        return {
            "charger_calendar_coverage_complete": inspected == self.chargers,
            "expected_departures": len(self.departures),
            "measured_departures": len(measured),
            "unexpected_departures": unexpected,
            "ev_deficit_kwh": math.fsum(measured.values()) if complete else None,
            # With a verified calendar, a charger and its last connected step
            # identify the request. Omitted departures then have zero deficit.
            "ev_shortfalls_by_departure": [
                {"charger": charger, "last_connected_step": step, "deficit_kwh": float(deficit)}
                for (charger, step), deficit in sorted(measured.items())
                if deficit > 0
            ]
            if complete
            else None,
        }

    def programme_shortfall(self, site, ledger, *, check_deadlines=False):
        measured, unexpected, missed, late = {}, 0, 0, 0
        # A missed window alone does not establish that the solver requested a start.
        unstarted = {"planned": 0, "omitted": 0, "unknown": 0}
        examples = []
        summary = ledger.get("buildings", {}).get(site, {})
        for row in ledger.get("records", ()):
            if row["member_id"] != site or not row["included"]:
                continue
            key = f"{site}::{row['appliance_id']}::{row['cycle_id']}"
            if key not in self.known_cycles or key in measured:
                unexpected += 1
                continue
            if key not in self.programmes or row["state"] not in {"missed", "completed"}:
                continue
            requested, served, unserved, outstanding = (
                row.get(field)
                for field in (
                    "requested_energy_kwh",
                    "served_energy_kwh",
                    "final_unserved_energy_kwh",
                    "outstanding_energy_kwh",
                )
            )
            if not all(finite(v) and v >= 0 for v in (requested, served, unserved, outstanding)):
                continue
            if (
                abs(requested - served - unserved) > ENERGY_TOLERANCE_KWH
                or outstanding > ENERGY_TOLERANCE_KWH
                or (
                    key not in self.running
                    and abs(requested - self.programmes[key]) > ENERGY_TOLERANCE_KWH
                )
                or row.get("last_executed_time_step") != self.horizon - 1
            ):
                continue
            if check_deadlines and row["state"] == "completed":
                start = row.get("start_time_step")
                window = (
                    row.get("earliest_start_time_step"),
                    row.get("latest_start_time_step"),
                    row.get("deadline_time_step"),
                )
                if not all(finite(t) for t in (start, *window)):
                    continue
                first, last, deadline = window
                end = (0 if key in self.running else start) + self.durations[key] - 1
                late += int(not first <= start <= last or end > deadline)
            measured[key] = unserved
            missed += int(row["state"] == "missed")
            if (
                key not in self.running
                and row["state"] == "missed"
                and "start_time_step" in row
                and row["start_time_step"] is None
            ):
                planned = None
                category = "unknown"
                if self.planned_starts is not None and key in self.planned_starts:
                    planned = self.planned_starts[key]
                    category = "omitted" if planned is None else "planned"
                unstarted[category] += 1
                if len(examples) < 10:
                    examples.append(
                        {
                            "cycle": key,
                            "plan": category,
                            "planned_step": planned,
                            "reason": row.get("reason"),
                        }
                    )
        balanced = all(
            finite(v) and abs(v) <= ENERGY_TOLERANCE_KWH
            for v in (
                summary.get("physical_balance_residual_kwh"),
                summary.get("service_balance_residual_kwh"),
            )
        )
        complete = (
            balanced
            and not unexpected
            and summary.get("duplicate_offered_count") == 0
            and len(measured) == len(self.programmes)
        )
        return {
            "programme_ledger_balanced": balanced,
            "expected_mandatory_programmes": len(self.programmes),
            "measured_mandatory_programmes": len(measured),
            "missed_mandatory_programmes": missed if complete else None,
            "programme_window_violations": late if check_deadlines and complete else None,
            "unexpected_programmes": unexpected,
            "programme_deficit_kwh": math.fsum(measured.values()) if complete else None,
            "unstarted_programmes_by_plan": unstarted if complete else None,
            "unstarted_programme_examples": examples if complete else None,
        }

    def finish(self, record, building, env, ledger):
        coverage = self.contiguous and self.intervals == env.time_step == self.horizon
        strict = record.get("annual_objective") == "ev_deficit"
        evidence = {
            "physical_intervals": self.intervals,
            "complete_calendar": coverage,
            "metered_limit_intervals": self.metered,
            "limit_violation_intervals": self.violated,
            "energy_tolerance_kwh": ENERGY_TOLERANCE_KWH,
            **self.ev_shortfall(building, env._kpi_service, env.time_step),
            **self.programme_shortfall(building.name, ledger, check_deadlines=strict),
        }
        missing, different = [], []
        if record.get("bau_origin_verified") is not True:
            missing.append("measured_bau_origin")
        if not coverage:
            missing.append("incomplete_calendar")
        for component in ("ev_deficit_kwh", "programme_deficit_kwh"):
            if evidence[component] is None:
                missing.append(component)
        if strict:
            # Programme service and terminal stock are hard constraints. Neither
            # may be exchanged for a reduction in the measured departure deficit.
            if evidence["programme_window_violations"]:
                different.append("programme_window")
            if evidence["missed_mandatory_programmes"] or (
                finite(evidence["programme_deficit_kwh"])
                and evidence["programme_deficit_kwh"] > ENERGY_TOLERANCE_KWH
            ):
                different.append("mandatory_programmes")
            initial = record.get("observed_storage_kwh")
            device = getattr(building, "electrical_storage", None)
            present = device is not None and device.capacity > 0
            if initial is None or len(initial) != int(present):
                missing.append("stationary_inventory")
            elif present:
                before, after = next(iter(initial.values())), device.energy_init
                if not finite(before) or not finite(after):
                    missing.append("terminal_storage")
                else:
                    evidence["terminal_storage_kwh"] = float(after)
                    evidence["storage_change_kwh"] = float(after - before)
                    if after + ENERGY_TOLERANCE_KWH < before:
                        different.append("terminal_storage")
            total = None if missing else evidence["ev_deficit_kwh"]
        else:
            total = (
                None if missing else evidence["ev_deficit_kwh"] + evidence["programme_deficit_kwh"]
            )
        evidence["service_shortfall_kwh"] = total
        incumbent = record.get("service_shortfall_incumbent_kwh")
        evidence["difference_from_incumbent_kwh"] = (
            total - incumbent
            if total is not None
            and finite(incumbent)
            and record["replay_policy"] == "service_incumbent"
            else None
        )
        target = record["minimum_service_shortfall_kwh"]
        delta = total - target if total is not None and target is not None else None
        evidence["difference_from_model_minimum_kwh"] = delta
        if target is None:
            missing.append("uncertified_model_minimum")
        if record["replay_policy"] != "service_incumbent":
            missing.append("no_bound_schedule")
        if delta is not None and abs(delta) > ENERGY_TOLERANCE_KWH:
            different.append("service_shortfall")
        if self.violated:
            different.append("applied_electrical_limit")
        if self.metered != self.horizon:
            missing.append("applied_site_or_phase_meter")
        if self.ratings["mismatching_intervals"]:
            different.append("runtime_electrical_rating")
        if (
            self.ratings["matching_intervals"] + self.ratings["mismatching_intervals"]
            != self.horizon
        ):
            missing.append("runtime_electrical_rating")
        status = "indeterminate"
        if target is not None and record["replay_policy"] == "service_incumbent":
            if different:
                status = "mismatch"
            elif not missing:
                status = "verified"
        record.update(
            replay_verified=status == "verified",
            replay_status=status,
            replay_evidence={
                **evidence,
                "mismatches": different,
                "missing_evidence": missing,
            },
        )


def finish_annual_replay(policy, env):
    buildings = {building.name: building for building in env.buildings}
    programmes = env.get_deferrable_service_audit()
    for record in policy.annual_records:
        site = record["site"]
        replay = policy.annual_replay.get(site)
        if replay is None or site not in buildings:
            record["replay_evidence"] = {
                "missing_evidence": [
                    "model_service_cohort" if replay is None else "replay_building"
                ]
            }
            continue
        replay.finish(record, buildings[site], env, programmes)
