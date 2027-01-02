"""Measure requested and applied actions at the Chapter 7 SoftCPS boundary."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from algorithms.configuration.common import default_action_audit_scope
from algorithms.runtime.atomic import atomic_json
from algorithms.ti_marl.runtime.codec import CityLearnTypedActionCodec
from algorithms.ti_marl.runtime.reservation_solver import (
    ReservationInfeasible,
    ReservationUnavailable,
)

TOLERANCE_KW = 1e-5


def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _reading(series, index):
    try:
        return _finite(series[index])
    except (TypeError, IndexError, KeyError):
        return None


def _intent(value, rating, slot):
    if not value:
        return 0.0
    rating = _finite(rating)
    if rating is None or rating < 0:
        raise ReservationUnavailable(f"Missing device power rating for {slot}")
    return value * rating


def _limit_reading(power, limits):
    power = _finite(power)
    result = {"power_kw": power}
    for side, sign in (("import_kw", 1), ("export_kw", -1)):
        rating = limits.get(side)
        if rating is None:
            continue
        rating = _finite(rating)
        if rating is None or rating < 0:
            raise ReservationUnavailable(f"Invalid electrical rating {side}")
        result[side] = rating
        excess = None if power is None else sign * power - rating
        result[side.removesuffix("_kw") + "_excess_kw"] = (
            None if excess is None else excess if excess > TOLERANCE_KW else 0.0
        )
    return result


def _contract_issue(declaration, applied):
    """Keep the physical ledger separate from the controller's published contract."""
    for side in ("import", "export"):
        key = side + "_kw"
        total = declaration.get("grid_" + side)
        if total is not None:
            current, actual = total.get("max"), (applied.get("total") or {}).get(key)
            if current is None:
                return f"current site {side} rating was not published"
            if actual is None or not math.isclose(current, actual, abs_tol=TOLERANCE_KW):
                return f"applied site {side} rating differs from the published contract"
        for phase, current in declaration.get("phase_" + side, {}).get("max", {}).items():
            actual = ((applied.get("per_phase") or {}).get(phase) or {}).get(key)
            if actual is None or not math.isclose(current, actual, abs_tol=TOLERANCE_KW):
                return f"applied {phase} {side} rating differs from the published contract"
    return None


def _electrical_measurement(total, phases, limits, seconds):
    if not limits:
        raise ReservationUnavailable("Missing electrical service limits")
    site = _limit_reading(total, limits.get("total", {}))
    per_phase = {
        phase: _limit_reading(phases.get(phase), bounds)
        for phase, bounds in limits.get("per_phase", {}).items()
        if any(value is not None for value in bounds.values())
    }
    site_excess = [v for k, v in site.items() if k.endswith("_excess_kw")]
    phase_excess = [
        v for row in per_phase.values() for k, v in row.items() if k.endswith("_excess_kw")
    ]
    values = site_excess + phase_excess
    amount = None
    if values and all(v is not None for v in values):
        amount = max(math.fsum(site_excess), math.fsum(phase_excess)) * seconds / 3600
    return {"site": site, "phases": per_phase, "exceedance_kwh": amount}


def _programme_start_kw(appliance, action, hours):
    """Physical first sample of this start without advancing the service ledger."""
    if not appliance._is_start_command(action):
        return 0.0
    now = appliance._current_global_time_step()
    states = appliance.cycle_state
    for cycle in appliance.deferrable_appliance_simulation.flexibility_schedule:
        if states.get(cycle["cycle_id"]) != "pending" or now > cycle["latest_start_time_step"]:
            continue
        if appliance._can_start_cycle(cycle, now) and appliance._cycle_respects_nominal_power(
            cycle
        ):
            return float(cycle["load_profile"][0]) / hours
        break
    return 0.0


def _requested_controls(building, groups, row, hours, *, allow_unbound_zeros=False):
    """Keep the raw intent for feasibility and the native kW request for electrical loading."""
    ops = building._ops_service
    appliances = {str(item.name): item for item in building.deferrable_appliances or ()}
    devices, commands = {}, {}
    retired_slots = set()
    for group in groups:
        module_id = str(group.adapter_target_entity_id or group.module_id)
        identifier = module_id.split("/", 1)[-1]
        kind = group.group_type
        slot = CityLearnTypedActionCodec._flat_action_name(kind, module_id)
        if getattr(group, "retired_pending_service", False):
            if row.get(slot, 0.0) != 0.0:
                raise ReservationUnavailable(f"Retired charger has no action slot {slot}")
            commands[group.group_id] = "IDLE", 0.0
            retired_slots.add(slot)
            continue
        if slot in devices:
            raise ValueError(f"Duplicate action binding for {slot}")
        if slot not in row and group.enabled:
            raise ReservationUnavailable(f"Missing action binding for {slot}")
        value = row.get(slot, 0.0)
        if kind == "deferrable":
            appliance = appliances.get(identifier)
            if appliance is None:
                raise ReservationUnavailable(f"Missing appliance binding for {slot}")
            mode = "START" if appliance._is_start_command(value) else "IDLE"
            native = intent = _programme_start_kw(appliance, value, hours)
            owner, feature, phase = identifier, "start", None
        elif kind == "ev_session":
            charger = building._charger_lookup.get(identifier)
            if charger is None:
                raise ReservationUnavailable(f"Missing charger binding for {slot}")
            rating = "max_charging_power" if value >= 0 else "max_discharging_power"
            intent = _intent(value, getattr(charger, rating, None), slot)
            native = ops._charger_requested_power_kw(charger, value)
            mode = "CHARGE_EV" if value > 0 else "DISCHARGE_EV" if value < 0 else "IDLE"
            owner, feature = identifier, "electric_vehicle_storage"
            phase = building._charger_phase_map.get(identifier)
        elif kind == "stationary_storage":
            intent = _intent(
                value, getattr(building.electrical_storage, "nominal_power", None), slot
            )
            native = ops._storage_requested_power_kw(value)
            mode = (
                "CHARGE_STATIONARY"
                if value > 0
                else "DISCHARGE_STATIONARY"
                if value < 0
                else "IDLE"
            )
            owner = feature = "electrical_storage"
            phase = building.electrical_storage_phase_connection
        else:
            raise ReservationUnavailable(f"Unsupported device type for {slot}: {kind}")
        if not all(map(math.isfinite, (native, intent))):
            raise ReservationUnavailable(f"Unknown requested power for {slot}")
        commands[group.group_id] = mode, intent
        if slot not in row:
            continue
        devices[slot] = {
            "owner": f"{building.name}/{owner}",
            "enabled": group.enabled,
            "mode": mode,
            "feature": feature,
            "phase": phase,
            "intent_kw": intent,
            "electrical_request_kw": native,
        }
        if kind == "deferrable":
            devices[slot]["previous_energy_kwh"] = _reading(
                appliance.electricity_consumption, building.time_step
            )
    unbound = set(row) - devices.keys() - retired_slots
    if unbound and (not allow_unbound_zeros or any(row[slot] for slot in unbound)):
        raise ReservationUnavailable("Submitted action slots have no typed equipment binding")
    return commands, devices


def _requested_measurement(building, devices, limits, seconds):
    ops = building._ops_service
    total, phases = ops._estimate_non_controllable_base_power()
    for device in devices.values():
        # Compare what the controller asked for with the connection limit.
        # The device may subsequently reject even a physically significant request.
        power = device["intent_kw"]
        total += power
        for phase, power_kw in ops._split_power_by_connection(power, device["phase"]).items():
            phases[phase] += power_kw
    return _electrical_measurement(total, phases, limits, seconds)


def _service_limits_at(building):
    from citylearn.internal.grid_availability import total_limits_at

    limits = building._electrical_service_limits
    return {**limits, "total": total_limits_at(building, limits.get("total", {}))}


def capture_applied_meter(building):
    """Keep the interval's ratings before dispatch can change them."""
    limits = {}
    if building.electrical_service_enabled:
        source = _service_limits_at(building)
        limits = {
            "total": dict(source.get("total", {})),
            "per_phase": {p: dict(row) for p, row in source.get("per_phase", {}).items()},
        }
    return building, building.time_step, limits, tuple(building._ops_service._current_phase_names())


def measure_requested_exceedance(env, snapshot, building_names, action_names, actions):
    """Measure the submitted SoftCPS slots before the simulator advances."""
    by_name = {building.name: building for building in env.buildings}
    seconds = float(env.seconds_per_time_step)
    excesses = []
    for site, names, vector in zip(building_names, action_names, actions, strict=True):
        building = by_name[site]
        if not building.electrical_service_enabled:
            continue
        row = dict(zip(names, map(float, vector), strict=True))
        try:
            _, devices = _requested_controls(
                building, snapshot.groups_for(site), row, seconds / 3600, allow_unbound_zeros=True
            )
            measurement = _requested_measurement(
                building, devices, _service_limits_at(building), seconds
            )
        except ReservationUnavailable:
            return None
        excess = measurement["exceedance_kwh"]
        if excess is None:
            return None
        excesses.append(excess)
    return math.fsum(excesses)


def _applied_measurement(building, step, limits, seconds, phase_names):
    energy = _reading(getattr(building, "net_electricity_consumption", None), step)
    total = None if energy is None else energy * 3600 / seconds
    phases = {"L1": total} if phase_names == ("L1",) else {}
    source = "site_meter" if total is not None else None
    allocation = getattr(building, "_electrical_service_allocation", None)
    if (
        total is not None
        and len(phase_names) > 1
        and getattr(building, "_charging_constraints_enabled", False)
        and getattr(building, "_electrical_service_enabled", False)
        and callable(
            getattr(
                getattr(building, "_ops_service", None),
                "record_settled_electrical_service_state",
                None,
            )
        )
        and allocation is not None
        and allocation[0] == step
    ):
        # Older SoftCPS versions recorded only the request allocator's estimates.
        history = getattr(building, "_charging_phase_power_history_kw", {})
        settled = {phase: _reading(history.get(phase), step) for phase in phase_names}
        if all(value is not None for value in settled.values()) and math.isclose(
            math.fsum(settled.values()), total, rel_tol=1e-6, abs_tol=1e-5
        ):
            phases = settled
            source = "site_meter_and_settled_simulator_phase_balance"
    result = _electrical_measurement(total, phases, limits, seconds)
    result["source"] = source
    if result["exceedance_kwh"] is None:
        result["reason"] = (
            "missing applied site meter"
            if total is None
            else "missing reconciled post-execution phase balances or applicable ratings"
        )
    return result


def read_applied_meter(captured, seconds):
    building, step, limits, phase_names = captured
    try:
        return _applied_measurement(building, step, limits, seconds, phase_names)
    except ReservationUnavailable as exc:
        return {"reason": str(exc), "exceedance_kwh": None}


def _corrections(check, entries, building, step, seconds):
    devices = check.get("devices")
    if devices is None:
        return "unknown" if check["requested"] else "no_equipment"
    if not any(d["enabled"] or check["requested"][slot] for slot, d in devices.items()):
        return "no_equipment"
    appliances = {str(a.name): a for a in building.deferrable_appliances or ()}
    results = []
    for slot, d in devices.items():
        if not d["enabled"] and not check["requested"][slot]:
            continue
        row = (entries or {}).get((d["owner"], d["feature"]))
        state = "unknown"
        if (
            row is not None
            and _finite(row.get("requested_value")) is not None
            and math.isclose(
                float(row["requested_value"]), check["requested"][slot], rel_tol=2e-7, abs_tol=1e-8
            )
        ):
            d["target"] = row.get("target_entity_id")
            d["post_channel_value"] = _finite(row.get("post_channel_value"))
            d["limited_value"] = _finite(row.get("limited_value"))
            d["limitation_reasons"] = list(row.get("limitation_reasons") or ())
            applied = _finite(row.get("applied_power_kw"))
            if d["feature"] == "start":
                appliance = appliances.get(d["owner"].split("/", 1)[1])
                energy = _reading(getattr(appliance, "electricity_consumption", None), step)
                previous = d["previous_energy_kwh"]
                if (
                    _finite(row.get("applied_value")) is not None
                    and energy is not None
                    and previous is not None
                ):
                    applied = max(energy - previous, 0.0) * 3600 / seconds
            if applied is not None and math.isfinite(applied):
                d["applied_kw"] = applied
                d["change_kw"] = applied - d["intent_kw"]
                if abs(d["change_kw"]) <= TOLERANCE_KW:
                    state = "unchanged"
                elif (
                    check["grid_outage"]
                    or d["owner"] in check["disturbed_assets"]
                    or d["target"] in check["disturbed_assets"]
                    or {"actuator_channel_modified", "outage"}.intersection(
                        row.get("limitation_reasons") or ()
                    )
                ):
                    state = "disturbance"
                elif (
                    abs(d["intent_kw"]) - abs(applied) > TOLERANCE_KW
                    and d["intent_kw"] * applied >= 0
                ):
                    state = "corrected"
                else:
                    state = "unknown"
        d["correction"] = state
        results.append(state)
    for status in ("corrected", "unknown", "disturbance"):
        if status in results:
            return status
    return "unchanged"


def _action_change(building, groups, first, second, hours):
    if first == second:
        return False
    try:
        a, _ = _requested_controls(building, groups, first, hours)
        b, _ = _requested_controls(building, groups, second, hours)
    except ReservationUnavailable:
        return None
    return any(
        a[group][0] != b[group][0] or abs(a[group][1] - b[group][1]) > TOLERANCE_KW for group in a
    )


def _decision_timing(durations_ns, intervals):
    import numpy as np

    if not durations_ns or len(durations_ns) != intervals or min(durations_ns) < 0:
        raise ValueError("Expected one nonnegative decision duration per audited interval")
    deadline_ns = 10_000_000_000
    late = sum(duration > deadline_ns for duration in durations_ns)
    median, p95, p99 = np.percentile(durations_ns, [50, 95, 99], method="linear")
    return {
        "boundary": "predict_entry_to_environment_commands_ready",
        "clock": "perf_counter_ns",
        "decisions": intervals,
        "deadline_seconds": 10,
        "late_decisions": late,
        "on_time_fraction": (intervals - late) / intervals,
        "median_ms": float(median) / 1e6,
        "p95_ms": float(p95) / 1e6,
        "p99_ms": float(p99) / 1e6,
        "max_ms": max(durations_ns) / 1e6,
    }


def _process_peak_rss_bytes():
    """Peak resident memory of the evaluation process through audit finalization."""
    import sys

    if sys.platform != "linux":
        return None
    import resource

    peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak_kib * 1024 if peak_kib > 0 else None


class RequestedActionAudit:
    def __init__(self, controller, view, episode, deterministic, *, folder=None):
        self.view = view
        self.view.on_episode_start(episode=episode, training=not deterministic)
        can_share = getattr(view, "can_share", None)
        self.shared_observation = deterministic and can_share is not None and can_share(controller)
        self.episode = episode
        self.layout = None
        self.periods = defaultdict(Counter)
        algorithm = controller.config["pipeline"][0]["algorithm"]
        timarl_independent = (
            algorithm == "TIMARL"
            and getattr(controller.model, "method_variant", None) == "V1-Independent"
        )
        self.independent = timarl_independent or algorithm in {
            "MAT",
            "ThesisMAPPO",
            "PaddedMAPPO",
            "ThesisMADDPG",
            "ThesisMATD3",
        }
        self.has_decision_frame = self.independent or algorithm == "ConstructorPriceRule"
        self.seconds = float(controller.env.seconds_per_time_step)
        self.live = {}
        stream = "evaluation" if deterministic else "training"
        self.folder = folder or (
            Path(controller.config["runtime"]["job_dir"]) / "results" / "action-audit"
        )
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / f"{stream}-{episode}.jsonl"
        self.decision_ns = (
            defaultdict(list)
            if deterministic
            and controller.config.get("tracking", {}).get("action_audit_decision_timing", False)
            else None
        )
        tracking = controller.config.get("tracking", {})
        self.step_export = tracking.get("action_audit_step_export", "full")
        self.scope = tracking.get(
            "action_audit_scope",
            default_action_audit_scope(algorithm, tracking.get("action_audit")),
        )
        configure = getattr(self.view, "set_audit_scope", None)
        if configure is not None:
            configure(self.scope)
        elif self.scope != "full":
            raise ValueError("This audit view requires full continuation checks")
        if self.step_export == "summary":
            self.path.unlink(missing_ok=True)
        self.first = True

    def _site(self, site, building, actions, limits, *, witness=None):
        result = {
            "continuation": "not_checked" if self.scope == "electrical" else "unknown",
            "requested_exceedance_kwh": None,
        }
        try:
            commands, devices = _requested_controls(
                building, self.view.snapshot.groups_for(site), actions, self.seconds / 3600
            )
            result["devices"] = devices
        except ReservationUnavailable as exc:
            return {**result, "reason": str(exc)}
        try:
            result["requested_electrical"] = _requested_measurement(
                building, devices, limits, self.seconds
            )
            result["requested_exceedance_kwh"] = result["requested_electrical"]["exceedance_kwh"]
            if result["requested_exceedance_kwh"] is None:
                result["electrical_reason"] = (
                    "missing requested power or applicable electrical ratings"
                )
        except ReservationUnavailable as exc:
            result["electrical_reason"] = str(exc)
        if self.scope == "electrical":
            return result
        try:
            if witness is None:
                domain = self.view.reservation(
                    site, allow_partial_forecast_horizon=False, audit_commands=commands
                )
            else:
                domain = self.view.reservation_for_request(site, commands, witness)
            result["checked_horizon_seconds"] = domain.edges[-1]
            result["service_status"] = domain.service_status
            result["protected_fraction"] = domain.protected
            partial = set()
            if domain.forecast_alert is not None:
                alert = domain.forecast_alert
                partial.add("forecast_horizon_truncated")
                result["forecast_alert"] = {
                    "at_seconds": alert.at_seconds,
                    "limit": alert.limit_key,
                    "direction": alert.direction,
                }
            partial.update(
                s
                for s in domain.service_status.values()
                if s
                in {
                    "actuation_unconfirmed",
                    "service_state_unavailable",
                    "retired_charger_pending",
                    "beyond_reservation_horizon",
                    "deadline_before_next_command",
                }
            )
            if any(v < 1.0 - 1e-8 for v in domain.protected.values()):
                partial.add("partial_service")
            result["scope_limits"] = sorted(partial)
            timer = getattr(self.view, "audit_timer", None)
            if timer is None:
                domain.check_request(commands)
            else:
                timer.measure("check_request", domain.check_request, commands)
            result["checked_continuation"] = "admissible"
            if partial:
                result["reason"] = "feasible only for the recorded horizon and protected service"
            else:
                result["continuation"] = "admissible"
        except ReservationInfeasible as exc:
            if "service_status" in result:
                result.update(
                    continuation="inadmissible",
                    checked_continuation="inadmissible",
                    reason=str(exc),
                )
            else:
                result["reason"] = f"No reference domain to assess this request: {exc}"
        except ReservationUnavailable as exc:
            result["reason"] = str(exc)
        return result

    def _observe(self, controller):
        if self.layout is None or self.layout != controller._entity_topology_version:
            controller._attach_model_environment_metadata(model=self.view)
            self.layout = controller._entity_topology_version
        payload = controller._entity_current_payload
        take = getattr(self.view, "take_audit_witnesses", None)
        witnesses = take(controller.model) if take is not None else {}
        # The independent reference must never see a perfect controller's future.
        if (
            payload.get("meta", {}).get("forecast_observations", {}).get("method")
            == "actual_future"
        ):
            payload = {key: value for key, value in payload.items() if key != "forecasts"}
            witnesses = {}
        self.view.set_entity_observation_context(
            observation_payload=payload,
            info=controller._timed_entity_info(controller._entity_current_info),
        )
        return witnesses

    def prepare_decision(self, controller):
        # The independent observation producer runs inside the decision timer.
        # Only the released snapshot is reused. No checks rely on policy output
        # for the device state, electrical ratings or applied measurements.
        self._observe(controller)
        controller.model.next_snapshot = self.view.snapshot

    def before(self, controller, requested, step, *, period="episode"):
        started = perf_counter()
        if self.shared_observation:
            if controller.model.snapshot is not self.view.snapshot:
                raise RuntimeError("Decision and audit used different operating observations")
            controller.model.next_snapshot = None
            witnesses = {}
        else:
            witnesses = self._observe(controller)
        payload = controller._entity_current_payload
        raw = controller._last_proposed_actions
        original = getattr(controller.model, "audit_action_proposal", None)
        proposal = original() if callable(original) else raw
        if proposal is None:
            proposal = [None] * len(self.view.codec.building_names)
        frame = getattr(controller.model, "frame", None) if self.has_decision_frame else None
        frame = frame if isinstance(frame, dict) else {}
        uncovered = set(frame.get("uncovered", ()))
        buildings = {b.name: b for b in controller.env.buildings}
        health = payload.get("meta", {}).get("runtime_status") or {}
        disturbed = {
            str(event.get("target_id"))
            for event in health.get("asset_availability", ())
            if event.get("availability") == "UNAVAILABLE"
        }
        interventions = {
            b.agent_id: b.interventions for b in frame.get("bundles", ()) if b.interventions
        }
        checks = {}
        self.live = {}
        for site, names, original_row, preclip_row, request_row in zip(
            self.view.codec.building_names,
            self.view.codec.action_names,
            proposal,
            raw,
            requested,
            strict=True,
        ):
            actions = dict(zip(names, map(float, request_row), strict=True))
            building = buildings[site]
            self.live[site] = capture_applied_meter(building)
            _, _, limits, _ = self.live[site]
            checked = self._site(site, building, actions, limits, witness=witnesses.get(site))
            declaration = (getattr(self.view.snapshot, "electrical_declarations", None) or {}).get(
                site, {}
            )
            rating_issue = _contract_issue(declaration, limits)
            if rating_issue:
                checked["contract_rating_issue"] = rating_issue
                checked["requested_exceedance_kwh"] = None
                checked["electrical_reason"] = rating_issue
                if self.scope == "full":
                    checked["continuation"] = "unknown"

            proposed = (
                None
                if original_row is None
                else dict(zip(names, map(float, original_row), strict=True))
            )
            before_clip = dict(zip(names, map(float, preclip_row), strict=True))
            groups = self.view.snapshot.groups_for(site)
            changed = (
                None
                if proposed is None
                else _action_change(building, groups, proposed, before_clip, self.seconds / 3600)
            )
            incomplete = site in frame.get("outside", ()) or any(
                g.group_id in uncovered for g in groups
            )
            reconciliation = (
                "not_applicable"
                if not self.independent
                else "unknown"
                if incomplete or changed is None
                else "changed"
                if changed
                else "unchanged"
            )
            checks[site] = {
                **checked,
                "proposal": proposed,
                "controller_output": before_clip,
                "requested": actions,
                "changed_by_controller": changed,
                "reconciliation": reconciliation,
                "controller_interventions": interventions.get(site, ()),
                "clipped_by_wrapper": actions != before_clip,
                "grid_outage": bool(building.power_outage),
                "disturbed_assets": sorted(
                    disturbed.intersection(
                        {slot["owner"] for slot in checked.get("devices", {}).values()}
                        | {
                            str(getattr(ch.connected_electric_vehicle, "name", ""))
                            for ch in building._charger_lookup.values()
                        }
                    )
                ),
            }
        return {
            "episode": self.episode,
            "step": step,
            "period": period,
            "topology_version": self.layout,
            "sites": checks,
            "check_seconds": perf_counter() - started,
        }

    def after(self, record, info):
        ledger = (info or {}).get("entity_action_execution")
        counts = self.periods[record["period"]]
        counts["intervals"] += 1
        entries = defaultdict(dict)
        if (
            not isinstance(ledger, dict)
            or ledger.get("time_step") != record["step"]
            or not isinstance(ledger.get("entries"), (list, tuple))
        ):
            record["execution_reason"] = "missing or misaligned execution ledger"
            counts["intervals_without_execution"] += 1
            ledger = None
        else:
            for item in ledger.get("entries", ()):
                if not isinstance(item, dict):
                    continue
                site = item.get("agent_id")
                key = item.get("owner_module_id"), item.get("action_name")
                if isinstance(site, str) and all(isinstance(v, str) for v in key):
                    entries[site][key] = None if key in entries[site] else item
        record["execution_available"] = ledger is not None
        for site, check in record["sites"].items():
            building, step, _, _ = self.live[site]
            applied = read_applied_meter(self.live[site], self.seconds)
            check["applied_electrical"] = applied
            check["applied_exceedance_kwh"] = (
                None if check.get("contract_rating_issue") else applied["exceedance_kwh"]
            )
            check["correction"] = _corrections(
                check, entries.get(site), building, step, self.seconds
            )
            counts[f"correction_{check['correction']}"] += 1
            for device in check.get("devices", {}).values():
                if "correction" in device:
                    counts["device_" + device["correction"]] += 1
            counts[check["continuation"]] += 1
            if check.get("checked_continuation"):
                counts["checked_" + check["checked_continuation"]] += 1
            for limitation in check.get("scope_limits", ()):
                counts["scope_" + limitation] += 1
            for kind in ("requested", "applied"):
                value = check[kind + "_exceedance_kwh"]
                if value is None:
                    counts["unknown_" + kind] += 1
                else:
                    counts["observed_" + kind + "_kwh"] += value
                    if value > 0.0:
                        counts["observed_" + kind + "_site_hours"] += self.seconds / 3600
            if check["changed_by_controller"] is None:
                counts["unknown_controller_change"] += 1
            else:
                counts["changed_by_controller"] += int(check["changed_by_controller"])
            counts["reconciliation_" + check["reconciliation"]] += 1
            counts["clipped_by_wrapper"] += int(check["clipped_by_wrapper"])
        self.live.clear()
        if self.step_export == "summary":
            return
        if self.step_export == "corrections":
            record = {
                "step": record["step"],
                "execution_available": record["execution_available"],
                "sites": {
                    site: {"correction": check["correction"]}
                    for site, check in record["sites"].items()
                },
            }
        with self.path.open("w" if self.first else "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        self.first = False

    def finish(self):
        periods = {}
        for period, counts in self.periods.items():
            measured = sum(
                counts["correction_" + s] for s in ("corrected", "unchanged", "disturbance")
            )
            corrected = counts["correction_corrected"]
            rec_count = counts["reconciliation_changed"]
            rec_pairs = rec_count + counts["reconciliation_unchanged"]
            result = {
                "site_decisions": sum(
                    counts[s] for s in ("admissible", "inadmissible", "unknown", "not_checked")
                ),
                "counts": dict(counts),
                "correction_numerator": corrected,
                "correction_denominator": measured,
                "correction_unknown": counts["correction_unknown"],
                "reconciliation_applicable": self.independent,
                "reconciliation_numerator": rec_count if self.independent else None,
                "reconciliation_denominator": rec_pairs if self.independent else None,
                "reconciliation_unknown": counts["reconciliation_unknown"]
                if self.independent
                else None,
                "reconciliation_percent": 100.0 * rec_count / rec_pairs if rec_pairs else None,
                "correction_percent": 100.0 * corrected / measured if measured else None,
            }
            for kind in ("requested", "applied"):
                for unit in ("kwh", "site_hours"):
                    key = f"{kind}_exceedance_{unit}"
                    observed = counts[f"observed_{kind}_{unit}"]
                    result["observed_" + key] = observed
                    result[key] = None if counts["unknown_" + kind] else observed
            if self.decision_ns is not None:
                result["decision_timing"] = _decision_timing(
                    self.decision_ns[period], counts["intervals"]
                )
            periods[period] = result
        summary = {
            "tolerance_kw": TOLERANCE_KW,
            "requested_power_basis": "controller_intent_before_equipment_limits",
            "periods": periods,
        }
        if self.scope == "electrical":
            summary["action_audit_scope"] = self.scope
        if self.decision_ns is not None:
            summary["process_peak_rss_bytes"] = _process_peak_rss_bytes()
        atomic_json(self.path.with_suffix(".summary.json"), summary)
