"""Measure requested and applied actions at the Chapter 7 SoftCPS boundary."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from algorithms.runtime.atomic import atomic_json
from algorithms.runtime.command_coverage import record_commands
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


def _entity_post_device_request(building, groups, devices, actions, limits, seconds):
    """Preview the values that the entity table decoder passes to the equipment."""
    from citylearn.internal.entity_interface import CityLearnEntityInterfaceService

    # SoftCPS 3.2.0 converts every table element to float32 before dispatch.
    # Keep the original request for the intent and correction records. Rebuild
    # only the preview if decoding changed a command, before applying device caps.
    if any(v not in (-1.0, 0.0, 1.0) for v in actions.values()):
        table = CityLearnEntityInterfaceService._to_2d_array(
            [list(actions.values())], rows=1, cols=len(actions)
        )
        decoded = dict(zip(actions, map(float, table[0]), strict=True))
        if decoded != actions:
            actions = decoded
            _, devices = _requested_controls(building, groups, actions, seconds / 3600)
    return _post_device_request(building, devices, actions, limits, seconds)


def _post_device_request(building, devices, actions, limits, seconds):
    """Preview the allocator input without advancing appliance schedules or battery state."""
    from citylearn.internal.electrical_limits import electrical_service_violation_kw

    ops = building._ops_service
    if not limits or building.power_outage:
        return None
    # SoftCPS includes a newly started appliance in the base. Its preview can
    # advance the cycle ledger, so reuse the read-only start sample from the audit.
    total, _ = ops._estimate_non_controllable_base_power()
    total += math.fsum(
        d["electrical_request_kw"] for d in devices.values() if d["feature"] == "start"
    )
    phases = ops._split_unassigned_power(total)
    for slot, device in devices.items():
        feature = device["feature"]
        power = device["electrical_request_kw"]
        if feature == "start":
            continue
        if feature == "electric_vehicle_storage":
            charger = building._charger_lookup[device["owner"].split("/", 1)[1]]
            power = ops._feasible_charger_power_kw(charger, actions[slot], power)
        elif feature == "electrical_storage":
            power = ops._feasible_storage_power_kw(power)
        else:
            return None
        if abs(power) <= 1e-9:
            continue
        total += power
        for phase, part in ops._split_power_by_connection(power, device["phase"]).items():
            phases[phase] += part
    # First reconcile the unsuppressed peak with the simulator, then apply
    # the protocol's tolerance separately to each import and export limit.
    raw = electrical_service_violation_kw(
        total, phases, limits.get("total", {}), limits.get("per_phase", {}), tuple(phases)
    )
    filtered = _electrical_measurement(total, phases, limits, seconds)["exceedance_kwh"]
    if filtered is None or not math.isfinite(raw):
        return None
    return {"raw_kw": raw, "filtered_kwh": filtered}


def _verified_post_device_kwh(building, step, preview):
    """Use only the current allocation, before site projection and settlement."""
    native = getattr(building, "_electrical_service_allocation", None)
    if native is None or native[0] != step:
        return None
    raw = _finite(native[1])
    if raw is None or raw < 0:
        return None
    # All excesses are nonnegative. When their maximum is within tolerance
    # each individual excess is too, even if a preview was unavailable.
    if raw <= TOLERANCE_KW:
        return 0.0
    if preview is None or not math.isclose(preview["raw_kw"], raw, rel_tol=1e-9, abs_tol=1e-9):
        return None
    return preview["filtered_kwh"]


def _record_import_limit(rows, site, step, limits, controller_snapshot):
    """Keep the first change per site and what was visible before its dispatch."""
    actual = _finite((limits.get("total") or {}).get("import_kw"))
    if actual is None:
        return
    if site not in rows:
        rows[site] = {"initial_kw": actual, "last_kw": actual, "changes": 0}
        return
    row = rows[site]
    if math.isclose(actual, row["last_kw"], abs_tol=TOLERANCE_KW):
        return
    row["changes"] += 1
    row["last_kw"] = actual
    if row["changes"] == 1:
        declarations = getattr(controller_snapshot, "electrical_declarations", None) or {}
        declaration = declarations.get(site, {}).get("grid_import") or {}
        observed = (
            _finite(declaration.get("max"))
            if getattr(controller_snapshot, "time_step", None) == step
            else None
        )
        row["first_change"] = {"step": step, "actual_kw": actual, "controller_kw": observed}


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


class RequestedActionAudit:
    def __init__(self, controller, view, episode, deterministic, *, folder=None):
        self.view = view
        self.view.on_episode_start(episode=episode, training=not deterministic)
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
        self.import_limits = defaultdict(dict)
        self.decision_ns = (
            defaultdict(list)
            if deterministic
            and controller.config.get("tracking", {}).get("action_audit_decision_timing", False)
            else None
        )
        self.command_rows = (
            defaultdict(dict)
            if deterministic
            and controller.config.get("tracking", {}).get("action_audit_first_commands", False)
            else None
        )
        self.post_device = controller.config.get("tracking", {}).get(
            "action_audit_post_device", False
        )
        self.step_export = controller.config.get("tracking", {}).get(
            "action_audit_step_export", "full"
        )
        if self.step_export == "summary":
            self.path.unlink(missing_ok=True)
        self.first = True

    def _site(self, site, building, actions, limits):
        result = {"continuation": "unknown", "requested_exceedance_kwh": None}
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
        try:
            domain = self.view.reservation(site, allow_partial_forecast_horizon=False)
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
            domain.check_request(commands)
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

    def before(self, controller, requested, step, *, period="episode"):
        started = perf_counter()
        if self.layout is None or self.layout != controller._entity_topology_version:
            controller._attach_model_environment_metadata(model=self.view)
            self.layout = controller._entity_topology_version
        payload = controller._entity_current_payload
        # The independent reference must never see a perfect controller's future.
        if (
            payload.get("meta", {}).get("forecast_observations", {}).get("method")
            == "actual_future"
        ):
            payload = {key: value for key, value in payload.items() if key != "forecasts"}
        self.view.set_entity_observation_context(
            observation_payload=payload,
            info=controller._timed_entity_info(controller._entity_current_info),
        )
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
            checked = self._site(site, building, actions, limits)
            groups = self.view.snapshot.groups_for(site)
            if self.post_device:
                _record_import_limit(
                    self.import_limits[period],
                    site,
                    step,
                    limits,
                    getattr(controller.model, "snapshot", None),
                )
            if self.post_device and "devices" in checked:
                try:
                    checked["post_device_request"] = _entity_post_device_request(
                        building, groups, checked["devices"], actions, limits, self.seconds
                    )
                except ReservationUnavailable as exc:
                    checked["post_device_reason"] = str(exc)
            declaration = (getattr(self.view.snapshot, "electrical_declarations", None) or {}).get(
                site, {}
            )
            rating_issue = _contract_issue(declaration, limits)
            if rating_issue:
                checked["contract_rating_issue"] = rating_issue
                checked["requested_exceedance_kwh"] = None
                checked["electrical_reason"] = rating_issue
                checked["continuation"] = "unknown"

            proposed = (
                None
                if original_row is None
                else dict(zip(names, map(float, original_row), strict=True))
            )
            before_clip = dict(zip(names, map(float, preclip_row), strict=True))
            changed = (
                None
                if proposed is None
                else _action_change(building, groups, proposed, before_clip, self.seconds / 3600)
            )
            if self.command_rows is not None:
                # The two direct RBCs have no BAU substitution. The inventory
                # controllers explicitly mark entire sites and individual groups.
                bindings_known = not self.independent or {"outside", "uncovered"} <= frame.keys()
                for group in groups:
                    if getattr(group, "retired_pending_service", False):
                        continue
                    target = group.adapter_target_entity_id or group.module_id
                    slot = CityLearnTypedActionCodec._flat_action_name(group.group_type, target)
                    device = checked.get("devices", {}).get(slot)
                    if device is not None and bindings_known:
                        fallback = site in frame.get("outside", ()) or group.group_id in uncovered
                        device["command_source"] = "bau" if fallback else "policy"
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
            if self.command_rows is not None:
                if "devices" not in check and check["requested"]:
                    counts["unbound_command_site_steps"] += 1
                record_commands(
                    self.command_rows[record["period"]],
                    record["step"],
                    site,
                    check,
                    entries.get(site, {}),
                )
            if self.post_device:
                amount = (
                    None
                    if check.get("contract_rating_issue")
                    else _verified_post_device_kwh(building, step, check.get("post_device_request"))
                )
                check["post_device_pre_site_excess_kwh"] = amount
                if amount is None:
                    counts["unknown_post_device"] += 1
                else:
                    counts["observed_post_device_kwh"] += amount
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
                "site_decisions": sum(counts[s] for s in ("admissible", "inadmissible", "unknown")),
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
            if self.post_device:
                result["import_limit_changes"] = {
                    site: row for site, row in self.import_limits[period].items() if row["changes"]
                }
                result["post_device_pre_site_excess_kwh"] = (
                    None if counts["unknown_post_device"] else counts["observed_post_device_kwh"]
                )
            if self.decision_ns is not None:
                result["decision_timing"] = _decision_timing(
                    self.decision_ns[period], counts["intervals"]
                )
            if self.command_rows is not None:
                rows = self.command_rows[period]
                result["first_commands"] = [rows[key] for key in sorted(rows)]
            periods[period] = result
        atomic_json(
            self.path.with_suffix(".summary.json"),
            {
                "tolerance_kw": TOLERANCE_KW,
                "requested_power_basis": "controller_intent_before_equipment_limits",
                "periods": periods,
            },
        )
