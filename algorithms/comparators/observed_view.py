"""Release operating evidence from local telemetry before constructing policy inputs."""

import math
import re
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache, partial

from algorithms.ti_marl.contracts.enums import HEALTH_SEVERITY, HealthState

# Community telemetry is limited to the public settlement and demand-response channels.
_SHARED = {
    "hour",
    "day_type",
    "month",
    "daylight_savings_status",
    "electricity_pricing",
    "community_net_power_kw",
    "community_import_power_kw",
    "community_export_power_kw",
    "community_net_energy_kwh_step",
    "community_import_energy_kwh_step",
    "community_export_energy_kwh_step",
    "community_pv_power_kw",
    "community_pv_energy_kwh_step",
    "community_load_power_kw",
    "community_load_energy_kwh_step",
    "community_shared_energy_kwh",
    "community_shared_energy_kwh_step",
}
_DR = {
    "dr_active",
    "dr_issuer_code",
    "dr_direction",
    "dr_target_power_kw",
    "dr_baseline_power_kw",
    "dr_baseline_valid",
    "dr_time_remaining_hours",
    "dr_activation_price_eur_per_kwh",
    "dr_shortfall_penalty_eur_per_kwh",
    "dr_previous_delivered_power_kw",
    "dr_previous_shortfall_power_kw",
}
_GRID_HEADROOM = re.compile(r"charging_(?:building|phase_(L[123]))_(export_)?headroom_kw$")
_CHARGER_DERIVED = {
    "hours_until_departure",
    "energy_to_required_soc_kwh",
    "required_average_power_kw",
    "avg_power_to_departure_kw",
    "charging_slack_kw",
    "charging_priority_ratio",
    "connected_ev_energy_available_kwh",
    "connected_ev_energy_to_full_kwh",
}
_PROGRAMME_DERIVED = {
    "slack_steps",
    "slack_ratio",
    "urgency_ratio",
    "hours_until_latest_start",
    "hours_until_deadline",
    "hours_until_earliest_start",
    "must_start_now",
}
# The allowlist is intentionally independent of the simulator's full feature
# registry. New diagnostics do not become policy inputs through regeneration.
_CLOCK = set(
    "month day_type hour minute minutes seconds hour_sin hour_cos day_type_sin day_type_cos month_sin month_cos seconds_of_day_sin seconds_of_day_cos is_weekend".split()
)
_FEEDBACK = {"last_applied_power_kw", "applied_power_kw", "applied_energy_kwh_step"}
_PHASES = {f"phase_connection_L{i}" for i in (1, 2, 3)}
_SITE = set(
    "non_shiftable_load solar_generation electricity_pricing available_grid_power electrical_storage_soc electrical_storage_soc_ratio net_power_kw charging_total_service_power_kw import_power_kw export_power_kw pv_power_kw pv_surplus_power_kw pv_surplus_energy_kwh_step building_import_headroom_kw building_export_headroom_kw".split()
)
# Pre-arrival information requires a received mobility notice. The simulator's
# charger schedule is generated from the eventual session and has no receipt.
ARRIVAL_NOTICE_FIELDS = {
    "incoming_state",
    "incoming_ev_estimated_arrival_time_step",
    "incoming_ev_estimated_soc_arrival",
}
_CHARGER = ARRIVAL_NOTICE_FIELDS | set(
    "connected_state connected_ev_soc connected_ev_required_soc_departure connected_ev_battery_capacity_kwh connected_ev_departure_time_step connected_ev_soc_min_ratio connected_ev_battery_nominal_power_kw hours_until_departure last_charged_kwh max_charging_power_kw min_charging_power_kw max_discharging_power_kw min_discharging_power_kw charger_efficiency_ratio charge_efficiency_at_max_ratio discharge_efficiency_at_max_ratio".split()
)
_STORAGE = set(
    "soc capacity_kwh degraded_capacity_kwh nominal_power_kw max_charge_power_kw max_discharge_power_kw min_charge_power_kw min_discharge_power_kw soc_min_ratio efficiency_ratio round_trip_efficiency_ratio one_way_efficiency_ratio current_efficiency_ratio".split()
)
_PROGRAMME = set(
    "pending running can_start deadline_missed earliest_start_time_step latest_start_time_step deadline_time_step cycle_duration_steps cycle_energy_kwh remaining_energy_kwh current_step_energy_kwh priority must_run cycle_average_power_kw cycle_peak_power_kw cycle_peak_step_offset_ratio remaining_duration_steps start_energy_kwh_step start_power_kw current_step_power_kw last_start_applied".split()
)
_ALLOWED = {
    "community_aggregate_service": _SHARED | _CLOCK | _DR,
    "building_meter": _SITE | _CLOCK | _DR,
    "stationary_battery": _STORAGE | _FEEDBACK | _PHASES,
    "bidirectional_ev_charger": _CHARGER | _CHARGER_DERIVED | _FEEDBACK | _PHASES,
    "ev_charger": _CHARGER | _CHARGER_DERIVED | _FEEDBACK | _PHASES,
    "deferrable_appliance": _PROGRAMME | _PROGRAMME_DERIVED | _PHASES,
    "pv_monitor": {
        "installed_power_kw",
        "generation_power_kw",
        "generation_energy_kwh_step",
        "power",
    },
}


def announced_runtime_status(status):
    """Release only fault causes disclosed to Chapter 7 controllers."""

    # SoftCPS exposes an event ledger to auditors. The same perturbed
    # reading must reach the policy without diagnosing a stuck meter,
    # clipped sensor, measurement noise, forecast bias or schedule error.
    def announced(record, domain):
        mode = record.get("fault_mode")
        if mode is None:
            return True  # A measured connection/quality flag has no simulator event cause.
        mode = str(mode).lower()
        return (
            mode in {"missing", "unavailable", "outage", "power_outage", "grid_outage"}
            or domain == "ACTUATOR_CHANNEL"
            and mode in {"dropout", "delay", "stuck"}
        )

    filtered = dict(status)
    collections = {
        "active_events": None,
        "asset_connections": "ASSET_CONNECTION",
        "asset_availability": "ASSET_AVAILABILITY",
        "sensor_channels": "SENSOR_CHANNEL",
        "actuator_channels": "ACTUATOR_CHANNEL",
        "communication_links": "COMMUNICATION_LINK",
        "value_quality": "VALUE_QUALITY",
    }
    active = {r.get("event_id"): r for r in status.get("active_events", ())}
    for collection, domain in collections.items():
        kept = []
        for row in status.get(collection, ()) or ():
            ids = tuple(
                dict.fromkeys(i for i in (row.get("event_id"), *(row.get("event_ids") or ())) if i)
            )
            # A row referencing a hidden event must not reveal that event
            # merely because its own fault_mode is null or another event co-occurs.
            permitted = [
                i
                for i in ids
                if i not in active or announced(active[i], active[i].get("event_domain", domain))
            ]
            if ids and not permitted:
                continue
            metadata = {k: v for k, v in row.items() if v is not None}
            if announced(metadata, metadata.get("event_domain", domain)):
                visible = dict(row)
                if permitted and "event_ids" in visible:
                    visible["event_ids"] = permitted
                if permitted and "event_id" in visible:
                    visible["event_id"] = permitted[0]
                kept.append(visible)
        filtered[collection] = kept
    return filtered


def resolve_service_contract(commissioned, mounted, published_import_kw):
    """Resolve the current site and phase ratings using the mounted service contract."""
    declaration = {key: row for key, row in commissioned.items() if key != "variable_import"}
    sources = {}
    for key, row in mounted.items():
        if key != "variable_import":
            declaration[key] = row
            sources[key] = "mounted_electrical_service"
    if mounted.get("variable_import") or (
        "variable_import" not in mounted and commissioned.get("variable_import")
    ):
        rating = published_import_kw
        if rating is not None and (not math.isfinite(rating) or rating < 0):
            rating = None
        ceiling = declaration.get("grid_import", {}).get("max")
        if rating is not None and ceiling is not None:
            rating = min(rating, ceiling)
        declaration["grid_import"] = {"unit": "kW", "max": rating}
        sources["grid_import"] = (
            "unpublished_variable_import" if rating is None else "current_available_grid_power"
        )
    return declaration, sources


def released_field(sensor_type, field):
    if field in _ALLOWED.get(sensor_type, ()):
        return True
    if sensor_type in {"building_meter", "community_aggregate_service"} and re.fullmatch(
        r"forecast_price_next_\d+[mh]", field
    ):
        return True
    if sensor_type == "building_meter" and re.fullmatch(
        r"forecast_(?:load|pv)_next_\d+[mh]_kw", field
    ):
        return True
    return sensor_type == "building_meter" and bool(
        _GRID_HEADROOM.fullmatch(field) or re.fullmatch(r"charging_phase_L[123]_power_kw", field)
    )


_known_field = lru_cache(maxsize=1024)(released_field)


def _same_float(left, right):
    return (
        type(left) is float
        and type(right) is float
        and left == right
        and (left != 0.0 or math.copysign(1, left) == math.copysign(1, right))
    )


def _derived(template, sources, function, *, update=replace):
    # Propagate validity, the worst health and oldest reading in a single
    # pass. Derived fields often depend on the very same scalar meters.
    args = []
    health = HealthState.HEALTHY
    age = None
    estimated = False
    for part in sources:
        if (
            part is None
            or not part.valid
            or len(part.values) != 1
            or not math.isfinite(part.values[0])
        ):
            return update(
                template,
                values=(0.0,),
                valid=False,
                health=HealthState.MISSING,
                validity_reasons=("observed_dependency_unavailable",),
            )
        args.append(part.values[0])
        if part.health is not health and HEALTH_SEVERITY[part.health] > HEALTH_SEVERITY[health]:
            health = part.health
        if age is None or part.age_seconds > age:
            age = part.age_seconds
        estimated = estimated or part.estimated
    value = function(*args)
    if value is None or not math.isfinite(value):
        return update(
            template,
            values=(0.0,),
            valid=False,
            health=HealthState.UNKNOWN,
            validity_reasons=("undefined_observed_quantity",),
        )
    value = float(value)
    age = 0.0 if age is None else age
    # Retain an immutable scalar only after evaluating every dependency,
    # including clocks and quality. Preserve signed zero in both floats.
    if (
        update is not replace
        and template.valid is True
        and template.health is health
        and template.estimated is bool(estimated)
        and template.validity_reasons == ()
        and len(template.values) == 1
        and _same_float(template.values[0], value)
        and _same_float(template.age_seconds, age)
    ):
        return template
    return update(
        template,
        values=(value,),
        valid=True,
        validity_reasons=(),
        health=health,
        age_seconds=age,
        estimated=bool(estimated),
    )


def _ev(part, fields, step_hours, *, derive, legacy=False):
    field = part.observation_id
    soc, capacity, target = (
        fields.get(k)
        for k in (
            "connected_ev_soc",
            "connected_ev_battery_capacity_kwh",
            "connected_ev_required_soc_departure",
        )
    )
    connected = fields.get("connected_state")
    if connected and connected.valid and connected.values[0] <= 0:
        if field == "hours_until_departure" and not legacy:
            return derive(part, (connected,), lambda _: None)
        return derive(part, (connected,), lambda _: 0.0)
    departure = derive(
        part,
        (connected, fields.get("connected_ev_departure_time_step")),
        lambda _, steps: steps * step_hours if steps >= 0 else None,
    )
    # SoftCPS supports countdowns ending at either zero or one on the last
    # connected interval. The released hour meter disambiguates the former.
    reported = fields.get("hours_until_departure")
    if (
        not legacy
        and departure.valid
        and reported is not None
        and reported.valid
        and math.isclose(reported.values[0], departure.values[0] + step_hours, abs_tol=1e-6)
    ):
        departure = derive(part, (departure, reported), lambda _, hours: hours)
    if field == "hours_until_departure":
        return departure
    if field == "connected_ev_energy_to_full_kwh":
        return derive(
            part,
            (connected, soc, capacity),
            lambda _, s, c: (1 - s) * c if 0 <= s <= 1 and c > 0 else None,
        )
    if field == "connected_ev_energy_available_kwh":
        return derive(
            part,
            (connected, soc, capacity, fields.get("connected_ev_soc_min_ratio")),
            lambda _, s, c, floor: max(s - floor, 0) * c if 0 <= s <= 1 and c > 0 else None,
        )
    energy = derive(
        part,
        (connected, soc, capacity, target),
        lambda _, s, c, t: max(t - s, 0) * c if 0 <= s <= 1 and 0 <= t <= 1 and c > 0 else None,
    )
    if field == "energy_to_required_soc_kwh":
        return energy
    average = derive(
        part,
        (energy, departure),
        lambda e, h: e / max(h, 1.0e-6)
        if legacy
        else (e / h if h > 0 else 0.0 if e == 0 else None),
    )
    if field in {"required_average_power_kw", "avg_power_to_departure_kw"}:
        return average
    return derive(
        part,
        (average, fields.get("max_charging_power_kw")),
        (lambda avg, cap: cap - avg)
        if field == "charging_slack_kw"
        else (lambda avg, cap: min(avg / cap, 1.0) if cap > 0 else float(avg > 0)),
    )


def _programme(part, fields, now, hours, *, derive):
    name = part.observation_id
    if "latest_start_time_step" not in fields:
        if name == "slack_ratio":
            return derive(part, (fields.get("urgency_ratio"),), lambda urgency: 1.0 - urgency)
        return part
    if name.startswith("hours_until_"):
        field = name.removeprefix("hours_until_") + "_time_step"
        return derive(
            part,
            (fields.get(field),),
            lambda step: max(step - now, 0) * hours if step >= 0 else None,
        )
    end = fields.get("latest_start_time_step")
    slack = derive(part, (end,), lambda stop: max(stop - now, 0) if stop >= 0 else None)
    if name == "slack_steps":
        return slack
    if name == "must_start_now":
        return derive(part, (slack, fields.get("pending")), lambda s, p: float(s == 0 and p > 0))
    ratio = derive(
        part,
        (slack, end, fields.get("earliest_start_time_step")),
        lambda s, b, a: min(1.0, s / max(b - a, 1)) if 0 <= a <= b else None,
    )
    return ratio if name == "slack_ratio" else derive(part, (ratio,), lambda r: 1 - r)


def _policy_reading(part, update):
    if part.valid and (
        (
            part.unit in {"fraction", "boolean"}
            and (
                not 0 <= part.values[0] <= 1
                if len(part.values) == 1
                else any(not 0 <= x <= 1 for x in part.values)
            )
        )
        or (
            part.observation_id
            in {
                "connected_ev_departure_time_step",
                "earliest_start_time_step",
                "latest_start_time_step",
                "deadline_time_step",
                "hours_until_departure",
                "hours_until_earliest_start",
                "hours_until_latest_start",
                "hours_until_deadline",
            }
            and any(x < 0 for x in part.values)
        )
    ):
        part = update(
            part,
            values=(0.0,) * len(part.values),
            valid=False,
            health=HealthState.UNKNOWN,
            validity_reasons=("outside_observed_range",),
        )
    # Invalid channels keep their health and age, never the hidden value.
    elif not part.valid and not (len(part.values) == 1 and _same_float(part.values[0], 0.0)):
        part = update(part, values=(0.0,) * len(part.values))
    return policy_normalisation(part, update)


def policy_normalisation(part, update):
    """Apply the policy's fixed scale independently of measurement validity."""
    if part.normalisation != "identity" and (
        part.unit in {"boolean", "fraction"}
        or part.observation_id.endswith(("_sin", "_cos"))
        or part.observation_id
        in {"dr_direction", "dr_issuer_code", "day_type", "is_weekend", "daylight_savings_status"}
    ):
        part = update(part, normalisation="identity")
    return part


def release_parts(
    parts,
    registry,
    *,
    seconds,
    now,
    active_actuators=None,
    active_sensors=None,
    declarations=None,
    received_notices=(),
    native_policy_price_only=False,
    update=replace,
):
    """Derive features per sensor, propagating missingness through every dependency."""
    derive = _derived if update is replace else partial(_derived, update=update)
    eligible = released_field if update is replace else _known_field
    balances = None if update is replace else {}
    records = defaultdict(dict)
    selected = []
    for part in parts:
        if part.policy_input and eligible(part.sensor_type, part.observation_id):
            records[(part.owner_agent_id, part.sensor_id)][part.observation_id] = part
            selected.append(part)
    hours = seconds / 3600.0
    result = []
    for part in selected:
        field = part.observation_id
        if native_policy_price_only and (
            field.startswith("forecast_load_next_") or field == "dr_baseline_valid"
        ):
            continue
        if field in ARRIVAL_NOTICE_FIELDS and part.part_id not in received_notices:
            continue
        fields = records[part.owner_agent_id, part.sensor_id]
        if (
            part.sensor_type in {"bidirectional_ev_charger", "ev_charger"}
            and field in _CHARGER_DERIVED
        ):
            part = _ev(part, fields, hours, derive=derive, legacy=native_policy_price_only)
        elif part.sensor_type == "deferrable_appliance" and field in _PROGRAMME_DERIVED:
            part = _programme(part, fields, now, hours, derive=derive)
        elif part.sensor_type == "building_meter":
            part = _site_meter(
                part,
                fields,
                records,
                registry.for_agent(part.owner_agent_id),
                hours,
                active_actuators,
                active_sensors,
                None if declarations is None else declarations[part.owner_agent_id],
                derive=derive,
                balances=balances,
            )
            if native_policy_price_only and field.startswith("forecast_pv_next_"):
                part = update(part, policy_input=False, use="safety_dependency")
        elif part.sensor_type == "pv_monitor" and field in {
            "generation_power_kw",
            "generation_energy_kwh_step",
        }:
            measured = records[part.owner_agent_id, "self"].get("solar_generation")
            part = derive(
                part,
                (measured,),
                lambda energy: abs(energy) / (hours if field == "generation_power_kw" else 1),
            )
        if not native_policy_price_only:
            if field == "dr_baseline_power_kw":
                part = derive(
                    part,
                    (part, fields.get("dr_baseline_valid")),
                    lambda value, valid: value if valid > 0 else None,
                )
            part = _policy_reading(part, update)
            if (
                part.sensor_type == "building_meter"
                and field == "non_shiftable_load"
                and part.unit in {"kWh", "kW"}
            ):
                # Native load_power_kw includes flexible loads. This meter
                # represents only the site's measured non-shiftable demand.
                name = "non_shiftable_load_power_kw"
                power = update(
                    part,
                    part_id=part.part_id + "_power_kw",
                    observation_id=name,
                    feature_names=(name,),
                    unit="kW",
                )
                factor = 1 / hours if part.unit == "kWh" else 1.0
                result.append(derive(power, (part,), lambda value: value * factor))
        result.append(part)
    return tuple(result)


@lru_cache(maxsize=256)
def _meter_routing(field):
    """Only field names are static. Read the actual phase and rating each time."""
    alias = {
        "building_import_headroom_kw": "charging_building_headroom_kw",
        "building_export_headroom_kw": "charging_building_export_headroom_kw",
    }
    match = _GRID_HEADROOM.fullmatch(alias.get(field, field))
    phase_meter = re.fullmatch(r"charging_phase_(L[123])_power_kw", field)
    if (
        not match
        and not phase_meter
        and field
        not in {
            "net_power_kw",
            "charging_total_service_power_kw",
            "import_power_kw",
            "export_power_kw",
        }
    ):
        return None
    phase = match[1] if match else phase_meter[1] if phase_meter else None
    export = bool(match and match[2])
    return bool(match), phase, export


def _site_meter(
    part,
    fields,
    records,
    spec,
    hours,
    active_actuators,
    active_sensors,
    declaration,
    *,
    derive,
    balances,
):
    declaration = spec.constraints if declaration is None else declaration
    field = part.observation_id
    if field in {"electrical_storage_soc", "electrical_storage_soc_ratio"}:
        meters = [
            records.get((part.owner_agent_id, sensor.sensor_id), {}).get("soc")
            for sensor in spec.sensors
            if sensor.sensor_type == "stationary_battery"
            and (
                active_sensors is None or (part.owner_agent_id, sensor.sensor_id) in active_sensors
            )
        ]
        return derive(part, meters if len(meters) == 1 else (None,), lambda soc: soc)
    demand = fields.get("non_shiftable_load")
    pv = fields.get("solar_generation")
    if field == "pv_power_kw":
        return derive(part, (pv,), lambda x: abs(x) / hours)
    if field in {"pv_surplus_energy_kwh_step", "pv_surplus_power_kw"}:
        return derive(
            part,
            (pv, demand),
            lambda p, d: max(abs(p) - d, 0) / (hours if field.endswith("power_kw") else 1),
        )
    routing = _meter_routing(field)
    if routing is None:
        return part
    match, phase, export = routing
    rating = None
    if match:
        side = "export" if export else "import"
        rating = declaration.get(("phase_" if phase else "grid_") + side, {}).get("max")
        if phase and rating is not None:
            rating = rating.get(phase)
        if rating is None:
            return derive(part, (None,), lambda x: x)
    share = spec.constraints.get("background_phase_weights", {}).get(phase) if phase else 1.0
    # Without a known phase allocation there is no phase measurement of net
    # demand. For one-sided certification put all adverse flow on that phase.
    if share is None and not match:
        return derive(part, (None,), lambda x: x)

    def apply_rating(net):
        if match:
            return rating + net if export else rating - net
        if field == "import_power_kw":
            return max(net, 0)
        if field == "export_power_kw":
            return max(-net, 0)
        return net

    # A measured balance can feed both directional limits in this frame.
    # Missing PV or an unknown phase split requires direction-specific bounds.
    reusable = balances is not None and share is not None and pv is not None and pv.valid
    key = part.owner_agent_id, part.sensor_id, phase
    if reusable and key in balances:
        return derive(part, (balances[key],), apply_rating)
    dweight = (0.0 if export else 1.0) if share is None else share
    pweight = (1.0 if export else 0.0) if share is None else share
    if (pv is None or not pv.valid) and match:
        if export:
            ratings = [
                records.get((part.owner_agent_id, sensor.sensor_id), {}).get("installed_power_kw")
                for sensor in spec.sensors
                if sensor.sensor_type == "pv_monitor"
                and (
                    active_sensors is None
                    or (part.owner_agent_id, sensor.sensor_id) in active_sensors
                )
            ]
            solar = derive(part, ratings, lambda *power: sum(power))
        else:
            solar = derive(part, (), lambda: 0.0)
    else:
        solar = derive(part, (pv,), lambda kwh: abs(kwh) / hours)
    terms = [demand, solar]
    weights = [dweight / hours, -pweight]
    for actuator in spec.actuators:
        if (
            active_actuators is not None
            and (part.owner_agent_id, actuator.actuator_id) not in active_actuators
        ):
            continue
        meter = records.get((part.owner_agent_id, actuator.actuator_id))
        meter = meter or {}
        if actuator.group_type == "deferrable":
            running = meter.get("running")
            if running and running.valid and running.values[0] <= 0.5:
                power = derive(part, (running,), lambda _: 0.0)
            else:
                power = meter.get("current_step_power_kw")
        else:
            power = meter.get("applied_power_kw", meter.get("last_applied_power_kw"))
        weight = dict(actuator.phase_weights).get(phase, 0.0) if phase else 1.0
        if phase and not actuator.phase_weights:
            # Unknown routing cannot be silently assumed to carry no power.
            return derive(part, (None,), lambda x: x)
        if weight:
            terms.append(power)
            weights.append(weight)

    def measured(*values):
        return sum(w * v for w, v in zip(weights, values, strict=True))

    if reusable:
        balance = derive(part, terms, measured)
        if balance.valid:
            balances[key] = balance
            return derive(part, (balance,), apply_rating)
    return derive(part, terms, lambda *values: apply_rating(measured(*values)))
