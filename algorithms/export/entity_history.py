"""Causal meter and compiler state preceding the first exported observation."""

from dataclasses import asdict

from algorithms.export.portable import decode, encode
from algorithms.ti_marl.compiler.compiler import _ChargerCommitment
from algorithms.ti_marl.contracts.models import ActionGroupInstance, ActionPortInstance
from algorithms.ti_marl.runtime.forecasts import PhysicalForecastFeedback
from algorithms.ti_marl.runtime.issued_forecasts import DeliveryWindow
from algorithms.ti_marl.runtime.net_meter import NetMeterBounds
from algorithms.ti_marl.runtime.passive_export import PassiveExportFeedback
from algorithms.ti_marl.runtime.programme_envelope import ProgrammeMeterEnvelope

METERS = {
    "net_meters": NetMeterBounds,
    "feedback": PhysicalForecastFeedback,
    "export_feedback": PassiveExportFeedback,
    "historical_export_feedback": PassiveExportFeedback,
    "programme_feedback": ProgrammeMeterEnvelope,
}


def capture(unit):
    state = capture_runtime(unit, unit._attachment["metadata"]["building_names"])
    state["initial_population"] = (
        unit.initial_population if hasattr(unit.settings, "reference_sites") else None
    )
    return state


def capture_runtime(unit, sites):
    forecast = unit.forecasts
    by_site = {}
    for site in sites:
        item = {
            "load": {block: rows[site] for block, rows in forecast.history.items() if site in rows},
            "policy_load": {b: rows[site] for b, rows in forecast.policy_history.items() if site in rows},
            "pv": {b: rows[site] for b, rows in forecast.pv_history.items() if site in rows},
            "policy_pv": {b: rows[site] for b, rows in forecast.policy_pv_history.items() if site in rows},
            "margin": forecast.issued_margins.get(site),
            "deliveries": [row for _, row in forecast.live.records.get(site, ())],
            "stuck": {key: value for key, value in forecast.disturbances.stuck.items() if key[1] == site},
            "meters": {},
            "demand_kw": {},
        }
        for name in METERS:
            meters = getattr(forecast, name)
            if meters is not None and site in meters:
                item["meters"][name] = vars(meters[site])
        for name in ("rule", "rb", "fallback"):
            last = getattr(getattr(unit, name, None), "_last_demand_kw", {})
            if site in last:
                item["demand_kw"][name] = last[site]
        by_site[site] = encode(item)
    compiler = dict(unit.compiler.checkpoint_state())
    compiler["charger_commitments"] = {key: asdict(value) for key, value in compiler.get("charger_commitments", {}).items()}
    return {
        "calibration_cutoff": forecast.calibration_cutoff,
        "last_timestamp": forecast.last_timestamp,
        "sites": by_site,
        "compiler": encode(compiler),
    }


def restore(unit, state, sites):
    population = state["initial_population"]
    if population is not None:
        expected = unit.settings.reference_sites
        if type(population) is not int or population < 1 or expected not in (None, population):
            raise ValueError("Invalid episode reference population")
        unit.initial_population = population
    restore_runtime(unit, state, sites)


def restore_runtime(unit, state, sites):
    forecast = unit.forecasts
    if set(state["sites"]) != set(sites):
        raise ValueError("Meter history belongs to a different building inventory")
    forecast.last_timestamp = state["last_timestamp"]
    forecast.calibration_cutoff = state.get("calibration_cutoff", forecast.last_timestamp)
    for site, packed in state["sites"].items():
        item = decode(packed)
        for block, reading in item["load"].items():
            forecast.history.setdefault(block, {})[site] = reading
        for block, reading in item.get("policy_load", item["load"]).items():
            forecast.policy_history.setdefault(block, {})[site] = reading
        for block, reading in item.get("pv", {}).items():
            forecast.pv_history.setdefault(block, {})[site] = reading
        for block, reading in item.get("policy_pv", {}).items():
            forecast.policy_pv_history.setdefault(block, {})[site] = reading
        if item.get("margin") is not None:
            forecast.issued_margins[site] = item["margin"]
        deliveries = item.get("deliveries", [])
        if deliveries:
            forecast.live.records[site] = [(DeliveryWindow.from_record(row), row) for row in deliveries]
        forecast.disturbances.stuck.update(item.get("stuck", {}))
        for name, fields in item["meters"].items():
            meter = METERS[name]()
            allowed = set(vars(meter))
            if isinstance(meter, PhysicalForecastFeedback):
                allowed.update(("area", "cursor"))
            if not fields.keys() <= allowed:
                raise ValueError("Unknown physical forecast state")
            vars(meter).update(fields)
            getattr(forecast, name)[site] = meter
        if item.get("passive_kw"):
            raise ValueError("Legacy net passive power cannot restore a gross demand meter")
        for name, value in item.get("demand_kw", {}).items():
            if name not in ("rule", "rb", "fallback"):
                raise ValueError("Unknown rule meter")
            getattr(unit, name)._last_demand_kw[site] = value
    compiler = decode(state["compiler"])
    for key, item in compiler.get("charger_commitments", {}).items():
        group = item["group"]
        ports = tuple(ActionPortInstance(**port) for port in group["ports"])
        compiler["charger_commitments"][key] = _ChargerCommitment(
            **{**item, "group": ActionGroupInstance(**{**group, "ports": ports})}
        )
    unit.compiler.load_checkpoint_state(compiler)
