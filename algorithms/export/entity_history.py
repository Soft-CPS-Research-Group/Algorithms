"""Causal meter and compiler state preceding the first exported observation."""

from algorithms.export.portable import decode, encode
from algorithms.ti_marl.runtime.forecasts import PhysicalForecastFeedback
from algorithms.ti_marl.runtime.passive_export import PassiveExportFeedback
from algorithms.ti_marl.runtime.programme_envelope import ProgrammeMeterEnvelope

METERS = {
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
            "meters": {},
            "passive_kw": {},
        }
        for name in METERS:
            meters = getattr(forecast, name)
            if meters is not None and site in meters:
                item["meters"][name] = vars(meters[site])
        for name in ("rule", "rb", "fallback"):
            last = getattr(getattr(unit, name, None), "_last_passive_kw", {})
            if site in last:
                item["passive_kw"][name] = last[site]
        by_site[site] = encode(item)
    return {
        "last_timestamp": forecast.last_timestamp,
        "sites": by_site,
        "compiler": encode(unit.compiler.checkpoint_state()),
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
    for site, packed in state["sites"].items():
        item = decode(packed)
        for block, reading in item["load"].items():
            forecast.history.setdefault(block, {})[site] = reading
        for name, fields in item["meters"].items():
            meter = METERS[name]()
            allowed = set(vars(meter))
            if isinstance(meter, PhysicalForecastFeedback):
                allowed.update(("area", "cursor"))
            if not fields.keys() <= allowed:
                raise ValueError("Unknown physical forecast state")
            vars(meter).update(fields)
            getattr(forecast, name)[site] = meter
        for name, value in item["passive_kw"].items():
            if name not in ("rule", "rb", "fallback"):
                raise ValueError("Unknown rule meter")
            getattr(unit, name)._last_passive_kw[site] = value
    unit.compiler.load_checkpoint_state(decode(state["compiler"]))
