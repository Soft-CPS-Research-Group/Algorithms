"""Bind whole-site balances once per validated, scalar comparator table layout."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from operator import itemgetter

from algorithms.comparators.observed_view import _meter_routing
from algorithms.ti_marl.contracts.models import LocalConstraint
from algorithms.ti_marl.runtime.reservation_inputs import physical_reading


def grid_pair(site, groups, readings, declaration, sources):
    """Resolve two whole-site limits when no phase or subgroup needs splitting."""
    if (
        len(groups) != 1
        or len(readings) != 3
        or declaration.keys() != {"grid_import", "grid_export"}
    ):
        return None
    group = groups[0]
    incoming = outgoing = applied = None
    for part in readings:
        if part.unit != "kW" or part.scope != "local" or not physical_reading(part):
            return None
        name = part.observation_id
        if (
            name in {"applied_power_kw", "last_applied_power_kw"}
            and part.sensor_id == group.module_id
        ):
            applied = float(part.values[0])
        elif part.sensor_type == "building_meter":
            if name in {"building_import_headroom_kw", "charging_building_headroom_kw"}:
                incoming = part.values[0]
            elif name in {"building_export_headroom_kw", "charging_building_export_headroom_kw"}:
                outgoing = part.values[0]
    if incoming is None or outgoing is None or applied is None:
        return None
    limits = []
    for side, kind, measured, running in (
        ("grid_import", "charging_headroom_kw", incoming, applied),
        ("grid_export", "export_headroom_kw", outgoing, -applied),
    ):
        spec = declaration[side]
        if spec.get("members") or spec.get("max") is None:
            return None
        rating = float(spec["max"])
        # Undo only the current flow in this direction. Preserve the order
        # used by the general headroom calculation, including signed zeros.
        available = max(float(measured), 0.0) + (running if running > 0 else 0)
        net = rating - measured
        limits.append(
            LocalConstraint(
                f"{site}:{kind}",
                site,
                kind,
                upper_bound=min(available, max(rating, 0.0)),
                member_group_ids=(group.group_id,),
                nameplate_kw=rating,
                directional_meter_kw=-net if side == "grid_export" else net,
                rating_source=sources.get(side, "typed_interface"),
            )
        )
    return limits


@dataclass(frozen=True, slots=True)
class MeterProjection:
    """Only table values and current service ratings may vary within a binding.

    The ordinary release supplies immutable templates, including health, age,
    provenance and normalisation. A new table plan discards the binding.
    """

    hours: float
    columns: itemgetter
    fractions: tuple
    meters: tuple
    health: dict

    @classmethod
    def bind(cls, parts, released, registry, active, seconds):
        indexes = {}
        fractions = []
        for i, part in enumerate(parts):
            name = part.observation_id
            key = part.owner_agent_id, part.sensor_id, name
            if (
                key in indexes
                or len(part.values) != 1
                or part.sensor_type
                not in {"building_meter", "stationary_battery", "community_aggregate_service"}
                or name == "dr_baseline_power_kw"
            ):
                return None
            indexes[key] = i
            if part.unit in {"fraction", "boolean"}:
                fractions.append(i)

        columns, health = [], {}
        outputs = defaultdict(list)
        for pos, part in enumerate(released):
            site, sensor, name = part.owner_agent_id, part.sensor_id, part.observation_id
            if not part.valid:
                return None
            health[site, f"{sensor}.{part.channel_id}.{name}"] = part.health
            power = name == "non_shiftable_load_power_kw"
            i = indexes[site, sensor, "non_shiftable_load" if power else name]
            columns.append(i)
            route = _meter_routing(name) if part.sensor_type == "building_meter" else None
            if power or route is not None or name == "pv_power_kw":
                if part.unit != "kW" or (route and route[1] is not None):
                    return None
                outputs[site, sensor].append((pos, part, route))
            elif (
                name
                in {
                    "electrical_storage_soc",
                    "electrical_storage_soc_ratio",
                    "pv_surplus_energy_kwh_step",
                    "pv_surplus_power_kw",
                }
                or parts[i] is not part
            ):
                return None
        if not outputs or len(columns) < 2:
            return None

        meters = []
        for (site, sensor), targets in outputs.items():
            demand = indexes.get((site, sensor, "non_shiftable_load"))
            solar = indexes.get((site, sensor, "solar_generation"))
            if demand is None or solar is None:
                return None
            powers = []
            for actuator in registry.for_agent(site).actuators:
                key = site, actuator.actuator_id
                if key not in active:
                    continue
                source = indexes.get(
                    (*key, "applied_power_kw"), indexes.get((*key, "last_applied_power_kw"))
                )
                if source is None or actuator.group_type == "deferrable":
                    return None
                powers.append(source)
            meters.append((site, demand, solar, tuple(powers), tuple(targets)))
        return cls(seconds / 3600.0, itemgetter(*columns), tuple(fractions), tuple(meters), health)

    def release(self, parts, declarations, copy):
        # A range failure must go through the full masking and safety path.
        for i in self.fractions:
            if not 0 <= parts[i].values[0] <= 1:
                return None
        result = list(self.columns(parts))
        factor = 1.0 / self.hours
        for site, demand, solar, powers, targets in self.meters:
            load = parts[demand].values[0]
            pv = abs(parts[solar].values[0]) / self.hours
            # Keep the original operation order, including Python's sum
            # and the different unit conversion used by the load channel.
            net = sum((factor * load, -pv, *(parts[i].values[0] for i in powers)))
            if not isfinite(net):
                return None
            for pos, template, route in targets:
                name = template.observation_id
                if route and route[0]:
                    export = route[2]
                    side = "grid_export" if export else "grid_import"
                    rating = declarations[site].get(side, {}).get("max")
                    if rating is None:
                        return None
                    value = rating + net if export else rating - net
                elif name == "non_shiftable_load_power_kw":
                    value = load * factor if parts[demand].unit == "kWh" else load
                elif name == "pv_power_kw":
                    value = pv
                elif name == "import_power_kw":
                    value = max(net, 0)
                elif name == "export_power_kw":
                    value = max(-net, 0)
                else:
                    value = net
                if not isfinite(value):
                    return None
                result[pos] = copy(template, {"values": (float(value),)})
        return tuple(result)
