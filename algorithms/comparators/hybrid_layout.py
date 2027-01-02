"""Fixed inventory rows, their mixed action masks and the shared reconciliation."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain

import numpy as np

from algorithms.comparators.constructor import MODES
from algorithms.comparators.forecast_inputs import policy_arrays
from algorithms.comparators.observation_features import (
    EMPTY_READING,
    FORECAST_WIDTH,
    READING_WIDTH,
    reading_features,
)
from algorithms.comparators.observed_view import released_field
from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle, ObservationPart
from algorithms.ti_marl.runtime.forecasts import (
    ELECTRICAL_BOUNDARIES,
    PUBLISHED_FAULTS,
    physical_envelope_features,
    site_fault_indicators,
)

OUTLOOK_WIDTH = 3 * 96 * FORECAST_WIDTH + 8
# Closed ports and unconfirmed commands remain observable even for idle equipment.
GROUP_WIDTH = 19
# Physical boundaries have a semantic position. Group constraints are ordered
# by their slot memberships, independent of site and equipment identifiers.


def topology_width(nslots, group_limits):
    return (
        len(PUBLISHED_FAULTS)
        + (len(ELECTRICAL_BOUNDARIES) + group_limits) * (5 + nslots)
        + len(ELECTRICAL_BOUNDARIES) * 96 * 2
    )


def topology_vector(snapshot, site, slots, width, group_limits, *, site_limits=None):
    members = {slot.group_id: i for i, slot in enumerate(slots) if slot}
    result = np.zeros(topology_width(width, group_limits), dtype=np.float32)
    matrix_size = (len(ELECTRICAL_BOUNDARIES) + group_limits) * (5 + width)
    matrix = result[:matrix_size].reshape(-1, 5 + width)
    result[matrix_size : -len(PUBLISHED_FAULTS)] = physical_envelope_features(snapshot, site)
    result[-len(PUBLISHED_FAULTS) :] = site_fault_indicators(snapshot, site)
    limits = []
    if site_limits is None:
        site_limits = (c for c in getattr(snapshot, "constraints", ()) if c.owner_agent_id == site)
    for limit in site_limits:
        coefficients = dict(limit.member_group_coefficients) or dict.fromkeys(
            limit.member_group_ids, 1.0
        )
        weights = tuple(coefficients.get(slot.group_id, 0.0) if slot else 0.0 for slot in slots)
        if limit.constraint_type == "group_import_limit_kw":
            if any(key in members for key in coefficients):
                limits.append((weights, limit.upper_bound, limit))
            continue
        key = limit.constraint_id.removeprefix(site + ":")
        if key not in ELECTRICAL_BOUNDARIES:
            raise ValueError(f"Unknown electrical boundary {key}")
        index = ELECTRICAL_BOUNDARIES.index(key)
        write_limit(matrix[index], limit, weights)
    if len(limits) > group_limits:
        raise ValueError("More shared charger limits than the trained inventory supports")
    for row, (weights, _, limit) in enumerate(sorted(limits, key=lambda x: (x[0], x[1] or 0))):
        write_limit(matrix[len(ELECTRICAL_BOUNDARIES) + row], limit, weights)
    return result


def write_limit(row, limit, weights):
    row[:5] = (
        float(limit.active),
        np.arcsinh(limit.upper_bound or 0),
        limit.upper_bound is not None,
        np.arcsinh(limit.nameplate_kw or 0),
        limit.nameplate_kw is not None,
    )
    row[5 : 5 + len(weights)] = weights


def group_features(group):
    if group is None:
        return (0.0,) * GROUP_WIDTH
    available = {port.mode for port in group.ports if port.valid}
    modes = MODES[group.group_type]
    phases = dict(getattr(group, "phase_weights", ()))
    return (
        1.0,
        float(group.enabled),
        float(group.output_unconfirmed),
        float(group.forced_mode is not None),
        float(group.degraded_mode is not None),
        *(float(i < len(modes) and modes[i] in available) for i in range(3)),
        *(
            np.arcsinh(getattr(group, name, 0.0))
            for name in ("max_charge_power_kw", "max_discharge_power_kw", "activation_power_kw")
        ),
        *(phases.get(phase, 0.0) for phase in ("L1", "L2", "L3")),
        *(
            bound
            for mode in (*modes[1:], None)[:2]
            for bound in next(
                ((p.lower_bound, p.upper_bound) for p in group.ports if p.mode == mode and p.valid),
                (0.0, 0.0),
            )
        ),
        float(getattr(group, "forced_fraction", None) or 0.0),
    )


@dataclass(frozen=True)
class Slot:
    group_id: str
    kind: str


class InventoryLayout:
    """Assign fixed sites and fixed equipment slots before the first policy decision."""

    def __init__(self, snapshot):
        self.sites = tuple(snapshot.agent_ids)
        self.slots = {
            site: tuple(
                Slot(g.group_id, g.group_type)
                for g in sorted(snapshot.groups_for(site), key=lambda group: group.group_id)
            )
            for site in self.sites
        }
        self.features = {
            site: tuple(
                sorted(
                    {
                        (p.sensor_id, p.channel_id, p.observation_id, index)
                        for p in snapshot.parts_for(site)
                        if p.policy_input
                        for index in range(len(p.values))
                    }
                )
            )
            for site in self.sites
        }
        self.group_limits = max(
            (
                sum(
                    limit.owner_agent_id == site
                    and limit.constraint_type == "group_import_limit_kw"
                    for limit in getattr(snapshot, "constraints", ())
                )
                for site in self.sites
            ),
            default=0,
        )
        self._set_dimensions()

    @classmethod
    def from_signature(cls, signature):
        layout = cls.__new__(cls)
        layout.group_limits, signature = signature
        layout.sites = tuple(site for site, _, _ in signature)
        layout.slots = {site: tuple(Slot(*slot) for slot in slots) for site, slots, _ in signature}
        layout.features = {site: fields for site, _, fields in signature}
        layout._set_dimensions()
        return layout

    def _set_dimensions(self):
        self.action_slots = max(1, max(map(len, self.slots.values())))
        self.group_limits = max(self.group_limits, self.action_slots)
        self.input_size = (
            max(map(len, self.features.values())) * READING_WIDTH
            + self.action_slots * GROUP_WIDTH
            + topology_width(self.action_slots, self.group_limits)
            + OUTLOOK_WIDTH
        )
        self.signature = (
            self.group_limits,
            tuple(
                (site, tuple((s.group_id, s.kind) for s in self.slots[site]), self.features[site])
                for site in self.sites
            ),
        )

    def surviving_slots(self, snapshot):
        # Absent equipment keeps its trained position but has only an idle action.
        current = {
            site: {g.group_id: g.group_type for g in snapshot.groups_for(site)}
            for site in self.sites
        }
        return {
            site: tuple(
                slot if current[site].get(slot.group_id) == slot.kind else None
                for slot in self.slots[site]
            )
            for site in self.sites
        }

    def active_slots(self, snapshot):
        current = {
            site: {group.group_id for group in snapshot.groups_for(site)}
            for site in snapshot.agent_ids
        }
        if set(current) != set(self.sites) or any(
            current[site] != {slot.group_id for slot in self.slots[site]} for site in current
        ):
            raise ValueError("A fixed-layout comparator cannot change its trained inventory")
        return self.slots

    def _ordered_readings(self, snapshot, site):
        values = readings(snapshot, site)
        return [values.get(key, EMPTY_READING) for key in self.features[site]]

    def view(self, snapshot):
        curves = {c.site: c for c in snapshot.outlooks}
        limits = defaultdict(list)
        for limit in getattr(snapshot, "constraints", ()):
            limits[limit.owner_agent_id].append(limit)
        result = np.zeros((len(self.sites), self.input_size), dtype=np.float32)
        for i, site in enumerate(self.sites):
            # Keep trained column order and the explicit missing-slot encoding.
            # Fill the section in one write instead of slicing per scalar.
            ordered = self._ordered_readings(snapshot, site)
            size = READING_WIDTH * len(ordered)
            result[i, :size] = np.fromiter(
                chain.from_iterable(ordered), dtype=np.float32, count=size
            )
            groups = {g.group_id: g for g in snapshot.groups_for(site)}
            section = topology_width(self.action_slots, self.group_limits)
            start = self.input_size - OUTLOOK_WIDTH - section - self.action_slots * GROUP_WIDTH
            for slot in self.slots[site]:
                result[i, start : start + GROUP_WIDTH] = group_features(groups.get(slot.group_id))
                start += GROUP_WIDTH
            result[i, -OUTLOOK_WIDTH - section : -OUTLOOK_WIDTH] = topology_vector(
                snapshot,
                site,
                self.slots[site],
                self.action_slots,
                self.group_limits,
                site_limits=limits[site],
            )
            result[i, -OUTLOOK_WIDTH:] = outlook_vector(
                curves.get(site), getattr(snapshot, "clock_seconds", 0.0)
            )
        return result


class CachedInventory(InventoryLayout):
    """Reuse scalar encodings when the compiler retains an immutable reading."""

    def _set_dimensions(self):
        super()._set_dimensions()
        self._columns = {
            site: {key: i for i, key in enumerate(fields)} for site, fields in self.features.items()
        }
        self._last_readings = {}

    def _ordered_readings(self, snapshot, site):
        columns = self._columns[site]
        previous = self._last_readings.get(site, {})
        current = {}
        ordered = [EMPTY_READING] * len(columns)
        for part in snapshot.parts_for(site):
            if not part.policy_input:
                continue
            if type(part) is not ObservationPart or len(part.values) != 1:
                return super()._ordered_readings(snapshot, site)
            entry = previous.get(part.part_id)
            if entry is None or entry[0] is not part:
                key = part.sensor_id, part.channel_id, part.observation_id, 0
                entry = part, columns.get(key), reading_features(part)
            current[part.part_id] = entry
            if entry[1] is not None:
                ordered[entry[1]] = entry[2]
        # Retain only the last site frame. Never write into a previous replay row.
        self._last_readings[site] = current
        return ordered


def readings(snapshot, site):
    result = {}
    for part in snapshot.parts_for(site):
        if part.policy_input:
            for i in range(len(part.values)):
                key = part.sensor_id, part.channel_id, part.observation_id, i
                result[key] = reading_features(part, i)
    return result


def outlook_vector(curve, clock_seconds):
    result = np.zeros(OUTLOOK_WIDTH, dtype=np.float32)
    if curve is None:
        return result
    readings = result[:-8].reshape(3, 96, FORECAST_WIDTH)
    admitted_values, admitted_quality = policy_arrays(curve)
    values = np.asarray(admitted_values, dtype=float)[:, :96]
    quality = admitted_quality[:, :96]
    valid = (quality > 0) & np.isfinite(values)
    readings[:, : values.shape[1], 0] = np.where(valid, np.arcsinh(values), 0.0)
    readings[:, : values.shape[1], 1] = np.where(valid, quality, 0)
    for i, stamp in enumerate((curve.issued_at_seconds, curve.received_at_seconds)):
        if stamp is not None:
            result[-8 + 2 * i] = np.log1p(max(clock_seconds - stamp, 0.0))
            result[-7 + 2 * i] = 1.0
    for i, amount in enumerate(getattr(curve, "calibration_error_kw", None) or ()):
        result[-4 + 2 * i] = np.arcsinh(amount)
        result[-3 + 2 * i] = 1.0
    return result


def inventory_masks(domains, sites, slots, width):
    modes = np.zeros((len(sites), width, 3), dtype=bool)
    bounds = np.zeros((len(sites), width, 3, 2), dtype=np.float32)
    modes[:, :, 0] = True
    for i, site in enumerate(sites):
        domain = domains[site]
        for j, slot in enumerate(slots[site]):
            if slot is None:
                continue
            modes[i, j] = False
            allowed = domain.equipment_modes(slot.group_id)
            for k, mode in enumerate(MODES[slot.kind]):
                if mode in allowed:
                    modes[i, j, k] = True
                    bounds[i, j, k] = domain.equipment_fraction_bounds(slot.group_id, mode)
    if not modes.any(axis=-1).all():
        raise ValueError("No physically available individual mode for a comparator slot")
    return modes, bounds


def bundles_for(sites, slots, modes, fractions):
    return tuple(
        LocalActionBundle(
            site,
            tuple(
                ActionDecision(
                    slot.group_id, MODES[slot.kind][int(mode)], float(fraction), int(mode)
                )
                for slot, mode, fraction in zip(slots[site], modes[i], fractions[i])
                if slot is not None
            ),
        )
        for i, site in enumerate(sites)
    )


class PaddedInventory:
    """Use the declared scalar policy fields in fixed per-type positions."""

    def __init__(self, settings, registry):
        self.counts = {
            "stationary_storage": settings.pad_storage,
            "ev_session": settings.pad_ev,
            "deferrable": settings.pad_deferrable,
        }
        fields = {kind: set() for kind in ("site", "pv", *self.counts)}
        for definition in registry.interfaces.values():
            types = {a.actuator_id: a.group_type for a in definition.actuators}
            for sensor in definition.sensors:
                kind = (
                    "pv"
                    if sensor.sensor_type == "pv_monitor"
                    else types.get(sensor.sensor_id, "site")
                )
                for part in sensor.observations:
                    if part.policy_input and released_field(
                        sensor.sensor_type, part.observation_id
                    ):
                        key = self.field_key(
                            kind, sensor.sensor_id, part.channel_id, part.observation_id
                        )
                        fields[kind].add(key)
                        if (
                            sensor.sensor_type == "building_meter"
                            and part.observation_id == "non_shiftable_load"
                            and part.unit in {"kW", "kWh"}
                        ):
                            fields[kind].add(
                                self.field_key(
                                    kind,
                                    sensor.sensor_id,
                                    part.channel_id,
                                    "non_shiftable_load_power_kw",
                                )
                            )
        self.spec = {kind: tuple(sorted(keys)) for kind, keys in fields.items()}
        self.group_limits = max(
            self.counts["ev_session"],
            max(
                (
                    sum(
                        bool(entry.get("members"))
                        for entry in getattr(d, "constraints", {}).values()
                    )
                    for d in registry.interfaces.values()
                ),
                default=0,
            ),
        )
        self._set_dimensions()

    @classmethod
    def from_signature(cls, signature):
        """Keep trained columns when the deployment declares fewer sensor types."""
        layout = cls.__new__(cls)
        layout.group_limits, counts, spec = signature
        layout.counts = dict(counts)
        layout.spec = dict(spec)
        layout._set_dimensions()
        return layout

    def _set_dimensions(self):
        self.action_slots = sum(self.counts.values())
        self.input_size = (
            READING_WIDTH * len(self.spec["site"])
            + 1
            + READING_WIDTH * len(self.spec["pv"])
            + sum(
                n * (GROUP_WIDTH + READING_WIDTH * len(self.spec[kind]))
                for kind, n in self.counts.items()
            )
            + OUTLOOK_WIDTH
            + topology_width(self.action_slots, self.group_limits)
        )
        self.signature = self.group_limits, tuple(self.counts.items()), tuple(self.spec.items())
        # Missing sensors carry UNKNOWN health. Build the padding once per
        # trained layout and overwrite only the ports present at this step.
        self._empty_ports = {
            kind: np.asarray(
                (group_features(None) + EMPTY_READING * len(self.spec[kind])) * count,
                dtype=np.float32,
            )
            for kind, count in self.counts.items()
        }

    @staticmethod
    def field_key(kind, sensor, channel, observation):
        return (sensor, channel, observation) if kind == "site" else (channel, observation)

    def project(self, snapshot, declared_sites, orders):
        curves = {c.site: c for c in snapshot.outlooks}
        sites, slots, outside = [], {}, []
        rows = np.empty((len(declared_sites), self.input_size), dtype=np.float32)
        limits = defaultdict(list)
        for limit in getattr(snapshot, "constraints", ()):
            limits[limit.owner_agent_id].append(limit)
        pv_by_site = {}
        for module in snapshot.modules:
            if module.module_type == "pv":
                pv_by_site.setdefault(module.owner_agent_id, set()).add(module.entity_id)
        for site in declared_sites:
            panels = pv_by_site.get(site, set())
            groups = {kind: {} for kind in self.counts}
            for group in snapshot.groups_for(site):
                groups[group.group_type][group.group_id] = group
            if len(panels) > 1 or any(
                len(groups[kind]) > count for kind, count in self.counts.items()
            ):
                outside.append(site)
                continue

            by_module = {
                g.module_id: kind for kind, group in groups.items() for g in group.values()
            }
            observed = {"site": {}, "pv": {}}
            for part in snapshot.parts_for(site):
                if not part.policy_input:
                    continue
                if len(part.values) != 1:
                    raise ValueError(
                        f"Padded MAPPO requires a declared scalar slot for {part.part_id}"
                    )
                if part.sensor_type == "pv_monitor":
                    if part.source_entity_id not in panels:
                        continue
                    kind = "pv"
                else:
                    kind = by_module.get(part.sensor_id, "site")
                key = self.field_key(kind, part.sensor_id, part.channel_id, part.observation_id)
                pool = (
                    observed[kind]
                    if kind in {"site", "pv"}
                    else observed.setdefault(part.sensor_id, {})
                )
                pool[key] = reading_features(part)
            row = rows[len(sites)]
            common = []
            for name in self.spec["site"]:
                common.extend(observed["site"].get(name, EMPTY_READING))
            common.append(float(bool(panels)))
            for name in self.spec["pv"]:
                common.extend(observed["pv"].get(name, EMPTY_READING))
            offset = len(common)
            row[:offset] = common
            allocated = []
            for kind, count in self.counts.items():
                ranked = sorted(groups[kind], key=lambda key: orders(site, kind, key))
                padding = self._empty_ports[kind]
                end = offset + len(padding)
                row[offset:end] = padding
                for key in ranked:
                    group = groups[kind][key]
                    block = list(group_features(group))
                    source = observed.get(group.module_id, {})
                    for name in self.spec[kind]:
                        block.extend(source.get(name, EMPTY_READING))
                    row[offset : offset + len(block)] = block
                    offset += len(block)
                    allocated.append(Slot(group.group_id, kind))
                offset = end
                allocated.extend([None] * (count - len(ranked)))
            row[offset:-OUTLOOK_WIDTH] = topology_vector(
                snapshot,
                site,
                allocated,
                self.action_slots,
                self.group_limits,
                site_limits=limits[site],
            )
            row[-OUTLOOK_WIDTH:] = outlook_vector(
                curves.get(site), getattr(snapshot, "clock_seconds", 0.0)
            )
            sites.append(site)
            slots[site] = tuple(allocated)
        return tuple(sites), rows[: len(sites)], slots, tuple(outside)
