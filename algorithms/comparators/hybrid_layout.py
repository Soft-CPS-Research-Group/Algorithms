"""Fixed inventory rows, their mixed action masks and the shared reconciliation."""

from dataclasses import dataclass

import numpy as np

from algorithms.comparators.constructor import MODES
from algorithms.comparators.observation_features import (
    EMPTY_READING,
    FORECAST_WIDTH,
    READING_WIDTH,
    reading_features,
)
from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle

OUTLOOK_WIDTH = 3 * 96 * FORECAST_WIDTH + 4
# Closed ports and unconfirmed commands remain observable even for idle equipment.
GROUP_WIDTH = 8


def group_features(group):
    if group is None:
        return (0.0,) * GROUP_WIDTH
    available = {port.mode for port in group.ports if port.valid}
    modes = MODES[group.group_type]
    return (
        1.0,
        float(group.enabled),
        float(group.output_unconfirmed),
        float(group.forced_mode is not None),
        float(group.degraded_mode is not None),
        *(float(i < len(modes) and modes[i] in available) for i in range(3)),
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
        self._set_dimensions()

    @classmethod
    def from_signature(cls, signature):
        layout = cls.__new__(cls)
        layout.sites = tuple(site for site, _, _ in signature)
        layout.slots = {site: tuple(Slot(*slot) for slot in slots) for site, slots, _ in signature}
        layout.features = {site: fields for site, _, fields in signature}
        layout._set_dimensions()
        return layout

    def _set_dimensions(self):
        self.action_slots = max(1, max(map(len, self.slots.values())))
        self.input_size = (
            max(map(len, self.features.values())) * READING_WIDTH
            + self.action_slots * GROUP_WIDTH
            + OUTLOOK_WIDTH
        )
        self.signature = tuple(
            (site, tuple((s.group_id, s.kind) for s in self.slots[site]), self.features[site])
            for site in self.sites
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

    def view(self, snapshot):
        curves = {c.site: c for c in snapshot.outlooks}
        result = np.zeros((len(self.sites), self.input_size), dtype=np.float32)
        for i, site in enumerate(self.sites):
            values = readings(snapshot, site)
            for j, key in enumerate(self.features[site]):
                start = READING_WIDTH * j
                result[i, start : start + READING_WIDTH] = values.get(key, EMPTY_READING)
            groups = {g.group_id: g for g in snapshot.groups_for(site)}
            start = self.input_size - OUTLOOK_WIDTH - self.action_slots * GROUP_WIDTH
            for slot in self.slots[site]:
                result[i, start : start + GROUP_WIDTH] = group_features(groups.get(slot.group_id))
                start += GROUP_WIDTH
            result[i, -OUTLOOK_WIDTH:] = outlook_vector(
                curves.get(site), getattr(snapshot, "clock_seconds", 0.0)
            )
        return result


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
    readings = result[:-4].reshape(3, 96, FORECAST_WIDTH)
    values = np.asarray(curve.values, dtype=float)[:, :96]
    quality = np.asarray(curve.quality)[:, :96]
    valid = (quality > 0) & np.isfinite(values)
    readings[:, : values.shape[1], 0] = np.where(valid, np.arcsinh(values), 0.0)
    readings[:, : values.shape[1], 1] = np.where(valid, quality, 0)
    for i, stamp in enumerate((curve.issued_at_seconds, curve.received_at_seconds)):
        if stamp is not None:
            result[-4 + 2 * i] = np.log1p(max(clock_seconds - stamp, 0.0))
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
                    if part.policy_input:
                        key = self.field_key(
                            kind, sensor.sensor_id, part.channel_id, part.observation_id
                        )
                        fields[kind].add(key)
        self.spec = {kind: tuple(sorted(keys)) for kind, keys in fields.items()}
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
        )
        self.signature = tuple(self.counts.items()), tuple(self.spec.items())

    @staticmethod
    def field_key(kind, sensor, channel, observation):
        return (sensor, channel, observation) if kind == "site" else (channel, observation)

    def project(self, snapshot, declared_sites, orders):
        curves = {c.site: c for c in snapshot.outlooks}
        sites, rows, slots, outside = [], [], {}, []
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
            row = []

            def append(names, source):
                for name in names:
                    row.extend(source.get(name, EMPTY_READING))

            append(self.spec["site"], observed["site"])
            row.append(float(bool(panels)))
            append(self.spec["pv"], observed["pv"])
            allocated = []
            for kind, count in self.counts.items():
                ranked = sorted(groups[kind], key=lambda key: orders(site, kind, key))
                for j in range(count):
                    group = groups[kind][ranked[j]] if j < len(ranked) else None
                    row.extend(group_features(group))
                    append(
                        self.spec[kind], {} if group is None else observed.get(group.module_id, {})
                    )
                    allocated.append(None if group is None else Slot(group.group_id, kind))
            row.extend(outlook_vector(curves.get(site), getattr(snapshot, "clock_seconds", 0.0)))
            sites.append(site)
            rows.append(row)
            slots[site] = tuple(allocated)
        return (
            tuple(sites),
            np.asarray(rows, dtype=np.float32).reshape(-1, self.input_size),
            slots,
            tuple(outside),
        )
