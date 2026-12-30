"""Direct observation and site-local limits for Chapter 7 comparators."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial
from itertools import groupby
from math import copysign, isfinite
from operator import attrgetter

import numpy as np

from algorithms.comparators.observed_view import released_field
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.ti_marl.contracts.enums import EventDomain
from algorithms.ti_marl.contracts.models import ObservationPart
from algorithms.ti_marl.runtime.adapters import SimulatorAdapter

_PLAIN_READING = "__dict__" in vars(ObservationPart) and not hasattr(
    ObservationPart, "__post_init__"
)


def _update_reading(part, **changes):
    """Shallow structural copy of one immutable scalar observation.

    ObservationPart is a plain frozen data record. All fields are constructor
    fields and its nested values are immutable. Copy the field dictionary in
    one operation, keeping the previous snapshot and any signed zeros intact.
    """
    if (
        not _PLAIN_READING
        or type(part) is not ObservationPart
        or not changes.keys() <= vars(part).keys()
    ):
        return replace(part, **changes)
    result = object.__new__(ObservationPart)
    object.__setattr__(result, "__dict__", vars(part) | changes)
    return result


@dataclass(frozen=True)
class _Layout:
    registry: str
    topology: int
    agents: tuple
    rows: dict
    owners: dict
    withheld: set
    evidence: dict
    shapes: dict


@dataclass(frozen=True)
class _TablePlan:
    """Bindings validated by the reference reader, before any derived quantities."""

    layout: _Layout
    health: dict
    columns: tuple
    paths: dict
    actuators: set
    sensors: set

    def read(self, tables):
        readings = []
        for part, source in self.columns:
            if source is not None:
                table, row, column = source
                value = float(tables[table][row, column])
                original = part.values[0]
                if value != original or (
                    value == 0 and copysign(1, value) != copysign(1, original)
                ):
                    part = _update_reading(part, values=(value,))
            readings.append(part)
        # Both release and the service ledger update path health in place.
        return readings, self.paths.copy(), set(), self.actuators, self.sensors


class _RuleAdapter(SimulatorAdapter):
    """Only the attached compiler may consume a frame backed by entity tables."""

    plan = None
    layout = None
    direct = False
    tables = None
    full_samples = None
    _owner_registry = None

    @staticmethod
    def _finite(value):
        # SimulatorAdapter converts each table cell to a Python float first.
        number = float(value)
        return number if isfinite(number) else 0.0

    def _owner_for_target(self, target_type, target_id):
        # A connection event can be repeated every interval. Its target is
        # resolved by the commissioned bindings, independently of live edges.
        if self._owner_registry != self.registry.registry_hash:
            self._owner_registry = self.registry.registry_hash
            self._owners_by_target = {}
        key = target_type, target_id
        if key not in self._owners_by_target:
            owner = super()._owner_for_target(target_type, target_id)
            if owner is not None:
                self._owners_by_target[key] = owner
            return owner
        return self._owners_by_target[key]

    def _samples(self, payload, rows, owners, agents, now, evidence, links, withheld):
        if self.direct:
            tables = payload.get("tables", {})
            if (
                not links
                and all(
                    item.event_domain == EventDomain.ASSET_CONNECTION and not item.fault_mode
                    for items in evidence.values()
                    for item in items
                )
                and all(
                    isinstance(t, np.ndarray)
                    and t.ndim == 2
                    and t.dtype.kind in "bifu"
                    and np.isfinite(t).all()
                    for t in tables.values()
                )
            ):
                self.tables = tables
                self.layout = _Layout(
                    self.registry.registry_hash,
                    payload["meta"].get("topology_version"),
                    agents,
                    rows,
                    owners,
                    withheld,
                    evidence,
                    {k: v.shape for k, v in tables.items()},
                )
                if self.plan is not None and self.plan.layout == self.layout:
                    # The compiler still derives health, commitments and limits on
                    # every frame. Defer sample objects until it knows the health.
                    self.full_samples = partial(
                        super()._samples,
                        payload,
                        rows,
                        owners,
                        agents,
                        now,
                        evidence,
                        links,
                        withheld,
                    )
                    return ()
            else:
                self.plan = None
        return super()._samples(payload, rows, owners, agents, now, evidence, links, withheld)

    def attach_entity_specs(self, *args, **kwargs):
        self.plan = None
        self._owner_registry = None
        super().attach_entity_specs(*args, **kwargs)


def _by_owner(items):
    sites = defaultdict(list)
    for item in items:
        sites[item.owner_agent_id].append(item)
    return sites


class DirectComparatorCompiler(ComparatorCompiler):
    """Keep global evidence and the service ledger, index local readings once per pass."""

    update_reading = staticmethod(_update_reading)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.adapter = _RuleAdapter(self.interface_registry, bindings=self.simulator_bindings)
        self._safety_inputs = {}

    def reset_runtime_state(self, **kwargs):
        super().reset_runtime_state(**kwargs)
        self.adapter.plan = None

    def restore_state(self, payload):
        super().restore_state(payload)
        self.adapter.plan = None

    def load_checkpoint_state(self, payload):
        super().load_checkpoint_state(payload)
        self.adapter.plan = None

    def compile(self, payload):
        self.adapter.direct = True
        try:
            return super().compile(payload)
        finally:
            self.adapter.tables = None
            self.adapter.full_samples = None
            self.adapter.direct = False
            self.adapter.layout = None

    def _sample_validation(self, definition, sample):
        # A vehicle connection can invalidate the layout. Validate scalar
        # telemetry without a NumPy reduction for every field on that step.
        if (
            sample is not None
            and sample.shape == (1,)
            and len(sample.value) == 1
            and not definition.dimensions
            and sample.unit == definition.unit
            and isfinite(float(sample.value[0]))
        ):
            return ()
        return super()._sample_validation(definition, sample)

    def _operating_inputs(self, frame, samples, targets, links, assessments):
        layout = self.adapter.layout
        if layout is None:
            return super()._operating_inputs(frame, samples, targets, links, assessments)
        health = {key: item.state for key, item in assessments.items()}
        plan = self.adapter.plan
        if plan is not None and plan.layout == layout:
            if plan.health == health:
                return plan.read(self.adapter.tables)
            # A recovering sensor can change state even with identical evidence.
            samples = {sample.sample_id: sample for sample in self.adapter.full_samples()}
        inputs = super()._operating_inputs(frame, samples, targets, links, assessments)
        allowed, paths, notices, actuators, sensors = inputs
        self.adapter.plan = None
        if notices:
            return inputs
        indices = {
            (kind, feature): i
            for kind, table in self.entity_specs["tables"].items()
            for i, feature in enumerate(table.get("features", ()))
        }
        columns = []
        for part in allowed:
            if not part.policy_input or not released_field(part.sensor_type, part.observation_id):
                continue
            source = None
            if part.source_feature is not None and not part.validity_reasons:
                key = f"{part.owner_agent_id}:{part.sensor_id}:{part.channel_id}:{part.observation_id}"
                sample = samples[key]
                kind = sample.source_entity_type
                row = layout.rows[kind, sample.source_entity_id]
                source = kind, row, indices[kind, sample.source_feature]
            columns.append((part, source))
        self.adapter.plan = _TablePlan(
            layout, health, tuple(columns), paths.copy(), actuators, sensors
        )
        return inputs

    def _default_fail_safe(self, group, actuator, interface, parts, health):
        # The default closure reads grid paths, connection and service fields.
        # Storage and community checks retain their sensor readings. All
        # explicit actuator dependencies have already run on the full schema.
        original, reduced = self._safety_inputs.get(interface.agent_id, (None, None))
        if original is not interface:
            sensors = tuple(
                sensor
                if sensor.sensor_type == "building_meter"
                else replace(
                    sensor,
                    observations=tuple(
                        obs
                        for obs in sensor.observations
                        if obs.observation_id == "connected_state"
                        or any(
                            word in obs.observation_id for word in ("soc", "departure", "schedule")
                        )
                    ),
                )
                for sensor in interface.sensors
            )
            reduced = replace(interface, sensors=sensors)
            self._safety_inputs[interface.agent_id] = interface, reduced
        return super()._default_fail_safe(group, actuator, reduced, parts, health)

    def _apply_safety(self, frame, groups, parts, path_health, evidence, assessments):
        # The comparator's grid closure uses the directional paths in path_health.
        # Keep the actual readings used by the remaining defaults and by recovery
        # of an unconfirmed output. Explicit dependencies still see every path.
        readings = defaultdict(list)
        for part in parts:
            field = part.observation_id
            if (
                part.scope == "community"
                or field
                in {
                    "connected_state",
                    "applied_power_kw",
                    "last_applied_power_kw",
                    "current_step_power_kw",
                }
                or "soc" in field
                or "departure" in field
                or "schedule" in field
            ):
                readings[part.owner_agent_id].append(part)

        # The outage rule is global, even for an item with an owner. Only
        # partition ordinary owner-specific connection reports. Otherwise
        # let the reference checks inspect the complete sequence in order.
        local_evidence = defaultdict(list)
        for item in evidence:
            if (
                item.agent_id is None
                or item.fault_mode
                or item.event_domain != EventDomain.ASSET_CONNECTION
            ):
                local_evidence = None
                break
            local_evidence[item.agent_id].append(item)

        checked, log = [], []
        for site, batch in groupby(groups, attrgetter("owner_agent_id")):
            local, events = super()._apply_safety(
                frame,
                tuple(batch),
                readings[site],
                path_health,
                evidence if local_evidence is None else local_evidence[site],
                assessments,
            )
            checked.extend(local)
            log.extend(events)
        return tuple(checked), tuple(log)

    def _constraints(self, frame, samples, groups, parts):
        readings = _by_owner(parts)
        actuators = _by_owner(groups)
        limits = []
        for site in frame.active_agent_ids:
            # Only the list of sites being checked changes. Shared readings
            # have already been released to each eligible owner.
            limits.extend(
                super()._constraints(
                    replace(frame, active_agent_ids=(site,)),
                    samples,
                    actuators[site],
                    readings[site],
                )
            )
        return tuple(limits)


class RuleCompiler(DirectComparatorCompiler):
    """Only the reference RBCs may omit reservation rows for the electrical audit."""

    reservation_constraints = True

    def _constraints(self, frame, samples, groups, parts):
        if not self.reservation_constraints:
            return ()
        return super()._constraints(frame, samples, groups, parts)
