"""V5 observation reader with the full safety fields and site-local limits."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial
from itertools import groupby
from math import copysign
from operator import attrgetter

import numpy as np

from algorithms.comparators.observed_view import released_field
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.comparators.rule_compiler import TableReadings
from algorithms.ti_marl.contracts.enums import EventDomain
from algorithms.ti_marl.runtime.adapters import SimulatorAdapter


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
    gathered: TableReadings | None = None

    def read(self, tables):
        # A subclass may implement scalar lookup (for example masked data).
        if self.gathered is not None and all(type(t) is np.ndarray for t in tables.values()):
            return self.gathered.read(tables), self.paths.copy(), set(), self.actuators, self.sensors
        readings = []
        for part, source in self.columns:
            if source is not None:
                table, row, column = source
                value = float(tables[table][row, column])
                original = part.values[0]
                if value != original or (
                    value == 0 and copysign(1, value) != copysign(1, original)
                ):
                    part = replace(part, values=(value,))
            readings.append(part)
        # Both release and the service ledger update path health in place.
        return readings, self.paths.copy(), set(), self.actuators, self.sensors


class _RuleAdapter(SimulatorAdapter):
    """Only the in-process RBC compiler may consume a frame backed by entity tables."""

    plan = None
    layout = None
    direct = False
    tables = None
    full_samples = None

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
        super().attach_entity_specs(*args, **kwargs)


def _by_owner(items):
    sites = defaultdict(list)
    for item in items:
        sites[item.owner_agent_id].append(item)
    return sites


class RuleCompiler(ComparatorCompiler):
    """Keep global evidence and the service ledger, index local readings once per pass."""

    gather_readings = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.adapter = _RuleAdapter(self.interface_registry, bindings=self.simulator_bindings)

    def compile(self, payload):
        self.adapter.direct = True
        try:
            return super().compile(payload)
        finally:
            self.adapter.tables = None
            self.adapter.full_samples = None
            self.adapter.direct = False
            self.adapter.layout = None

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
        # The V5 contract and its health checks select the columns above.
        # Never share a reader, previous values or paths with the other view.
        gathered = TableReadings(columns) if self.gather_readings else None
        self.adapter.plan = _TablePlan(
            layout, health, tuple(columns), paths.copy(), actuators, sensors, gathered
        )
        return inputs

    def _apply_safety(self, frame, groups, parts, path_health, evidence, assessments):
        readings = _by_owner(parts)
        checked, log = [], []
        # Preserve the incoming order, including for non-contiguous owners.
        for site, batch in groupby(groups, attrgetter("owner_agent_id")):
            local, events = super()._apply_safety(
                frame, tuple(batch), readings[site], path_health, evidence, assessments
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
