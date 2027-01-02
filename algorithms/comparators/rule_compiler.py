"""Direct observation and site-local limits for Chapter 7 comparators."""

from collections import defaultdict
from copy import copy
from dataclasses import dataclass, replace

import numpy as np

from algorithms.comparators.meter_projection import MeterProjection, grid_pair
from algorithms.comparators.observed_view import policy_normalisation, released_field
from algorithms.comparators.operating_compiler import (
    _GRID_HEADROOM_FIELDS,
    ComparatorCompiler,
    _by_owner,
)
from algorithms.ti_marl.contracts.enums import EventDomain, HealthState
from algorithms.ti_marl.contracts.models import ObservationPart
from algorithms.ti_marl.runtime.adapters import SimulatorAdapter

# Inputs read by the storage/charger bound projection and rating check.
# Include START inputs as well for non-standard mixed-mode declarations.
_RATING_FIELDS = (
    "max_charge_power_kw",
    "max_discharge_power_kw",
    "max_charging_power_kw",
    "max_discharging_power_kw",
    "min_charging_power_kw",
    "min_discharging_power_kw",
    "available_start_action_normalized",
    "can_start",
    "start_power_kw",
    "cycle_peak_power_kw",
    "cycle_average_power_kw",
)

_PLAIN_READING = "__dict__" in vars(ObservationPart) and not hasattr(
    ObservationPart, "__post_init__"
)


def _copy_reading(part, changes):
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


def _scalar_reading(part, value):
    """Replace only the known values field of a bound observation."""
    if not _PLAIN_READING or type(part) is not ObservationPart:
        return replace(part, values=(value,))
    state = part.__dict__.copy()
    state["values"] = (value,)
    result = object.__new__(ObservationPart)
    object.__setattr__(result, "__dict__", state)
    return result


@dataclass(frozen=True)
class _Layout:
    registry: str
    topology: int
    agents: tuple
    rows: dict
    owners: dict
    withheld: set
    shapes: dict


class TableReadings:
    """Gather already validated columns for one reader, without selecting fields."""

    def __init__(self, columns):
        # Gather each table once. Only changed scalars need new immutable
        # records. Compare float64 bits so a transition to -0.0 is visible.
        indices = defaultdict(list)
        for pos, (part, source) in enumerate(columns):
            if source is not None:
                table, row, column = source
                indices[table].append((row, column, pos, part.values[0]))
        self.parts = [part for part, _ in columns]
        self.gathers = {}
        for table, records in indices.items():
            rows, cols, positions, values = zip(*records, strict=True)
            self.gathers[table] = (
                np.asarray(rows, dtype=np.intp),
                np.asarray(cols, dtype=np.intp),
                positions,
                np.asarray(values, dtype=np.float64).view(np.uint64),
            )

    def read(self, tables, *, copy=True):
        for table, (rows, cols, positions, previous) in self.gathers.items():
            values = np.asarray(tables[table], dtype=np.float64)[rows, cols]
            bits = values.view(np.uint64)
            changed = np.flatnonzero(bits != previous)
            for i, value in zip(changed.tolist(), values[changed].tolist(), strict=True):
                pos = positions[i]
                self.parts[pos] = _scalar_reading(self.parts[pos], value)
            previous[:] = bits
        # The next frame can replace slots. Keep earlier snapshots intact.
        return self.parts.copy() if copy else self.parts


@dataclass
class _TablePlan:
    """Reference-validated columns and paths, before any derived quantities."""

    layout: _Layout
    connections: dict
    columns: list
    paths: dict
    actuators: set
    sensors: set

    def __post_init__(self):
        self.readings = TableReadings(self.columns)
        self.masked = {}
        self.projection = None
        self.projected = False
        self.storage_check = None
        self.limit_columns = None

    def read(self, tables):
        # Release and the service ledger update path health in place.
        # Release freezes its own tuple before any subsequent read.
        parts = self.readings.read(tables, copy=False)
        return parts, self.paths.copy(), set(), self.actuators, self.sensors


class _RuleAdapter(SimulatorAdapter):
    """Only the attached compiler may consume a frame backed by entity tables."""

    plan = None
    layout = None
    direct = False
    tables = None
    full_samples = None
    _owner_registry = None
    _implicit_targets = None

    def _validate_runtime_bindings(self, sites, entities):
        # A purely positional catalogue declares no target ownership to
        # validate. Explicit bindings always check the current entity rows.
        if not self.bindings.agents:
            key = self.registry.registry_hash, sites
            if self._implicit_targets == key:
                return
            if all(
                not any(sensor.source_entity_id for sensor in spec.sensors)
                and not any(actuator.target_entity_id is not None for actuator in spec.actuators)
                for spec in (self.registry.for_agent(site) for site in sites)
            ):
                self._implicit_targets = key
                return
        super()._validate_runtime_bindings(sites, entities)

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
                and "*" not in evidence
                and all(
                    item.event_domain == EventDomain.ASSET_CONNECTION and not item.fault_mode
                    for items in evidence.values()
                    for item in items
                )
                and all(
                    isinstance(t, np.ndarray)
                    and t.ndim == 2
                    and t.dtype.kind in "bifu"
                    and np.isfinite(np.asarray(t, dtype=np.float64)).all()
                    for t in tables.values()
                )
            ):
                self.tables = tables
                self.layout = _Layout(
                    self.registry.registry_hash,
                    payload["meta"].get("topology_version"),
                    agents,
                    rows,
                    {key: site for key, site in owners.items() if key[0] != "ev"},
                    withheld,
                    {k: v.shape for k, v in tables.items()},
                )
                if self.plan is not None and self.plan.layout == self.layout:
                    # The compiler still derives health, commitments and limits on
                    # every frame. Defer sample objects until it knows the health.
                    read = super()._samples

                    def read_sites(sites):
                        return read(payload, rows, owners, sites, now, evidence, links, withheld)

                    self.full_samples = read_sites
                    return ()
            else:
                self.plan = None
        return super()._samples(payload, rows, owners, agents, now, evidence, links, withheld)

    def attach_entity_specs(self, *args, **kwargs):
        self.plan = None
        self._owner_registry = None
        self._implicit_targets = None
        super().attach_entity_specs(*args, **kwargs)


class DirectComparatorCompiler(ComparatorCompiler):
    """Keep global evidence and the service ledger, index local readings once per pass."""

    def update_reading(self, part, **changes):
        # The release path masks invalid readings with a canonical +0.0.
        # Reuse only the last identical mask on the exact immutable input.
        # A rebind replaces the table plan, including this bounded cache.
        plan = self.adapter.plan
        if plan is None or not self.adapter.direct or changes.get("valid") is not False:
            return _copy_reading(part, changes)
        previous = plan.masked.get(part.part_id)
        if previous is not None and previous[0] is part and previous[1] == changes:
            return previous[2]
        result = _copy_reading(part, changes)
        plan.masked[part.part_id] = part, changes, result
        return result

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.adapter = _RuleAdapter(self.interface_registry, bindings=self.simulator_bindings)
        self._safety_inputs = {}
        self._port_plan = None
        self._inventory_layout = None
        self._module_layout = None
        self._dependency_registry = None
        self._projected_parts = None

    def _dependencies(self):
        # Dependency descriptions contain only commissioned interface data.
        # Their evaluation against live path health still runs on every step.
        registry = self.interface_registry.registry_hash
        if self._dependency_registry != registry:
            self._declared_dependencies = super()._dependencies()
            self._dependency_registry = registry
        return self._declared_dependencies

    def _entities(self, items):
        # Only the adapter's table frames have a validated layout and always
        # active inventory rows. External frames may change individual flags.
        layout = self.adapter.layout
        if layout is None:
            return super()._entities(items)
        if self._inventory_layout != layout:
            self._public_entities = super()._entities(items)
            self._inventory_layout = layout
        return self._public_entities

    def _modules(self, items):
        layout = self.adapter.layout
        if layout is None:
            return super()._modules(items)
        if self._module_layout != layout:
            self._public_modules = super()._modules(items)
            self._module_layout = layout
        return self._public_modules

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
            self._projected_parts = None
            self.adapter.tables = None
            self.adapter.full_samples = None
            self.adapter.direct = False
            self.adapter.layout = None

    def _connections(self, frame, targets, assessments):
        """Track both ends of a move, including a disappearing report or recovery."""
        by_site = {site: [] for site in frame.active_agent_ids}
        owners = defaultdict(set)
        for entity in frame.entities:
            if entity.entity_type not in {"charger", "ev"}:
                continue
            site = entity.owner_agent_id
            sites = owners[entity.entity_id]
            if site is not None:
                if site not in by_site:
                    return None
                sites.add(site)
                by_site[site].append(
                    (entity.entity_id, entity.connected_ev_id, entity.related_entity_ids)
                )
        for target, events in targets.items():
            if target not in owners:
                return None
            sites = owners[target]
            sites.update(e.agent_id for e in events if e.agent_id is not None)
            # An unbound EV can stay in the inventory after unplugging.
            # Its old owner loses both the edge and the event.
            if any(site not in by_site for site in sites):
                return None
            for event in events:
                assessment = assessments.get(self.health_deriver.subject_id(event))
                state = assessment.state if assessment is not None else None
                for site in sites:
                    by_site[site].append((event, state))
        return by_site

    def _operating_inputs(self, frame, samples, targets, links, assessments):
        layout = self.adapter.layout
        if layout is None:
            return super()._operating_inputs(frame, samples, targets, links, assessments)
        connections = self._connections(frame, targets, assessments)
        plan = self.adapter.plan
        if self.adapter.full_samples is not None:
            if connections is not None:
                dirty = tuple(
                    site for site in layout.agents if plan.connections[site] != connections[site]
                )
                if not dirty:
                    return plan.read(self.adapter.tables)
                if len(dirty) < len(layout.agents):
                    updated = self._refresh_sites(
                        plan, dirty, connections, frame, targets, links, assessments
                    )
                    if updated is not None:
                        self.adapter.plan = updated
                        return updated.read(self.adapter.tables)
            samples = {s.sample_id: s for s in self.adapter.full_samples(layout.agents)}
        inputs = super()._operating_inputs(frame, samples, targets, links, assessments)
        allowed, paths, notices, actuators, sensors = inputs
        self.adapter.plan = None
        if connections is not None and not notices:
            self.adapter.plan = _TablePlan(
                layout,
                connections,
                self._columns(layout, allowed, samples),
                paths.copy(),
                actuators,
                sensors,
            )
        return inputs

    def _release_observations(self, frame, inputs):
        parts, paths = inputs[:2]
        plan = self.adapter.plan
        if plan is None or parts is not plan.readings.parts or self.native_policy_price_only:
            return super()._release_observations(frame, inputs)
        if not plan.projected:
            released, paths = super()._release_observations(frame, inputs)
            plan.projection = MeterProjection.bind(
                parts, released, self.interface_registry, plan.actuators, self.seconds_per_time_step
            )
            plan.projected = True
            return released, paths
        if plan.projection is not None:
            result = plan.projection.release(parts, self._operating_declarations, _scalar_reading)
            if result is not None:
                paths.update(plan.projection.health)
                self._projected_parts = result
                return result, paths
        return super()._release_observations(frame, inputs)

    def _refresh_sites(self, plan, sites, connections, frame, targets, links, assessments):
        # Restrict only the reference reader's iteration. Keep the full
        # inventory, evidence and health history. Never narrow the compiler
        # used for commitments, safety, constraints or the next frame.
        changed = set(sites)
        reader = copy(self)
        reader._observation_plan = tuple(p for p in self._observation_plan if p[0] in changed)
        reader._action_plan = tuple(p for p in self._action_plan if p[0] in changed)
        samples = {s.sample_id: s for s in self.adapter.full_samples(sites)}
        allowed, paths, notices, actuators, sensors = ComparatorCompiler._operating_inputs(
            reader, replace(frame, active_agent_ids=sites), samples, targets, links, assessments
        )
        if notices:
            return None
        columns = [c for c in plan.columns if c[0].owner_agent_id not in changed]
        columns.extend(self._columns(plan.layout, allowed, samples))
        columns.sort(key=lambda c: c[0].part_id)
        return _TablePlan(
            plan.layout,
            connections,
            columns,
            plan.paths | paths,
            {a for a in plan.actuators if a[0] not in changed} | actuators,
            {s for s in plan.sensors if s[0] not in changed} | sensors,
        )

    def _columns(self, layout, allowed, samples):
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
            # The scale depends only on the commissioned unit and name.
            # Keep raw values here. Range checks, masking and derivation
            # still run at release time, including on an unchanged column.
            if not self.native_policy_price_only:
                part = policy_normalisation(part, self.update_reading)
            columns.append((part, source))
        return columns

    def _action_groups(self, frame, samples):
        """Reuse only the immutable, pre-safety action ports of unchanged devices."""
        if self.adapter.layout is None or not self._action_plan:
            return super()._action_groups(frame, samples)

        # The structural plan owns the commissioned ratings, modes and site
        # bindings. Keep the last live capabilities per target, never its SOC,
        # safety state, outstanding commitments or selected command.
        if self._port_plan is not self._action_plan:
            self._port_plan = self._action_plan
            self._ports = {}
        active = {e.entity_id: e for e in frame.entities if e.active}
        dirty = []
        current = {}
        for binding in self._action_plan:
            target = binding[2]
            entity = active.get(target)
            if entity is None or target in current:
                return super()._action_groups(frame, samples)
            # Simulator-projected charge fractions for storage and chargers
            # are replaced by the live equipment ratings in ComparatorCompiler.
            # START also reads the cycle power and command availability.
            kind = entity.entity_type
            values = entity.values
            fields = _RATING_FIELDS if kind in {"storage", "charger"} else values
            observed = tuple((k, values[k].hex()) for k in fields if k in values)
            key = kind, entity.related_entity_ids, observed
            previous = self._ports.get(target)
            if previous is not None and previous[0] == key:
                current[target] = previous
            else:
                current[target] = (key, None)
                dirty.append(binding)
        if not dirty:
            return self._port_groups

        if len(dirty) == len(current):
            updated = super()._action_groups(frame, samples)
        else:
            reader = copy(self)
            reader._action_plan = tuple(dirty)
            updated = ComparatorCompiler._action_groups(reader, frame, samples)
        for group in updated:
            target = group.adapter_target_entity_id
            current[target] = current[target][0], group
        self._ports = current
        self._port_groups = tuple(
            sorted((g for _, g in current.values()), key=lambda g: g.group_id)
        )
        return self._port_groups

    def _default_fail_safe(self, group, actuator, interface, parts, health):
        # The default closure reads grid paths, connection and service fields.
        # Storage and community checks retain their sensor readings. All
        # explicit actuator dependencies have already run on the full schema.
        site = interface.agent_id
        binding = self._safety_inputs.get(site)
        if binding is None or binding[0] is not interface:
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
            grid = tuple(
                (site, obs.path)
                for sensor in sensors
                if sensor.sensor_type == "building_meter"
                for obs in sensor.observations
                if obs.observation_id in _GRID_HEADROOM_FIELDS
            )
            storage = frozenset(
                s.sensor_id for s in sensors if s.sensor_type == "stationary_battery"
            )
            binding = self._safety_inputs[site] = interface, reduced, grid, storage
        _, reduced, grid, storage = binding
        # All explicit dependencies, feedback and fault handling ran above.
        # The remaining storage defaults depend only on current grid and SOC
        # health and the validity of community readings, including prices.
        if (
            actuator.source_entity_type == "storage"
            and grid
            and storage
            and group.owner_agent_id == site
            and self._healthy_storage_inputs(site, grid, storage, parts, health)
        ):
            return group, []
        return super()._default_fail_safe(group, actuator, reduced, parts, health)

    @staticmethod
    def _healthy_storage_inputs(site, grid, storage, parts, health):
        healthy = HealthState.HEALTHY
        for key in grid:
            if health.get(key) is not healthy:
                return False
        found = False
        for key, part in parts.items():
            if key[0] != site:
                return False
            if part.scope == "community" and not part.valid:
                return False
            if part.sensor_id in storage and "soc" in part.observation_id:
                if not part.valid or health.get(key) is not healthy:
                    return False
                found = True
        return found

    def _apply_safety(self, frame, groups, parts, path_health, evidence, assessments):
        # A successful meter projection fixes validity, source and age. The
        # storage defaults and explicit dependencies then read only path
        # health, except during faults, mismatches and output recovery.
        # Never reuse a closure that changed a port or recorded an event.
        plan = self.adapter.plan
        storage_only = (
            plan is not None
            and parts is self._projected_parts
            and not evidence
            and not self._unconfirmed_outputs
            and not any(self._mismatch_counts.values())
            and all(group.group_type == "stationary_storage" for group in groups)
        )
        if storage_only and plan.storage_check == (groups, path_health):
            return groups, ()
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

        checked, log = self._safety_by_site(
            frame, groups, readings, path_health, evidence, assessments
        )
        if storage_only and not log and checked == groups:
            plan.storage_check = groups, path_health.copy()
        return checked, log

    @staticmethod
    def _limit_reading(part):
        name = part.observation_id
        return (
            "headroom" in name
            or name.startswith("phase_connection_")
            or name in {"applied_power_kw", "last_applied_power_kw"}
        )

    def _constraints(self, frame, samples, groups, parts):
        # The limit reader uses headroom, phase wiring and applied power.
        # The service ledger and safety already received the complete view.
        plan = self.adapter.plan
        if plan is not None and parts is self._projected_parts:
            if plan.limit_columns is None:
                plan.limit_columns = tuple(
                    i for i, part in enumerate(parts) if self._limit_reading(part)
                )
            readings = _by_owner(parts[i] for i in plan.limit_columns)
        else:
            readings = _by_owner(part for part in parts if self._limit_reading(part))
        actuators = _by_owner(groups)
        limits = []
        for site in frame.active_agent_ids:
            pair = grid_pair(
                site,
                actuators[site],
                readings[site],
                self._operating_declarations[site],
                self._rating_sources[site],
            )
            if pair is not None:
                limits.extend(pair)
                continue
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
