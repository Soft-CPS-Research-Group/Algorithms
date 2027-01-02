"""Chapter 7 operating boundary for mixed-action and typed policies."""

import math
from collections import defaultdict
from dataclasses import replace
from itertools import groupby
from operator import attrgetter

from algorithms.comparators.observed_view import (
    ARRIVAL_NOTICE_FIELDS,
    announced_runtime_status,
    release_parts,
    released_field,
    resolve_service_contract,
)
from algorithms.ti_marl.compiler.compiler import TypedInterfaceCompiler
from algorithms.ti_marl.contracts.enums import EventDomain
from algorithms.ti_marl.contracts.models import LocalConstraint
from algorithms.ti_marl.runtime.reservation_inputs import physical_reading

_GRID_HEADROOM_FIELDS = frozenset(
    {
        "building_import_headroom_kw",
        "building_export_headroom_kw",
        "charging_building_headroom_kw",
        "charging_building_export_headroom_kw",
    }
)


def _by_owner(items):
    sites = defaultdict(list)
    for item in items:
        sites[item.owner_agent_id].append(item)
    return sites


class ComparatorCompiler(TypedInterfaceCompiler):
    """Compile the operating view of §7.7 with only announced disturbances."""

    # The operating PV meter is derived from the exogenous solar_generation reading at t.
    pv_measurement_lag_steps = 0
    observed_view = "chapter7_v5"
    native_policy_price_only = False
    episode_start_time_step = 0
    update_reading = staticmethod(replace)

    def _constraint_declaration(self, agent_id):
        return self._operating_declarations[agent_id]

    def _resolve_grid_contracts(self, sites, parts):
        # The typed inventory is the commissioned fallback. The mounted
        # service declaration supersedes it, including earlier lower ratings.
        contracts = self.entity_specs.get("published_service_contracts", {})
        if not contracts:
            # With only fixed commissioned ratings there is no live import
            # meter to look up. Still return fresh mappings for this frame.
            fixed = {}
            for site in sites:
                spec = super()._constraint_declaration(site)
                if "variable_import" in spec:
                    break
                fixed[site] = dict(spec)
            else:
                self._operating_declarations = fixed
                self._rating_sources = {site: {} for site in sites}
                return
        rates = {
            p.owner_agent_id: p.values[0]
            for p in parts
            if p.policy_input
            and p.sensor_type == "building_meter"
            and p.observation_id == "available_grid_power"
            and p.unit == "kW"
            and physical_reading(p)
            and p.values[0] >= 0
        }
        self._operating_declarations = {}
        self._rating_sources = {}
        for site in sites:
            declaration, sources = resolve_service_contract(
                super()._constraint_declaration(site), contracts.get(site, {}), rates.get(site)
            )
            self._operating_declarations[site] = declaration
            self._rating_sources[site] = sources

    def _sample_validation(self, definition, sample):
        # A vehicle connection can invalidate the layout. Validate scalar
        # telemetry without a NumPy reduction for every field on that step.
        if (
            sample is not None
            and sample.shape == (1,)
            and len(sample.value) == 1
            and not definition.dimensions
            and sample.unit == definition.unit
            and math.isfinite(float(sample.value[0]))
        ):
            return ()
        return super()._sample_validation(definition, sample)

    def _operating_inputs(self, frame, samples, *args):
        parts, paths = super()._observation_parts(frame, samples, *args)
        active_actuators = {(site, act.actuator_id) for site, act, _ in self._action_plan}
        active_sensors = set(active_actuators)
        live = {
            (entity.entity_type, entity.entity_id) for entity in frame.entities if entity.active
        }
        for sample in samples.values():
            if (sample.source_entity_type, sample.source_entity_id) in live:
                active_sensors.add((sample.agent_id, sample.sensor_id))
        # A mounted PV panel remains present if its entire telemetry table is
        # unavailable. Its unknown production must still enter the export bound.
        panels_by_site = defaultdict(list)
        for entity in frame.entities:
            if entity.entity_type == "pv":
                panels_by_site[entity.owner_agent_id].append(entity.entity_id)
        for site in frame.active_agent_ids:
            panels = sorted(panels_by_site[site])
            pv_sensors = (
                s
                for s in self.interface_registry.for_agent(site).sensors
                if s.sensor_type == "pv_monitor"
            )
            for index, sensor in enumerate(pv_sensors):
                source = sensor.source_entity_id or self.adapter.bindings.sensor_entity_id(
                    site, sensor.sensor_id
                )
                source = source or (panels[index] if index < len(panels) else None)
                if ("pv", source) in live:
                    active_sensors.add((site, sensor.sensor_id))
        allowed = []
        received_notices = set()
        for part in parts:
            if (
                part.sensor_type not in {"building_meter", "community_aggregate_service"}
                and (part.owner_agent_id, part.sensor_id) not in active_sensors
            ):
                continue
            sample = samples.get(
                f"{part.owner_agent_id}:{part.sensor_id}:{part.channel_id}:{part.observation_id}"
            )
            if (
                part.observation_id in ARRIVAL_NOTICE_FIELDS
                and sample is not None
                and (
                    sample.provenance in {"member_request", "received_ev_forecast"}
                    and sample.received_at_seconds is not None
                    and math.isfinite(sample.timestamp_seconds)
                    and sample.timestamp_seconds
                    <= sample.received_at_seconds
                    <= frame.timestamp_seconds
                )
            ):
                received_notices.add(part.part_id)
            if (
                sample
                and part.part_id not in received_notices
                and (
                    sample.source_entity_type == "ev"
                    or part.observation_id == "available_grid_power"
                    and sample.source_feature != "available_grid_power"
                    or not released_field(
                        part.sensor_type, sample.source_feature or part.observation_id
                    )
                )
            ):
                continue
            allowed.append(part)
        return allowed, paths, received_notices, active_actuators, active_sensors

    def _observation_parts(self, frame, samples, *args):
        inputs = self._operating_inputs(frame, samples, *args)
        self._resolve_grid_contracts(frame.active_agent_ids, inputs[0])
        return self._release_observations(frame, inputs)

    def _release_observations(self, frame, inputs):
        allowed, paths, received_notices, active_actuators, active_sensors = inputs
        released = release_parts(
            allowed,
            self.interface_registry,
            seconds=self.seconds_per_time_step,
            now=self.episode_start_time_step + frame.sequence,
            declarations=self._operating_declarations,
            received_notices=received_notices,
            native_policy_price_only=self.native_policy_price_only,
            update=self.update_reading,
            active_actuators=active_actuators,
            active_sensors=active_sensors,
        )
        for part in released:
            paths[
                (part.owner_agent_id, f"{part.sensor_id}.{part.channel_id}.{part.observation_id}")
            ] = part.health
        return released, paths

    def _action_groups(self, frame, samples):
        # The simulator's "available_*" power already projects through the
        # shared grid headroom using its true state. The independent actors
        # use equipment permissions here; _profiles then applies measured SOC,
        # taper, ratings and deadbands before any joint reconciliation.
        bindings = {entity_id: act for _, act, entity_id in self._action_plan}
        entities = []
        for entity in frame.entities:
            actuator = bindings.get(entity.entity_id)
            if actuator is not None and entity.entity_type in {"storage", "charger"}:
                values = dict(entity.values)
                for side in ("charge", "discharge"):
                    # A published live equipment rating may reduce the declared port.
                    rated = max(
                        (
                            a.upper_bound
                            for a in actuator.actions
                            if a.mode.startswith(side.upper() + "_")
                        ),
                        default=0.0,
                    )
                    observed = values.get(
                        "max_"
                        + (
                            {"charge": "charging", "discharge": "discharging"}[side]
                            if entity.entity_type == "charger"
                            else side
                        )
                        + "_power_kw",
                        rated,
                    )
                    bound = (
                        min(1.0, max(0.0, observed) / rated)
                        if math.isfinite(observed) and rated > 0
                        else 0.0
                    )
                    values["available_" + side + "_action_normalized"] = bound
                entity = replace(entity, values=values)
            entities.append(entity)
        return super()._action_groups(replace(frame, entities=tuple(entities)), samples)

    def _default_fail_safe(self, group, actuator, interface, parts, health):
        # Aggregate net power is unknown with missing PV even when both
        # directional bounds remain certified. Only the canonical directional
        # meter paths should drive the inherited equipment safety closure.
        cache = getattr(self, "_safety_interfaces", None)
        if cache is None:
            self._safety_interfaces = cache = {}
        original, safety = cache.get(interface.agent_id, (None, None))
        if original is not interface:
            sensors = tuple(
                replace(
                    sensor,
                    observations=tuple(
                        p for p in sensor.observations if p.observation_id in _GRID_HEADROOM_FIELDS
                    ),
                )
                if sensor.sensor_type == "building_meter"
                else sensor
                for sensor in interface.sensors
            )
            safety = replace(interface, sensors=sensors)
            cache[interface.agent_id] = (interface, safety)
        return super()._default_fail_safe(group, actuator, safety, parts, health)

    def _apply_safety(self, frame, groups, parts, path_health, evidence, assessments):
        return self._safety_by_site(
            frame, groups, _by_owner(parts), path_health, evidence, assessments
        )

    def _safety_by_site(self, frame, groups, readings, path_health, evidence, assessments):
        # Consecutive batches preserve the original closure order even when
        # pending equipment adds a second batch for the same owner.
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

    def _base_limits(self, frame, samples, groups, parts):
        if len(frame.active_agent_ids) <= 1:
            return super()._constraints(frame, samples, groups, parts)
        readings, actuators = _by_owner(parts), _by_owner(groups)
        limits = []
        for site in frame.active_agent_ids:
            limits.extend(
                super()._constraints(
                    replace(frame, active_agent_ids=(site,)),
                    samples,
                    actuators[site],
                    readings[site],
                )
            )
        return tuple(limits)

    def _constraints(self, frame, samples, groups, parts):
        # Keep all ordinary limits before appending missing commissioned
        # phases. Interleaving the two changes the order of solver rows.
        limits = self._base_limits(frame, samples, groups, parts)
        meters = {
            (p.owner_agent_id, p.observation_id): p
            for p in parts
            if p.sensor_type == "building_meter"
        }
        output = []
        for limit in limits:
            site = limit.owner_agent_id
            key = limit.constraint_id.removeprefix(site + ":")
            if key == "charging_headroom_kw":
                key = (
                    "building_import_headroom_kw"
                    if (site, "building_import_headroom_kw") in meters
                    else "charging_building_headroom_kw"
                )
            elif key == "export_headroom_kw":
                key = (
                    "building_export_headroom_kw"
                    if (site, "building_export_headroom_kw") in meters
                    else "charging_building_export_headroom_kw"
                )
            elif limit.constraint_type == "export_phase_headroom_kw":
                phase = key.split("_")[2]
                key = f"charging_phase_{phase}_export_headroom_kw"
            if limit.constraint_type != "group_import_limit_kw":
                source_key = ("phase_" if "_phase_" in key else "grid_") + (
                    "export" if limit.constraint_type.startswith("export") else "import"
                )
                changes = {
                    "rating_source": self._rating_sources[site].get(source_key, "typed_interface")
                }
                part = meters.get((site, key))
                if part is None or not physical_reading(part):
                    changes["upper_bound"] = None
                elif limit.nameplate_kw is not None:
                    net = limit.nameplate_kw - part.values[0]
                    if limit.constraint_type.startswith("export"):
                        net = -net
                    changes["directional_meter_kw"] = net
                limit = replace(limit, **changes)
            output.append(limit)
        existing = {limit.constraint_id for limit in output}
        # The generic compiler emits only phases with valid headroom. Keep a
        # commissioned limit in the reservation even if its meter went missing.
        for site in frame.active_agent_ids:
            weights = None
            for direction, prefix in (("import", "charging"), ("export", "export")):
                ratings = (
                    self._constraint_declaration(site).get("phase_" + direction, {}).get("max", {})
                )
                for phase, rating in ratings.items():
                    key = f"{site}:{prefix}_phase_{phase}_headroom_kw"
                    if key in existing:
                        continue
                    if weights is None:
                        spec = self.interface_registry.for_agent(site)
                        weights = self._group_phase_weights(
                            parts, site, groups, spec.constraints.get("background_phase_weights")
                        )
                    members = tuple(
                        (group, shares[phase])
                        for group, shares in weights.items()
                        if shares.get(phase, 0) > 0
                    )
                    if members:
                        output.append(
                            LocalConstraint(
                                key,
                                site,
                                prefix + "_phase_headroom_kw",
                                upper_bound=None,
                                nameplate_kw=rating,
                                rating_source=self._rating_sources[site].get(
                                    "phase_" + direction, "typed_interface"
                                ),
                                member_group_ids=tuple(m[0] for m in members),
                                member_group_coefficients=members,
                            )
                        )
        return tuple(output)

    def compile(self, payload):
        meta = payload.get("meta", {})
        filtered = announced_runtime_status(meta.get("runtime_status") or {})
        return super().compile({**payload, "meta": {**meta, "runtime_status": filtered}})

    def _entities(self, items):
        # Expose only physical inventory. Removing EV rows before the
        # per-type numbering cannot change the row of any other type.
        return tuple(
            replace(e, feature_names=(), values=())
            for e in super()._entities(item for item in items if item.entity_type != "ev")
        )

    def _modules(self, items):
        return super()._modules(item for item in items if item.entity_type != "ev")

    def compile_frame(self, frame):
        snapshot = super().compile_frame(frame)
        return replace(snapshot, electrical_declarations=self._operating_declarations)


class TariffOnlyComparatorCompiler(ComparatorCompiler):
    """Reproduce the native observation contract of deployed chapter7_v4 actors."""

    observed_view = "chapter7_v4"
    native_policy_price_only = True
