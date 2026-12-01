"""Common CityLearn boundary for comparators using the physical reservation model."""

import math
from pathlib import Path
from shutil import copyfile

from algorithms.agents.base_agent import BaseAgent
from algorithms.ti_marl.compiler.compiler import TypedInterfaceCompiler
from algorithms.ti_marl.operational import OperatingControl
from algorithms.ti_marl.runtime.codec import CityLearnTypedActionCodec
from algorithms.ti_marl.runtime.forecasts import ForecastInputs, IssuedForecastArchive
from algorithms.ti_marl.runtime.reservation import SiteReservation, group_order_for
from algorithms.ti_marl.runtime.reservation_inputs import (
    Equipment,
    PowerMode,
    _parts_by_sensor,
    _profiles,
)
from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable


def policy_meter_values(snapshot, site):
    """Use only scalar readings released to the policy by the typed interface."""
    values = {}
    for part in snapshot.parts_for(site):
        if (
            part.policy_input
            and part.valid
            and len(part.values) == 1
            and math.isfinite(part.values[0])
        ):
            values.setdefault(part.sensor_id, {})[part.observation_id] = part.values[0]
    return values


class IndividualDomain:
    """Mask equipment modes without reconciling any shared power or service limit."""

    equipment_fraction_bounds = SiteReservation.equipment_fraction_bounds
    power_scale_kw = SiteReservation.power_scale_kw

    def __init__(self, snapshot, site, seconds, tolerance, seed):
        obs = _parts_by_sensor(snapshot, site)
        self.group_order = group_order_for(snapshot, site, seed)
        self.dt = seconds
        self.units = {}
        unavailable = {}
        for group in snapshot.groups_for(site):
            try:
                unit = _profiles(group, obs.get(group.module_id, {}), seconds, tolerance, [])
            except ReservationUnavailable as exc:
                # A missing equipment reading precludes a new discretionary command.
                # Physical output and running jobs remain the simulator's responsibility.
                unit = Equipment(group.group_id, (PowerMode("IDLE", 0, 0.0, 0.0, 0.0),))
                unavailable[group.group_id] = str(exc)
            self.units[group.group_id] = unit
        self.modes = {key: {m.name: m for m in unit.modes} for key, unit in self.units.items()}
        self.diagnostics = {
            "verified": False,
            "reconciled": False,
            "unavailable_inputs": unavailable,
        }

    def equipment_modes(self, key):
        options = []
        for name, mode in self.modes[key].items():
            if mode.available_now:
                lo, hi = self.equipment_fraction_bounds(key, name)
                if hi >= lo and (name == "IDLE" or hi > 0):
                    options.append(name)
        return options

    @staticmethod
    def reconcile(bundle):
        # The constrained learner sends its independent proposals to SoftCPS.
        return bundle


class ComparatorCompiler(TypedInterfaceCompiler):
    """Compile the operating view of §7.7 with only announced disturbances."""

    def compile(self, payload):
        meta = payload.get("meta", {})
        status = meta.get("runtime_status", {})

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
                event_id = row.get("event_id") or next(iter(row.get("event_ids") or ()), None)
                event = active.get(event_id, {})
                metadata = {**event, **row}
                if announced(metadata, metadata.get("event_domain", domain)):
                    kept.append(row)
            filtered[collection] = kept
        return super().compile({**payload, "meta": {**meta, "runtime_status": filtered}})


class ComparatorView:
    """Decision-time observations and reservations shared by actors and the passive audit."""

    def __init__(self, settings):
        self.settings = settings
        self._attachment = None
        self.compiler = ComparatorCompiler(
            contract_version="ti_marl_v1",
            typed_interfaces_dir=settings.typed_interfaces_dir,
            simulator_bindings_path=settings.simulator_bindings_path,
        )
        self.codec = CityLearnTypedActionCodec()
        path = settings.issued_forecasts_path
        self.archive = IssuedForecastArchive(path) if path else None
        self.forecasts = None
        self.snapshot = None
        self.initial_population = None
        self.reservation_error = settings.reservation_error_kw
        self.metered_export_reserve = settings.metered_export_reserve

    _prepare_outlook = OperatingControl._prepare_outlook

    def attach_environment(self, *, metadata, action_names, action_space, **kwargs):
        self._attachment = {
            **kwargs,
            "metadata": metadata,
            "action_names": action_names,
            "action_space": action_space,
        }
        if metadata.get("interface") != "entity":
            raise ValueError("The comparator requires the CityLearn entity interface")
        seconds = float(metadata["seconds_per_time_step"])
        self.compiler.attach_entity_specs(metadata["entity_specs"], seconds_per_time_step=seconds)
        self.codec.attach(
            building_names=metadata["building_names"],
            action_names=action_names,
            action_space=action_space,
        )
        if self.forecasts is None or self.forecasts.step_seconds != seconds:
            self.forecasts = ForecastInputs(
                seconds, metered_export_reserve=self.metered_export_reserve, frozen_calibration=True
            )

    def snapshot_topology_state(self):
        return self._attachment, self.compiler.snapshot_state()

    def restore_topology_state(self, state):
        attachment, compiler_state = state
        if attachment is not None:
            self.attach_environment(**attachment)
        self.compiler.restore_state(compiler_state)

    def on_episode_start(self, *, episode, training):
        self.compiler.reset_runtime_state()
        self.snapshot = None
        self.initial_population = None
        self.next_snapshot = self.following = None
        if self.forecasts is not None:
            self.forecasts = ForecastInputs(
                self.forecasts.step_seconds,
                metered_export_reserve=self.metered_export_reserve,
                frozen_calibration=True,
            )

    def set_entity_observation_context(self, *, observation_payload, info=None):
        meta = observation_payload.get("meta", {})
        candidate = getattr(self, "next_snapshot", None) or getattr(self, "following", None)
        if (
            candidate is not None
            and candidate.time_step == meta.get("time_step")
            and candidate.topology_version == meta.get("topology_version")
        ):
            self.snapshot = candidate
        else:
            snapshot = self.compiler.compile(observation_payload)
            self.snapshot = self._prepare_outlook(snapshot, observation_payload, info)
        if self.initial_population is None:
            population = len(self.snapshot.agent_ids)
            expected = getattr(self.settings, "reference_sites", None)
            if hasattr(self.settings, "reference_sites") and population == 0:
                raise ValueError("The initial reward reference population must be positive")
            if expected is not None and expected != population:
                raise ValueError(
                    f"reference_sites must match the initial active population ({population})"
                )
            self.initial_population = population

    def reconcile_site(self, bundle):
        try:
            domain = self.reservation(bundle.agent_id)
        except ReservationUnavailable as exc:
            return self.isolate_site(bundle.agent_id, exc)
        try:
            return domain.reconcile(bundle)
        except ReservationUnavailable as exc:
            try:
                return domain.verified_fallback(bundle.agent_id, cause=exc)
            except ReservationUnavailable:
                return self.isolate_site(bundle.agent_id, exc)

    def isolate_site(self, site, reason):
        """Suppress new discretionary commands when the local domain cannot be certified."""
        from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle

        decisions = tuple(
            ActionDecision(group.group_id, "IDLE", 0.0, 0)
            for group in self.snapshot.groups_for(site)
        )
        return LocalActionBundle(site, decisions, ({"reason": str(reason), "verified": False},))

    def reservation(self, agent_id):
        return SiteReservation.from_snapshot(
            self.snapshot,
            agent_id,
            step_seconds=self.forecasts.step_seconds,
            tolerance_soc=self.settings.ev_service_tolerance_ratio,
            reserve_programmes_in_certified_window=self.settings.reserve_programmes_in_certified_window,
            budget_seconds=self.settings.reservation_budget_seconds,
        )


class ComparatorInterface(ComparatorView, BaseAgent):
    requires_entity_observation_context = True
    requires_final_pipeline_stage = True
    _use_raw_observations = True

    def __init__(self, config, settings):
        BaseAgent.__init__(self)
        ComparatorView.__init__(self, settings)


def preparation_artifact(source, output_dir):
    """Include the replay data itself when the preparation job requests a bundle."""
    target = Path(output_dir) / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, target)
    return {
        "format": "policy_description",
        "deployable": False,
        "runtime_only_reason": "preparation archive used by a subsequent training job",
        "artifacts": [{"agent_index": 0, "format": "policy_description", "path": target.name}],
    }
