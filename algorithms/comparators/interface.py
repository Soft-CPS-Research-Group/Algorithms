"""Common CityLearn boundary for comparators using the physical reservation model."""

import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from algorithms.agents.base_agent import BaseAgent
from algorithms.comparators.forecast_inputs import ComparatorForecastInputs
from algorithms.comparators.nominal_forecasts import build_nominal_forecast_archive
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.comparators.rule_compiler import DirectComparatorCompiler
from algorithms.runtime.randomness import training_job_seed
from algorithms.ti_marl.operational import OperatingControl
from algorithms.ti_marl.runtime.codec import CityLearnTypedActionCodec
from algorithms.ti_marl.runtime.forecasts import ForecastInputs, attach_issued_forecasts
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
        self.fixed_modes = {}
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


class ComparatorView:
    """Decision-time observations and reservations shared by actors and the passive audit."""

    requires_public_service_contracts = True

    compiler_type = ComparatorCompiler
    forecast_type = ForecastInputs

    @classmethod
    def for_audit(cls, settings, model):
        from algorithms.comparators.rule_inputs import RuleAuditView, ThesisRBC

        if type(model) is ThesisRBC:
            return RuleAuditView(settings)
        if isinstance(model, ComparatorInterface) or getattr(model, "agent_name", None) in {
            "NormalTargetPolicy",
            "LocalMPC",
            "MILP",
        }:
            return _IndependentComparatorAudit(settings)
        return cls(settings)

    def __init__(self, settings):
        self.settings = settings
        self._attachment = None
        self.compiler = self.compiler_type(
            contract_version="ti_marl_v1",
            typed_interfaces_dir=settings.typed_interfaces_dir,
            simulator_bindings_path=settings.simulator_bindings_path,
        )
        self.codec = CityLearnTypedActionCodec()
        self.archive = None  # The first attachment selects the correct community feed.
        self._nominal_forecast_workspace = None
        self._native_calibration_path = None
        self.native_margins = None
        self.startup_demand = {}
        self.archive_only = False
        self.forecasts = None
        self.snapshot = None
        self.initial_population = None
        self.reservation_error = settings.reservation_error_kw
        self.metered_export_reserve = settings.metered_export_reserve

    def _new_forecast_inputs(self, seconds):
        inputs = (
            ComparatorForecastInputs
            if isinstance(self.compiler, DirectComparatorCompiler)
            else self.forecast_type
        )
        return inputs(
            seconds,
            metered_export_reserve=self.metered_export_reserve,
            frozen_calibration=True,
            initial_demand_kw=getattr(self, "startup_demand", None),
        )

    _prepare_outlook = OperatingControl._prepare_outlook

    def _compile_outlook(self, payload, info):
        # A transition can prepare the successor before the decision hook runs.
        if getattr(self, "_export_references", None) == []:
            from algorithms.export.entity_history import capture

            self._export_context_history = capture(self)
        return self._prepare_outlook(self.compiler.compile(payload), payload, info)

    def attach_environment(self, *, metadata, action_names, action_space, **kwargs):
        self._attachment = {
            **kwargs,
            "metadata": metadata,
            "action_names": action_names,
            "action_space": action_space,
        }
        if metadata.get("interface") != "entity":
            raise ValueError("The comparator requires the CityLearn entity interface")
        calibration = (metadata.get("community_episode") or {}).get(
            "native_forecast_calibration_path"
        ) or getattr(self.settings, "native_forecast_calibration_path", None)
        calibration_changed = calibration != getattr(self, "_native_calibration_path", None)
        if calibration_changed:
            from algorithms.ti_marl.runtime.forecasts import load_native_calibration

            self.native_margins, self.startup_demand = load_native_calibration(calibration)
            self._native_calibration_path = calibration
        archive_path = self.settings.issued_forecasts_path
        if (
            archive_path
            and str(archive_path).endswith(".nominal-forecasts.json")
            and not metadata.get("confirmation_forecasts_path")
            and not (metadata.get("community_episode") or {}).get("issued_forecasts_path")
        ):
            if self._nominal_forecast_workspace is None:
                workspace = TemporaryDirectory(prefix="nominal-forecasts-")
                try:
                    build_nominal_forecast_archive(
                        Path(archive_path), Path(workspace.name) / "issued-forecasts.jsonl"
                    )
                except BaseException:
                    workspace.cleanup()
                    raise
                self._nominal_forecast_workspace = workspace
            archive_path = Path(self._nominal_forecast_workspace.name) / "issued-forecasts.jsonl"
        self.archive, self.archive_only = attach_issued_forecasts(
            self.archive, archive_path, metadata
        )
        seconds = float(metadata["seconds_per_time_step"])
        if (metadata.get("community_episode") or {}).get("interface_paths"):
            self.compiler = self.compiler.for_community(metadata)
        self.compiler.attach_entity_specs(metadata["entity_specs"], seconds_per_time_step=seconds)
        self.codec.attach(
            building_names=metadata["building_names"],
            action_names=action_names,
            action_space=action_space,
        )
        if calibration_changed or self.forecasts is None or self.forecasts.step_seconds != seconds:
            self.forecasts = self._new_forecast_inputs(seconds)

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
            self.forecasts = self._new_forecast_inputs(self.forecasts.step_seconds)

    def set_entity_observation_context(self, *, observation_payload, info=None):
        self.compiler.episode_start_time_step = (info or {}).get("episode_start_time_step", 0)
        samples = getattr(self, "_export_references", None)
        if samples is not None and len(samples) < self._export_reference_limit:
            from algorithms.export.entity_policy import capture_frame
            from algorithms.export.support import ENTITY_POLICIES

            if getattr(self, "agent_name", None) in ENTITY_POLICIES:
                self._export_entity_frame = capture_frame(self, observation_payload, info)
        meta = observation_payload.get("meta", {})
        candidate = getattr(self, "next_snapshot", None) or getattr(self, "following", None)
        if (
            candidate is not None
            and candidate.time_step == meta.get("time_step")
            and candidate.topology_version == meta.get("topology_version")
        ):
            self.snapshot = candidate
        else:
            self.snapshot = self._compile_outlook(observation_payload, info)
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

    def acting_settings(self):
        # Changes to attention heads and ordering can change decisions without
        # changing a single tensor shape in a PyTorch state_dict.
        return self.settings.model_dump(
            mode="json",
            include={
                "hidden_size",
                "attention_heads",
                "attention_layers",
                "pad_storage",
                "pad_ev",
                "pad_deferrable",
                "ev_service_tolerance_ratio",
                "reserve_programmes_in_certified_window",
                "reservation_error_kw",
                "metered_export_reserve",
                "reservation_budget_seconds",
            },
        )

    def reconcile_site(self, bundle, *, fixed_group_ids=()):
        try:
            domain = self.reservation(bundle.agent_id)
        except ReservationUnavailable as exc:
            return self.isolate_site(bundle.agent_id, exc, fixed_group_ids, bundle)
        try:
            if fixed_group_ids:
                return domain.reconcile(bundle, fixed_group_ids=fixed_group_ids)
            return domain.reconcile(bundle)
        except ReservationUnavailable as exc:
            if fixed_group_ids:
                return self.isolate_site(bundle.agent_id, exc, fixed_group_ids, bundle)
            try:
                return domain.verified_fallback(bundle.agent_id, cause=exc)
            except ReservationUnavailable:
                return self.isolate_site(bundle.agent_id, exc)

    def isolate_site(self, site, reason, fixed_group_ids=(), bundle=None):
        """Suppress new discretionary commands when the local domain cannot be certified."""
        from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle

        fixed = (
            {d.group_id: d for d in bundle.decisions if d.group_id in fixed_group_ids}
            if bundle
            else {}
        )
        decisions = tuple(
            fixed.get(group.group_id, ActionDecision(group.group_id, "IDLE", 0.0, 0))
            for group in self.snapshot.groups_for(site)
        )
        return LocalActionBundle(site, decisions, ({"reason": str(reason), "verified": False},))

    def reservation(self, agent_id, *, allow_partial_forecast_horizon=True, audit_commands=None):
        return SiteReservation.from_snapshot(
            self.snapshot,
            agent_id,
            step_seconds=self.forecasts.step_seconds,
            tolerance_soc=self.settings.ev_service_tolerance_ratio,
            reserve_programmes_in_certified_window=self.settings.reserve_programmes_in_certified_window,
            budget_seconds=self.settings.reservation_budget_seconds,
            allow_partial_forecast_horizon=allow_partial_forecast_horizon,
            audit_commands=audit_commands,
        )


class _IndependentComparatorAudit(ComparatorView):
    """Use a separate compiler, service ledger and forecast history for the audit."""

    compiler_type = DirectComparatorCompiler


class ComparatorInterface(ComparatorView, BaseAgent):
    compiler_type = DirectComparatorCompiler
    requires_entity_observation_context = True
    requires_final_pipeline_stage = True
    _use_raw_observations = True

    def __init__(self, config, settings):
        BaseAgent.__init__(self)
        ComparatorView.__init__(self, settings)
        self.job_training_seed = training_job_seed(config)
        self.checkpoint_training_seed = self.job_training_seed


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
