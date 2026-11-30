"""Common CityLearn boundary for comparators using the physical reservation model."""

from algorithms.agents.base_agent import BaseAgent
from algorithms.ti_marl.compiler.compiler import TypedInterfaceCompiler
from algorithms.ti_marl.operational import OperatingControl
from algorithms.ti_marl.runtime.codec import CityLearnTypedActionCodec
from algorithms.ti_marl.runtime.forecasts import ForecastInputs, IssuedForecastArchive
from algorithms.ti_marl.runtime.reservation import SiteReservation


class ComparatorInterface(BaseAgent):
    requires_entity_observation_context = True
    requires_final_pipeline_stage = True
    _use_raw_observations = True

    def __init__(self, config, settings):
        super().__init__()
        self.settings = settings
        self._attachment = None
        self.compiler = TypedInterfaceCompiler(
            contract_version="ti_marl_v1",
            typed_interfaces_dir=settings.typed_interfaces_dir,
            simulator_bindings_path=settings.simulator_bindings_path,
        )
        self.codec = CityLearnTypedActionCodec()
        path = settings.issued_forecasts_path
        self.archive = IssuedForecastArchive(path) if path else None
        self.forecasts = None
        self.snapshot = None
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
                seconds, metered_export_reserve=self.metered_export_reserve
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
        self.next_snapshot = self.following = None
        if self.forecasts is not None:
            self.forecasts = ForecastInputs(
                self.forecasts.step_seconds, metered_export_reserve=self.metered_export_reserve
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

    def reservation(self, agent_id):
        return SiteReservation.from_snapshot(
            self.snapshot,
            agent_id,
            step_seconds=self.forecasts.step_seconds,
            tolerance_soc=self.settings.ev_service_tolerance_ratio,
            reserve_programmes_in_certified_window=self.settings.reserve_programmes_in_certified_window,
            budget_seconds=self.settings.reservation_budget_seconds,
        )
