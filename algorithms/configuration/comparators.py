"""Strict stage settings for the Chapter 7 comparators."""

from typing import Literal

from pydantic import Field, model_validator

from algorithms.configuration.agents import RuleBasedHyperparameters, TIMARLRewardPenalties
from algorithms.configuration.common import ActionAuditConfig as ComparatorInterface
from algorithms.configuration.forecasts import AgentStage
from algorithms.configuration.milp import WeeklyOracleHyperparameters
from algorithms.configuration.model import StrictModel


class ConstructorPriceSettings(ComparatorInterface):
    local_rule: RuleBasedHyperparameters


def check_rule(settings, *, shared=False):
    rule = settings.local_rule
    thresholds = rule.thesis_thresholds
    if thresholds is None or (thresholds.community_import_kw_per_member is not None) != shared:
        raise ValueError(
            "Set thesis_thresholds and provide a per-member trigger only for the Community RBC"
        )
    if rule.basic_price_policy != "forecast_relative" or rule.allow_v2g:
        raise ValueError("The Chapter 7 rule uses forecast-relative prices and disables V2G")


class ConstructorPriceStage(AgentStage):
    algorithm: Literal["ConstructorPriceRule"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: ConstructorPriceSettings

    @model_validator(mode="after")
    def validate_rule(self):
        check_rule(self.hyperparameters)
        return self


class LocalMPCSettings(StrictModel):
    forecast_candidate: Literal[
        "previous_day", "four_matching_days", "four_matching_days_with_ev"
    ] = "previous_day"
    demand_and_solar: Literal["issued", "perfect"] = "issued"
    issued_forecasts_path: str | None = Field(default=None, min_length=1)
    mpc_window_inputs_path: str | None = Field(default=None, min_length=1)
    horizon_boundary: Literal["full_24h", "shorten_at_dataset_end"] = "full_24h"
    perfect_continuation_path: str | None = None
    forecast_error_kw: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    reserve_slack_eur_per_kwh: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    mpc_operating_profile_path: str | None = None
    time_limit_seconds: float = Field(gt=0, allow_inf_nan=False)
    mip_relative_gap: float = Field(ge=0, le=0.01, allow_inf_nan=False)
    terminal_storage_soc: float = Field(default=0.10, ge=0, le=0.99)
    solver_threads: Literal[1] = 1
    decision_log: Literal["full", "summary"] = "full"
    warm_start_economic: bool = False
    protect_service_deadlines: bool = False
    prioritize_earlier_ev_departures: bool = False
    use_recent_load_for_programmes: bool = False

    @model_validator(mode="after")
    def check_continuation(self):
        if bool(self.issued_forecasts_path) == bool(self.mpc_window_inputs_path):
            raise ValueError("Choose exactly one issued archive or simulator window input file")
        if self.mpc_window_inputs_path and self.forecast_candidate != "previous_day":
            raise ValueError("Simulator windows require the previous_day candidate")
        if self.prioritize_earlier_ev_departures and not self.protect_service_deadlines:
            raise ValueError("EV departure priority requires service deadline protection")
        if self.mpc_operating_profile_path and self.reserve_slack_eur_per_kwh is not None:
            raise ValueError("The MPC operating profile already defines the reserve slack penalty")
        if self.mpc_operating_profile_path and (
            self.forecast_candidate != "previous_day"
            or self.demand_and_solar != "issued"
            or self.forecast_error_kw is not None
        ):
            raise ValueError("The MPC operating profile requires issued previous-day forecasts")
        if self.perfect_continuation_path and (
            self.demand_and_solar != "perfect" or self.horizon_boundary != "full_24h"
        ):
            raise ValueError(
                "perfect_continuation_path requires perfect load/PV and a full 24-hour horizon"
            )
        return self


class LocalMPCStage(AgentStage):
    algorithm: Literal["LocalMPC"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: LocalMPCSettings

    @model_validator(mode="after")
    def check_window(self):
        request = self.forecast_observations
        if isinstance(request, list):
            request = request[0] if len(request) == 1 else None
        if request is not None:
            method = (
                "actual_future"
                if self.hyperparameters.demand_and_solar == "perfect"
                else "daily_persistence"
            )
            if (
                not self.hyperparameters.mpc_window_inputs_path
                or request.hours != 24
                or set(request.signals) != {"price_per_kwh", "non_shiftable_kw", "solar_kw"}
                or request.method != method
            ):
                raise ValueError(
                    f"LocalMPC needs window inputs and all three 24 h signals with {method}"
                )
        return self


def thesis_penalties():
    return TIMARLRewardPenalties(ev_excess_kwh=0.05)


class LearnedSettings(ComparatorInterface):
    reward_penalties: TIMARLRewardPenalties = Field(default_factory=thesis_penalties)
    gamma_per_hour: float = Field(default=0.99, gt=0, le=1)


class ActorCriticSettings(LearnedSettings):
    reference_sites: int = Field(gt=0)
    hidden_size: int = Field(default=128, gt=0)
    actor_lr: float = Field(default=0.0003, gt=0, allow_inf_nan=False)
    critic_lr: float = Field(default=0.0003, gt=0, allow_inf_nan=False)


class PPOSettings(ActorCriticSettings):
    rollout_steps: int = Field(default=256, gt=0)
    ppo_epochs: int = Field(default=4, gt=0)
    clip_eps: float = Field(default=0.2, gt=0, lt=1)
    entropy_coeff: float = Field(default=0.01, ge=0, allow_inf_nan=False)
    minibatch_size: int = Field(default=32, gt=0)
    target_kl: float = Field(default=0.03, gt=0, allow_inf_nan=False)


class MAPPOSettings(PPOSettings):
    hidden_size: int = Field(default=256, gt=0)
    gae_lambda: float = Field(default=1.0, ge=0, le=1)


class SiteActorSettings(StrictModel):
    actor_cuda: bool = Field(
        default=True,
        description=(
            "Use CUDA for deterministic actor proposals when layer outputs match the CPU. "
            "Set false to force CPU. Sampling and replay stay on CPU."
        ),
    )


class FixedMAPPOSettings(MAPPOSettings, SiteActorSettings):
    pass


class AttentionSettings(MAPPOSettings):
    hidden_size: int = Field(default=128, gt=0)
    attention_heads: int = Field(default=4, gt=0)
    attention_layers: int = Field(default=2, gt=0)

    @model_validator(mode="after")
    def compatible_attention(self):
        if self.hidden_size % self.attention_heads:
            raise ValueError("hidden_size must divide evenly across attention heads")
        return self


class PaddedSettings(MAPPOSettings):
    reference_sites: int | None = Field(default=None, gt=0)
    critic_pooling: Literal["equipment", "legacy_site"] = "equipment"
    pad_storage: int = Field(default=1, ge=0)
    pad_ev: int = Field(default=18, ge=0)
    pad_deferrable: int = Field(default=3, ge=0)

    @model_validator(mode="after")
    def nonempty_layout(self):
        if self.pad_storage + self.pad_ev + self.pad_deferrable == 0:
            raise ValueError("Padded MAPPO needs at least one equipment position")
        return self


class MADDPGSettings(ActorCriticSettings, SiteActorSettings):
    hidden_size: int = Field(default=256, gt=0)
    critic_lr: float = Field(default=0.001, gt=0, allow_inf_nan=False)
    replay_capacity: int = Field(default=200000, gt=0)
    replay_batch_size: int = Field(default=256, gt=0)
    warmup_steps: int = Field(default=5000, ge=0)
    polyak: float = Field(default=0.005, gt=0, le=1)
    exploration_std: float = Field(default=0.1, ge=0, allow_inf_nan=False)
    exploration_clip: float = Field(default=0.3, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def compatible_replay(self):
        if self.replay_batch_size > self.replay_capacity:
            raise ValueError("replay_batch_size cannot exceed replay_capacity")
        return self


class MATD3Settings(MADDPGSettings):
    target_std: float = Field(default=0.2, ge=0, allow_inf_nan=False)
    target_clip: float = Field(default=0.5, ge=0, allow_inf_nan=False)


class MAPPOStage(AgentStage):
    algorithm: Literal["ThesisMAPPO"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: FixedMAPPOSettings


class MATStage(MAPPOStage):
    algorithm: Literal["MAT"]
    hyperparameters: AttentionSettings


class PaddedStage(MAPPOStage):
    algorithm: Literal["PaddedMAPPO"]
    hyperparameters: PaddedSettings


class MADDPGStage(MAPPOStage):
    algorithm: Literal["ThesisMADDPG"]
    hyperparameters: MADDPGSettings


class MATD3Stage(MAPPOStage):
    algorithm: Literal["ThesisMATD3"]
    hyperparameters: MATD3Settings


class LagrangianSettings(PPOSettings):
    reference_sites: int | None = Field(default=None, gt=0)
    attention_heads: int = Field(default=4, gt=0)
    attention_layers: int = Field(default=2, gt=0)
    cost_tolerance_kwh: float = Field(ge=0, allow_inf_nan=False)
    multiplier_lr: float = Field(default=0.01, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_actor(self):
        if self.hidden_size % self.attention_heads:
            raise ValueError("hidden_size must divide evenly across attention heads")
        return self


class LagrangianStage(MAPPOStage):
    algorithm: Literal["MAPPOLagrangian"]
    hyperparameters: LagrangianSettings


class ArchiveOracleSettings(WeeklyOracleHyperparameters):
    forecast: Literal["perfect_week"] = "perfect_week"
    continuation_hours: Literal[24] = 24
    # HiGHS 1.16 can crash during the weekly teacher's EV service solve with presolve.
    solver_presolve: bool = False
    time_limit_seconds: float = Field(default=300, gt=0, allow_inf_nan=False)
    mip_relative_gap: float = Field(default=0.01, ge=0, le=0.01, allow_inf_nan=False)


class GNNDTSettings(LearnedSettings):
    reference_sites: int = Field(gt=0)
    local_rule: RuleBasedHyperparameters
    phase: Literal["collect", "fit", "evaluate"] = "fit"
    archive_sources_path: str | None = None
    archive_split: Literal["train", "validation"] = "train"
    archive_teacher: Literal["bau", "local_rbc", "ideal_optimisation"] | None = None
    teacher_solver: ArchiveOracleSettings | None = None
    eligible_start: int | None = Field(default=None, ge=0)
    eligible_end_exclusive: int | None = Field(default=None, gt=0)
    archive_path: str | None = None
    validation_archive_path: str | None = None
    archive_transitions: int | None = Field(default=None, gt=0)
    collect_transitions: int | None = Field(default=None, gt=0, strict=True)
    context_steps: Literal[20] = 20
    batch_size: Literal[64] = 64
    passes: int = Field(default=50, ge=1, le=50)
    return_horizon_steps: int = Field(default=96, gt=0, le=672)
    return_percentile: Literal[50, 75, 90] = 75
    return_target: float | None = Field(default=None, allow_inf_nan=False)
    learning_rate: Literal[0.0001, 0.0003, 0.001] = 0.0003
    width: int = Field(default=128, gt=0)
    heads: int = Field(default=4, gt=0)

    @model_validator(mode="after")
    def validate_phase(self):
        check_rule(self)
        if self.collect_transitions is not None and self.phase != "collect":
            raise ValueError("collect_transitions is only used while collecting a teacher archive")
        if self.phase == "fit" and self.archive_transitions and self.archive_transitions % 3:
            raise ValueError(
                "The training transition budget must divide equally over three teachers"
            )
        if self.phase != "evaluate" and not self.archive_sources_path:
            raise ValueError("GNN-DT preparation requires the Stage 1 source manifest")
        if self.width % self.heads:
            raise ValueError("width must divide evenly across attention heads")
        if self.phase == "collect":
            if (
                self.archive_teacher is None
                or self.eligible_start is None
                or self.eligible_end_exclusive is None
            ):
                raise ValueError("Collection requires a teacher and explicit eligible boundaries")
            if self.eligible_start >= self.eligible_end_exclusive:
                raise ValueError("GNN-DT needs a nonempty eligible training block")
            if self.archive_teacher == "ideal_optimisation" and (
                self.teacher_solver is None or self.teacher_solver.continuation_hours != 24
            ):
                raise ValueError("The ideal-information teacher requires its 24-hour continuation")
        elif self.phase == "fit":
            if not (
                self.archive_path and self.validation_archive_path and self.archive_transitions
            ):
                raise ValueError(
                    "Fit requires the training and validation archives and transition budget"
                )
        return self


class GNNDTStage(AgentStage):
    algorithm: Literal["GNNDT"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: GNNDTSettings


class PASPOSettings(LearnedSettings):
    deterministic_statistic: Literal["mean", "mode"] = "mean"
    minibatch_size: int = Field(default=32, gt=0)
    target_kl: float = Field(default=0.03, gt=0, allow_inf_nan=False)
    coordinator_condition: Literal["neutral", "issued"] = "neutral"
    phase: Literal["gather", "train", "evaluate"]
    fixed_modes: dict[str, Literal["IDLE", "START", "CHARGE_EV"]]
    archive_sources_path: str | None = None
    short_budget_transitions: int | None = Field(default=None, gt=0)
    samples_path: str | None = None
    preparation_seed: int | None = Field(default=None, ge=0)
    learning_rate: float = Field(default=0.0003, gt=0, allow_inf_nan=False)
    rollout_steps: int = Field(default=256, gt=0)
    ppo_epochs: int = Field(default=4, gt=0)
    clip_eps: float = Field(default=0.2, gt=0, lt=1)
    entropy_coeff: float = Field(default=0.01, ge=0, allow_inf_nan=False)
    sample_domain_budget_seconds: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_phase(self):
        if "CHARGE_EV" not in self.fixed_modes.values():
            raise ValueError("PASPO needs at least one declared charging position")
        if self.phase != "evaluate" and not self.archive_sources_path:
            raise ValueError("PASPO preparation and training require the Stage 1 source manifest")
        if self.phase != "evaluate" and not self.short_budget_transitions:
            raise ValueError("PASPO preparation and training require the short BAU + PPO budget")
        if self.phase == "train" and not self.samples_path:
            raise ValueError("PASPO train requires the chronological preparation archive")
        return self


class PASPOStage(AgentStage):
    algorithm: Literal["PASPO"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: PASPOSettings


class ThesisRuleStage(AgentStage):
    algorithm: Literal["ThesisLocalRBC", "ThesisCommunityRBC"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: ConstructorPriceSettings

    @model_validator(mode="after")
    def validate_rule(self):
        check_rule(self.hyperparameters, shared=self.algorithm == "ThesisCommunityRBC")
        return self


class GNNDTCollectStage(GNNDTStage):
    algorithm: Literal["GNNDTCollect"]

    @model_validator(mode="after")
    def collect_only(self):
        if self.hyperparameters.phase != "collect":
            raise ValueError("GNNDTCollect requires phase=collect")
        return self


class PASPOPrepareStage(PASPOStage):
    algorithm: Literal["PASPOPrepare"]

    @model_validator(mode="after")
    def gather_only(self):
        if self.hyperparameters.phase != "gather":
            raise ValueError("PASPOPrepare requires phase=gather")
        return self


def validate_comparator_job(stage, project):
    """Check phase and runtime settings before loading the numerical stack."""
    if project.simulator.central_agent:
        raise ValueError(
            f"{stage.algorithm} expects one observation row per site (central_agent=false)"
        )
    hp = stage.hyperparameters
    profile = project.job.profile
    if (
        isinstance(stage, LocalMPCStage)
        and hp.mpc_window_inputs_path
        and project.experiment_protocol is not None
        and project.experiment_protocol.phase == "confirmation"
    ):
        raise ValueError("Confirmation requires a released Predictor archive")
    if (
        isinstance(stage, (MADDPGStage, MATD3Stage))
        and project.simulator.topology_mode == "dynamic"
        and profile != "evaluate"
    ):
        raise ValueError(
            "Changed-inventory panels require evaluation of a trained fixed-layout checkpoint"
        )
    training = project.simulator.episodes - int(project.simulator.deterministic_finish)
    if isinstance(stage, (ThesisRuleStage, ConstructorPriceStage, LocalMPCStage)) and training:
        raise ValueError(f"{stage.algorithm} requires an evaluation job")
    if isinstance(stage, (GNNDTStage, PASPOStage)):
        phase = hp.phase
        if stage.algorithm == "GNNDT" and phase == "collect":
            raise ValueError("Use GNNDTCollect to collect teacher data")
        if stage.algorithm == "PASPO" and phase == "gather":
            raise ValueError("Use PASPOPrepare to gather the initialisation data")
        if phase in {"fit", "train"}:
            if profile == "evaluate" or stage.frozen:
                raise ValueError(
                    f"{stage.algorithm}: set phase=evaluate when loading frozen weights"
                )
            if (phase == "fit" and training) or (phase == "train" and not training):
                raise ValueError(
                    "GNN-DT fits offline with zero online training episodes; PASPO trains online"
                )
        elif profile != "evaluate":
            raise ValueError(f"{stage.algorithm} phase={phase} requires job.profile=evaluate")
    if isinstance(stage, GNNDTCollectStage):
        sim = project.simulator
        start = sim.simulation_start_time_step or 0
        end = sim.simulation_end_time_step
        if end is None or not hp.eligible_start <= start < end <= hp.eligible_end_exclusive:
            raise ValueError("The teacher window and continuation must fit the eligible block")
        permitted = end - start - (96 if hp.archive_teacher == "ideal_optimisation" else 0)
        if hp.collect_transitions is not None and hp.collect_transitions > permitted:
            raise ValueError("The teacher prefix exceeds its eligible decisions")
        if hp.archive_teacher == "ideal_optimisation" and (
            end - start != 768 or sim.topology_mode != "static"
        ):
            raise ValueError(
                "The ideal teacher needs a static seven-day window plus its 24-hour continuation"
            )
    if (
        isinstance(stage, PASPOStage)
        and project.simulator.building_ids is not None
        and len(project.simulator.building_ids) != 1
    ):
        raise ValueError("PASPO needs exactly one selected site")
