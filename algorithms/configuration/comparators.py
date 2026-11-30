"""Strict stage settings for the Chapter 7 comparators."""

from typing import Literal

from pydantic import Field, model_validator

from algorithms.configuration.agents import RuleBasedHyperparameters
from algorithms.configuration.milp import WeeklyOracleHyperparameters
from algorithms.configuration.model import StrictModel


class ComparatorInterface(StrictModel):
    typed_interfaces_dir: str
    simulator_bindings_path: str
    issued_forecasts_path: str | None = None
    reservation_error_kw: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    metered_export_reserve: bool = False
    ev_service_tolerance_ratio: float = Field(default=0.05, ge=0, le=1)
    reserve_programmes_in_certified_window: bool = True
    reservation_budget_seconds: float = Field(default=5.0, gt=0, allow_inf_nan=False)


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


class ConstructorPriceStage(StrictModel):
    algorithm: Literal["ConstructorPriceRule"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: ConstructorPriceSettings

    @model_validator(mode="after")
    def validate_rule(self):
        check_rule(self.hyperparameters)
        return self


class LocalMPCSettings(StrictModel):
    demand_and_solar: Literal["issued", "perfect"] = "issued"
    issued_forecasts_path: str
    forecast_error_kw: float = Field(ge=0, allow_inf_nan=False)
    time_limit_seconds: float = Field(gt=0, allow_inf_nan=False)
    mip_relative_gap: float = Field(ge=0, le=0.01, allow_inf_nan=False)
    terminal_storage_soc: float = Field(default=0.10, ge=0, le=0.99)
    solver_threads: Literal[1] = 1


class LocalMPCStage(StrictModel):
    algorithm: Literal["LocalMPC"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: LocalMPCSettings


class HybridSettings(ComparatorInterface):
    reference_sites: int = Field(gt=0)
    hidden_size: int = Field(default=128, gt=0)
    attention_heads: int = Field(default=4, gt=0)
    attention_layers: int = Field(default=2, gt=0)
    actor_lr: float = Field(default=0.0003, gt=0)
    critic_lr: float = Field(default=0.0003, gt=0)
    gamma_per_hour: float = Field(default=0.99, gt=0, le=1)
    gae_lambda: float = Field(default=0.95, ge=0, le=1)
    rollout_steps: int = Field(default=256, gt=0)
    ppo_epochs: int = Field(default=4, gt=0)
    clip_eps: float = Field(default=0.2, gt=0, lt=1)
    entropy_coeff: float = Field(default=0.01, ge=0)
    minibatch_size: int = Field(default=32, gt=0)
    target_kl: float = Field(default=0.03, gt=0)
    replay_capacity: int = Field(default=200000, gt=0)
    replay_batch_size: int = Field(default=256, gt=0)
    warmup_steps: int = Field(default=5000, ge=0)
    polyak: float = Field(default=0.005, gt=0, le=1)
    exploration_std: float = Field(default=0.1, ge=0)
    exploration_clip: float = Field(default=0.3, ge=0)
    target_std: float = Field(default=0.2, ge=0)
    target_clip: float = Field(default=0.5, ge=0)
    pad_storage: int = Field(default=1, ge=0)
    pad_ev: int = Field(default=4, ge=0)
    pad_deferrable: int = Field(default=4, ge=0)

    @model_validator(mode="after")
    def compatible_attention(self):
        if self.hidden_size % self.attention_heads:
            raise ValueError("hidden_size must divide evenly across attention heads")
        if self.replay_batch_size > self.replay_capacity:
            raise ValueError("replay_batch_size cannot exceed replay_capacity")
        return self


class HybridStage(StrictModel):
    algorithm: Literal["ThesisMAPPO", "MAT", "ThesisMADDPG", "ThesisMATD3", "PaddedMAPPO"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: HybridSettings


class LagrangianSettings(HybridSettings):
    cost_tolerance_kwh: float = Field(ge=0, allow_inf_nan=False)
    multiplier_lr: float = Field(default=0.01, gt=0, allow_inf_nan=False)


class LagrangianStage(StrictModel):
    algorithm: Literal["MAPPOLagrangian"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: LagrangianSettings


class GNNDTSettings(ComparatorInterface):
    reference_sites: int = Field(gt=0)
    local_rule: RuleBasedHyperparameters
    phase: Literal["collect", "fit", "evaluate"] = "fit"
    archive_teacher: Literal["bau", "local_rbc", "ideal_optimisation"] | None = None
    teacher_solver: WeeklyOracleHyperparameters | None = None
    eligible_start: int | None = Field(default=None, ge=0)
    eligible_end_exclusive: int | None = Field(default=None, gt=0)
    archive_path: str | None = None
    validation_archive_path: str | None = None
    archive_transitions: int | None = Field(default=None, gt=0)
    context_steps: Literal[20] = 20
    batch_size: Literal[64] = 64
    passes: int = Field(default=50, ge=1, le=50)
    return_percentile: Literal[50, 75, 90] = 75
    return_target: float | None = None
    learning_rate: Literal[0.0001, 0.0003, 0.001] = 0.0003
    width: int = Field(default=128, gt=0)
    heads: int = Field(default=4, gt=0)

    @model_validator(mode="after")
    def validate_phase(self):
        check_rule(self)
        if self.width % self.heads:
            raise ValueError("width must divide evenly across attention heads")
        if self.phase == "collect":
            if (
                self.archive_teacher is None
                or self.eligible_start is None
                or self.eligible_end_exclusive is None
            ):
                raise ValueError("Collection requires a teacher and explicit eligible boundaries")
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


class GNNDTStage(StrictModel):
    algorithm: Literal["GNNDT"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: GNNDTSettings


class PASPOSettings(ComparatorInterface):
    phase: Literal["gather", "train", "evaluate"]
    fixed_modes: dict[str, Literal["IDLE", "START", "CHARGE_EV"]]
    samples_path: str | None = None
    preparation_seed: int = 22
    gamma_per_hour: float = Field(default=0.99, gt=0, le=1)
    learning_rate: float = Field(default=0.0003, gt=0)
    rollout_steps: int = Field(default=256, gt=0)
    ppo_epochs: int = Field(default=4, gt=0)
    clip_eps: float = Field(default=0.2, gt=0, lt=1)
    entropy_coeff: float = Field(default=0.01, ge=0)
    sample_domain_budget_seconds: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_phase(self):
        if "CHARGE_EV" not in self.fixed_modes.values():
            raise ValueError("PASPO needs at least one declared charging position")
        if self.phase == "train" and not self.samples_path:
            raise ValueError("PASPO train requires the chronological preparation archive")
        return self


class PASPOStage(StrictModel):
    algorithm: Literal["PASPO"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: PASPOSettings


class ThesisRuleStage(StrictModel):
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
