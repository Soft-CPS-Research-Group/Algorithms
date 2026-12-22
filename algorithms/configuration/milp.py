"""Lightweight contract for the receding-horizon community reference."""

from typing import Literal

from pydantic import Field, model_validator

from algorithms.configuration.forecasts import AgentStage
from algorithms.configuration.model import StrictModel


class MILPHyperparameters(StrictModel):
    horizon_hours: float = Field(default=24.0, gt=0, le=24, allow_inf_nan=False)
    terminal_storage_soc: float = Field(default=0.5, ge=0, le=0.99, allow_inf_nan=False)
    time_limit_seconds: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    solver_threads: int = Field(default=1, ge=1)
    solver_presolve: bool = True
    mip_relative_gap: float = Field(default=0.001, ge=0, le=0.01, allow_inf_nan=False)
    forecast: Literal["perfect_24h"] = "perfect_24h"
    physics: Literal["conservative", "simulator_linear"] = "simulator_linear"


class WeeklyOracleHyperparameters(MILPHyperparameters):
    # Explicit opt-in keeps the per-step MPC's 24-hour cap intact.
    forecast: Literal["perfect_week"]
    horizon_hours: Literal[168] = 168
    continuation_hours: Literal[0, 24] = 0
    community_import_limit_kw: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    physics: Literal["simulator_linear"] = "simulator_linear"
    time_limit_seconds: float = Field(default=900, gt=0, allow_inf_nan=False)
    mip_relative_gap: float = Field(default=1e-6, ge=0, le=0.01, allow_inf_nan=False)


class AnnualServiceHyperparameters(MILPHyperparameters):
    forecast: Literal["annual_site_service"]
    annual_objective: Literal["combined_shortfall", "ev_deficit"] = "combined_shortfall"
    horizon_hours: Literal[8760] = 8760
    terminal_storage_soc: Literal[0.0] = 0.0
    physics: Literal["simulator_linear"] = "simulator_linear"
    mip_relative_gap: Literal[0.0] = 0.0
    time_limit_seconds: float = Field(default=3600.0, gt=0, allow_inf_nan=False)
    restricted_sites_file: str = "events/restricted_limits.csv"
    bau_handover_path: str | None = Field(default=None, min_length=1)
    bau_handover_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    annual_plan_cache_dir: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_origin_evidence(self):
        if bool(self.bau_handover_path) != bool(self.bau_handover_sha256):
            raise ValueError("Provide both the measured BAU handover and its SHA-256")
        if self.annual_objective == "ev_deficit" and not self.bau_handover_path:
            raise ValueError("Annual EV deficit requires the measured BAU handover")
        return self


class MILPStageConfig(AgentStage):
    algorithm: Literal["MILP"]
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: (
        MILPHyperparameters | WeeklyOracleHyperparameters | AnnualServiceHyperparameters
    ) = Field(default_factory=MILPHyperparameters)
