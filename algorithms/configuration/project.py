"""Canonical project configuration and cross-service compatibility checks."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import ConfigDict, Field, SerializeAsAny, field_validator, model_validator
from typing_extensions import Literal

from algorithms.configuration.agents import (
    SingleAgentRLStageConfig,
    TIMARLStageConfig,
    TransformerMATD3StageConfig,
    TransformerPPOStageConfig,
)
from algorithms.configuration.common import (
    BundleConfig,
    CheckpointingConfig,
    EvaluationConfig,
    ExecutionConfig,
    ExperimentProtocolConfig,
    JobConfig,
    MetadataConfig,
    OutputConfig,
    RuntimeConfig,
    SimulatorConfig,
    TopologyConfig,
    TrackingConfig,
    TrainingConfig,
    default_action_audit_scope,
)
from algorithms.configuration.forecasts import simulator_forecasts
from algorithms.configuration.migration import SCHEMA_VERSION, normalize_config
from algorithms.configuration.model import StrictModel as BaseModel
from algorithms.configuration.profiles import resolve_profile, validate_capabilities
from algorithms.registry import agent_spec, import_symbol

CALENDAR_OFFLINE_POLICIES = frozenset({"IQLEntityAgent", "BCEntityAgent", "CQLEntityAgent"})
CALENDAR_FIXED_POLICIES = CALENDAR_OFFLINE_POLICIES | {
    "RBCBasicPolicy",
    "RBCSmartLocalPolicy",
    "RBCSmartPolicy",
    "RBCCommunityPolicy",
}


class ProjectConfig(BaseModel):
    schema_version: Literal["algorithms.config.v1"] = SCHEMA_VERSION
    job: JobConfig = Field(default_factory=JobConfig)
    outputs: OutputConfig = Field(default_factory=OutputConfig)
    metadata: MetadataConfig
    runtime: RuntimeConfig = RuntimeConfig()
    tracking: TrackingConfig = TrackingConfig()
    checkpointing: CheckpointingConfig = CheckpointingConfig()
    simulator: SimulatorConfig
    training: TrainingConfig = TrainingConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    topology: TopologyConfig = TopologyConfig()
    pipeline: List[SerializeAsAny[BaseModel]] = Field(
        ...,
        min_length=1,
        description=(
            "Ordered list of execution stages. A single-element list represents "
            "a single agent (current default). Multi-element lists describe a "
            "vertical hierarchy (top stage feeds context to the next)."
        ),
    )
    execution: Optional[ExecutionConfig] = None
    bundle: BundleConfig = BundleConfig()
    experiment_protocol: Optional[ExperimentProtocolConfig] = None

    model_config = ConfigDict(extra="forbid")

    @field_validator("pipeline", mode="before")
    @classmethod
    def validate_agent_parameters(cls, value):
        if not isinstance(value, list):
            raise ValueError("pipeline must be a list of agent stages")
        stages = []
        for index, stage in enumerate(value):
            if hasattr(stage, "model_dump"):
                stage = stage.model_dump(by_alias=True)
            if not isinstance(stage, dict):
                raise ValueError(f"pipeline[{index}] must be an agent stage mapping")
            name = stage.get("algorithm")
            if name == "SingleAgentRL":
                stages.append(SingleAgentRLStageConfig.model_validate(stage))
                continue
            spec = agent_spec(name)
            if "tokenizer_config_path" in stage and isinstance(stage["tokenizer_config_path"], str):
                from algorithms.configuration.assets import configuration_asset

                stage = dict(stage)
                stage["tokenizer_config_path"] = str(
                    configuration_asset(stage["tokenizer_config_path"])
                )
            if spec.capabilities.single_controller and stage.get("count", 1) != 1:
                raise ValueError(f"{name} pipeline stages require count=1")
            stages.append(import_symbol(spec.configuration).model_validate(stage))
        return stages

    @model_validator(mode="after")
    def validate_cross_constraints(self) -> "ProjectConfig":
        forecast_config = simulator_forecasts(self.pipeline, self.simulator.interface)
        if forecast_config and forecast_config["method"] == "actual_future":
            for stage in self.pipeline:
                if isinstance(stage, TIMARLStageConfig) or hasattr(
                    stage.hyperparameters, "typed_interfaces_dir"
                ):
                    raise ValueError("Thesis policies require causal entity forecasts")
        if self.experiment_protocol and self.experiment_protocol.phase == "confirmation":
            if forecast_config:
                raise ValueError("Confirmation runs require the received forecast archive")
            for stage in self.pipeline:
                settings = stage.hyperparameters
                if (
                    getattr(settings, "forecast", None) == "annual_site_service"
                    and not settings.bau_handover_path
                ):
                    raise ValueError(
                        "Annual service confirmation requires the measured BAU handover"
                    )
        boundary = self.evaluation.bau_handover_time_step
        if boundary is not None:
            stage = self.pipeline[0]
            from algorithms.configuration.agents import RuleBasedAlgorithmConfig

            standard = RuleBasedAlgorithmConfig(
                algorithm="NormalTargetPolicy",
                hyperparameters={"storage_min_soc": 0.1, "storage_max_soc": 1.0},
            ).hyperparameters
            if (
                self.job.profile != "evaluate"
                or len(self.pipeline) != 1
                or stage.algorithm != "NormalTargetPolicy"
                or stage.hyperparameters != standard
                or self.evaluation.comparison_week is not None
                or self.simulator.simulation_start_time_step not in (0, None)
                or self.simulator.simulation_end_time_step is None
                or boundary >= self.simulator.simulation_end_time_step
            ):
                raise ValueError(
                    "BAU handover requires standard BAU evaluation from origin through the specified boundary"
                )
        if self.training.community_episodes is not None:
            stage = self.pipeline[0]
            if isinstance(stage, TIMARLStageConfig):
                supports_calendar = stage.hyperparameters.method_variant != "legacy"
            else:
                supports_calendar = (
                    stage.algorithm in {"PaddedMAPPO", "MAPPOLagrangian"}
                    and stage.hyperparameters.reference_sites is None
                )
            # A fixed policy (offline or rule) is scored over the calendar's windows.
            fixed_policy = stage.algorithm in CALENDAR_FIXED_POLICIES and (
                stage.algorithm not in CALENDAR_OFFLINE_POLICIES or stage.frozen
            )
            if (
                self.job.profile != "train"
                or len(self.pipeline) != 1
                or (stage.frozen and not fixed_policy)
                or not (supports_calendar or fixed_policy)
                or self.simulator.interface != "entity"
                or self.simulator.central_agent
                or self.training.simulators != 1
            ):
                raise ValueError(
                    "community_episodes requires one trainable thesis TIMARL stage, a "
                    "PaddedMAPPO or MAPPOLagrangian with reference_sites=null, or one fixed "
                    "rule or frozen offline policy, using one simulator and per-site entity actions"
                )
            if self.checkpointing.resume_mode == "episode":
                raise ValueError(
                    "A community calendar supports checkpoint initialisation with resume_mode=weights"
                )
            if self.checkpointing.restore_replay_buffer is True:
                raise ValueError("A community calendar starts with an empty trajectory buffer")
            evaluation_window = self.simulator.episode_time_steps
            if self.simulator.deterministic_finish and (
                evaluation_window == 1
                or (
                    isinstance(evaluation_window, list)
                    and (
                        len(evaluation_window) != 1
                        or evaluation_window[0][0] == evaluation_window[0][1]
                    )
                )
            ):
                raise ValueError(
                    "A community calendar evaluates one window with at least one transition"
                )
        if (
            self.checkpointing.resume_training
            and self.checkpointing.resume_mode == "weights"
            and self.checkpointing.restore_replay_buffer is True
            and any(
                isinstance(stage, TIMARLStageConfig)
                and stage.hyperparameters.method_variant != "legacy"
                for stage in self.pipeline
            )
        ):
            raise ValueError("TI-MARL weights resume requires an empty trajectory buffer")
        if self.training.simulators > 1:
            stage = self.pipeline[0]
            if (
                len(self.pipeline) != 1
                or stage.algorithm != "MADDPG"
                or stage.count != 1
                or stage.frozen
                or self.simulator.topology_mode != "static"
                or self.job.profile != "train"
                or self.simulator.episodes <= int(self.simulator.deterministic_finish)
            ):
                raise ValueError(
                    f"training.simulators > 1 requires one trainable static MADDPG stage; configured stage: {stage.algorithm}"
                )
            if self.checkpointing.resume_mode == "episode":
                raise ValueError(
                    "Multiple simulators support checkpoint initialization with resume_mode=weights"
                )
            params = stage.exploration.params
            if params.get("warm_start_policy") or params.get(
                "actor_behavior_cloning_teacher_policy"
            ):
                raise ValueError(
                    "Multiple simulators currently support MADDPG without an external teacher or base policy"
                )
        if self.tracking.action_audit_decision_timing and self.tracking.action_audit is None:
            raise ValueError("tracking.action_audit_decision_timing requires tracking.action_audit")
        default_scope = default_action_audit_scope(
            self.pipeline[0].algorithm, self.tracking.action_audit
        )
        if (
            default_scope == "electrical"
            and "action_audit_scope" not in self.tracking.model_fields_set
        ):
            self.tracking = self.tracking.model_copy(update={"action_audit_scope": default_scope})
        if self.tracking.action_audit_scope == "electrical" and (
            default_scope != "electrical" or len(self.pipeline) != 1
        ):
            raise ValueError("Electrical-only auditing requires action_audit and a thesis RBC")
        if self.tracking.action_audit is not None and (
            self.simulator.interface != "entity"
            or self.simulator.central_agent
            or len(self.pipeline) != 1
            or self.pipeline[0].count != 1
        ):
            raise ValueError("Action auditing requires one controller and per-site entity actions")
        if self.tracking.offline_transitions is not None and (
            self.simulator.interface != "entity"
            or self.simulator.central_agent
            or self.simulator.topology_mode != "static"
            or self.training.episodes != 0
            or self.evaluation.episodes != 1
            or len(self.pipeline) != 1
        ):
            raise ValueError(
                "Offline transitions record one deterministic static-entity episode "
                "of one controller (training.episodes=0, evaluation.episodes=1)"
            )
        week = self.evaluation.comparison_week
        if week is not None:
            sim = self.simulator
            end = week.start_time_step + 8 * 96
            if (
                self.job.profile != "evaluate"
                or len(self.pipeline) != 1
                or sim.interface != "entity"
                or sim.central_agent
                or sim.topology_mode != "static"
                or sim.random_seed is None
                or sim.community_market is None
                or not sim.community_market.enabled
            ):
                raise ValueError("comparison_week requires one static, seeded community evaluation")
            if (
                sim.simulation_start_time_step != 0
                or sim.simulation_end_time_step != end
                or sim.episode_time_steps != end + 1
            ):
                raise ValueError(
                    "comparison_week must cover the BAU prefix from 0, seven days and one continuation day"
                )
            stage = self.pipeline[0]
            if stage.algorithm != "NormalTargetPolicy" and not week.bau_result_path:
                raise ValueError("comparison_week requires the matching BAU result")
            if (
                stage.algorithm == "MILP"
                and getattr(stage.hyperparameters, "continuation_hours", None) != 24
            ):
                raise ValueError(
                    "comparison_week requires the weekly oracle with a 24-hour continuation"
                )
        for index, stage in enumerate(self.pipeline):
            if (
                isinstance(stage, (TransformerPPOStageConfig, TransformerMATD3StageConfig))
                and index != len(self.pipeline) - 1
            ):
                raise ValueError(
                    f"{stage.algorithm} must be the final pipeline stage because "
                    "it learns from its own executed actions."
                )
            if isinstance(stage, TIMARLStageConfig):
                if len(self.pipeline) != 1:
                    raise ValueError("TIMARL v1 must run as a standalone single-stage pipeline")
                if index != len(self.pipeline) - 1:
                    raise ValueError("TIMARL must be the final pipeline stage")
                if self.simulator.interface != "entity":
                    raise ValueError("TIMARL requires simulator.interface='entity'")
                if self.simulator.central_agent:
                    raise ValueError("TIMARL requires simulator.central_agent=false")
                hierarchy = stage.hyperparameters.hierarchy
                if stage.hyperparameters.optimized_execution and self.job.profile == "train":
                    if self.training.steps_between_training_updates != 1:
                        raise ValueError("optimized_execution requires an update every step")
                    if (self.metadata.run_name or "").startswith("tm312-lab-gpu-"):
                        raise ValueError("optimized_execution cannot override a timing trial")
                if hierarchy is not None and hierarchy.training_phase == "coordinator":
                    if not self.checkpointing.resume_training or not (
                        self.checkpointing.checkpoint_local_path
                        or self.checkpointing.checkpoint_run_id
                    ):
                        raise ValueError(
                            "The TI-MARL coordinator requires a prepared site-policy checkpoint"
                        )

            if isinstance(stage, TransformerMATD3StageConfig):
                if self.simulator.interface != "entity":
                    raise ValueError("AgentTransformerMATD3 requires simulator.interface='entity'.")
                if (
                    stage.hyperparameters.local_price_conditioning_enabled
                    and self.simulator.entity_encoding.profile != "minmax_space"
                ):
                    raise ValueError(
                        "AgentTransformerMATD3 local price conditioning requires "
                        "simulator.entity_encoding.profile='minmax_space'."
                    )

        stage_checkpoint_paths = self.checkpointing.stage_checkpoint_local_paths
        if stage_checkpoint_paths:
            if len(self.pipeline) < 2:
                raise ValueError(
                    "checkpointing.stage_checkpoint_local_paths requires a multi-stage pipeline"
                )
            invalid_indices = sorted(
                index for index in stage_checkpoint_paths if index >= len(self.pipeline)
            )
            if invalid_indices:
                raise ValueError(
                    "checkpointing.stage_checkpoint_local_paths contains stage indices "
                    f"outside pipeline range 0:{len(self.pipeline) - 1}: {invalid_indices}"
                )

        if self.simulator.interface == "entity" and self.simulator.topology_mode == "dynamic":
            for stage in self.pipeline:
                capabilities = agent_spec(stage.algorithm).capabilities
                if not capabilities.dynamic_topology:
                    if stage.algorithm == "MADDPG":
                        raise ValueError(
                            "algorithm.name='MADDPG' does not support simulator.interface='entity' "
                            "with simulator.topology_mode='dynamic'."
                        )
                    raise ValueError(
                        f"algorithm={stage.algorithm!r} does not support "
                        "simulator.topology_mode='dynamic' (supports_dynamic_topology=False)."
                    )

        protocol = self.experiment_protocol
        if protocol is not None:
            is_evaluation = protocol.phase in {"development", "confirmation"}
            if is_evaluation:
                if self.simulator.random_seed is None:
                    raise ValueError(
                        "development/confirmation requires explicit simulator.random_seed"
                    )
                if self.simulator.episodes != 1 or not self.simulator.deterministic_finish:
                    raise ValueError("development/confirmation must be one deterministic episode")
                export = self.simulator.export
                if not export.export_kpis_on_episode_end or not export.final_episode_only:
                    raise ValueError("development/confirmation must export final-episode KPIs")
                if (
                    self.checkpointing.checkpoint_interval is not None
                    or self.checkpointing.checkpoint_on_episode_end
                ):
                    raise ValueError("evaluation runs must not write training checkpoints")
                if (
                    protocol.phase == "confirmation"
                    and protocol.role == "candidate"
                    and self.pipeline[-1].algorithm
                    in {
                        "GNNDT",
                        "PASPO",
                        "MAT",
                        "ThesisMADDPG",
                        "ThesisMATD3",
                        "ThesisMAPPO",
                        "MAPPOLagrangian",
                        "PaddedMAPPO",
                    }
                    and (not protocol.selection_record_path or len(self.pipeline) != 1)
                ):
                    raise ValueError(
                        "Chapter 7 confirmation requires a single selected stage and selection_record_path"
                    )
                if protocol.role == "candidate":
                    has_source = bool(
                        self.checkpointing.checkpoint_local_path
                        or self.checkpointing.checkpoint_run_id
                    )
                    if not self.checkpointing.resume_training or not has_source:
                        raise ValueError(
                            "evaluated candidates require one explicit checkpoint source"
                        )
                    for stage in self.pipeline:
                        if isinstance(stage, TIMARLStageConfig) and not stage.frozen:
                            raise ValueError(
                                "TIMARL evaluation requires pipeline stage frozen=true"
                            )
            else:
                if protocol.role != "candidate":
                    raise ValueError("train phase only supports role='candidate'")
                if self.simulator.deterministic_finish:
                    if self.simulator.episodes < 2:
                        raise ValueError(
                            "protocol train phase deterministic_finish requires at "
                            "least one trainable episode before the diagnostic evaluation"
                        )
                    episode_windows = self.simulator.episode_time_steps
                    scheduled = self.training.community_episodes is not None
                    if scheduled and not (
                        isinstance(episode_windows, int)
                        or (isinstance(episode_windows, list) and len(episode_windows) == 1)
                    ):
                        raise ValueError(
                            "A community calendar requires a single diagnostic evaluation window"
                        )
                    if not scheduled and (
                        not isinstance(episode_windows, list)
                        or len(episode_windows) != self.simulator.episodes
                    ):
                        raise ValueError(
                            "protocol train phase deterministic_finish requires one "
                            "explicit episode_time_steps window per episode"
                        )
                    export = self.simulator.export
                    if (
                        not export.export_kpis_on_episode_end
                        or not export.final_episode_only
                        or export.kpis_final_episode_only is False
                        or export.timeseries_final_episode_only is False
                    ):
                        raise ValueError(
                            "protocol train phase deterministic_finish must export "
                            "KPIs and timeseries only for the final diagnostic episode"
                        )
                if any(isinstance(stage, TIMARLStageConfig) for stage in self.pipeline):
                    if not (
                        self.checkpointing.checkpoint_on_episode_end
                        and self.checkpointing.keep_episode_checkpoints
                    ):
                        raise ValueError(
                            "TIMARL protocol training must preserve every episode-end checkpoint"
                        )
                    for stage in self.pipeline:
                        if not isinstance(stage, TIMARLStageConfig):
                            continue
                        behavior_cloning = stage.hyperparameters.behavior_cloning
                        if (
                            behavior_cloning is not None
                            and behavior_cloning.enabled
                            and (self.simulator.episodes - int(self.simulator.deterministic_finish))
                            <= behavior_cloning.demonstration_episodes
                        ):
                            raise ValueError(
                                "TIMARL protocol training requires at least one "
                                "post-BC learning episode; simulator.episodes must "
                                "exceed behavior_cloning.demonstration_episodes"
                            )

        return self

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dictionary using original key names (aliases)."""
        payload = self.model_dump(by_alias=True)
        # Omit inactive options so pre-existing resolved recipes keep their identity.
        tracking = payload["tracking"]
        # An explicit full audit on a thesis RBC must survive a round trip.
        if (
            tracking.get("action_audit_scope") == "full"
            and default_action_audit_scope(self.pipeline[0].algorithm, self.tracking.action_audit)
            == "full"
        ):
            tracking.pop("action_audit_scope")
        if not tracking.get("action_audit_decision_timing"):
            tracking.pop("action_audit_decision_timing", None)
        encoding = payload["simulator"]["entity_encoding"]
        if not encoding.get("batch_transfer"):
            encoding.pop("batch_transfer", None)
        for stage in payload.get("pipeline", []) or []:
            if not isinstance(stage, dict):
                continue
            if stage.get("forecast_observations") is None:
                stage.pop("forecast_observations", None)
            hyperparameters = stage.get("hyperparameters")
            if stage["algorithm"] == "TIMARL" and not hyperparameters.get("optimized_execution"):
                hyperparameters.pop("optimized_execution", None)
            if (
                stage["algorithm"] in {"ThesisMADDPG", "ThesisMATD3", "ThesisMAPPO"}
                and hyperparameters.get("actor_cuda") is True
            ):
                hyperparameters.pop("actor_cuda", None)
            if isinstance(hyperparameters, dict) and agent_spec(
                stage["algorithm"]
            ).configuration.endswith(":RuleBasedAlgorithmConfig"):
                # Omitted limits retain the agent's unbounded/default behaviour;
                # JSON/YAML do not need Infinity and null must not reach float().
                for key in (
                    "deferrable_import_block_threshold_kw",
                    "deferrable_community_import_block_threshold_kw",
                ):
                    if hyperparameters.get(key, "missing") is None:
                        hyperparameters.pop(key)
            networks = stage.get("networks")
            if not isinstance(networks, dict):
                continue
            for network in networks.values():
                if not isinstance(network, dict):
                    continue
                for key in ("state_layers", "action_layers", "joint_layers", "head_layers"):
                    if network.get(key) is None:
                        network.pop(key, None)
        return payload


def validate_config(raw_config: Dict[str, Any]) -> ProjectConfig:
    """Validate a raw configuration dictionary and return the structured model."""
    if isinstance(raw_config, dict) and "algorithm" in raw_config and "pipeline" not in raw_config:
        raise ValueError(
            "Configuration uses the deprecated top-level 'algorithm' key. "
            "Migrate to a 'pipeline' list, e.g.:\n\n"
            "  pipeline:\n"
            '    - algorithm: "<name>"\n'
            "      count: 1\n"
            "      hyperparameters: { ... }\n"
            "      networks: { ... }   # if applicable\n"
            "      replay_buffer: { ... }   # if applicable\n"
            "      exploration: { ... }   # if applicable\n"
        )
    project = ProjectConfig.model_validate(resolve_profile(normalize_config(raw_config)))
    validate_capabilities(project)

    for stage in project.pipeline:
        if isinstance(stage, (TransformerPPOStageConfig, TransformerMATD3StageConfig)):
            from utils.entity_tokenizer_schema import (
                _load_default_sample,
                load_entity_tokenizer_config,
                validate_against_payload,
            )

            tokenizer_cfg = load_entity_tokenizer_config(stage.tokenizer_config_path)
            sample = _load_default_sample()
            action_names_per_building = [
                [ca.action_field for ca in tokenizer_cfg.ca_types.values()]
            ]
            validate_against_payload(tokenizer_cfg, sample, action_names_per_building)

    return project
