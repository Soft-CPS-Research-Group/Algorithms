"""Runner integration for the standalone ``TIMARL`` execution unit."""

from __future__ import annotations

import os
import random
import re
import time
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional

import numpy as np
import torch
import yaml

from algorithms.agents.base_agent import BaseAgent
from algorithms.agents.maddpg_agent import _select_torch_device
from algorithms.configuration.agents import TIMARLHyperparameters, canonical_timarl_variant
from algorithms.runtime.randomness import training_job_seed
from algorithms.ti_marl.compiler.compiler import TypedInterfaceCompiler
from algorithms.ti_marl.contracts.compatibility import CompatibilitySignature
from algorithms.ti_marl.contracts.models import LocalActionBundle, TypedTransition, canonical_value
from algorithms.ti_marl.experiments.integrated import ACTION_ARMS, PROOF_ARMS
from algorithms.ti_marl.learning.behavior_cloning import (
    TypedBehaviorCloningWarmStart,
)
from algorithms.ti_marl.learning.ev_planning import CausalEVPlanner
from algorithms.ti_marl.learning.mappo import TIMAPPO
from algorithms.ti_marl.learning.rollout import RolloutStep
from algorithms.ti_marl.learning.storage_planning import CausalStoragePlanner
from algorithms.ti_marl.operational import OperatingControl
from algorithms.ti_marl.policy.networks import (
    CentralSetCritic,
    LocalTypedCritic,
    TypedActor,
    TypedGroupCritic,
    parameter_count,
)
from algorithms.ti_marl.runtime.codec import (
    CityLearnTypedActionCodec,
    validate_reservation_action_slots,
)
from algorithms.ti_marl.runtime.commands import TypedCommandBuilder
from algorithms.ti_marl.runtime.feasibility import AnalyticLocalProjector
from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable
from algorithms.ti_marl.runtime.site_dispatch import dispatch_sites
from algorithms.ti_marl.runtime.traces import BufferedTraceWriter

if TYPE_CHECKING:
    from algorithms.comparators.rule_inputs import RuleInputs


_TIMING_TRIAL_NAME = (
    r"tm312-lab-gpu-(timing|reuse|boundary|audit|neural|tablesref|tables|tableaudit|"
    r"integratedref|integrated|actorcuda|auditproof|rolloutcuda|registrycuda|actioncuda|criticcuda|prefixcuda|actorfitcuda|groupcuda|assemblycuda|solvercuda|typedcuda)-(7220[34])"
)


def _boundary_bootstrap_trial(config, hyper):
    """Only the isolated V5 development arm changes training-time critic calls."""
    name = (config.get("metadata") or {}).get("run_name") or ""
    trial = re.fullmatch(r"tm312-lab-gpu-boundary-(7220[34])(-e[345])?", name)
    if not trial or trial[2]:
        return False
    hierarchy = hyper.get("hierarchy") or {}
    if (
        hyper.get("method_variant") != "V5-Choice-Critic"
        or hierarchy.get("training_phase") != "local"
        or hierarchy.get("signal") != "learned_per_site"
        or (config.get("training") or {}).get("steps_between_training_updates", 1) != 1
        or training_job_seed(config) != int(trial[1])
        or (config.get("job") or {}).get("profile") != "train"
    ):
        raise ValueError("Unexpected configuration for the V5 boundary bootstrap experiment")
    return True


class TypedController(BaseAgent):
    """Typed-interface control with PPO or MAPPO learning backbones."""

    supports_dynamic_topology = True
    handles_cross_topology_transitions = True
    requires_entity_observation_context = True
    requires_final_pipeline_stage = True
    _use_raw_observations = False

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        self.config = deepcopy(config)
        self.ev_initialisation_sha256 = None
        hyper = dict(config.get("algorithm", {}).get("hyperparameters", {}))
        feasibility_cfg = dict(hyper.get("feasibility", {}))
        simulator_cfg = dict(config.get("simulator") or {})
        community_market_cfg = dict(
            simulator_cfg.get("community_market") or {}
        )
        settlement_value_ratio = (
            float(
                community_market_cfg.get(
                    "local_price_ratio_to_grid_import",
                    community_market_cfg.get("intra_community_sell_ratio", 1.0),
                )
            )
            if bool(community_market_cfg.get("enabled", False))
            else 1.0
        )
        configured_v2g_value_ratio = feasibility_cfg.get(
            "ev_v2g_avoided_import_value_ratio"
        )
        effective_v2g_value_ratio = (
            settlement_value_ratio
            if configured_v2g_value_ratio is None
            else float(configured_v2g_value_ratio)
        )
        checkpoint_cfg = dict(config.get("checkpointing") or {})
        self.restore_optimizers = bool(
            checkpoint_cfg.get("restore_optimizers") is not False
        )
        self.restore_rollout = bool(
            checkpoint_cfg.get("restore_replay_buffer") is not False
        )
        backbone = dict(hyper.get("backbone", {}))
        critic_cfg = dict(hyper.get("critic", {}))
        self.backbone_name = str(backbone.get("name", "mappo")).lower()
        self.critic_kind = str(critic_cfg.get("kind", "set")).lower()
        expected_critic = {"ppo": "local", "mappo": "set"}.get(
            self.backbone_name
        )
        if expected_critic is None:
            raise ValueError("TIMARL v1 supports backbone.name in {'ppo', 'mappo'}")
        if self.critic_kind != expected_critic:
            raise ValueError(
                f"TIMARL backbone.name={self.backbone_name!r} requires "
                f"critic.kind={expected_critic!r}"
            )

        self.seed = int(config.get("training", {}).get("seed", 22))
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        cuda_usable = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
        if cuda_usable:
            torch.cuda.manual_seed_all(self.seed)
        require_cuda = bool(hyper.get("require_cuda", False))
        self.device = _select_torch_device(
            require_cuda=require_cuda,
            algorithm_name="TIMARL",
        )

        self.method_variant = canonical_timarl_variant(
            str(hyper.get("method_variant", "legacy"))
        )
        self.requires_public_service_contracts = self.method_variant != "legacy"
        compiler_class = TypedInterfaceCompiler
        if self.requires_public_service_contracts:
            from algorithms.comparators.operating_compiler import ComparatorCompiler

            compiler_class = ComparatorCompiler
        table_trial = re.fullmatch(
            r"tm312-lab-gpu-(tablesref|tables|tableaudit)-(7220[34])",
            (config.get("metadata") or {}).get("run_name") or "",
        )
        if table_trial:
            if (
                self.method_variant != "V5-Choice-Critic"
                or training_job_seed(config) != int(table_trial[2])
                or (config.get("job") or {}).get("profile") != "train"
            ):
                raise ValueError("Unexpected configuration for the direct observation experiment")
            if table_trial[1] == "tables":
                from algorithms.ti_marl.experiments.direct_observations import DirectObservations

                compiler_class = DirectObservations
        from algorithms.ti_marl.experiments.integrated import (
            FAST_ARMS,
            optimized_training,
            training_arm,
        )

        self._optimized_execution = optimized_training(config, hyper)
        self._integrated_arm = (
            "typedcuda" if self._optimized_execution else training_arm(config, hyper)
        )
        self._integrated_fast = self._integrated_arm in FAST_ARMS
        if self._integrated_fast:
            from algorithms.ti_marl.experiments.observation_fields import DirectFieldCompiler

            compiler_class = DirectFieldCompiler
        self.compiler = compiler_class(
            contract_version=str(hyper.get("contract_version", "ti_marl_v1")),
            typed_interfaces_dir=str(hyper.get("typed_interfaces_dir", "")),
            interface_polling=bool(hyper.get("interface_polling", False)),
            simulator_bindings_path=hyper.get("simulator_bindings_path"),
        )
        if bool(hyper.get("require_declared_electrical_service", False)):
            self._require_declared_electrical_service()
        self.allow_checkpoint_compiler_migration = bool(
            hyper.get("allow_checkpoint_compiler_migration", False)
        )
        credit_assignments = {
            "V1-Independent": "site_return",
            "V2-Site-Return": "site_return",
            "V3-Site-Critic": "site_critic",
            "V4-Choice-Return": "choice_return",
            "V5-Choice-Critic": "prefix",
        }
        if self.method_variant != "legacy" and self.method_variant not in credit_assignments:
            raise ValueError(f"Unknown TI-MARL method variant {self.method_variant!r}")
        self.thesis_method = self.method_variant != "legacy"
        self.evaluation_order_seed = int(hyper.get("evaluation_order_seed", 0))
        self._comparison_settings: dict[str, Any] = {}
        self._charger_only_rule: RuleInputs | None = None
        if (
            hyper.get("fixed_allocation_modes") is not None
            or hyper.get("charger_only_local_rule") is not None
        ):
            comparison = TIMARLHyperparameters.model_validate(hyper)
            self._comparison_settings = comparison.model_dump(
                include={"fixed_allocation_modes", "charger_only_local_rule"}, exclude_none=True
            )
            from algorithms.ti_marl.runtime.charging_view import PANEL_OBSERVATION_SCHEMA

            self._comparison_settings["comparison_observation_schema"] = PANEL_OBSERVATION_SCHEMA
        if self.thesis_method:
            from algorithms.ti_marl.learning.prefix_ppo import PrefixPPO
            from algorithms.ti_marl.policy.joint import JointActor, PrefixCritic

            # The runner can only resume between episodes. A saved partial
            # on-policy trajectory never belongs to the new environment.
            self.restore_rollout = False
            if checkpoint_cfg.get("resume_training") and checkpoint_cfg.get("resume_mode", "weights") == "weights":
                if checkpoint_cfg.get("restore_replay_buffer") is True:
                    raise ValueError("TI-MARL weights resume requires an empty trajectory buffer")
                self.restore_optimizers = checkpoint_cfg.get("restore_optimizers") is True
            if (hyper.get("behavior_cloning") or {}).get("enabled", False):
                raise ValueError("TI-MARL thesis variants require on-policy collection")
            if hyper.get("policy_anchor_reset_on_resume", False):
                raise ValueError("TI-MARL thesis variants do not use a policy anchor")
        actor_cfg = dict(hyper.get("actor", {}))
        d_model = int(actor_cfg.get("d_model", 128))
        relation_layers = int(actor_cfg.get("relation_layers", 2))
        self.actor_group_context_kind = (
            "action_conditioned" if self.thesis_method else str(actor_cfg.get("group_context_kind", "local"))
        )
        self.policy_credit_assignment = str(
            hyper.get("policy_credit_assignment", "joint_agent")
        )
        self.policy_anchor_reset_on_resume = bool(
            hyper.get("policy_anchor_reset_on_resume", False)
        )
        actor_class = JointActor if self.thesis_method else TypedActor
        self.actor_readout = actor_cfg.get("readout", "standard")
        if self.actor_readout in {"household", "household_start"}:
            from algorithms.ti_marl.policy.household import HouseholdActor

            if self.method_variant != "V5-Choice-Critic":
                raise ValueError("The household readout requires V5-Choice-Critic")
            actor_class = HouseholdActor
        self.actor_constructor = dict(
            d_model=d_model,
            attention_heads=int(actor_cfg.get("attention_heads", 4)),
            **({"variant": self.method_variant, "operating_bounds": True} if self.thesis_method else {}),
            relation_layers=relation_layers,
            group_context_kind=self.actor_group_context_kind,
            deterministic_mode_strategy=str(
                actor_cfg.get("deterministic_mode_strategy", "argmax")
            ),
            deterministic_mode_strategy_by_group_type=dict(
                actor_cfg.get("deterministic_mode_strategy_by_group_type", {})
            ),
            deterministic_expected_signed_gain_by_group_type=dict(
                actor_cfg.get(
                    "deterministic_expected_signed_gain_by_group_type", {}
                )
            ),
            deterministic_expected_signed_deadband_by_group_type=dict(
                actor_cfg.get(
                    "deterministic_expected_signed_deadband_by_group_type", {}
                )
            ),
            deterministic_non_idle_logit_margin_by_group_type=dict(
                actor_cfg.get(
                    "deterministic_non_idle_logit_margin_by_group_type", {}
                )
            ),
        )
        for option in (
            "stationary_export_solar_gain", "stationary_solar_peak", "ev_phase_headroom_ratio",
            "ev_tariff_delay_gain", "ev_tariff_buffer_quarters", "ev_minimum_charge_gain",
            "stationary_export_feedback", "stationary_no_pv_idle_bias", "stationary_community_surplus",
            "shared_ev_charge_margin",
        ):
            if actor_cfg.get(option):
                self.actor_constructor[option] = actor_cfg[option]
        if actor_cfg.get("stationary_outlook", "complete") != "complete":
            self.actor_constructor["stationary_outlook"] = actor_cfg["stationary_outlook"]
        self.actor = actor_class(self.compiler.type_registry, **self.actor_constructor).to(self.device)
        neural_trial = re.fullmatch(
            r"tm312-lab-gpu-neural-(7220[34])",
            (config.get("metadata") or {}).get("run_name") or "",
        )
        if neural_trial:
            if (
                self.method_variant != "V5-Choice-Critic"
                or self.actor_readout != "standard"
                or training_job_seed(config) != int(neural_trial[1])
                or (config.get("job") or {}).get("profile") != "train"
            ):
                raise ValueError("Unexpected configuration for the V5 neural replay experiment")
            self.actor.skip_unused_replay_prefixes = True
        rolling = hyper.get("rolling_service_reserve")
        if rolling is None:
            rolling = self.actor_readout == "household_start"
        if self.actor_readout in {"household", "household_start"}:
            self.actor.use_partial_ev_outlook = rolling or hyper.get("use_partial_ev_outlook", False)
        if self.actor_readout == "household_start":
            self.actor.observe_programme_start_solar = True
        critic_class = (
            CentralSetCritic if self.critic_kind == "set" else LocalTypedCritic
        )
        if self.thesis_method:
            self.actor.rolling_service_reserve = rolling
            self.actor.reserve_programmes_in_certified_window = rolling or hyper.get(
                "reserve_programmes_in_certified_window", False
            )
            self.actor.tolerance_soc = float(feasibility_cfg.get("ev_service_tolerance_ratio", 0.05))
            self.actor.departure_margin_seconds = float(hyper.get("departure_margin_seconds", 0.0))
            self.actor.reservation_failure = hyper.get("reservation_failure", "no_action")
            self.actor.fixed_allocation_modes = self._comparison_settings.get(
                "fixed_allocation_modes"
            )
            self.actor.charger_only = "charger_only_local_rule" in self._comparison_settings
            critic_class = PrefixCritic
            self.policy_credit_assignment = credit_assignments[self.method_variant]
        self.critic = critic_class(
            self.compiler.type_registry,
            d_model=d_model,
            relation_layers=relation_layers,
            **(
                {"centralised": self.critic_kind == "set", "operating_bounds": True}
                if self.thesis_method else {}
            ),
        ).to(self.device)
        if self.thesis_method:
            self.critic.fixed_allocation = "fixed_allocation_modes" in self._comparison_settings
            self.critic.charger_only = self.actor.charger_only
        self.group_critic = (
            TypedGroupCritic(
                self.compiler.type_registry,
                d_model=d_model,
                relation_layers=relation_layers,
                centralized=self.critic_kind == "set",
            ).to(self.device)
            if self.policy_credit_assignment == "typed_group"
            else None
        )
        self._parameter_count = self._current_parameter_count()
        ev_planning_cfg = dict(hyper.get("ev_planning", {}))
        ev_planning_auxiliary_coeff = float(
            ev_planning_cfg.get("auxiliary_coeff", 0.0)
        )
        configured_planner_v2g_value_ratio = ev_planning_cfg.get(
            "v2g_avoided_import_value_ratio"
        )
        planner_v2g_value_ratio = (
            effective_v2g_value_ratio
            if configured_planner_v2g_value_ratio is None
            else float(configured_planner_v2g_value_ratio)
        )
        ev_planner = (
            CausalEVPlanner(
                charge_fraction=float(
                    ev_planning_cfg.get("charge_fraction", 0.95)
                ),
                discharge_fraction=float(
                    ev_planning_cfg.get("discharge_fraction", 0.50)
                ),
                service_tolerance_ratio=float(
                    ev_planning_cfg.get("service_tolerance_ratio", 0.05)
                ),
                v2g_service_margin_ratio=float(
                    ev_planning_cfg.get("v2g_service_margin_ratio", 0.05)
                ),
                price_tie_tolerance=float(
                    ev_planning_cfg.get("price_tie_tolerance", 1.0e-6)
                ),
                urgency_duty_ratio=float(
                    ev_planning_cfg.get("urgency_duty_ratio", 0.85)
                ),
                minimum_price_spread=float(
                    ev_planning_cfg.get("minimum_price_spread", 0.0)
                ),
                minimum_v2g_price_spread=float(
                    ev_planning_cfg.get("minimum_v2g_price_spread", 0.01)
                ),
                minimum_v2g_departure_hours=float(
                    ev_planning_cfg.get("minimum_v2g_departure_hours", 1.0)
                ),
                v2g_avoided_import_value_ratio=planner_v2g_value_ratio,
                v2g_minimum_profit_margin_eur_per_kwh=float(
                    ev_planning_cfg.get(
                        "v2g_minimum_profit_margin_eur_per_kwh",
                        feasibility_cfg.get(
                            "ev_v2g_minimum_profit_margin_eur_per_kwh",
                            0.01,
                        ),
                    )
                ),
                v2g_degradation_cost_eur_per_kwh=float(
                    ev_planning_cfg.get(
                        "v2g_degradation_cost_eur_per_kwh",
                        feasibility_cfg.get(
                            "ev_v2g_degradation_cost_eur_per_kwh",
                            0.0,
                        ),
                    )
                ),
                opportunity_value_kind=str(
                    ev_planning_cfg.get("opportunity_value_kind", "tariff")
                ),
            )
            if ev_planning_auxiliary_coeff > 0.0
            else None
        )
        storage_planning_cfg = dict(hyper.get("storage_planning", {}))
        storage_planning_auxiliary_coeff = float(
            storage_planning_cfg.get("auxiliary_coeff", 0.0)
        )
        storage_planner = (
            CausalStoragePlanner(
                charge_fraction=float(
                    storage_planning_cfg.get("charge_fraction", 0.55)
                ),
                discharge_fraction=float(
                    storage_planning_cfg.get("discharge_fraction", 0.45)
                ),
                minimum_soc_ratio=float(
                    storage_planning_cfg.get("minimum_soc_ratio", 0.20)
                ),
                maximum_soc_ratio=float(
                    storage_planning_cfg.get("maximum_soc_ratio", 0.90)
                ),
                price_tie_tolerance=float(
                    storage_planning_cfg.get("price_tie_tolerance", 1.0e-6)
                ),
                minimum_price_spread=float(
                    storage_planning_cfg.get("minimum_price_spread", 0.01)
                ),
                pv_surplus_threshold_kw=float(
                    storage_planning_cfg.get("pv_surplus_threshold_kw", 0.25)
                ),
                import_threshold_kw=float(
                    storage_planning_cfg.get("import_threshold_kw", 0.25)
                ),
                price_regime_kind=str(
                    storage_planning_cfg.get(
                        "price_regime_kind",
                        "strict_extrema",
                    )
                ),
                forecast_mean_margin_fraction=float(
                    storage_planning_cfg.get(
                        "forecast_mean_margin_fraction",
                        0.20,
                    )
                ),
                forecast_edge_margin_fraction=float(
                    storage_planning_cfg.get(
                        "forecast_edge_margin_fraction",
                        0.10,
                    )
                ),
                forecast_spread_floor_ratio=float(
                    storage_planning_cfg.get(
                        "forecast_spread_floor_ratio",
                        0.05,
                    )
                ),
                scale_price_fraction_by_opportunity=bool(
                    storage_planning_cfg.get(
                        "scale_price_fraction_by_opportunity",
                        False,
                    )
                ),
                minimum_price_fraction_scale=float(
                    storage_planning_cfg.get(
                        "minimum_price_fraction_scale",
                        0.50,
                    )
                ),
            )
            if storage_planning_auxiliary_coeff > 0.0
            else None
        )
        self.learner = PrefixPPO(self.actor, self.critic, hyper) if self.thesis_method else TIMAPPO(
            self.actor,
            self.critic,
            group_critic=self.group_critic,
            learning_rate=float(hyper.get("learning_rate", 3.0e-4)),
            gamma=float(hyper.get("gamma", 0.99)),
            gae_lambda=float(hyper.get("gae_lambda", 0.95)),
            discount_timebase_seconds=(
                None
                if hyper.get("discount_timebase_seconds") is None
                else float(hyper["discount_timebase_seconds"])
            ),
            clip_eps=float(hyper.get("clip_eps", 0.2)),
            ppo_epochs=int(hyper.get("ppo_epochs", 4)),
            entropy_coeff=float(hyper.get("entropy_coeff", 0.01)),
            entropy_coeff_by_group_type=dict(
                hyper.get("entropy_coeff_by_group_type", {})
            ),
            advantage_normalization=str(
                hyper.get("advantage_normalization", "global")
            ),
            policy_credit_assignment=self.policy_credit_assignment,
            ppo_policy_group_types=hyper.get("ppo_policy_group_types"),
            actor_update_scope=str(hyper.get("actor_update_scope", "all")),
            actor_update_group_types=hyper.get("actor_update_group_types"),
            policy_anchor_coeff=float(hyper.get("policy_anchor_coeff", 0.0)),
            policy_anchor_coeff_by_group_type=dict(
                hyper.get("policy_anchor_coeff_by_group_type", {})
            ),
            exclude_intervened_actions_from_policy_loss=bool(
                hyper.get(
                    "exclude_intervened_actions_from_policy_loss",
                    False,
                )
            ),
            intervention_distillation_coeff=float(
                hyper.get("intervention_distillation_coeff", 0.0)
            ),
            ev_planner=ev_planner,
            ev_planning_auxiliary_coeff=ev_planning_auxiliary_coeff,
            ev_planning_balance_targets=bool(
                ev_planning_cfg.get("balance_targets", True)
            ),
            ev_planning_fraction_coeff=float(
                ev_planning_cfg.get("fraction_coeff", 0.25)
            ),
            ev_planning_replay_capacity_per_reason=int(
                ev_planning_cfg.get("replay_capacity_per_reason", 16)
            ),
            ev_planning_replay_samples_per_reason=int(
                ev_planning_cfg.get("replay_samples_per_reason", 8)
            ),
            storage_planner=storage_planner,
            storage_planning_auxiliary_coeff=(
                storage_planning_auxiliary_coeff
            ),
            storage_planning_balance_targets=bool(
                storage_planning_cfg.get("balance_targets", True)
            ),
            storage_planning_fraction_coeff=float(
                storage_planning_cfg.get("fraction_coeff", 0.25)
            ),
            storage_planning_replay_capacity_per_reason=int(
                storage_planning_cfg.get("replay_capacity_per_reason", 16)
            ),
            storage_planning_replay_samples_per_reason=int(
                storage_planning_cfg.get("replay_samples_per_reason", 8)
            ),
            value_coeff=float(hyper.get("value_coeff", 0.5)),
            max_grad_norm=float(hyper.get("max_grad_norm", 0.5)),
            target_kl=(None if hyper.get("target_kl", 0.03) is None else float(hyper.get("target_kl", 0.03))),
            rollout_steps=int(hyper.get("rollout_steps", 256)),
            normalize_value_targets=bool(hyper.get("normalize_value_targets", True)),
            value_target_scale_floor=float(
                hyper.get("value_target_scale_floor", 1.0)
            ),
            critic_loss=str(hyper.get("critic_loss", "huber")),
        )
        if self._integrated_arm:
            from algorithms.ti_marl.experiments.integrated import configure

            configure(self)
        bc_cfg = hyper.get("behavior_cloning")
        self.behavior_cloning = None
        self._bc_teacher = None
        self._bc_teacher_spec: Mapping[str, Any] = {}
        self._training_progress_callback: Optional[
            Callable[[Mapping[str, Any]], None]
        ] = None
        if isinstance(bc_cfg, Mapping) and bool(bc_cfg.get("enabled", True)):
            teacher = dict(bc_cfg.get("teacher") or {})
            if str(teacher.get("policy", "RBCSmartPolicy")) != "RBCSmartPolicy":
                raise ValueError(
                    "TIMARL behavior_cloning.teacher.policy must be 'RBCSmartPolicy'"
                )
            self.behavior_cloning = TypedBehaviorCloningWarmStart(
                demonstration_episodes=int(bc_cfg.get("demonstration_episodes", 1)),
                max_samples=int(bc_cfg.get("max_samples", 4096)),
                pretraining_epochs=int(bc_cfg.get("pretraining_epochs", 4)),
                batch_size=int(bc_cfg.get("batch_size", 64)),
                learning_rate=float(bc_cfg.get("learning_rate", 3.0e-4)),
                balance_action_modes=bool(
                    bc_cfg.get("balance_action_modes", True)
                ),
                mode_balance_exponent=float(
                    bc_cfg.get("mode_balance_exponent", 0.5)
                ),
                max_mode_weight=float(bc_cfg.get("max_mode_weight", 4.0)),
                seed=self.seed,
                balanced_loss_kind=str(
                    bc_cfg.get("balanced_loss_kind", "weighted")
                ),
                calibration_epochs=int(bc_cfg.get("calibration_epochs", 0)),
                calibration_learning_rate=(
                    None
                    if bc_cfg.get("calibration_learning_rate") is None
                    else float(bc_cfg["calibration_learning_rate"])
                ),
            )
            self._bc_teacher_spec = teacher
        self.requires_raw_observation_context = (
            self.behavior_cloning is not None or "charger_only_local_rule" in self._comparison_settings
        )
        self.projector = AnalyticLocalProjector(
            enforce_ev_service=bool(feasibility_cfg.get("enforce_ev_service", True)),
            ev_service_margin_ratio=float(
                feasibility_cfg.get("ev_service_margin_ratio", 0.05)
            ),
            ev_service_strategy=str(
                feasibility_cfg.get("ev_service_strategy", "average")
            ),
            ev_service_tolerance_ratio=float(
                feasibility_cfg.get("ev_service_tolerance_ratio", 0.05)
            ),
            ev_service_jit_buffer_seconds=float(
                feasibility_cfg.get("ev_service_jit_buffer_seconds", 0.0)
            ),
            ev_service_jit_minimum_average_fraction=float(
                feasibility_cfg.get(
                    "ev_service_jit_minimum_average_fraction",
                    0.0,
                )
            ),
            protect_ev_service_target=bool(
                feasibility_cfg.get("protect_ev_service_target", False)
            ),
            enforce_ev_discharge_reserve=bool(
                feasibility_cfg.get("enforce_ev_discharge_reserve", True)
            ),
            ev_v2g_reserve_margin_ratio=float(
                feasibility_cfg.get("ev_v2g_reserve_margin_ratio", 0.0)
            ),
            enforce_ev_economic_guard=bool(
                feasibility_cfg.get("enforce_ev_economic_guard", True)
            ),
            ev_v2g_avoided_import_value_ratio=float(
                effective_v2g_value_ratio
            ),
            ev_v2g_minimum_profit_margin_eur_per_kwh=float(
                feasibility_cfg.get(
                    "ev_v2g_minimum_profit_margin_eur_per_kwh",
                    0.01,
                )
            ),
            ev_v2g_degradation_cost_eur_per_kwh=float(
                feasibility_cfg.get(
                    "ev_v2g_degradation_cost_eur_per_kwh",
                    0.0,
                )
            ),
            ev_v2g_require_local_demand=bool(
                feasibility_cfg.get("ev_v2g_require_local_demand", True)
            ),
            headroom_reserve_kw=float(
                feasibility_cfg.get("headroom_reserve_kw", 0.0)
            ),
            deferrable_service_margin_seconds=float(
                feasibility_cfg.get("deferrable_service_margin_seconds", 0.0)
            ),
        )
        self.codec = CityLearnTypedActionCodec()
        self.command_builder = TypedCommandBuilder()

        trace_cfg = dict(hyper.get("trace", {}))
        job_dir = config.get("runtime", {}).get("job_dir")
        trace_dir = None if not job_dir else Path(job_dir) / "results" / "ti_marl_trace"
        self.trace_writer = BufferedTraceWriter(
            trace_dir,
            chunk_size=int(trace_cfg.get("chunk_size", 256)),
            snapshot_interval=int(trace_cfg.get("snapshot_interval", 256)),
            enabled=bool(trace_cfg.get("enabled", True)),
        )
        self.requires_deterministic_transition_observation = bool(
            self.trace_writer.enabled
        )

        self._current_snapshot = None
        self._decision_deadline = None
        self._next_snapshot = None
        self._transition_info: Mapping[str, Any] = {}
        self._pending: Optional[Dict[str, Any]] = None
        self._building_names: tuple[str, ...] = ()
        self._latest_training_metrics: Dict[str, float] = {}
        self._latest_diagnostics: Dict[str, float] = {}
        self._latest_raw_observations: Optional[List[np.ndarray]] = None
        self._episode_raw_modes: Counter[tuple[str, str]] = Counter()
        self._episode_final_modes: Counter[tuple[str, str]] = Counter()
        self._episode_raw_fraction_sums: Counter[tuple[str, str]] = Counter()
        self._episode_final_fraction_sums: Counter[tuple[str, str]] = Counter()
        self._episode_ev_control: Counter[str] = Counter()
        self._current_episode = 0
        self._current_episode_is_training = False
        self._boundary_bootstrap = (
            self._integrated_fast or _boundary_bootstrap_trial(config, hyper)
        )

    def _require_declared_electrical_service(self) -> None:
        """Fail before training when controllable members lack grid contracts.

        The deployment-safe default for unknown headroom is zero.  That is the
        correct runtime fallback, but it can make a long training campaign look
        healthy while silently suppressing every flexible action.  Campaigns
        that expect active control can opt into this structural preflight.
        """

        missing: dict[str, tuple[str, ...]] = {}
        for agent_id in self.compiler.interface_registry.agent_ids:
            interface = self.compiler.interface_registry.for_agent(agent_id)
            modes = {
                action.mode
                for actuator in interface.actuators
                for action in actuator.actions
            }
            required = set()
            if any(
                mode.startswith("CHARGE_") or mode == "START"
                for mode in modes
            ):
                required.add("grid_import")
            absent = tuple(
                sorted(
                    key
                    for key in required
                    if not self._has_positive_constraint_limit(
                        interface.constraints.get(key)
                    )
                )
            )
            if absent:
                missing[agent_id] = absent
        if missing:
            rendered = ", ".join(
                f"{agent_id} ({'/'.join(keys)})"
                for agent_id, keys in sorted(missing.items())
            )
            raise ValueError(
                "TI-MARL requires explicit electrical-service constraints for "
                f"this campaign; missing: {rendered}"
            )

    @staticmethod
    def _has_positive_constraint_limit(raw: Any) -> bool:
        if not isinstance(raw, Mapping):
            return False
        value = raw.get("max")
        return (
            isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(float(value))
            and float(value) > 0.0
        )

    def _current_parameter_count(self) -> int:
        return (
            parameter_count(self.actor)
            + parameter_count(self.critic)
            + (
                0
                if self.group_critic is None
                else parameter_count(self.group_critic)
            )
        )

    def attach_environment(
        self,
        *,
        observation_names: List[List[str]],
        action_names: List[List[str]],
        action_space: List[Any],
        observation_space: List[Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        metadata = dict(metadata or {})
        if self.thesis_method:
            validate_reservation_action_slots(action_names)
        if metadata.get("interface") != "entity":
            raise ValueError("TIMARL requires simulator.interface='entity'")
        topology_mode = str(metadata.get("topology_mode", "static"))
        if topology_mode not in {"static", "dynamic"}:
            raise ValueError(f"Unsupported TIMARL topology mode: {topology_mode}")
        entity_specs = metadata.get("entity_specs")
        if not isinstance(entity_specs, Mapping):
            raise ValueError("TIMARL attach_environment requires entity_specs")
        self.compiler.attach_entity_specs(
            entity_specs,
            seconds_per_time_step=float(metadata.get("seconds_per_time_step", 1.0)),
        )
        self.projector.set_seconds_per_time_step(
            float(metadata.get("seconds_per_time_step", 1.0))
        )
        self.learner.set_seconds_per_time_step(
            float(metadata.get("seconds_per_time_step", 1.0))
        )
        building_names = metadata.get("building_names") or entity_specs.get("tables", {}).get("building", {}).get("ids", [])
        self._building_names = tuple(str(item) for item in building_names)
        self.codec.attach(
            building_names=self._building_names,
            action_names=action_names,
            action_space=action_space,
        )
        if "fixed_allocation_modes" in self._comparison_settings and (
            len(self._building_names) != 1
            or float(metadata["seconds_per_time_step"]) != 900.0
            or topology_mode != "static"
        ):
            raise ValueError("Fixed allocation requires one static site with 15-minute decisions")
        if "charger_only_local_rule" in self._comparison_settings:
            from algorithms.comparators.rule_inputs import ChargerRule, RuleInputs

            if float(metadata["seconds_per_time_step"]) != 900.0:
                raise ValueError("The charger-only comparison requires 15-minute decisions")
            if self._charger_only_rule is None:
                rule = ChargerRule(
                    {
                        **self.config,
                        "algorithm": {
                            "name": "RBCSmartLocalPolicy",
                            "hyperparameters": self._comparison_settings["charger_only_local_rule"],
                        },
                    }
                )
                rule_inputs = RuleInputs(rule)
            else:
                rule_inputs = deepcopy(self._charger_only_rule)
            rule_inputs.attach(
                observation_names=observation_names,
                action_names=action_names,
                action_space=action_space,
                observation_space=observation_space,
                metadata={**metadata, "building_names": self._building_names},
            )
            self._charger_only_rule = rule_inputs
        if self.behavior_cloning is not None:
            from algorithms.agents.baseline_policies import RBCSmartPolicy

            teacher_config = deepcopy(self.config)
            teacher_config["algorithm"] = {
                "name": "RBCSmartPolicy",
                "hyperparameters": deepcopy(
                    dict(self._bc_teacher_spec.get("hyperparameters") or {})
                ),
            }
            self._bc_teacher = RBCSmartPolicy(teacher_config)
            self._bc_teacher.attach_environment(
                observation_names=observation_names,
                action_names=action_names,
                action_space=action_space,
                observation_space=observation_space,
                metadata=metadata,
            )
        if self._current_parameter_count() != self._parameter_count:
            raise AssertionError("TIMARL parameter count changed during topology attachment")

    def snapshot_topology_state(self) -> Mapping[str, Any]:
        return {
            "compiler": self.compiler.snapshot_state(),
            "building_names": self._building_names,
            "codec": deepcopy(self.codec.__dict__),
            "current_snapshot": self._current_snapshot,
            "next_snapshot": self._next_snapshot,
            "charger_only_rule": self._charger_only_rule,
        }

    def restore_topology_state(self, snapshot: Mapping[str, Any]) -> None:
        if self._integrated_arm in ACTION_ARMS:
            self.actor.release_decision_graphs()
        self.compiler.restore_state(snapshot["compiler"])
        self._building_names = tuple(snapshot["building_names"])
        self.codec.__dict__.clear()
        self.codec.__dict__.update(deepcopy(snapshot["codec"]))
        self._current_snapshot = snapshot.get("current_snapshot")
        self._next_snapshot = snapshot.get("next_snapshot")
        self._charger_only_rule = snapshot.get("charger_only_rule")

    def set_entity_observation_context(
        self,
        *,
        observation_payload: Mapping[str, Any],
        info: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if self.requires_public_service_contracts:
            self.compiler.episode_start_time_step = (info or {}).get("episode_start_time_step", 0)
        if self.thesis_method:
            self._decision_deadline = time.monotonic() + 10.0
        meta = observation_payload.get("meta", {})
        if not (
            self._current_snapshot is not None
            and self._current_snapshot.time_step == int(meta.get("time_step", -1))
            and self._current_snapshot.topology_version
            == int(meta.get("topology_version", -1))
        ):
            started = time.perf_counter()
            self._current_snapshot = self.compiler.compile(observation_payload)
            self._latest_diagnostics["TI_MARL/health_derivation_ms"] = (
                time.perf_counter() - started
            ) * 1000.0
        self._next_snapshot = None

    def set_observation_context(
        self,
        *,
        raw_observations: Optional[List[np.ndarray]] = None,
        encoded_observations: Optional[List[np.ndarray]] = None,
    ) -> None:
        """Retain physical readings for the optional rule-based controllers."""

        del encoded_observations
        self._latest_raw_observations = (
            [np.asarray(item, dtype=np.float64) for item in raw_observations]
            if raw_observations is not None
            else None
        )

    def set_entity_transition_context(
        self,
        *,
        observation_payload: Mapping[str, Any],
        next_observation_payload: Mapping[str, Any],
        info: Optional[Mapping[str, Any]] = None,
    ) -> None:
        del observation_payload
        if self._current_snapshot is None:
            raise RuntimeError("TIMARL transition context arrived before observation context")
        started = time.perf_counter()
        self._next_snapshot = self.compiler.compile(next_observation_payload)
        self._latest_diagnostics["TI_MARL/health_derivation_ms"] = (
            time.perf_counter() - started
        ) * 1000.0
        self._transition_info = dict(info or {})

    def _charging_rule_output(self, targets):
        if self._latest_raw_observations is None:
            raise RuntimeError("The charger-only comparison requires raw observation context")
        rule = self._charger_only_rule
        rule.rule.charging = targets
        return rule.typed_dispatch(
            self._current_snapshot, self._latest_raw_observations, self.codec, self.actor.group_modes
        )

    def _combine_charging_dispatch(self, evaluation, rule_without_charging, ev_groups, deadline):
        """Use the same EV-first Local RBC dispatch as the graph comparator."""
        snapshot = self._current_snapshot
        commands = self.codec.encode(snapshot, evaluation.executed)
        targets = {
            (site, slot): value / max(1.0, high)
            for site, names, row, (_, highs) in zip(
                self.codec.building_names, self.codec.action_names, commands, self.codec.action_bounds,
                strict=True,
            )
            for slot, value, high in zip(names, row, highs, strict=True)
            if slot.startswith("electric_vehicle_storage_")
        }
        if not any(targets.values()):
            return
        actual = {bundle.agent_id: bundle for bundle in self._charging_rule_output(targets)}
        proposals = {bundle.agent_id: bundle for bundle in evaluation.executed}

        def verify(site):
            proposal = proposals[site]
            if evaluation.traces[site].unresolved:
                return proposal
            chosen = actual[site]
            prior = evaluation.diagnostics[site]
            expected = {d.group_id: (d.mode, d.fraction) for d in proposal.decisions}
            changed = any(
                d.mode != expected[d.group_id][0] or abs(d.fraction - expected[d.group_id][1]) > 1e-8
                for d in chosen.decisions
            )
            if not changed and time.monotonic() <= deadline:
                return proposal
            started = time.monotonic()
            spent = prior["construction_seconds"]
            budget = min(5.0 - spent, deadline - started)
            try:
                if budget <= 0.0:
                    raise ReservationUnavailable("No decision time left to verify Local RBC response")
                rule_decisions = {d.group_id: d for d in chosen.decisions if d.group_id not in ev_groups}
                verified = self.actor.verify_charging_dispatch(
                    snapshot, chosen, rule_decisions, prior, budget
                )
                if time.monotonic() > min(started + budget, deadline):
                    raise ReservationUnavailable("Local RBC verification exceeded its deadline")
                prior.update(verified)
            except ReservationUnavailable as error:
                evaluation.traces[site] = replace(evaluation.traces[site], choices=(), unresolved=True)
                prior.update(no_action=True, verified=False, status="unresolved", reason=str(error))
                chosen = LocalActionBundle(site, tuple(rule_without_charging[site].values()))
            prior["construction_seconds"] = spent + time.monotonic() - started
            prior["site_budget_reached"] = prior["construction_seconds"] >= 5.0
            return chosen

        evaluation.executed = tuple(dispatch_sites(proposals, verify))

    def predict(
        self,
        observations: List[np.ndarray],
        deterministic: bool | None = None,
        *,
        context: Any = None,
    ) -> List[List[float]]:
        del observations, context
        if self._current_snapshot is None:
            raise RuntimeError("TIMARL predict requires set_entity_observation_context")
        if self._in_demonstration_phase():
            if self._bc_teacher is None or self._latest_raw_observations is None:
                raise RuntimeError(
                    "TIMARL behavior cloning requires an attached SMART teacher "
                    "and raw physical observation context"
                )
            self._pending = None
            return self._bc_teacher.predict(
                self._latest_raw_observations,
                deterministic=True,
            )
        self.actor.eval()
        self.critic.eval()
        if self.group_critic is not None:
            self.group_critic.eval()
        actor_options = {}
        if self._integrated_arm in PROOF_ARMS and not deterministic:
            actor_options["audit_witnesses"] = {}
        if self.thesis_method:
            actor_options["decision_deadline"] = self._decision_deadline
        if self._charger_only_rule is not None:
            ev_groups = {
                group.group_id for group in self._current_snapshot.action_groups
                if group.group_type == "ev_session"
            }
            rule_without_charging = {
                bundle.agent_id: {
                    d.group_id: d for d in bundle.decisions if d.group_id not in ev_groups
                }
                for bundle in self._charging_rule_output({})
            }
            actor_options.update(
                decision_deadline=self._decision_deadline or time.monotonic() + 10.0,
                rule_decisions=rule_without_charging,
            )
        with torch.no_grad():
            evaluation = self.actor(
                self._current_snapshot,
                deterministic=bool(deterministic),
                **actor_options,
            )
            if self._charger_only_rule is not None:
                self._combine_charging_dispatch(
                    evaluation, rule_without_charging, ev_groups, actor_options["decision_deadline"]
                )
            values = {} if self.thesis_method else self.critic(self._current_snapshot)
            group_values = (
                {}
                if self.group_critic is None
                else self.group_critic(self._current_snapshot)
            )
        raw_bundles = evaluation.bundles
        if self.thesis_method:
            final_bundles = evaluation.executed
        else:
            final_bundles = self.projector.project(self._current_snapshot, raw_bundles)
            self.projector.assert_feasible(self._current_snapshot, final_bundles)
        if self._integrated_arm in ACTION_ARMS:
            from algorithms.ti_marl.experiments.snapshot_json import prepare_snapshot

            prepare_snapshot(self._current_snapshot)
        typed_commands = self.command_builder.build(
            self._current_snapshot,
            final_bundles,
        )
        commands = self.codec.encode_typed(self._current_snapshot, typed_commands)
        intervention_count = sum(len(bundle.interventions) for bundle in final_bundles)
        intervention_magnitude = sum(
            float(item.get("magnitude", 0.0))
            for bundle in final_bundles
            for item in bundle.interventions
        )
        total_groups = max(sum(len(bundle.decisions) for bundle in raw_bundles), 1)
        active_durations = [
            float(item.active_duration_seconds)
            for item in self._current_snapshot.fault_evidence
            if item.fault_mode is not None
        ]
        recovery_pending = [
            float(item.recovery_pending_seconds)
            for item in self._current_snapshot.health
            if item.recovery_pending_seconds > 0
        ]
        self._latest_diagnostics = {
            **self._latest_diagnostics,
            **self._action_mode_diagnostics(raw_bundles, final_bundles),
            **self._ev_actor_control_diagnostics(
                self._current_snapshot,
                raw_bundles,
                final_bundles,
            ),
            "TI_MARL/agents": float(len(self._current_snapshot.agent_ids)),
            "TI_MARL/registered_agents": float(
                len(self._current_snapshot.registered_agent_ids)
            ),
            "TI_MARL/groups": float(sum(len(self._current_snapshot.groups_for(agent)) for agent in self._current_snapshot.agent_ids)),
            "TI_MARL/ports": float(
                sum(len(group.ports) for group in self._current_snapshot.action_groups)
            ),
            "TI_MARL/invalid_port_rate": self._invalid_port_rate(self._current_snapshot),
            "TI_MARL/intervention_rate": float(intervention_count) / float(total_groups),
            "TI_MARL/raw_final_infeasibility": float(intervention_count) / float(total_groups),
            "TI_MARL/intervention_magnitude": float(intervention_magnitude),
            "TI_MARL/fallback_rate": float(
                sum(item.get("reason") == "invalid_port_fallback" for bundle in final_bundles for item in bundle.interventions)
            ) / float(total_groups),
            "TI_MARL/parameter_count": float(self._parameter_count),
            "TI_MARL/effective_gamma": float(self.learner.gamma),
            "TI_MARL/effective_gae_lambda": float(self.learner.gae_lambda),
            "TI_MARL/structure_recompilations": float(
                self.compiler.structure_recompilations
            ),
            "TI_MARL/binding_errors": float(
                sum(
                    bool(part.validity_reasons)
                    for part in self._current_snapshot.observation_parts
                )
            ),
            "TI_MARL/detection_latency_seconds": (
                float(np.mean(active_durations)) if active_durations else 0.0
            ),
            "TI_MARL/recovery_latency_seconds": (
                float(np.max(recovery_pending)) if recovery_pending else 0.0
            ),
        }
        self._pending = {
            "snapshot": self._current_snapshot,
            "raw_bundles": raw_bundles,
            "final_bundles": final_bundles,
            "commands": commands,
            "typed_commands": typed_commands,
            "old_log_probs": {} if self.thesis_method else {
                key: float(value.detach().cpu()) for key, value in evaluation.log_prob_by_agent.items()
            },
            "values": {key: float(value.detach().cpu()) for key, value in values.items()},
            "group_values": {
                agent_id: {
                    group_id: float(value.detach().cpu())
                    for group_id, value in values_by_group.items()
                }
                for agent_id, values_by_group in group_values.items()
            },
        }
        if self.thesis_method:
            if "audit_witnesses" in actor_options:
                # Private, single-decision scratch. Never include these arrays
                # in the trace, a replay buffer, a checkpoint or a policy input.
                self._pending["audit_witnesses"] = actor_options["audit_witnesses"]
            self._pending["prefix_traces"] = evaluation.traces
            self._pending["reservations"] = evaluation.diagnostics
            self._latest_diagnostics["TI_MARL/supervised_site_decisions"] = sum(
                trace.supervised for trace in evaluation.traces.values()
            )
            self._latest_diagnostics["TI_MARL/no_action_site_decisions"] = sum(
                trace.unresolved for trace in evaluation.traces.values()
            )
            self._latest_diagnostics["TI_MARL/site_budgets_reached"] = sum(
                bool(row.get("site_budget_reached")) for row in evaluation.diagnostics.values()
            )
            if self._decision_deadline is not None:
                elapsed = 10.0 + time.monotonic() - self._decision_deadline
                self._latest_diagnostics["TI_MARL/complete_decision_seconds"] = elapsed
                self._latest_diagnostics["TI_MARL/complete_decision_budget_reached"] = float(elapsed >= 10.0)
                self._pending["decision_seconds"] = elapsed
        return commands

    def audit_action_proposal(self):
        """Return the pre-reconciliation action in the simulator's slot order."""
        if self._pending is None:
            return None
        if not self.thesis_method:
            return self._pending["commands"]
        snapshot = self._pending["snapshot"]
        bundles = self._pending["raw_bundles"]
        vectors = self.codec.encode(snapshot, bundles)
        proposed = {bundle.agent_id for bundle in bundles}
        traces = self._pending["prefix_traces"]
        return [
            vector if site in proposed and traces[site].has_policy_decision else None
            for site, vector in zip(self.codec.building_names, vectors, strict=True)
        ]

    def _action_mode_diagnostics(
        self,
        raw_bundles,
        final_bundles,
    ) -> Mapping[str, float]:
        """Report cumulative learned versus post-feasibility action rates."""

        assert self._current_snapshot is not None
        group_types = {
            (group.owner_agent_id, group.group_id): group.group_type
            for group in self._current_snapshot.action_groups
        }
        for bundles, counter, fraction_sums in (
            (
                raw_bundles,
                self._episode_raw_modes,
                self._episode_raw_fraction_sums,
            ),
            (
                final_bundles,
                self._episode_final_modes,
                self._episode_final_fraction_sums,
            ),
        ):
            for bundle in bundles:
                for decision in bundle.decisions:
                    group_type = group_types.get(
                        (bundle.agent_id, decision.group_id),
                        "unknown",
                    )
                    counter[(group_type, decision.mode)] += 1
                    fraction_sums[(group_type, decision.mode)] += abs(
                        float(decision.fraction)
                    )

        metrics: dict[str, float] = {}
        group_types_seen = sorted(
            {
                group_type
                for group_type, _mode in (
                    set(self._episode_raw_modes) | set(self._episode_final_modes)
                )
            }
        )
        for label, counter, fraction_sums in (
            (
                "raw",
                self._episode_raw_modes,
                self._episode_raw_fraction_sums,
            ),
            (
                "final",
                self._episode_final_modes,
                self._episode_final_fraction_sums,
            ),
        ):
            for group_type in group_types_seen:
                total = sum(
                    count
                    for (candidate_type, _mode), count in counter.items()
                    if candidate_type == group_type
                )
                if total <= 0:
                    continue
                modes = sorted(
                    mode
                    for candidate_type, mode in counter
                    if candidate_type == group_type
                )
                for mode in modes:
                    metrics[
                        f"TI_MARL/{label}_mode_{group_type.lower()}_"
                        f"{mode.lower()}_rate"
                    ] = float(counter[(group_type, mode)]) / float(total)
                metrics[
                    f"TI_MARL/{label}_non_idle_rate_{group_type.lower()}"
                ] = float(
                    sum(
                        count
                        for (candidate_type, mode), count in counter.items()
                        if candidate_type == group_type and mode != "IDLE"
                    )
                ) / float(total)
                non_idle_total = sum(
                    count
                    for (candidate_type, mode), count in counter.items()
                    if candidate_type == group_type and mode != "IDLE"
                )
                metrics[
                    f"TI_MARL/{label}_mean_abs_fraction_{group_type.lower()}"
                ] = float(
                    sum(
                        value
                        for (candidate_type, _mode), value in fraction_sums.items()
                        if candidate_type == group_type
                    )
                ) / float(total)
                metrics[
                    f"TI_MARL/{label}_non_idle_mean_abs_fraction_"
                    f"{group_type.lower()}"
                ] = (
                    float(
                        sum(
                            value
                            for (candidate_type, mode), value in fraction_sums.items()
                            if candidate_type == group_type and mode != "IDLE"
                        )
                    )
                    / float(non_idle_total)
                    if non_idle_total > 0
                    else 0.0
                )
        return metrics

    def _ev_actor_control_diagnostics(
        self,
        snapshot,
        raw_bundles,
        final_bundles,
    ) -> Mapping[str, float]:
        """Distinguish learned EV control from safety-projector takeovers."""

        ev_groups = {
            (group.owner_agent_id, group.group_id): group
            for group in snapshot.action_groups
            if group.group_type == "ev_session"
        }
        raw = {
            (bundle.agent_id, decision.group_id): decision
            for bundle in raw_bundles
            for decision in bundle.decisions
            if (bundle.agent_id, decision.group_id) in ev_groups
        }
        final = {
            (bundle.agent_id, decision.group_id): decision
            for bundle in final_bundles
            for decision in bundle.decisions
            if (bundle.agent_id, decision.group_id) in ev_groups
        }
        self._episode_ev_control["groups"] += len(ev_groups)
        for key, final_decision in final.items():
            label = {
                "CHARGE_EV": "charge",
                "DISCHARGE_EV": "discharge",
            }.get(final_decision.mode)
            if label is None:
                continue
            self._episode_ev_control[f"final_{label}"] += 1
            raw_decision = raw.get(key)
            if (
                raw_decision is not None
                and raw_decision.mode == final_decision.mode
            ):
                self._episode_ev_control[f"actor_{label}"] += 1
            else:
                self._episode_ev_control[
                    f"projector_{label}_takeover"
                ] += 1

        planner = getattr(self.learner, "ev_planner", None)
        if planner is not None:
            for target in planner.targets(
                snapshot,
                seconds_per_time_step=self.learner.seconds_per_time_step,
            ):
                self._episode_ev_control["targets"] += 1
                label = {
                    "CHARGE_EV": "charge",
                    "DISCHARGE_EV": "discharge",
                    "IDLE": "idle",
                }[target.decision.mode]
                self._episode_ev_control[f"targets_{label}"] += 1
                raw_decision = raw.get((target.agent_id, target.group_id))
                if (
                    raw_decision is not None
                    and raw_decision.mode == target.decision.mode
                ):
                    self._episode_ev_control["agreements"] += 1
                    self._episode_ev_control[f"agreements_{label}"] += 1

        def ratio(numerator: str, denominator: str) -> float:
            total = self._episode_ev_control[denominator]
            return (
                float(self._episode_ev_control[numerator]) / float(total)
                if total > 0
                else 0.0
            )

        return {
            "TI_MARL/ev_planning_target_coverage_rate": ratio(
                "targets", "groups"
            ),
            "TI_MARL/ev_planning_mode_agreement_rate": ratio(
                "agreements", "targets"
            ),
            "TI_MARL/ev_planning_charge_recall": ratio(
                "agreements_charge", "targets_charge"
            ),
            "TI_MARL/ev_planning_discharge_recall": ratio(
                "agreements_discharge", "targets_discharge"
            ),
            "TI_MARL/ev_planning_idle_recall": ratio(
                "agreements_idle", "targets_idle"
            ),
            "TI_MARL/ev_actor_charge_ownership_rate": ratio(
                "actor_charge", "final_charge"
            ),
            "TI_MARL/ev_projector_charge_takeover_rate": ratio(
                "projector_charge_takeover", "final_charge"
            ),
            "TI_MARL/ev_actor_discharge_ownership_rate": ratio(
                "actor_discharge", "final_discharge"
            ),
            "TI_MARL/ev_projector_discharge_takeover_rate": ratio(
                "projector_discharge_takeover", "final_discharge"
            ),
        }

    def _reward_components_by_agent(
        self,
        snapshot,
    ) -> Mapping[str, Mapping[str, float]]:
        """Align unflattened reward evidence with stable typed agent IDs."""

        payload = self._transition_info.get("reward_components", {})
        rows = payload.get("per_agent", []) if isinstance(payload, Mapping) else []
        if not isinstance(rows, (list, tuple)):
            return {}
        aligned: dict[str, dict[str, float]] = {}
        for index, agent_id in enumerate(snapshot.agent_ids):
            if index >= len(rows) or not isinstance(rows[index], Mapping):
                continue
            numeric: dict[str, float] = {}
            for key, value in rows[index].items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    numeric[str(key)] = float(value)
            aligned[agent_id] = numeric
        return aligned

    def update(
        self,
        observations: List[np.ndarray],
        actions: List[np.ndarray],
        rewards: List[float],
        next_observations: List[np.ndarray],
        terminated: bool,
        truncated: bool,
        *,
        update_target_step: bool,
        global_learning_step: int,
        update_step: bool,
        initial_exploration_done: bool,
    ) -> None:
        del observations, next_observations, update_target_step, global_learning_step, initial_exploration_done
        if self._next_snapshot is None:
            raise RuntimeError("TIMARL update requires a complete typed transition context")
        if self._in_demonstration_phase():
            assert self.behavior_cloning is not None
            assert self._current_snapshot is not None
            bundles = self.codec.decode_teacher_actions(
                self._current_snapshot,
                actions,
                group_modes=self.actor.group_modes,
            )
            self.behavior_cloning.record(self._current_snapshot, bundles)
            self._latest_training_metrics = {
                "TI_MARL/teacher_action_execution": 1.0,
                **{
                    f"TI_MARL/{key}": float(value)
                    for key, value in self.behavior_cloning.metrics().items()
                },
            }
            self._current_snapshot = self._next_snapshot
            self._next_snapshot = None
            self._pending = None
            return
        if self._pending is None:
            raise RuntimeError("TIMARL update requires a pending actor decision")
        current = self._pending["snapshot"]
        following = self._next_snapshot
        reward_by_agent = {
            agent_id: float(rewards[index]) if index < len(rewards) else 0.0
            for index, agent_id in enumerate(current.agent_ids)
        }
        removed = set(current.agent_ids) - set(following.agent_ids)
        if terminated:
            removed.update(current.agent_ids)
        if self.thesis_method:
            from algorithms.ti_marl.learning.prefix_ppo import PrefixStep

            community, adjustments = self._thesis_rewards(current, rewards)
            community_value = None
            next_values = None
            if not self._boundary_bootstrap or self.learner.needs_bootstrap(
                terminated=terminated, truncated=truncated, update_step=update_step
            ):
                with torch.no_grad():
                    if adjustments:
                        values, value = self.critic.prefix_values(following, include_community=True)
                        community_value = float(value)
                        next_values = {key: float(prefix[0]) for key, prefix in values.items()}
                    else:
                        next_values = {key: float(value) for key, value in self.critic(following).items()}
            step = PrefixStep(
                current, self._pending["prefix_traces"], community, adjustments,
                next_values, bool(terminated), bool(truncated),
                self._interval_duration_seconds(), community_value,
            )
        else:
            with torch.no_grad():
                next_values = {
                    key: float(value.detach().cpu()) for key, value in self.critic(following).items()
                }
                next_group_values = (
                    {}
                    if self.group_critic is None
                    else {
                        agent_id: {
                            group_id: float(value.detach().cpu())
                            for group_id, value in values_by_group.items()
                        }
                        for agent_id, values_by_group in self.group_critic(
                            following
                        ).items()
                    }
                )
            step = RolloutStep(
                snapshot=current,
                next_snapshot=following,
                bundles=tuple(self._pending["raw_bundles"]),
                old_log_probs=dict(self._pending["old_log_probs"]),
                values=dict(self._pending["values"]),
                next_values=next_values,
                rewards=reward_by_agent,
                terminated_agent_ids=tuple(sorted(removed)),
                truncated=bool(truncated),
                reward_components_by_agent=self._reward_components_by_agent(current),
                group_values=dict(self._pending.get("group_values", {})),
                next_group_values=next_group_values,
                final_bundles=tuple(self._pending["final_bundles"]),
            )
        self.learner.rollout.add(step)
        if update_step and self.learner.ready():
            self.actor.train()
            self.critic.train()
            if self.group_critic is not None:
                self.group_critic.train()
            metrics = self.learner.update(
                progress_callback=self._training_progress_callback,
            )
            self._latest_training_metrics = {
                f"TI_MARL/train_{key}": float(value) for key, value in metrics.items()
            }

        self._record_typed_transition(
            current=current,
            following=following,
            reward_by_agent=reward_by_agent,
            removed=removed,
        )

    def learn_transition(self, transition, schedule):
        if self.thesis_method and transition.duration_seconds is not None:
            self._transition_info["duration_seconds"] = transition.duration_seconds
        return super().learn_transition(transition, schedule)

    def _interval_duration_seconds(self):
        seconds = float(self._transition_info.get("duration_seconds", self.actor.step_seconds))
        if not np.isfinite(seconds) or seconds <= 0.0:
            raise ValueError("TI-MARL requires a finite positive transition duration")
        return seconds

    def _thesis_rewards(self, current, rewards):
        """Environment convention: mean of the per-member community reward signal."""
        community_reward = float(np.mean(rewards)) if len(rewards) else 0.0
        return community_reward, {}

    def _extra_policy_state(self):
        return {}

    def _extra_model_state(self):
        return self._extra_deployment_state()

    def _extra_deployment_state(self):
        return {}

    def _restore_extra_policy_state(self, state):
        if state:
            raise ValueError("Unexpected coordinator state for a standalone TI-MARL policy")

    def observe_transition(
        self,
        observations: List[np.ndarray],
        actions: List[np.ndarray],
        rewards: List[float],
        next_observations: List[np.ndarray],
        terminated: bool,
        truncated: bool,
    ) -> None:
        """Persist one deterministic transition without updating either critic."""

        del observations, actions, next_observations, truncated
        if self._next_snapshot is None:
            raise RuntimeError(
                "TIMARL observation requires a complete typed transition context"
            )
        if self._pending is None:
            raise RuntimeError("TIMARL observation requires a pending actor decision")
        current = self._pending["snapshot"]
        following = self._next_snapshot
        reward_by_agent = {
            agent_id: float(rewards[index]) if index < len(rewards) else 0.0
            for index, agent_id in enumerate(current.agent_ids)
        }
        removed = set(current.agent_ids) - set(following.agent_ids)
        if terminated:
            removed.update(current.agent_ids)
        self._record_typed_transition(
            current=current,
            following=following,
            reward_by_agent=reward_by_agent,
            removed=removed,
        )

    def _record_typed_transition(
        self,
        *,
        current,
        following,
        reward_by_agent: Mapping[str, float],
        removed: set[str],
    ) -> None:
        bootstrap = set(current.agent_ids) & set(following.agent_ids) - removed
        if self._integrated_arm in ACTION_ARMS:
            from algorithms.ti_marl.experiments.snapshot_json import prepare_snapshot

            prepare_snapshot(current)
            prepare_snapshot(following)
        typed_transition = TypedTransition(
            snapshot_hash=current.snapshot_hash,
            next_snapshot_hash=following.snapshot_hash,
            agent_ids=current.agent_ids,
            next_agent_ids=following.agent_ids,
            raw_bundles=tuple(self._pending["raw_bundles"]),
            final_bundles=tuple(self._pending["final_bundles"]),
            commands=tuple(tuple(float(value) for value in command) for command in self._pending["commands"]),
            execution=dict(self._transition_info.get("entity_action_execution", {})),
            rewards=tuple(sorted(reward_by_agent.items())),
            reward_components=dict(self._transition_info.get("reward_components", {})),
            terminated_agent_ids=tuple(sorted(removed)),
            bootstrap_agent_ids=tuple(sorted(bootstrap)),
            health_events=tuple(canonical_value(item) for item in following.closure_log),
            topology_events=tuple(
                canonical_value(item) for item in self._transition_info.get("topology_events_applied", []) or []
            ),
            typed_commands=tuple(
                canonical_value(item) for item in self._pending["typed_commands"]
            ),
        )
        if self.thesis_method:
            self.trace_writer.record(current, following, typed_transition, construction={
                "prefixes": self._pending["prefix_traces"],
                "reservations": self._pending["reservations"],
                "complete_decision_seconds": self._pending.get("decision_seconds"),
            })
        else:
            self.trace_writer.record(current, following, typed_transition)
        execution = self._transition_info.get("entity_action_execution", {})
        execution_entries = execution.get("entries", []) if isinstance(execution, Mapping) else []
        requested_applied_errors = [
            abs(float(item["requested_value"]) - float(item["applied_value"]))
            for item in execution_entries
            if item.get("requested_value") is not None and item.get("applied_value") is not None
        ]
        self._latest_diagnostics["TI_MARL/requested_applied_action_error"] = (
            float(np.mean(requested_applied_errors)) if requested_applied_errors else 0.0
        )
        self._latest_diagnostics["TI_MARL/trace_completeness"] = float(
            execution.get("version") == "entity_action_execution_v1"
            and typed_transition.snapshot_hash == current.snapshot_hash
            and typed_transition.next_snapshot_hash == following.snapshot_hash
        )
        self._current_snapshot = following
        self._next_snapshot = None
        self._pending = None

    def on_episode_end(self, *, episode: int, training: bool) -> None:
        if self._integrated_arm in ACTION_ARMS:
            self.actor.release_decision_graphs()
        if (
            self.behavior_cloning is not None
            and training
            and not self.behavior_cloning.pretraining_complete
            and int(episode) + 1 == self.behavior_cloning.demonstration_episodes
        ):
            metrics = self.behavior_cloning.pretrain(
                self.actor,
                max_grad_norm=self.learner.max_grad_norm,
                progress_callback=self._training_progress_callback,
            )
            self.learner.reset_policy_anchor()
            self._latest_training_metrics.update(
                {f"TI_MARL/{key}": float(value) for key, value in metrics.items()}
            )
        if training and len(self.learner.rollout):
            self.actor.train()
            self.critic.train()
            if self.group_critic is not None:
                self.group_critic.train()
            metrics = self.learner.update()
            self._latest_training_metrics = {
                f"TI_MARL/train_{key}": float(value) for key, value in metrics.items()
            }
        self.trace_writer.flush()
        timer = getattr(self.learner, "phase_timer", None)
        if timer is not None:
            self._latest_training_metrics.update(timer.metrics())
            self.learner.phase_timer = None

    def set_training_progress_callback(
        self,
        callback: Optional[Callable[[Mapping[str, Any]], None]],
    ) -> None:
        """Install best-effort progress telemetry for long boundary training.

        The callback is deliberately supplied by the runner rather than kept
        in checkpoints.  It lets behavior cloning expose epoch-level liveness
        without coupling the TI-MARL learner to the job orchestrator.
        """

        self._training_progress_callback = callback

    def on_episode_start(self, *, episode: int, training: bool) -> None:
        if self._integrated_arm in ACTION_ARMS:
            self.actor.release_decision_graphs()
        self._current_episode = int(episode)
        self._current_episode_is_training = bool(training)
        if self._integrated_arm and not self._optimized_execution:
            from algorithms.ti_marl.experiments.ppo_timing import PhaseTimer

            self.learner.phase_timer = PhaseTimer(self.device) if training else None
        if self._charger_only_rule is not None:
            self._charger_only_rule.rule.on_episode_start(episode=episode, training=training)
        if self.thesis_method:
            # Same recorded permutation in collection and bootstrap; zero in evaluation.
            self.actor.order_seed = self.seed + int(episode) + 1 if training else self.evaluation_order_seed
            self.critic.order_seed = self.actor.order_seed
        self.compiler.reset_runtime_state()
        self._current_snapshot = None
        self._next_snapshot = None
        self._pending = None
        self._episode_raw_modes.clear()
        self._episode_final_modes.clear()
        self._episode_raw_fraction_sums.clear()
        self._episode_final_fraction_sums.clear()
        self._episode_ev_control.clear()

    def consume_latest_training_metrics(self) -> Mapping[str, float]:
        metrics = dict(self._latest_training_metrics)
        self._latest_training_metrics.clear()
        return metrics

    def get_diagnostic_metrics(self) -> Mapping[str, float]:
        return dict(self._latest_diagnostics)

    def save_checkpoint(self, output_dir: str, step: int) -> str:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        path = root / "latest_checkpoint.pth"
        temporary_path = root / f".{path.name}.tmp"
        payload = {
            "format": "ti_marl_checkpoint_v1",
            "ev_initialisation_sha256": self.ev_initialisation_sha256,
            "step": int(step),
            "learning_architecture": {
                "backbone": self.backbone_name,
                "critic": self.critic_kind,
                "actor_group_context": self.actor_group_context_kind,
                "policy_credit_assignment": self.policy_credit_assignment,
                **({"method_variant": self.method_variant} if self.thesis_method else {}),
                **({"observed_view": self.compiler.observed_view} if self.thesis_method else {}),
                **({"actor_readout": self.actor_readout} if self.actor_readout != "standard" else {}),
                **self._comparison_settings,
            },
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "group_critic": (
                None
                if self.group_critic is None
                else self.group_critic.state_dict()
            ),
            "learner": self.learner.state_dict(),
            **({"extra_policy_state": self._extra_policy_state()} if self.thesis_method else {}),
            "compiler_state": self.compiler.checkpoint_state(),
            "compatibility_signature": asdict(self.compiler.compatibility_signature),
            "configuration": deepcopy(self.config),
            "versions": self._versions(),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
            "normalizers": {},
            "behavior_cloning": (
                None
                if self.behavior_cloning is None
                else self.behavior_cloning.state_dict()
            ),
        }
        name = (self.config.get("metadata") or {}).get("run_name") or ""
        timed = re.fullmatch(_TIMING_TRIAL_NAME, name)
        if self._optimized_execution:
            if timed:
                raise ValueError("Optimized jobs cannot save timing checkpoints")
        elif self._integrated_arm and not timed:
            raise ValueError("Missing integrated timing identity")
        if timed:
            arm, seed = timed[1], training_job_seed(self.config)
            from algorithms.ti_marl.experiments.integrated import FAST_ARMS, check_identity

            if self._integrated_arm or arm in (*FAST_ARMS, "integratedref"):
                check_identity(self, arm)
            if int(timed[2]) != seed or (
                self._boundary_bootstrap != (arm in ("boundary", *FAST_ARMS))
                or getattr(self, "_reuse_signal_snapshot", False) != (arm in ("reuse", *FAST_ARMS))
                or getattr(self.actor, "skip_unused_replay_prefixes", False) != (arm in ("neural", *FAST_ARMS))
            ):
                raise ValueError("Unexpected timing campaign identity")
            payload["lab"] = dict(arm=arm, seed=seed, run_name=name, version=1)
            payload["lab_runtime"] = {
                "device": self.device.type,
                "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                "torch_threads": torch.get_num_threads(),
                "torch_version": str(torch.__version__),
            }
            streams = getattr(self, "random_streams", None)
            if streams is not None:
                payload["lab_streams"] = streams.states
        # Replace the latest checkpoint atomically.  Apart from protecting a
        # previously valid checkpoint from interrupted writes, this lets the
        # checkpoint manager preserve episode boundaries with hard links:
        # replacing ``latest`` then creates a new inode and cannot mutate an
        # older episode checkpoint.
        try:
            torch.save(payload, temporary_path)
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return str(path)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        if self._integrated_arm in ACTION_ARMS:
            self.actor.release_decision_graphs()
        path = Path(checkpoint_path)
        if path.is_dir():
            path = path / "latest_checkpoint.pth"
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if payload.get("format") != "ti_marl_checkpoint_v1":
            raise ValueError("Unsupported TIMARL checkpoint format")
        name = (self.config.get("metadata") or {}).get("run_name") or ""
        timed = re.fullmatch(_TIMING_TRIAL_NAME + r"(-e[345])?", name)
        if "lab" in payload or timed:
            if not timed or not timed[3] or payload.get("step") != 1631:
                raise ValueError("Timing checkpoints are for matched evaluation only")
            expected = dict(arm=timed[1], seed=int(timed[2]), run_name=name[:-3], version=1)
            if payload.get("lab") != expected or training_job_seed(self.config) != expected["seed"]:
                raise ValueError("Mismatched timing checkpoint")
        self.checkpoint_training_seed = training_job_seed(payload.get("configuration", {}))
        self.checkpoint_training_step = payload["step"]
        self.ev_initialisation_sha256 = payload.get("ev_initialisation_sha256")
        if (
            self.behavior_cloning is not None
            and payload.get("behavior_cloning") is None
        ):
            raise ValueError(
                "TI-MARL checkpoint has no behavior-cloning state while the "
                "current configuration enables behavior cloning. Disable "
                "behavior_cloning for continuation/inference, or resume from "
                "a checkpoint that preserves the teacher phase state."
            )
        architecture = dict(
            payload.get(
                "learning_architecture",
                {"backbone": "mappo", "critic": "set"},
            )
        )
        expected_architecture = {
            "backbone": self.backbone_name,
            "critic": self.critic_kind,
            "actor_group_context": self.actor_group_context_kind,
            "policy_credit_assignment": self.policy_credit_assignment,
            **({"method_variant": self.method_variant} if self.thesis_method else {}),
            **({"observed_view": self.compiler.observed_view} if self.thesis_method else {}),
            **({"actor_readout": self.actor_readout} if self.actor_readout != "standard" else {}),
            **self._comparison_settings,
        }
        architecture.setdefault("actor_group_context", "local")
        architecture.setdefault("policy_credit_assignment", "joint_agent")
        if "method_variant" in architecture:
            architecture["method_variant"] = canonical_timarl_variant(architecture["method_variant"])
        if architecture != expected_architecture:
            raise ValueError(
                "TIMARL checkpoint learning architecture does not match: "
                f"checkpoint={architecture}, configured={expected_architecture}"
            )
        raw_signature = dict(payload["compatibility_signature"])
        for key in ("supported_module_types", "supported_action_group_types"):
            raw_signature[key] = tuple(raw_signature[key])
        checkpoint_signature = CompatibilitySignature(**raw_signature)
        compatible = self.compiler.compatibility_signature.accepts(
            checkpoint_signature
        )
        compiler_migration = (
            self.allow_checkpoint_compiler_migration
            and self.compiler.compatibility_signature.accepts_explicit_compiler_migration(
                checkpoint_signature
            )
        )
        if not compatible and not compiler_migration:
            raise ValueError("TIMARL checkpoint compatibility signature is not accepted")
        self._restore_extra_policy_state(payload.get("extra_policy_state", {}))
        compatible_training_state = not self.thesis_method or (
            "site_inventory.weight" in payload["actor"] and "site_inventory.weight" in payload["critic"]
        )
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        if self.group_critic is not None:
            group_critic_state = payload.get("group_critic")
            if group_critic_state is None:
                raise ValueError(
                    "TIMARL typed group checkpoint is missing its critic"
                )
            self.group_critic.load_state_dict(group_critic_state)
        self.learner.load_state_dict(
            payload["learner"],
            restore_optimizers=self.restore_optimizers and compatible_training_state,
            restore_rollout=self.restore_rollout and compatible_training_state,
        )
        if self.policy_anchor_reset_on_resume:
            self.learner.reset_policy_anchor()
        self.compiler.load_checkpoint_state(payload.get("compiler_state", {}))
        if self.behavior_cloning is not None:
            self.behavior_cloning.load_state_dict(payload["behavior_cloning"])
        rng = payload.get("rng", {})
        if rng and (
            not self.thesis_method
            or (compatible_training_state and (self.restore_optimizers or self.restore_rollout))
        ):
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"].cpu())
            if torch.cuda.is_available() and rng.get("cuda"):
                torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])

    def export_artifacts(
        self,
        output_dir: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        del context
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.trace_writer.close()
        model_path = root / "ti_marl_model.pth"
        deployment_path = root / "ti_marl_deployment_bundle.pth"
        interface_path = root / "typed_interfaces.resolved.yaml"
        # Keep each source description loadable by the installed compiler. The
        # combined resolved registry is useful for inspection and provenance.
        interface_files = []
        registry = self.compiler.interface_registry
        for definition in registry.interfaces.values():
            rel = f"interfaces/{Path(definition.source_path).name}"
            path = root / rel
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(Path(definition.source_path).read_bytes())
            if type(definition).load(path, profiles=registry.profiles).interface_hash != definition.interface_hash:
                raise ValueError("Typed interface changed since the evaluated policy was attached")
            interface_files.append(rel)
        bindings_path = root / "simulator_bindings.resolved.yaml"
        bindings_path.write_text(yaml.safe_dump(self.compiler.simulator_bindings.payload, sort_keys=True), encoding="utf-8")
        # These are source-side bindings. Each live installation binds its channels
        # to the same typed identifiers and units through its own configuration.
        serving_contract = {
            "version": "ti_marl.serving.v1",
            "input": "typed_runtime_v1",
            **({"observed_view": self.compiler.observed_view} if self.thesis_method else {}),
            "method_variant": self.method_variant,
            "output": "TypedActionCommand",
            "actor": deployment_path.name,
            "interfaces": interface_path.name,
            "site_interfaces": interface_files,
            "training_bindings": bindings_path.name,
            "contract_version": self.compiler.contract_version,
            "compatibility_signature": asdict(self.compiler.compatibility_signature),
            "training_step_seconds": getattr(getattr(self, "forecasts", None), "step_seconds", None),
            "needs_reservation_solver": self.thesis_method,
            "requires_community_coordinator": getattr(self, "manager", None) is not None,
            "actor_constructor": self.actor_constructor,
            "comparison_settings": dict(self._comparison_settings),
            "adaptive_reservation_error": getattr(self, "adaptive_reservation_error", None),
            "evaluation_order_seed": self.evaluation_order_seed,
            "decision_settings": {key: getattr(self.actor, key) for key in (
                "step_seconds", "tolerance_soc", "departure_margin_seconds",
                "reserve_programmes_in_certified_window", "use_partial_ev_outlook", "rolling_service_reserve",
                "observe_programme_start_solar", "reservation_failure",
            ) if hasattr(self.actor, key)},
            "reservation_error_kw": getattr(self, "reservation_error", None),
            "metered_export_reserve": getattr(self, "metered_export_reserve", False),
            "requires_applied_action_feedback": True,
            "requires_installation_bindings": True,
        }
        with interface_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                self.compiler.resolved_typed_interface(),
                handle,
                sort_keys=False,
                allow_unicode=True,
            )
        torch.save(
            {
                "format": "ti_marl_torch",
                "deployable": False,
                **({"extra_policy_state": self._extra_model_state()} if self.thesis_method else {}),
                "learning_architecture": {
                    "backbone": self.backbone_name,
                    "critic": self.critic_kind,
                    "policy_credit_assignment": self.policy_credit_assignment,
                    **({"method_variant": self.method_variant} if self.thesis_method else {}),
                    **({"observed_view": self.compiler.observed_view} if self.thesis_method else {}),
                    **({"actor_readout": self.actor_readout} if self.actor_readout != "standard" else {}),
                    **self._comparison_settings,
                },
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "group_critic": (
                    None
                    if self.group_critic is None
                    else self.group_critic.state_dict()
                ),
                "compatibility_signature": asdict(self.compiler.compatibility_signature),
                "versions": self._versions(),
            },
            model_path,
        )
        # Actor-only, technology-neutral handoff. The critic and optimizers are
        # intentionally absent; adapters provide runtime frames in deployment.
        torch.save(
            {
                "format": "ti_marl_deployment_bundle_v1",
                "serving_contract": serving_contract,
                **({"extra_policy_state": self._extra_deployment_state(),
                    "hyperparameters": deepcopy(self.config["algorithm"]["hyperparameters"])} if self.thesis_method else {}),
                "actor": self.actor.state_dict(),
                "training_backbone": self.backbone_name,
                "actor_group_context": self.actor_group_context_kind,
                "policy_credit_assignment": self.policy_credit_assignment,
                **({"method_variant": self.method_variant} if self.thesis_method else {}),
                **({"observed_view": self.compiler.observed_view} if self.thesis_method else {}),
                **({"actor_readout": self.actor_readout} if self.actor_readout != "standard" else {}),
                "behavior_cloning_warm_start": self.behavior_cloning is not None,
                "typed_interfaces": self.compiler.resolved_typed_interface(),
                "compiler": {
                    "version": self._versions()["algorithms"],
                    "contract_version": self.compiler.contract_version,
                    "health_rules": deepcopy(self.compiler.health_rules),
                },
                "feasibility": (
                    {"kind": "site_reservation", "variant": self.method_variant}
                    if self.thesis_method else dict(self.projector.configuration())
                ),
                "normalisation": {"kind": "per_observation_declared"},
                "compatibility_signature": asdict(self.compiler.compatibility_signature),
                "versions": self._versions(),
            },
            deployment_path,
        )
        return {
            "format": "ti_marl_torch",
            "deployable": False,
            "model_path": model_path.name,
            "typed_interfaces_path": interface_path.name,
            "deployment_bundle_path": deployment_path.name,
            "auxiliary_files": [
                {
                    "path": interface_path.name,
                    "format": "typed_interface_registry_v1",
                    "editable": True,
                },
                {
                    "path": deployment_path.name,
                    "format": "ti_marl_deployment_bundle_v1",
                    "contains_critic": False,
                },
            ],
            "contract_version": self.compiler.contract_version,
            "learning_architecture": {
                "backbone": self.backbone_name,
                "critic": self.critic_kind,
                "policy_credit_assignment": self.policy_credit_assignment,
                **({"method_variant": self.method_variant} if self.thesis_method else {}),
                **({"observed_view": self.compiler.observed_view} if self.thesis_method else {}),
                **({"actor_readout": self.actor_readout} if self.actor_readout != "standard" else {}),
            },
            "compatibility_signature": asdict(self.compiler.compatibility_signature),
            "trace": dict(self.trace_writer.manifest()),
            "artifacts": [
                {
                    "agent_index": 0,
                    "path": model_path.name,
                    "format": "ti_marl_torch",
                    "deployable": False,
                    "config": {"deployable": False, "serving_contract": serving_contract,
                               "auxiliary_paths": [deployment_path.name, interface_path.name, bindings_path.name, *interface_files]},
                }
            ],
        }

    def is_initial_exploration_done(self, global_learning_step: int) -> bool:
        del global_learning_step
        return True

    def _in_demonstration_phase(self) -> bool:
        return bool(
            self.behavior_cloning is not None
            and self.behavior_cloning.in_demonstration_phase(
                episode=self._current_episode,
                training=self._current_episode_is_training,
            )
        )

    @staticmethod
    def _invalid_port_rate(snapshot) -> float:
        ports = [port for group in snapshot.action_groups for port in group.ports if port.mode != "IDLE"]
        if not ports:
            return 0.0
        return float(sum(not port.valid for port in ports)) / float(len(ports))

    @staticmethod
    def _versions() -> Mapping[str, str]:
        try:
            import citylearn

            simulator_version = str(citylearn.__version__)
        except (ImportError, AttributeError):
            simulator_version = "unknown"
        return {
            "algorithms": os.environ.get("ALGORITHMS_VERSION", "working-tree"),
            "simulator": simulator_version,
        }


class TIMARL(OperatingControl, TypedController):
    """Public controller for legacy and thesis recipes, including the V3 hierarchy."""
