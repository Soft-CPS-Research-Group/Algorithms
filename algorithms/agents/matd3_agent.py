from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from algorithms.runtime.tracking import mlflow
import numpy as np
import torch
from loguru import logger
from torch.nn.utils import clip_grad_norm_

from algorithms.agents.maddpg_agent import MADDPG
from algorithms.utils.citylearn_local_action_safety import (
    CityLearnLocalSafetyAdapter,
    CityLearnSafetyConfig,
    preserve_teacher_service_with_storage_fallback,
)
from algorithms.utils.networks import build_actor_network, build_critic_network
from algorithms.utils.price_multiplier_adapter import (
    ForecastMode,
    PriceMultiplierObservationAdapter,
    normalize_price_multiplier_contexts,
    price_feature_bounds_from_metadata,
    price_observation_names_from_metadata,
)
from algorithms.utils.torch_amp import autocast


class MATD3(MADDPG):
    """Multi-Agent TD3 variant.

    This keeps the same runtime/export contract as :class:`MADDPG`, but uses
    twin centralized critics per agent, clipped target policy smoothing, and
    delayed actor/target updates. It is the closest controlled comparator for
    checking whether MADDPG is limited by critic overestimation/instability.
    """

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        exploration_cfg = ((config["algorithm"].get("exploration") or {}).get("params") or {})
        self.checkpoint_mode = str(
            (config.get("checkpointing") or {}).get("checkpoint_mode", "full") or "full"
        ).strip().lower()
        if self.checkpoint_mode not in {"full", "inference"}:
            raise ValueError("MATD3 checkpoint_mode must be 'full' or 'inference'.")
        self.local_price_conditioning_enabled = bool(
            exploration_cfg.get("local_price_conditioning_enabled", False)
        )
        self.local_price_forecast_mode = ForecastMode(
            str(
                exploration_cfg.get(
                    "local_price_forecast_mode",
                    ForecastMode.REAL_UNMODIFIED.value,
                )
            )
        )
        # TD3 is a MATD3 subclass but already owns its one-slot adapter.  Keep
        # the joint adapter off there to avoid transforming the price twice.
        self._joint_local_price_conditioning_enabled = bool(
            self.local_price_conditioning_enabled
            and not getattr(self, "single_agent_only", False)
        )
        self._joint_local_price_adapters: List[PriceMultiplierObservationAdapter] = []
        self._last_joint_local_price_diagnostics = []
        self._last_joint_local_price_context_non_neutral = False
        # TD3 owns the equivalent one-building adapter itself.  MATD3 needs one
        # projector per actor/building after the joint residual action has been
        # composed and exploration noise has been applied.
        self._joint_local_action_safety_enabled = bool(
            exploration_cfg.get("local_action_safety_enabled", False)
            and not getattr(self, "single_agent_only", False)
        )
        self._joint_local_action_safety_fail_on_infeasible = bool(
            exploration_cfg.get("local_action_safety_fail_on_infeasible", False)
        )
        self._joint_local_action_safety_protect_ev_minimum = bool(
            exploration_cfg.get("local_action_safety_protect_ev_minimum", True)
        )
        self._joint_local_action_safety_ev_minimum_mode = str(
            exploration_cfg.get("local_action_safety_ev_minimum_mode", "average")
            or "average"
        )
        self._joint_local_action_safety_protect_ev_service_target = bool(
            exploration_cfg.get("local_action_safety_protect_ev_service_target", False)
        )
        self._allow_ev_service_target_to_use_reserved_headroom = bool(
            exploration_cfg.get("local_action_safety_allow_ev_service_target_to_use_reserved_headroom", False)
        )
        self._joint_local_action_safety_allow_discretionary_deferrable_start = bool(
            exploration_cfg.get(
                "local_action_safety_allow_discretionary_deferrable_start",
                False,
            )
        )
        self._joint_local_action_safety_protect_deferrable_must_start = bool(
            exploration_cfg.get(
                "local_action_safety_protect_deferrable_must_start",
                True,
            )
        )
        self._joint_local_action_safety_headroom_reserve_kw = max(
            0.0,
            float(
                exploration_cfg.get(
                    "local_action_safety_headroom_reserve_kw",
                    0.0,
                )
                or 0.0
            ),
        )
        self._joint_local_action_safety_runtime_only_export = bool(
            exploration_cfg.get("local_action_safety_runtime_only_export", False)
        )
        self._joint_local_action_safety_adapters: List[CityLearnLocalSafetyAdapter] = []
        self._last_joint_local_action_projections = []
        if self._joint_local_action_safety_enabled:
            self.requires_raw_observation_context = True

    def attach_environment(
        self,
        *,
        observation_names: List[List[str]],
        action_names: List[List[str]],
        action_space: List[Any],
        observation_space: List[Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().attach_environment(
            observation_names=observation_names,
            action_names=action_names,
            action_space=action_space,
            observation_space=observation_space,
            metadata=metadata,
        )
        self._joint_local_price_adapters = []
        self._last_joint_local_price_diagnostics = []
        self._joint_local_action_safety_adapters = []
        self._last_joint_local_action_projections = []

        if self._joint_local_action_safety_enabled:
            if not (
                len(observation_names)
                == len(action_names)
                == int(self.num_agents)
            ):
                raise ValueError(
                    "MATD3 local action safety requires one observation/action "
                    "layout per actor."
                )
            building_names = list((metadata or {}).get("building_names") or [])
            for agent_idx in range(int(self.num_agents)):
                agent_metadata = dict(metadata or {})
                if agent_idx < len(building_names):
                    agent_metadata["building_names"] = [building_names[agent_idx]]
                self._joint_local_action_safety_adapters.append(
                    CityLearnLocalSafetyAdapter(
                        observation_names=observation_names[agent_idx],
                        action_names=action_names[agent_idx],
                        action_low=self._action_low_for_agent(agent_idx),
                        action_high=self._action_high_for_agent(agent_idx),
                        metadata=agent_metadata,
                        config=CityLearnSafetyConfig(
                            fail_on_infeasible=(
                                self._joint_local_action_safety_fail_on_infeasible
                            ),
                            protect_ev_minimum=(
                                self._joint_local_action_safety_protect_ev_minimum
                            ),
                            ev_minimum_mode=(
                                self._joint_local_action_safety_ev_minimum_mode
                            ),
                            protect_ev_service_target=(
                                self._joint_local_action_safety_protect_ev_service_target
                            ),
                            allow_ev_service_target_to_use_reserved_headroom=(
                                self._allow_ev_service_target_to_use_reserved_headroom
                            ),
                            protect_deferrable_must_start=(
                                self._joint_local_action_safety_protect_deferrable_must_start
                            ),
                            headroom_reserve_kw=(
                                self._joint_local_action_safety_headroom_reserve_kw
                            ),
                            allow_discretionary_deferrable_start=(
                                self._joint_local_action_safety_allow_discretionary_deferrable_start
                            ),
                        ),
                    )
                )

        if self._joint_local_price_conditioning_enabled:
            if len(observation_names) != int(self.num_agents):
                raise ValueError(
                    "MATD3 local price conditioning requires one observation layout per actor."
                )
            for agent_idx in range(int(self.num_agents)):
                feature_low, feature_high = price_feature_bounds_from_metadata(
                    metadata=metadata,
                    agent_index=agent_idx,
                )
                actor_observation_names = price_observation_names_from_metadata(
                    metadata=metadata,
                    agent_index=agent_idx,
                    fallback_observation_names=observation_names[agent_idx],
                )
                self._joint_local_price_adapters.append(
                    PriceMultiplierObservationAdapter(
                        observation_names=actor_observation_names,
                        feature_low=feature_low,
                        feature_high=feature_high,
                        forecast_mode=self.local_price_forecast_mode,
                        # MATD3 may already include community features in its
                        # established observation profile.  The adapter neither
                        # appends nor changes them; it modifies exact price fields.
                        require_strict_local=False,
                    )
                )

    def _apply_joint_local_price_context(
        self,
        observations: List[Any],
        context: Any,
    ) -> List[Any]:
        self._last_joint_local_price_diagnostics = []
        self._last_joint_local_price_context_non_neutral = False
        if not self._joint_local_price_conditioning_enabled:
            return observations
        if len(self._joint_local_price_adapters) != int(self.num_agents):
            raise RuntimeError(
                "MATD3 local price conditioning is enabled but the environment is not attached."
            )
        if len(observations) != int(self.num_agents):
            raise ValueError(
                "MATD3 local price conditioning requires one observation per actor."
            )

        contexts = normalize_price_multiplier_contexts(
            context,
            num_agents=int(self.num_agents),
        )
        if all(value is None for value in contexts):
            return observations

        transformed: List[np.ndarray] = []
        for adapter, observation, actor_context in zip(
            self._joint_local_price_adapters,
            observations,
            contexts,
        ):
            if actor_context is None:
                transformed.append(np.asarray(observation).copy())
                continue
            conditioned, diagnostics = adapter.transform(observation, actor_context)
            transformed.append(conditioned)
            self._last_joint_local_price_diagnostics.append(diagnostics)
            self._last_joint_local_price_context_non_neutral |= not diagnostics.neutral_noop
        return transformed

    def predict(
        self,
        observations,
        deterministic: bool = False,
        *,
        context: Any = None,
    ) -> List[List[float]]:
        observations = self._apply_joint_local_price_context(observations, context)
        actions = super().predict(
            observations,
            deterministic=deterministic,
            context=context,
        )
        return self._project_joint_local_actions(actions)

    def _project_joint_local_actions(
        self,
        actions: List[List[float]],
    ) -> List[List[float]]:
        self._last_joint_local_action_projections = []
        if not self._joint_local_action_safety_enabled:
            return actions
        if len(self._joint_local_action_safety_adapters) != int(self.num_agents):
            raise RuntimeError(
                "MATD3 local action safety is enabled but the environment is not attached."
            )
        if (
            self._latest_raw_observations is None
            or len(self._latest_raw_observations) != int(self.num_agents)
            or len(actions) != int(self.num_agents)
        ):
            raise RuntimeError(
                "MATD3 local action safety requires one raw observation and action "
                "group per actor before predict."
            )

        base_actions = getattr(self, "_last_warm_start_policy_actions", None)
        executed_actions: List[List[float]] = []
        for agent_idx, (adapter, raw_observation, proposed) in enumerate(
            zip(
                self._joint_local_action_safety_adapters,
                self._latest_raw_observations,
                actions,
            )
        ):
            result = adapter.project(raw_observation, proposed)
            self._last_joint_local_action_projections.append(result)
            executed = list(result.executed_actions)
            fallback = (
                base_actions[agent_idx]
                if base_actions is not None and agent_idx < len(base_actions)
                else None
            )
            executed = preserve_teacher_service_with_storage_fallback(
                action_names=self.action_names[agent_idx],
                teacher_merged_actions=proposed,
                projected_actions=executed,
                storage_fallback_actions=fallback,
            )
            executed_actions.append(executed)
        return executed_actions

    def _initialize_networks(self):
        logger.debug("Initializing MATD3 actor and twin critic networks.")
        critic_cfg = self.config["algorithm"]["networks"]["critic"]

        actors, critics, actor_targets, critic_targets = [], [], [], []
        self.critics_2, self.critic_targets_2 = [], []
        self.actor_aux_heads = []
        global_state_size = sum(self.observation_dimension)
        global_action_size = self._critic_global_action_feature_size()
        for agent_idx in range(self.num_agents):
            state_size = self.observation_dimension[agent_idx]
            action_size = self.action_dimension[agent_idx]
            actor_cfg = self._actor_network_config_for_agent(agent_idx)

            actors.append(build_actor_network(state_size, action_size, self.seed, actor_cfg).to(self.device))
            actor_targets.append(build_actor_network(state_size, action_size, self.seed, actor_cfg).to(self.device))
            self.actor_aux_heads.append(self._build_actor_auxiliary_head(actors[-1]).to(self.device))

            critics.append(build_critic_network(global_state_size, global_action_size, self.seed, critic_cfg).to(self.device))
            critic_targets.append(
                build_critic_network(global_state_size, global_action_size, self.seed, critic_cfg).to(self.device)
            )
            self.critics_2.append(
                build_critic_network(global_state_size, global_action_size, self.seed + 7919, critic_cfg).to(self.device)
            )
            self.critic_targets_2.append(
                build_critic_network(global_state_size, global_action_size, self.seed + 7919, critic_cfg).to(self.device)
            )

        for actor, actor_target in zip(actors, actor_targets):
            actor_target.load_state_dict(actor.state_dict())
        for critic, critic_target in zip(critics, critic_targets):
            critic_target.load_state_dict(critic.state_dict())
        for critic, critic_target in zip(self.critics_2, self.critic_targets_2):
            critic_target.load_state_dict(critic.state_dict())

        # TD3 should use smoothing/delayed actors by default, while still
        # allowing configs to override the concrete values.
        self.target_policy_smoothing = bool(
            self.config["algorithm"]["exploration"]["params"].get("target_policy_smoothing", True)
        )
        self.critic_update_count = 0
        self._target_update_pending = False
        self.actor_update_interval = max(
            1,
            int(self.config["algorithm"]["exploration"]["params"].get("actor_update_interval", 2) or 2),
        )
        return actors, critics, actor_targets, critic_targets

    def _initialize_optimizers(self):
        actor_optimizers = self._initialize_actor_optimizers()
        critic_optimizers = [torch.optim.Adam(critic.parameters(), lr=self.lr_critic) for critic in self.critics]
        self.critic_optimizers_2 = [
            torch.optim.Adam(critic.parameters(), lr=self.lr_critic) for critic in self.critics_2
        ]
        return actor_optimizers, critic_optimizers

    def update(
        self,
        observations: List[torch.Tensor],
        actions: List[torch.Tensor],
        rewards: List[float],
        next_observations: List[torch.Tensor],
        terminated: bool,
        truncated: bool,
        *,
        update_target_step: bool,
        global_learning_step: int,
        update_step: bool,
        initial_exploration_done: bool,
    ) -> None:
        if self._last_joint_local_price_context_non_neutral:
            raise RuntimeError(
                "MATD3 received a non-neutral local price context during learning. "
                "Price-conditioned MATD3 leaves are inference-only and must be frozen "
                "under the community coordinator."
            )
        update_start_time = time.time()
        observations, next_observations = self._prepare_transition_actor_observations(
            observations,
            next_observations,
            done=bool(terminated or truncated),
        )

        self._update_reward_normalizer(rewards)
        behavior_actions = self._transition_behavior_actions(actions)
        next_behavior_actions = self._transition_next_behavior_actions(behavior_actions)
        cloning_actions = self._transition_cloning_actions(
            actions,
            base_actions=behavior_actions,
        )
        stored_cloning_actions = self._distinct_cloning_actions_for_replay(
            cloning_actions,
            behavior_actions,
        )
        priority_boost = self._transition_observation_event_priority_boost()
        self._store_replay_transition(
            observations=observations,
            actions=actions,
            rewards=rewards,
            next_observations=next_observations,
            done=bool(terminated),
            truncated=bool(truncated),
            behavior_actions=behavior_actions,
            next_behavior_actions=next_behavior_actions,
            cloning_actions=stored_cloning_actions,
            priority_boost=priority_boost,
        )
        self._maybe_run_actor_offline_bc_pretraining(global_learning_step)

        if len(self.replay_buffer) < self.batch_size:
            return
        if not self._should_train_on_step(initial_exploration_done, global_learning_step):
            return
        # The runtime schedules targets by environment step. Carry its request
        # to the next delayed actor update, which uses the critic-update clock.
        self._target_update_pending |= bool(update_target_step)
        if not update_step:
            return

        if hasattr(self.replay_buffer, "sample_with_policy_and_cloning_actions"):
            (
                states,
                actions_all,
                rewards_all,
                next_states,
                dones_all,
                behavior_actions_all,
                next_behavior_actions_all,
                cloning_actions_all,
            ) = self.replay_buffer.sample_with_policy_and_cloning_actions()
        elif hasattr(self.replay_buffer, "sample_with_policy_context_actions"):
            states, actions_all, rewards_all, next_states, dones_all, behavior_actions_all, next_behavior_actions_all = (
                self.replay_buffer.sample_with_policy_context_actions()
            )
            cloning_actions_all = behavior_actions_all
        elif hasattr(self.replay_buffer, "sample_with_behavior_actions"):
            states, actions_all, rewards_all, next_states, dones_all, behavior_actions_all = (
                self.replay_buffer.sample_with_behavior_actions()
            )
            next_behavior_actions_all = behavior_actions_all
            cloning_actions_all = behavior_actions_all
        else:
            states, actions_all, rewards_all, next_states, dones_all = self.replay_buffer.sample()
            behavior_actions_all = actions_all
            next_behavior_actions_all = actions_all
            cloning_actions_all = behavior_actions_all

        raw_rewards_all = torch.stack(rewards_all).to(self.device, dtype=torch.float32, non_blocking=True)
        individual_rewards_all = self._normalize_reward_tensor(raw_rewards_all)
        rewards_all = self._critic_training_rewards(individual_rewards_all)
        dones_all = dones_all.to(self.device, dtype=torch.float32, non_blocking=True)
        states = [state.to(self.device, non_blocking=True) for state in states]
        actions_all = [action.to(self.device, non_blocking=True) for action in actions_all]
        behavior_actions_all = [action.to(self.device, non_blocking=True) for action in behavior_actions_all]
        next_behavior_actions_all = [action.to(self.device, non_blocking=True) for action in next_behavior_actions_all]
        cloning_actions_all = [action.to(self.device, non_blocking=True) for action in cloning_actions_all]
        next_states = [state.to(self.device, non_blocking=True) for state in next_states]

        global_state = torch.cat(states, dim=1)
        global_next_state = torch.cat(next_states, dim=1)
        global_actions = self._critic_action_features(
            actions_all,
            behavior_actions_all,
        )

        with torch.no_grad():
            next_policy_actions = []
            for agent_idx in range(self.num_agents):
                next_action = self._policy_action_from_actor_output(
                    agent_idx,
                    self.actor_targets[agent_idx](next_states[agent_idx]),
                    base_action=next_behavior_actions_all[agent_idx],
                    global_learning_step=global_learning_step,
                )
                next_action = self._add_target_policy_smoothing(agent_idx, next_action)
                next_policy_actions.append(next_action)
            global_next_actions = self._critic_action_features(
                next_policy_actions,
                next_behavior_actions_all,
            )

            q_targets = []
            bootstrap_gamma = self._sampled_bootstrap_discount()
            for agent_idx in range(self.num_agents):
                q1_next = self.critic_targets[agent_idx](global_next_state, global_next_actions)
                q2_next = self.critic_targets_2[agent_idx](global_next_state, global_next_actions)
                q_next = torch.minimum(q1_next, q2_next)
                target = rewards_all[agent_idx] + bootstrap_gamma * q_next * (1 - dones_all[agent_idx])
                if self.critic_target_clip_abs > 0.0:
                    target = torch.clamp(target, -self.critic_target_clip_abs, self.critic_target_clip_abs)
                q_targets.append(target)

        critics_updated = True
        critic_loss_values: List[float] = []
        critic_2_loss_values: List[float] = []
        critic_td_abs_values: List[float] = []
        critic_gap_values: List[float] = []
        critic_grad_norm_values: List[float] = []
        q1_expected_tensors: List[torch.Tensor] = []
        q2_expected_tensors: List[torch.Tensor] = []

        for agent_idx in range(self.num_agents):
            critic_1 = self.critics[agent_idx]
            critic_2 = self.critics_2[agent_idx]
            optimizer_1 = self.critic_optimizers[agent_idx]
            optimizer_2 = self.critic_optimizers_2[agent_idx]
            target = q_targets[agent_idx]

            with autocast(device_type=self.device.type, enabled=self.use_amp):
                q1_expected = critic_1(global_state, global_actions)
                q2_expected = critic_2(global_state, global_actions)
                critic_1_loss = self._critic_loss(q1_expected, target)
                critic_2_loss = self._critic_loss(q2_expected, target)
                critic_loss = critic_1_loss + critic_2_loss

            optimizer_1.zero_grad(set_to_none=True)
            optimizer_2.zero_grad(set_to_none=True)
            self.scaler.scale(critic_loss).backward()
            self.scaler.unscale_(optimizer_1)
            self.scaler.unscale_(optimizer_2)
            grad_norm = clip_grad_norm_(
                [*critic_1.parameters(), *critic_2.parameters()],
                max_norm=1.0,
            )
            scale_before = self.scaler.get_scale() if self.use_amp else None
            self.scaler.step(optimizer_1)
            self.scaler.step(optimizer_2)
            self.scaler.update()
            if scale_before is not None and self.scaler.get_scale() < scale_before:
                critics_updated = False

            critic_loss_values.append(float(critic_1_loss.detach().item()))
            critic_2_loss_values.append(float(critic_2_loss.detach().item()))
            critic_td_abs_values.append(float((q1_expected.detach() - target.detach()).abs().mean().item()))
            critic_gap_values.append(float((q1_expected.detach() - q2_expected.detach()).abs().mean().item()))
            critic_grad_norm_values.append(float(grad_norm))
            q1_expected_tensors.append(q1_expected.detach())
            q2_expected_tensors.append(q2_expected.detach())

        should_log_step_metrics = self._should_log_training_step(global_learning_step)

        with torch.no_grad():
            detached_policy_actions = [
                self._policy_action_from_actor_output(
                    agent_idx,
                    actor(state),
                    base_action=behavior_actions_all[agent_idx],
                    global_learning_step=global_learning_step,
                ).detach()
                for agent_idx, (actor, state) in enumerate(zip(self.actors, states))
            ]

        if critics_updated:
            self.critic_update_count += 1
        actor_update_due = critics_updated and self.critic_update_count % self.actor_update_interval == 0
        total_actor_loss = 0.0
        actor_loss_values: List[float] = []
        actor_policy_loss_values: List[float] = []
        actor_policy_loss_weighted_values: List[float] = []
        actor_policy_loss_scale_values: List[float] = []
        actor_policy_q_abs_mean_values: List[float] = []
        actor_grad_norm_values: List[float] = []
        actor_bc_values: List[float] = []
        actor_bc_ev_values: List[float] = []
        actor_bc_storage_values: List[float] = []
        actor_bc_deferrable_values: List[float] = []
        actor_bc_other_values: List[float] = []
        actor_bc_extra_loss_values: List[float] = []
        actor_bc_extra_grad_norm_values: List[float] = []
        actor_reg_values: List[float] = []
        actor_residual_delta_l2_values: List[float] = []
        actor_storage_smoothness_values: List[float] = []
        actor_auxiliary_loss_values: List[float] = []
        actor_behavior_cloning_effective_weight = self._actor_behavior_cloning_effective_weight(
            global_learning_step
        )
        actor_policy_loss_effective_weight = self._actor_policy_loss_effective_weight(
            global_learning_step
        )
        actor_behavior_cloning_extra_updates = (
            self._actor_behavior_cloning_extra_updates_for_step(
                global_learning_step,
                actor_behavior_cloning_effective_weight,
            )
        )

        if actor_update_due:
            for agent_idx, (actor, critic, optimizer) in enumerate(
                zip(self.actors, self.critics, self.actor_optimizers)
            ):
                extra_losses, extra_grad_norms = (
                    self._run_actor_behavior_cloning_extra_updates(
                        agent_num=agent_idx,
                        actor=actor,
                        actor_optimizer=optimizer,
                        observations=states[agent_idx],
                        behavior_actions=behavior_actions_all[agent_idx],
                        cloning_actions=cloning_actions_all[agent_idx],
                        behavior_cloning_weight=(
                            actor_behavior_cloning_effective_weight
                        ),
                        extra_updates=actor_behavior_cloning_extra_updates,
                    )
                )
                actor_bc_extra_loss_values.extend(extra_losses)
                actor_bc_extra_grad_norm_values.extend(extra_grad_norms)
                predicted_action = self._policy_action_from_actor_output(
                    agent_idx,
                    actor(states[agent_idx]),
                    base_action=behavior_actions_all[agent_idx],
                    global_learning_step=global_learning_step,
                )
                joint_policy_actions = list(detached_policy_actions)
                joint_policy_actions[agent_idx] = predicted_action
                global_predicted_actions = self._critic_action_features(
                    joint_policy_actions,
                    behavior_actions_all,
                )

                with autocast(device_type=self.device.type, enabled=self.use_amp):
                    (
                        actor_policy_loss,
                        actor_policy_loss_for_optimization,
                        actor_policy_loss_scale,
                        actor_policy_q_abs_mean,
                    ) = self._actor_policy_loss_from_critic(
                        critic,
                        global_state,
                        global_predicted_actions,
                    )
                    weighted_actor_policy_loss = (
                        actor_policy_loss_effective_weight * actor_policy_loss_for_optimization
                    )
                    (
                        _action_l2,
                        _action_saturation,
                        _storage_action_l2,
                        storage_smoothness_l2,
                        _ev_v2g_action_l2,
                        _ev_v2g_action_mass,
                        actor_regularization,
                    ) = self._actor_action_regularization_terms(
                        agent_idx,
                        predicted_action,
                        base_action=behavior_actions_all[agent_idx],
                        state=states[agent_idx],
                    )
                    actor_auxiliary_loss = self._actor_auxiliary_prediction_loss(
                        agent_idx,
                        actor,
                        states[agent_idx],
                        next_states[agent_idx],
                    )
                    behavior_cloning_loss = self._actor_behavior_cloning_loss(
                        agent_idx,
                        predicted_action,
                        cloning_actions_all[agent_idx],
                        base_action=behavior_actions_all[agent_idx],
                    )
                    (
                        behavior_cloning_ev_loss,
                        behavior_cloning_storage_loss,
                        behavior_cloning_deferrable_loss,
                        behavior_cloning_other_loss,
                    ) = self._actor_behavior_cloning_type_losses(
                        agent_idx,
                        predicted_action,
                        cloning_actions_all[agent_idx],
                    )
                    residual_delta_l2 = self._residual_delta_l2(
                        agent_idx,
                        predicted_action,
                        behavior_actions_all[agent_idx],
                    )
                    behavior_cloning_regularization = (
                        actor_behavior_cloning_effective_weight * behavior_cloning_loss
                    )
                    auxiliary_regularization = (
                        float(getattr(self, "actor_auxiliary_loss_weight", 0.0)) * actor_auxiliary_loss
                    )
                    actor_loss = (
                        weighted_actor_policy_loss
                        + actor_regularization
                        + behavior_cloning_regularization
                        + auxiliary_regularization
                    )

                optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(actor_loss).backward()
                self.scaler.unscale_(optimizer)
                actor_grad_norm = clip_grad_norm_(actor.parameters(), max_norm=1.0)
                self.scaler.step(optimizer)
                self.scaler.update()

                with torch.no_grad():
                    detached_policy_actions[agent_idx] = self._policy_action_from_actor_output(
                        agent_idx,
                        actor(states[agent_idx]),
                        base_action=behavior_actions_all[agent_idx],
                        global_learning_step=global_learning_step,
                    ).detach()

                total_actor_loss += float(actor_loss.detach().item())
                actor_loss_values.append(float(actor_loss.detach().item()))
                actor_policy_loss_values.append(float(actor_policy_loss.detach().item()))
                actor_policy_loss_weighted_values.append(float(weighted_actor_policy_loss.detach().item()))
                actor_policy_loss_scale_values.append(float(actor_policy_loss_scale.detach().item()))
                actor_policy_q_abs_mean_values.append(float(actor_policy_q_abs_mean.detach().item()))
                actor_reg_values.append(float(actor_regularization.detach().item()))
                actor_bc_values.append(float(behavior_cloning_loss.detach().item()))
                actor_bc_ev_values.append(float(behavior_cloning_ev_loss.detach().item()))
                actor_bc_storage_values.append(float(behavior_cloning_storage_loss.detach().item()))
                actor_bc_deferrable_values.append(float(behavior_cloning_deferrable_loss.detach().item()))
                actor_bc_other_values.append(float(behavior_cloning_other_loss.detach().item()))
                actor_residual_delta_l2_values.append(float(residual_delta_l2.detach().item()))
                actor_storage_smoothness_values.append(float(storage_smoothness_l2.detach().item()))
                actor_auxiliary_loss_values.append(float(actor_auxiliary_loss.detach().item()))
                actor_grad_norm_values.append(float(actor_grad_norm))

                if self._target_update_pending:
                    self._soft_update(actor, self.actor_targets[agent_idx], self.tau)
                    self._soft_update(self.critics[agent_idx], self.critic_targets[agent_idx], self.tau)
                    self._soft_update(self.critics_2[agent_idx], self.critic_targets_2[agent_idx], self.tau)
            self._target_update_pending = False
        else:
            actor_loss_values = [0.0 for _ in range(self.num_agents)]
            actor_policy_loss_values = [0.0 for _ in range(self.num_agents)]
            actor_policy_loss_weighted_values = [0.0 for _ in range(self.num_agents)]
            actor_policy_loss_scale_values = [1.0 for _ in range(self.num_agents)]
            actor_policy_q_abs_mean_values = [0.0 for _ in range(self.num_agents)]
            actor_reg_values = [0.0 for _ in range(self.num_agents)]
            actor_bc_values = [0.0 for _ in range(self.num_agents)]
            actor_bc_ev_values = [0.0 for _ in range(self.num_agents)]
            actor_bc_storage_values = [0.0 for _ in range(self.num_agents)]
            actor_bc_deferrable_values = [0.0 for _ in range(self.num_agents)]
            actor_bc_other_values = [0.0 for _ in range(self.num_agents)]
            actor_residual_delta_l2_values = [0.0 for _ in range(self.num_agents)]
            actor_storage_smoothness_values = [0.0 for _ in range(self.num_agents)]
            actor_auxiliary_loss_values = [0.0 for _ in range(self.num_agents)]
            actor_grad_norm_values = [0.0 for _ in range(self.num_agents)]

        if not actor_bc_extra_loss_values:
            actor_bc_extra_loss_values = [0.0]
        if not actor_bc_extra_grad_norm_values:
            actor_bc_extra_grad_norm_values = [0.0]

        if should_log_step_metrics and self.training_diagnostics_enabled:
            q1_flat = torch.cat([tensor.reshape(-1) for tensor in q1_expected_tensors])
            q2_flat = torch.cat([tensor.reshape(-1) for tensor in q2_expected_tensors])
            q_target_flat = torch.cat([target.reshape(-1) for target in q_targets])
            policy_deviation_metrics = self._tensor_action_deviation_metrics(
                detached_policy_actions,
                behavior_actions_all,
                prefix="MATD3/policy_vs_teacher",
            )
            replay_deviation_metrics = self._tensor_action_deviation_metrics(
                actions_all,
                behavior_actions_all,
                prefix="MATD3/replay_vs_teacher",
            )
            metrics: Dict[str, float] = {
                "MATD3/critic_1_loss_mean": float(np.mean(critic_loss_values)),
                "MATD3/critic_2_loss_mean": float(np.mean(critic_2_loss_values)),
                "MATD3/critic_loss_mean": float(np.mean(critic_loss_values) + np.mean(critic_2_loss_values)),
                "MATD3/critic_td_abs_mean": float(np.mean(critic_td_abs_values)),
                "MATD3/critic_gap_abs_mean": float(np.mean(critic_gap_values)),
                "MATD3/critic_grad_norm_mean": float(np.mean(critic_grad_norm_values)),
                "MATD3/actor_update_performed": float(actor_update_due),
                "MATD3/actor_loss_mean": float(np.mean(actor_loss_values)),
                "MATD3/actor_policy_loss_mean": float(np.mean(actor_policy_loss_values)),
                "MATD3/actor_policy_loss_weighted_mean": float(np.mean(actor_policy_loss_weighted_values)),
                "MATD3/actor_policy_loss_effective_weight": float(actor_policy_loss_effective_weight),
                "MATD3/actor_policy_loss_normalization_enabled": float(
                    getattr(self, "actor_policy_loss_normalization", False)
                ),
                "MATD3/actor_policy_loss_scale_mean": float(np.mean(actor_policy_loss_scale_values)),
                "MATD3/actor_policy_q_abs_mean": float(np.mean(actor_policy_q_abs_mean_values)),
                "MATD3/actor_regularization_loss_mean": float(np.mean(actor_reg_values)),
                "MATD3/actor_residual_delta_l2_mean": float(np.mean(actor_residual_delta_l2_values)),
                "MATD3/actor_storage_smoothness_l2_mean": float(np.mean(actor_storage_smoothness_values)),
                "MATD3/actor_auxiliary_loss_mean": float(np.mean(actor_auxiliary_loss_values)),
                "MATD3/actor_behavior_cloning_loss_mean": float(np.mean(actor_bc_values)),
                "MATD3/actor_behavior_cloning_ev_loss_mean": float(np.mean(actor_bc_ev_values)),
                "MATD3/actor_behavior_cloning_storage_loss_mean": float(
                    np.mean(actor_bc_storage_values)
                ),
                "MATD3/actor_behavior_cloning_deferrable_loss_mean": float(
                    np.mean(actor_bc_deferrable_values)
                ),
                "MATD3/actor_behavior_cloning_other_loss_mean": float(np.mean(actor_bc_other_values)),
                "MATD3/actor_behavior_cloning_effective_weight": float(
                    actor_behavior_cloning_effective_weight
                ),
                "MATD3/actor_behavior_cloning_extra_updates": float(
                    actor_behavior_cloning_extra_updates
                ),
                "MATD3/actor_behavior_cloning_extra_loss_mean": float(
                    np.mean(actor_bc_extra_loss_values)
                ),
                "MATD3/actor_behavior_cloning_extra_grad_norm_mean": float(
                    np.mean(actor_bc_extra_grad_norm_values)
                ),
                "MATD3/critic_action_input_mode_final_base_delta": float(
                    getattr(self, "critic_action_input_mode", "final")
                    in {"final_base_delta", "final_base_delta_normalized"}
                ),
                "MATD3/critic_action_input_mode_delta_normalized": float(
                    getattr(self, "critic_action_input_mode", "final") == "final_base_delta_normalized"
                ),
                "MATD3/residual_policy_enabled": float(
                    getattr(self, "residual_policy_enabled", False)
                ),
                "MATD3/residual_action_scale_effective": float(
                    getattr(self, "_last_residual_action_scale", 0.0)
                ),
                "MATD3/actor_grad_norm_mean": float(np.mean(actor_grad_norm_values)),
                "MATD3/q1_expected_mean": float(q1_flat.mean().item()),
                "MATD3/q2_expected_mean": float(q2_flat.mean().item()),
                "MATD3/q_min_expected_mean": float(torch.minimum(q1_flat, q2_flat).mean().item()),
                "MATD3/q_target_mean": float(q_target_flat.mean().item()),
                "MATD3/reward_raw_mean": float(raw_rewards_all.mean().item()),
                "MATD3/reward_train_mean": float(rewards_all.mean().item()),
                "MATD3/reward_train_std": float(rewards_all.std(unbiased=False).item()),
                "MATD3/reward_individual_train_std": float(
                    individual_rewards_all.std(unbiased=False).item()
                ),
                "MATD3/critic_team_reward_mix": float(
                    getattr(self, "critic_team_reward_mix", 0.0)
                ),
                "MATD3/replay_buffer_size": float(len(self.replay_buffer)),
                "MATD3/replay_push_count": float(getattr(self, "_replay_push_count", 0)),
                "MATD3/n_step_returns": float(getattr(self, "n_step_returns", 1)),
                "MATD3/n_step_queue_size": float(getattr(self, "_last_n_step_queue_size", 0)),
                "MATD3/target_policy_smoothing": float(getattr(self, "target_policy_smoothing", False)),
                "MATD3/target_policy_noise": float(getattr(self, "target_policy_noise", 0.0)),
                "MATD3/target_policy_noise_clip": float(getattr(self, "target_policy_noise_clip", 0.0)),
                "MATD3/actor_update_interval": float(getattr(self, "actor_update_interval", 1)),
                "MATD3/training_step_time": time.time() - update_start_time,
            }
            if self.training_diagnostics_detail == "per_agent":
                for agent_idx in range(self.num_agents):
                    metrics[f"MATD3/critic_1_loss_agent_{agent_idx}"] = critic_loss_values[agent_idx]
                    metrics[f"MATD3/critic_2_loss_agent_{agent_idx}"] = critic_2_loss_values[agent_idx]
                    metrics[f"MATD3/critic_gap_abs_agent_{agent_idx}"] = critic_gap_values[agent_idx]
                    metrics[f"MATD3/actor_loss_agent_{agent_idx}"] = actor_loss_values[agent_idx]
                    metrics[f"MATD3/actor_behavior_cloning_loss_agent_{agent_idx}"] = actor_bc_values[
                        agent_idx
                    ]
                    metrics[f"MATD3/actor_behavior_cloning_ev_loss_agent_{agent_idx}"] = (
                        actor_bc_ev_values[agent_idx]
                    )
                    metrics[f"MATD3/actor_behavior_cloning_storage_loss_agent_{agent_idx}"] = (
                        actor_bc_storage_values[agent_idx]
                    )
                    metrics[f"MATD3/actor_behavior_cloning_deferrable_loss_agent_{agent_idx}"] = (
                        actor_bc_deferrable_values[agent_idx]
                    )
                    metrics[f"MATD3/actor_behavior_cloning_other_loss_agent_{agent_idx}"] = (
                        actor_bc_other_values[agent_idx]
                    )
            metrics.update(policy_deviation_metrics)
            metrics.update(replay_deviation_metrics)
            self._record_training_metrics(metrics, global_learning_step)

    def get_diagnostic_metrics(self) -> Dict[str, float]:
        metrics = super().get_diagnostic_metrics()
        projections = self._last_joint_local_action_projections
        metrics.update(
            {
                "MATD3/enabled": 1.0,
                "MATD3/target_policy_smoothing": float(getattr(self, "target_policy_smoothing", False)),
                "MATD3/actor_update_interval": float(getattr(self, "actor_update_interval", 1)),
                "MATD3/local_price_conditioning_enabled": float(
                    self._joint_local_price_conditioning_enabled
                ),
                "MATD3/local_price_context_non_neutral": float(
                    self._last_joint_local_price_context_non_neutral
                ),
                "MATD3/local_price_clipping_count": float(
                    sum(
                        diagnostics.clipping_count
                        for diagnostics in self._last_joint_local_price_diagnostics
                    )
                ),
                "MATD3/local_action_safety_enabled": float(
                    self._joint_local_action_safety_enabled
                ),
                "MATD3/local_action_safety_interventions": float(
                    sum(len(result.interventions) for result in projections)
                ),
                "MATD3/local_action_safety_infeasible": float(
                    sum(len(result.infeasible_reasons) for result in projections)
                ),
            }
        )
        return metrics

    def export_artifacts(
        self,
        output_dir: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if (
            self._joint_local_action_safety_enabled
            and not self._joint_local_action_safety_runtime_only_export
        ):
            raise RuntimeError(
                "MATD3 local action safety is not embedded in the ONNX actors. "
                "Set local_action_safety_runtime_only_export=true only for "
                "non-deployable experiment evidence, or implement a composite bundle."
            )
        metadata = super().export_artifacts(output_dir, context)
        if self._joint_local_action_safety_enabled:
            for artifact in metadata.get("artifacts", []):
                artifact.setdefault("config", {}).update(
                    {
                        "deployable": False,
                        "requires_runtime_local_action_safety": True,
                        "runtime_only_reason": (
                            "external_residual_base_policy_and_local_safety_projector"
                        ),
                    }
                )
        return metadata

    def save_checkpoint(self, output_dir: str, step: int) -> str:
        checkpoint_mode = str(getattr(self, "checkpoint_mode", "full") or "full")
        checkpoint: Dict[str, Any] = {
            "checkpoint_version": 2,
            "checkpoint_mode": checkpoint_mode,
            "algorithm": "MATD3",
            "num_agents": int(self.num_agents),
            "observation_dimensions": list(getattr(self, "observation_dimension", [])),
            "action_dimensions": list(getattr(self, "action_dimension", [])),
            "step": int(step),
        }
        if checkpoint_mode == "full":
            checkpoint["critic_update_count"] = int(getattr(self, "critic_update_count", 0))
            checkpoint["target_update_pending"] = bool(getattr(self, "_target_update_pending", False))
        if checkpoint_mode == "inference":
            # The actors are only one part of a residual MATD3 policy.  Its
            # deterministic action authority is scheduled from
            # ``exploration_step`` as well, so an actor-only checkpoint that
            # resets this value to zero does not reproduce the exported leaf.
            # Keep this small operational state separate from trainable
            # replay/optimizer/exploration state.
            checkpoint["inference_policy_state"] = {
                "exploration_step": int(getattr(self, "exploration_step", step)),
            }
        for agent_idx in range(self.num_agents):
            checkpoint[f"actor_state_dict_{agent_idx}"] = self.actors[agent_idx].state_dict()
            if agent_idx < len(getattr(self, "actor_aux_heads", [])):
                checkpoint[f"actor_aux_head_state_dict_{agent_idx}"] = self.actor_aux_heads[agent_idx].state_dict()
            if checkpoint_mode == "inference":
                continue
            checkpoint[f"actor_target_state_dict_{agent_idx}"] = self.actor_targets[agent_idx].state_dict()
            checkpoint[f"critic_state_dict_{agent_idx}"] = self.critics[agent_idx].state_dict()
            checkpoint[f"critic_2_state_dict_{agent_idx}"] = self.critics_2[agent_idx].state_dict()
            checkpoint[f"critic_target_state_dict_{agent_idx}"] = self.critic_targets[agent_idx].state_dict()
            checkpoint[f"critic_target_2_state_dict_{agent_idx}"] = self.critic_targets_2[agent_idx].state_dict()
            checkpoint[f"actor_optimizer_state_dict_{agent_idx}"] = self.actor_optimizers[agent_idx].state_dict()
            checkpoint[f"critic_optimizer_state_dict_{agent_idx}"] = self.critic_optimizers[agent_idx].state_dict()
            checkpoint[f"critic_optimizer_2_state_dict_{agent_idx}"] = self.critic_optimizers_2[agent_idx].state_dict()

        if checkpoint_mode == "inference":
            output_dir_path = Path(output_dir)
            output_dir_path.mkdir(parents=True, exist_ok=True)
            latest_path = output_dir_path / (
                getattr(self, "checkpoint_artifact", None) or "latest_checkpoint.pth"
            )
            torch.save(checkpoint, latest_path)
            logger.info("MATD3 inference checkpoint saved at step {} -> {}", step, latest_path)
            return str(latest_path)

        if hasattr(self.replay_buffer, "get_state"):
            checkpoint["replay_buffer"] = self.replay_buffer.get_state()
        checkpoint["exploration_state"] = {
            "sigma": float(getattr(self, "sigma", 0.0)),
            "exploration_step": int(getattr(self, "exploration_step", 0)),
        }
        checkpoint["reward_normalization_state"] = {
            "enabled": bool(getattr(self, "reward_normalization_enabled", False)),
            "count": int(getattr(self, "reward_norm_count", 0)),
            "mean": float(getattr(self, "reward_norm_mean", 0.0)),
            "m2": float(getattr(self, "reward_norm_m2", 0.0)),
        }
        checkpoint["rng_state"] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

        output_dir_path = Path(output_dir)
        output_dir_path.mkdir(parents=True, exist_ok=True)
        latest_path = output_dir_path / (self.checkpoint_artifact or "latest_checkpoint.pth")
        torch.save(checkpoint, latest_path)
        return str(latest_path)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        checkpoint_file = Path(checkpoint_path)
        if not checkpoint_file.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_file}")

        checkpoint = torch.load(checkpoint_file, map_location=self.device, weights_only=False)
        checkpoint_mode = str(checkpoint.get("checkpoint_mode", "full") or "full")
        if checkpoint_mode not in {"full", "inference"}:
            raise ValueError(f"Unsupported MATD3 checkpoint_mode={checkpoint_mode!r}.")
        if checkpoint_mode == "inference" and not bool(getattr(self, "frozen", False)):
            raise RuntimeError(
                "MATD3 inference checkpoints contain actors only and may be loaded "
                "only into a frozen pipeline stage."
            )
        saved_num_agents = checkpoint.get("num_agents")
        if saved_num_agents is not None and int(saved_num_agents) != int(self.num_agents):
            raise ValueError(
                "MATD3 checkpoint actor count does not match the configured topology "
                f"({saved_num_agents} != {self.num_agents})."
            )
        restore_optimizers = checkpoint_mode == "full" and bool(
            getattr(self, "restore_optimizers", not self.fine_tune)
        )
        self.critic_update_count = self._checkpoint_critic_updates(checkpoint) if restore_optimizers else 0
        self._target_update_pending = restore_optimizers and bool(checkpoint.get("target_update_pending", False))
        for agent_idx in range(self.num_agents):
            self.actors[agent_idx].load_state_dict(checkpoint[f"actor_state_dict_{agent_idx}"])
            self.actor_targets[agent_idx].load_state_dict(
                checkpoint.get(f"actor_target_state_dict_{agent_idx}", checkpoint[f"actor_state_dict_{agent_idx}"])
            )
            aux_state = checkpoint.get(f"actor_aux_head_state_dict_{agent_idx}")
            if aux_state is not None and agent_idx < len(getattr(self, "actor_aux_heads", [])):
                self.actor_aux_heads[agent_idx].load_state_dict(aux_state)
            if checkpoint_mode == "inference":
                continue
            self.critics[agent_idx].load_state_dict(checkpoint[f"critic_state_dict_{agent_idx}"])
            self.critics_2[agent_idx].load_state_dict(checkpoint[f"critic_2_state_dict_{agent_idx}"])
            self.critic_targets[agent_idx].load_state_dict(
                checkpoint.get(f"critic_target_state_dict_{agent_idx}", checkpoint[f"critic_state_dict_{agent_idx}"])
            )
            self.critic_targets_2[agent_idx].load_state_dict(
                checkpoint.get(
                    f"critic_target_2_state_dict_{agent_idx}",
                    checkpoint[f"critic_2_state_dict_{agent_idx}"],
                )
            )
            if restore_optimizers:
                self.actor_optimizers[agent_idx].load_state_dict(
                    checkpoint[f"actor_optimizer_state_dict_{agent_idx}"]
                )
                self.critic_optimizers[agent_idx].load_state_dict(
                    checkpoint[f"critic_optimizer_state_dict_{agent_idx}"]
                )
                self.critic_optimizers_2[agent_idx].load_state_dict(
                    checkpoint[f"critic_optimizer_2_state_dict_{agent_idx}"]
                )

        if checkpoint_mode == "inference":
            inference_policy_state = checkpoint.get("inference_policy_state")
            if isinstance(inference_policy_state, dict):
                inference_step = int(
                    inference_policy_state.get(
                        "exploration_step",
                        checkpoint.get("step", 0),
                    )
                    or 0
                )
            else:
                # Backward compatibility for the historical actor-only V5
                # checkpoint.  Its top-level step is sufficient to recover
                # the saturated residual-authority schedule.
                inference_step = int(checkpoint.get("step", 0) or 0)
            self.exploration_step = max(
                int(getattr(self, "exploration_step", 0) or 0),
                inference_step,
            )
            logger.info(
                "Frozen MATD3 actors loaded from inference checkpoint {} "
                "with operational step {}",
                checkpoint_file,
                self.exploration_step,
            )
            return

        if "replay_buffer" in checkpoint and bool(
            getattr(self, "restore_replay_buffer", not self.reset_replay_buffer)
        ):
            self.replay_buffer.set_state(checkpoint["replay_buffer"])

        exploration_state = checkpoint.get("exploration_state")
        if bool(getattr(self, "restore_exploration_state", True)) and isinstance(
            exploration_state, dict
        ):
            self.sigma = float(exploration_state.get("sigma", self.sigma))
            self.exploration_step = int(exploration_state.get("exploration_step", self.exploration_step))

        reward_norm_state = checkpoint.get("reward_normalization_state")
        if bool(getattr(self, "restore_reward_normalizer", True)) and isinstance(
            reward_norm_state, dict
        ):
            self.reward_norm_count = int(reward_norm_state.get("count", self.reward_norm_count))
            self.reward_norm_mean = float(reward_norm_state.get("mean", self.reward_norm_mean))
            self.reward_norm_m2 = float(reward_norm_state.get("m2", self.reward_norm_m2))

        rng_state = checkpoint.get("rng_state")
        if bool(getattr(self, "restore_exploration_state", True)) and isinstance(
            rng_state, dict
        ):
            if rng_state.get("python") is not None:
                random.setstate(rng_state["python"])
            if rng_state.get("numpy") is not None:
                np.random.set_state(rng_state["numpy"])
            if rng_state.get("torch") is not None:
                torch.set_rng_state(rng_state["torch"].cpu())
            if rng_state.get("torch_cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([state.cpu() for state in rng_state["torch_cuda"]])

        if self.freeze_pretrained_layers:
            self.freeze_layers(freeze_actor=True, freeze_critic=False)

        logger.info("MATD3 checkpoint loaded from {}", checkpoint_file)
