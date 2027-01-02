"""The single simulation/training/evaluation loop, shared by every agent."""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import TYPE_CHECKING, Any, Dict, Mapping

import numpy as np
import psutil
import torch
from loguru import logger

from algorithms.runtime.randomness import call_hook
from algorithms.runtime.simulator import SimulatorAdapter
from algorithms.runtime.tracking import metrics_active, mlflow

if TYPE_CHECKING:
    from algorithms.runtime.controller import SimulationController


class _EpisodeTiming:
    """Sum disjoint phases across all steps, independently of log sampling.

    The legacy env_step_seconds includes the surrounding runtime (calendar,
    recording, etc.). Only the adapter's own elapsed time is split here.
    Step_Duration ends before progress and metrics logging. Model finalization
    is outside the last step and may include a partial learning update.
    """

    def __init__(self):
        self.steps = 0
        self.totals = Counter()

    def observe(self, metrics, duration, update):
        self.steps += 1
        self.totals["step"] += duration
        self.totals["update"] += update
        accounted = update
        for phase in ("predict", "audit_before", "simulator", "adapter", "audit_after"):
            key = f"Runtime/{phase}_seconds"
            if key in metrics:
                self.totals[phase] += metrics[key]
                accounted += metrics[key]
        self.totals["other"] += duration - accounted

    def metrics(self):
        return {
            "Runtime/episode_steps": self.steps,
            **{f"Runtime/episode_{k}_seconds": v for k, v in self.totals.items()},
        }


class RewardStatistics:
    """Online, position-wise statistics for variable-width reward vectors."""

    def __init__(self):
        self.sums = np.zeros(0)
        self.counts = np.zeros(0, dtype=np.int64)
        self.minima = np.zeros(0)
        self.maxima = np.zeros(0)

    def observe(self, rewards):
        values = np.asarray(rewards, dtype=np.float64).reshape(-1)
        n = len(values)
        extra = n - len(self.counts)
        if extra > 0:
            self.sums = np.pad(self.sums, (0, extra))
            self.counts = np.pad(self.counts, (0, extra))
            self.minima = np.pad(self.minima, (0, extra), constant_values=np.inf)
            self.maxima = np.pad(self.maxima, (0, extra), constant_values=-np.inf)
        valid = ~np.isnan(values)
        self.counts[:n] += valid
        np.add(self.sums[:n], values, where=valid, out=self.sums[:n])
        np.fmin(self.minima[:n], values, out=self.minima[:n])
        np.fmax(self.maxima[:n], values, out=self.maxima[:n])

    def summary(self):
        return {
            "sum": self.sums,
            "mean": self.sums / np.maximum(self.counts, 1),
            "min": np.where(self.counts, self.minima, 0.0),
            "max": np.where(self.counts, self.maxima, 0.0),
        }


def run_episodes(
    self: "SimulationController",
    episodes=None,
    deterministic=None,
    deterministic_finish=None,
    *,
    collector=None,
):
    """
    Train agent with MLflow logging for rewards (per step and per agent), PyTorch GPU memory usage, and system usage.
    """
    if self.model is None:
        logger.error("Wrapper invoked without a model; aborting training.")
        raise ValueError("Model is not set. Use `set_model` to provide a model.")

    episodes = episodes or self.default_episodes
    deterministic_finish = deterministic_finish if deterministic_finish is not None else False
    deterministic = deterministic if deterministic is not None else False
    if not getattr(self, "_resume_episode", 0):
        self._episode_execution_history = []
    self.learning_step = getattr(self, "learning_step", 0)

    overall_rewards = RewardStatistics()
    tracking = self.config.get("tracking", {})
    progress_log_interval = tracking.get("log_progress_interval_seconds", 60.0)
    audit_settings = tracking.get("action_audit")
    audit_view = None
    if audit_settings:
        from algorithms.comparators.interface import ComparatorView
        from algorithms.configuration.common import ActionAuditConfig
        from algorithms.runtime.action_audit import RequestedActionAudit

        audit_config = ActionAuditConfig.model_validate(audit_settings)

    for episode in range(getattr(self, "_resume_episode", 0), episodes):
        self._at_episode_boundary = False
        start_episode_time = time.time()
        episode_deterministic = bool(deterministic) or (
            deterministic_finish and episode >= episodes - 1
        )
        if getattr(self, "community_episode_source", None) is not None:
            self.select_community_episode(episode, training=not episode_deterministic)
        if audit_settings and (audit_view is None or getattr(self, "community_episode", None)):
            # A calendar can replace every site. Its first attachment selects the
            # episode's forecast archive and commissioned service contracts.
            from algorithms.runtime.step_evidence import audit_view_for

            audit_view = audit_view_for(self.config, ComparatorView, audit_config, self.model)
        phase_name = "evaluation" if episode_deterministic else "training"
        logger.info("Starting {} episode {}/{}", phase_name, episode + 1, episodes)
        next_log_at = 0.0
        export_this_episode = self._configure_episode_exports(
            episode, episodes, deterministic=episode_deterministic
        )

        week_settings = (self.config.get("evaluation") or {}).get("comparison_week")
        self._entity_model_observations_direct = (
            not week_settings and self._can_use_direct_entity_model_observations()
        )
        self._write_phase_progress(
            phase="episode_reset_start",
            episode=episode,
            step=0,
            episode_total=episodes,
            step_total=None,
            global_step_total=None,
        )
        self._prepare_episode_reset()
        reset_options = {"seed": self.config["simulator"]["random_seed"]} if week_settings else {}
        raw_observations, reset_info = self.simulator.reset(**reset_options)
        if self._entity_interface_mode:
            self._entity_current_payload = raw_observations
            self._entity_current_info = dict(reset_info or {})
            self._entity_next_payload = None
            self._entity_step_info = {}
            observations = self._apply_entity_layout(
                raw_observations,
                force_attach=True,
                model_observations=self._entity_model_observations_direct,
            )
        else:
            observations = raw_observations
        if getattr(self, "community_episode", None) is not None:
            from algorithms.runtime.preflight import validate_environment_layout

            self.reset()
            validate_environment_layout(self.config, self)
        on_episode_start = getattr(self.model, "on_episode_start", None)
        if callable(on_episode_start):
            call_hook(
                self.model,
                "on_episode_start",
                stream="evaluation" if episode_deterministic else "learning",
                episode=episode,
                training=not episode_deterministic,
            )
        if episode_deterministic:
            from algorithms.export.references import begin_capture
            from algorithms.runtime.context import OutputPlan
            from algorithms.runtime.evaluation import policy_digest
            from algorithms.runtime.resume import leaves

            selections = []
            for path, unit in leaves(self.model):
                selector = getattr(unit, "select_evaluation_policy", None)
                selected = (
                    call_hook(unit, "select_evaluation_policy", stream="evaluation")
                    if callable(selector)
                    else {"selection": "final"}
                )
                selections.append({"path": path, **selected})
            final_policy = all(item["selection"] == "final" for item in selections)
            if OutputPlan.from_config(self.config).bundle:
                begin_capture(self.model, self.config)
            self.evaluated_policy = {
                "selection": "final" if final_policy else "validated_selection",
                "stages": selections,
                "sha256": policy_digest(self.model),
                "checkpoint": getattr(self.checkpoint_manager, "latest_entry", None)
                if final_policy
                else None,
                "seed": self.config.get("simulator", {}).get("random_seed"),
                "window": [
                    week_settings["start_time_step"]
                    if week_settings
                    else getattr(self.episode_tracker, "episode_start_time_step", None),
                    getattr(self.episode_tracker, "episode_end_time_step", None),
                ],
                "topology": self.describe_environment(),
            }

        self.episode_time_steps = self.episode_tracker.episode_time_steps
        self._record_episode_execution(
            episode=episode,
            deterministic=episode_deterministic,
            training=not episode_deterministic,
            export_enabled=export_this_episode,
        )
        episode_step_total, global_step_total = self._resolve_progress_totals(episodes)
        self._write_phase_progress(
            phase="episode_reset_end",
            episode=episode,
            step=0,
            episode_total=episodes,
            step_total=episode_step_total,
            global_step_total=global_step_total,
        )
        comparison = None
        if week_settings:
            from algorithms.runtime.comparison_week import WEEK, ComparisonWeek

            comparison = ComparisonWeek(week_settings)
            raw_observations, reset_info = comparison.begin(self, raw_observations, reset_info)
            self._entity_current_payload = raw_observations
            self._entity_current_info = reset_info
            observations = self._apply_entity_layout(
                raw_observations,
                force_attach=False,
                model_observations=self._entity_model_observations_direct,
            )
        recorder = None
        handover_step = (self.config.get("evaluation") or {}).get("bau_handover_time_step")
        if handover_step is not None:
            from algorithms.runtime.annual_handover import BAUHandoverRecorder

            recorder = BAUHandoverRecorder(self, handover_step)
        annual = getattr(self.model, "annual", False)
        if annual:
            from algorithms.runtime.action_audit import capture_applied_meter, read_applied_meter
            from algorithms.runtime.comparison_week import pass_service_boundary, stationary_energy

            records = [
                r for r in self.env.get_deferrable_service_audit()["records"] if r["included"]
            ]
            from algorithms.runtime.annual_handover import verify_annual_origin

            self.model.annual_origin = verify_annual_origin(self)
            pass_service_boundary(self, stationary_energy(self.env), records)
            annual_buildings = {building.name: building for building in self.env.buildings}
            annual_step_seconds = float(self.env.seconds_per_time_step)
        audit = (
            RequestedActionAudit(self, audit_view, episode, episode_deterministic)
            if audit_view is not None
            else None
        )
        decision_times = audit.decision_ns if audit is not None else None
        timing = _EpisodeTiming() if self.runtime_profiling_enabled else None
        if isinstance(self.simulator, SimulatorAdapter):
            self.simulator.profile_env_step = timing is not None
        episode_evidence = None
        if (
            timing is not None
            and audit is not None
            and str((self.config.get("metadata") or {}).get("run_name", "")).startswith(
                "tm312-lab-gpu-"
            )
        ):
            from algorithms.runtime.step_evidence import EpisodeEvidence

            episode_evidence = EpisodeEvidence()
        score = None
        if (
            episode_deterministic
            and comparison is None
            and self._entity_interface_mode
            and not annual
        ):
            from algorithms.runtime.validation_return import ValidationReturn

            score = ValidationReturn.for_episode(self, audited=audit is not None)
        track_collectors = collector is not None and not episode_deterministic
        parallel_training = track_collectors and bool(collector.workers)
        if track_collectors:
            collector.reset(episode)
            collector_guard_context = dict(
                episode=episode,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
            )
        terminated = False
        truncated = False
        time_step = comparison.start if comparison else 0
        episode_rewards = RewardStatistics()
        last_rewards = None
        transition_log = None
        transition_settings = tracking.get("offline_transitions")
        if transition_settings and episode_deterministic:
            from algorithms.runtime.offline_transitions import OfflineTransitionRecorder

            transition_log = OfflineTransitionRecorder(self, transition_settings, episode)
        recording = None
        if episode_deterministic and getattr(self.model, "_export_references", None) is not None:
            from algorithms.export.recorded import DecisionRecording, needs_recording

            if needs_recording(self.config.get("pipeline", [])):
                if getattr(self, "_offline_recording", None) is not None:
                    self._offline_recording.close()
                origin = getattr(self.episode_tracker, "episode_start_time_step", 0) or 0
                recording = self._offline_recording = DecisionRecording(episode, int(origin))

        while not (terminated or truncated):
            step_start_time = time.perf_counter()
            self.global_step += 1
            if not episode_deterministic:
                self.learning_step += 1
            should_profile_step = (
                self.runtime_profiling_enabled
                and self.global_step % self.runtime_profiling_interval == 0
            )
            step_profile_start_time = time.perf_counter() if should_profile_step else 0.0
            runtime_profile_metrics: Dict[str, float] = {}
            model_update_duration = 0.0
            logger.debug(
                "Global step {} (episode {}, timestep {})",
                self.global_step,
                episode,
                time_step,
            )
            self._write_phase_progress(
                phase="step_start",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
            )
            self._enforce_resource_guards(
                phase="step_start",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
            )

            step_observations = [np.asarray(obs, dtype=np.float64) for obs in observations]
            self._write_phase_progress(
                phase="predict_start",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
            )
            phase_start_time = time.perf_counter() if timing is not None else 0.0
            decision_start_ns = time.perf_counter_ns() if decision_times is not None else 0
            if audit is not None and audit.shared_observation:
                audit.prepare_decision(self)
            actions = self.predict(
                observations,
                deterministic=episode_deterministic,
                episode_step=time_step,
            )
            if episode_deterministic and time_step == (comparison.start if comparison else 0):
                if self.evaluated_policy["sha256"] is None:
                    self.evaluated_policy["sha256"] = policy_digest(self.model)
            if timing is not None:
                runtime_profile_metrics["Runtime/predict_seconds"] = (
                    time.perf_counter() - phase_start_time
                )
            self._write_phase_progress(
                phase="predict_end",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
            )
            self._write_phase_progress(
                phase="action_prepare_start",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
            )
            phase_start_time = time.perf_counter() if should_profile_step else 0.0
            self._last_proposed_actions = [np.asarray(row).copy() for row in actions]
            actions = self._clip_actions(actions)
            if recorder is not None:
                recorder.observe(self, actions)
            if episode_deterministic:
                from algorithms.export.references import capture_submission

                capture_submission(self.model, actions, time_step)
            if not self._entity_interface_mode:
                self.actions = actions
            logger.debug("Predicted actions: {}", actions)

            # Apply actions to CityLearn environment
            env_actions = self._to_env_actions(actions)
            decision_ns = (
                time.perf_counter_ns() - decision_start_ns if decision_times is not None else 0
            )
            if should_profile_step:
                runtime_profile_metrics["Runtime/action_prepare_seconds"] = (
                    time.perf_counter() - phase_start_time
                )
            self._write_phase_progress(
                phase="action_prepare_end",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
            )
            self._write_phase_progress(
                phase="env_step_start",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
            )
            requested_exceedance = None
            contract_issues = {}
            if timing is not None:
                runtime_profile_metrics["Runtime/audit_before_seconds"] = 0.0
                runtime_profile_metrics["Runtime/audit_after_seconds"] = 0.0
            if audit:
                period = "episode"
                if comparison:
                    period = (
                        "scored_week" if time_step < comparison.start + WEEK else "service_followup"
                    )
                if decision_times is not None:
                    decision_times[period].append(decision_ns)
                audit_start = time.perf_counter() if timing is not None else 0.0
                audit_record = audit.before(self, actions, time_step, period=period)
                if timing is not None:
                    runtime_profile_metrics["Runtime/audit_before_seconds"] = (
                        time.perf_counter() - audit_start
                    )
                contract_issues = {
                    site: row["contract_rating_issue"]
                    for site, row in audit_record["sites"].items()
                    if row.get("contract_rating_issue")
                }
                excesses = [
                    site["requested_exceedance_kwh"] for site in audit_record["sites"].values()
                ]
                if all(value is not None for value in excesses):
                    requested_exceedance = math.fsum(excesses)
            if requested_exceedance is None and not contract_issues:
                measure_request = getattr(self.model, "operating_request_exceedance", None)
                if callable(measure_request):
                    requested_exceedance = measure_request(self.env, actions)
            phase_start_time = time.perf_counter() if should_profile_step else 0.0
            if parallel_training:
                collector.dispatch()
                if should_profile_step:
                    runtime_profile_metrics["Runtime/extra_collectors_dispatch_seconds"] = (
                        time.perf_counter() - phase_start_time
                    )
                    phase_start_time = time.perf_counter()
            if recording is not None:
                # The successor can already contain a different set of sites and actuators.
                decision_buildings = tuple(self._resolve_building_names())
                decision_labels = tuple(tuple(row) for row in self.action_names)
            if annual and not audit:
                annual_meters = {
                    site: capture_applied_meter(annual_buildings[site])
                    for site in self.model.annual_replay
                }
            adapter_start = time.perf_counter() if timing is not None else 0.0
            simulator_step = self.simulator.step(env_actions)
            if timing is not None:
                elapsed = time.perf_counter() - adapter_start
                simulation = getattr(self.simulator, "last_env_step_seconds", None)
                if isinstance(simulation, float):
                    runtime_profile_metrics["Runtime/simulator_seconds"] = simulation
                    runtime_profile_metrics["Runtime/adapter_seconds"] = elapsed - simulation
            next_observations_raw, rewards, terminated, truncated, step_info = (
                simulator_step.as_tuple()
            )
            if getattr(self, "community_episode", None) is not None:
                softcps_terminated = terminated
                terminated, truncated = self.community_episode.boundary(
                    time_step, terminated, truncated
                )
                if softcps_terminated and not terminated:
                    step_info = {**step_info, "algorithms_calendar_truncation": True}
            if recording is not None:
                recording.append(time_step, decision_buildings, decision_labels, actions)
            self._last_step_duration_seconds = simulator_step.duration_seconds
            if should_profile_step:
                runtime_profile_metrics["Runtime/env_step_seconds"] = (
                    time.perf_counter() - phase_start_time
                )
            if audit:
                audit_start = time.perf_counter() if timing is not None else 0.0
                audit.after(audit_record, step_info)
                if timing is not None:
                    runtime_profile_metrics["Runtime/audit_after_seconds"] = (
                        time.perf_counter() - audit_start
                    )
                if episode_evidence is not None:
                    episode_evidence.observe(actions, rewards, audit_record, step_info)
            if annual:
                for site, replay in self.model.annual_replay.items():
                    check = (
                        audit_record["sites"].get(site, {})
                        if audit
                        else {
                            "applied_electrical": read_applied_meter(
                                annual_meters[site], annual_step_seconds
                            )
                        }
                    )
                    replay.observe(time_step, self.env.time_step, check)
            if comparison:
                comparison.record(self.env, time_step)
            if self._entity_interface_mode:
                self._entity_next_payload = next_observations_raw
                self._entity_step_info = dict(step_info or {})
                if simulator_step.duration_seconds is not None:
                    self._entity_step_info["duration_seconds"] = simulator_step.duration_seconds
            self._write_phase_progress(
                phase="env_step_end",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=rewards,
            )
            self._write_phase_progress(
                phase="entity_layout_start"
                if self._entity_interface_mode
                else "observation_prepare_start",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=rewards,
            )
            phase_start_time = time.perf_counter() if should_profile_step else 0.0
            entity_layout_snapshot = None
            previous_layout_observations = None
            model_topology_snapshot = None
            restore_model_topology = None
            if self._entity_interface_mode:
                if self._entity_adapter is not None and self._entity_adapter.needs_rebuild(
                    next_observations_raw
                ):
                    previous_layout_observations = self._capture_previous_layout_observations(
                        observations
                    )
                    entity_layout_snapshot = self._snapshot_entity_layout_state()
                next_observations = self._apply_entity_layout(
                    next_observations_raw,
                    force_attach=False,
                    model_observations=self._entity_model_observations_direct,
                    attach_model=False,
                    # The rollback copy for the deferred attachment also
                    # protects this rebuild. Both describe the same layout.
                    **(
                        {"rollback_state": entity_layout_snapshot}
                        if entity_layout_snapshot is not None
                        and getattr(self, "_batch_entity_transfer", False)
                        else {}
                    ),
                )
            else:
                next_observations = next_observations_raw
            if should_profile_step:
                entity_layout_seconds = time.perf_counter() - phase_start_time
                runtime_profile_metrics["Runtime/observation_encoding_seconds"] = (
                    entity_layout_seconds
                )
                runtime_profile_metrics["Runtime/entity_layout_seconds"] = entity_layout_seconds
            self._write_phase_progress(
                phase="entity_layout_end"
                if self._entity_interface_mode
                else "observation_prepare_end",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=rewards,
            )
            self._write_phase_progress(
                phase="reward_shaping_start",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=rewards,
            )
            phase_start_time = time.perf_counter() if should_profile_step else 0.0
            rewards = self._shape_rewards(rewards, next_observations)
            if self._entity_interface_mode:
                self._entity_step_info = dict(self._entity_step_info)
                if "reward_components" not in self._entity_step_info:
                    self._entity_step_info["reward_components"] = (
                        self._get_reward_components_payload()
                    )
                feedback = getattr(self.model, "interval_reward_feedback", None)
                if not callable(feedback) and score is not None:
                    feedback = score.feedback
                if contract_issues:
                    self._entity_step_info["contract_rating_issues"] = contract_issues
                if callable(feedback):
                    if requested_exceedance is not None:
                        from algorithms.ti_marl.runtime.reward_feedback import merge_reward_evidence

                        # Training charges the same pre-correction request measured
                        # for evaluation, including any site under BAU fallback.
                        self._entity_step_info["thesis_reward_terms"] = merge_reward_evidence(
                            self._entity_step_info.get("thesis_reward_terms", {}),
                            {"proposal_exceedance_kwh": requested_exceedance},
                        )
                    self._entity_step_info.update(
                        feedback(self.env, time_step, self._entity_step_info)
                    )
                if score is not None:
                    score.observe(self._entity_step_info)
            if should_profile_step:
                runtime_profile_metrics["Runtime/reward_shaping_seconds"] = (
                    time.perf_counter() - phase_start_time
                )
            self._write_phase_progress(
                phase="reward_shaping_end",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=rewards,
            )
            if transition_log is not None:
                transition_log.append(
                    time_step,
                    step_observations,
                    actions,
                    rewards,
                    next_observations,
                    terminated or truncated,
                )
            episode_rewards.observe(rewards)
            last_rewards = rewards

            topology_transition_recorded = False
            if self._topology_changed_during_step:
                if previous_layout_observations is None:
                    raise RuntimeError("Topology changed without preserved decision observations.")
                handles_cross_topology = bool(
                    getattr(self.model, "handles_cross_topology_transitions", False)
                )
                snapshot_model_topology = getattr(self.model, "snapshot_topology_state", None)
                restore_model_topology = getattr(self.model, "restore_topology_state", None)
                try:
                    if callable(snapshot_model_topology) != callable(restore_model_topology):
                        raise RuntimeError(
                            "Model topology rollback requires both snapshot_topology_state() "
                            "and restore_topology_state()."
                        )
                    if callable(snapshot_model_topology):
                        model_topology_snapshot = snapshot_model_topology()
                    if not episode_deterministic and not handles_cross_topology:
                        transition_hook = getattr(self.model, "record_topology_transition", None)
                        if callable(transition_hook):
                            transition_hook(
                                observations=previous_layout_observations.encoded,
                                actions=actions,
                                rewards=rewards,
                                terminated=terminated,
                                truncated=truncated,
                                global_learning_step=self.global_step,
                            )
                            topology_transition_recorded = True
                    if episode_deterministic:
                        self._attach_model_environment_metadata()
                    else:
                        self._pending_model_environment_attach = True
                except Exception:
                    if model_topology_snapshot is not None and callable(restore_model_topology):
                        restore_model_topology(model_topology_snapshot)
                    if entity_layout_snapshot is not None:
                        self._restore_entity_layout_state(entity_layout_snapshot)
                    raise

            # Deterministic policies do not learn, but agents with an
            # explicit observation hook may still persist execution
            # evidence and advance their typed transition state.
            if (
                episode_deterministic
                and bool(
                    getattr(
                        self.model,
                        "requires_deterministic_transition_observation",
                        False,
                    )
                )
                and callable(getattr(self.model, "observe_transition", None))
            ):
                phase_start_time = time.perf_counter()
                self.update(
                    observations,
                    actions,
                    rewards,
                    next_observations,
                    terminated=terminated,
                    truncated=truncated,
                    learn=False,
                    previous_layout=previous_layout_observations,
                )
                model_update_duration = time.perf_counter() - phase_start_time
                self._last_model_update_seconds = model_update_duration

            # Update model if not in deterministic mode
            if not episode_deterministic:
                if (
                    self._topology_changed_during_step
                    and not self._pending_model_environment_attach
                ):
                    logger.debug(
                        "{} model.update at global step {} due to mid-step topology change.",
                        "Recorded old-layout transition before"
                        if topology_transition_recorded
                        else "Skipping",
                        self.global_step,
                    )
                    self._topology_changed_during_step = False
                else:
                    self._write_phase_progress(
                        phase="model_update_start",
                        episode=episode,
                        step=time_step,
                        episode_total=episodes,
                        step_total=episode_step_total,
                        global_step_total=global_step_total,
                        rewards=rewards,
                    )
                    self._synchronize_model_cuda_for_timing()
                    phase_start_time = time.perf_counter()
                    set_training_progress = getattr(
                        self.model,
                        "set_training_progress_callback",
                        None,
                    )

                    def report_model_update_progress(
                        payload: Mapping[str, Any],
                    ) -> None:
                        details = dict(payload)
                        training_phase = str(details.pop("phase", "model_update_training"))
                        self._write_phase_progress(
                            phase=training_phase,
                            episode=episode,
                            step=time_step,
                            episode_total=episodes,
                            step_total=episode_step_total,
                            global_step_total=global_step_total,
                            rewards=rewards,
                            force=True,
                            extra=details,
                        )

                    if callable(set_training_progress):
                        set_training_progress(report_model_update_progress)
                    try:
                        if self._pending_model_environment_attach:
                            self._pending_model_environment_attach = False
                            self._refresh_update_schedule()
                            self._attach_model_environment_metadata()
                            if bool(
                                getattr(
                                    self.model,
                                    "handles_cross_topology_transitions",
                                    False,
                                )
                            ):
                                self.update(
                                    observations,
                                    actions,
                                    rewards,
                                    next_observations,
                                    terminated=terminated,
                                    truncated=truncated,
                                    previous_layout=previous_layout_observations,
                                )
                        else:
                            self.update(
                                observations,
                                actions,
                                rewards,
                                next_observations,
                                terminated=terminated,
                                truncated=truncated,
                            )
                    except Exception:
                        if model_topology_snapshot is not None and callable(restore_model_topology):
                            restore_model_topology(model_topology_snapshot)
                        if entity_layout_snapshot is not None:
                            self._restore_entity_layout_state(entity_layout_snapshot)
                        raise
                    finally:
                        if callable(set_training_progress):
                            set_training_progress(None)
                    self._synchronize_model_cuda_for_timing()
                    model_update_duration = time.perf_counter() - phase_start_time
                    self._last_model_update_seconds = model_update_duration
                    self._enforce_update_duration_guard(
                        update_duration=model_update_duration,
                        episode=episode,
                        step=time_step,
                        episode_total=episodes,
                        step_total=episode_step_total,
                        global_step_total=global_step_total,
                        rewards=rewards,
                    )
                    if should_profile_step:
                        runtime_profile_metrics["Runtime/agent_update_seconds"] = (
                            model_update_duration
                        )
                        runtime_profile_metrics["Runtime/model_observation_encoding_seconds"] = (
                            float(
                                getattr(self, "_last_model_observation_encoding_seconds", 0.0)
                                or 0.0
                            )
                        )
                        runtime_profile_metrics["Runtime/model_update_seconds"] = float(
                            getattr(self, "_last_model_update_seconds", 0.0) or 0.0
                        )
                    logger.debug("Model update executed at global step {}", self.global_step)
                    self._write_phase_progress(
                        phase="model_update_end",
                        episode=episode,
                        step=time_step,
                        episode_total=episodes,
                        step_total=episode_step_total,
                        global_step_total=global_step_total,
                        rewards=rewards,
                    )
                    self._topology_changed_during_step = False

                self._write_phase_progress(
                    phase="checkpoint_start",
                    episode=episode,
                    step=time_step,
                    episode_total=episodes,
                    step_total=episode_step_total,
                    global_step_total=global_step_total,
                    rewards=rewards,
                )
                phase_start_time = time.perf_counter() if should_profile_step else 0.0
                self.checkpoint_manager.maybe_save(
                    agent=self.model,
                    step=self.learning_step if parallel_training else self.global_step,
                    initial_exploration_done=self.initial_exploration_done,
                    update_step=self.update_step,
                )
                if should_profile_step:
                    runtime_profile_metrics["Runtime/checkpoint_seconds"] = (
                        time.perf_counter() - phase_start_time
                    )
                if parallel_training:
                    extra_update_duration = collector.consume(collector_guard_context)
                    model_update_duration += extra_update_duration
                    if should_profile_step:
                        runtime_profile_metrics["Runtime/extra_collectors_update_seconds"] = (
                            extra_update_duration
                        )
                self._write_phase_progress(
                    phase="checkpoint_end",
                    episode=episode,
                    step=time_step,
                    episode_total=episodes,
                    step_total=episode_step_total,
                    global_step_total=global_step_total,
                    rewards=rewards,
                )
            elif should_profile_step:
                runtime_profile_metrics["Runtime/agent_update_seconds"] = 0.0
                runtime_profile_metrics["Runtime/model_observation_encoding_seconds"] = 0.0
                runtime_profile_metrics["Runtime/model_update_seconds"] = 0.0
                runtime_profile_metrics["Runtime/checkpoint_seconds"] = 0.0
            elif self._progress_phase_in_window():
                self._write_phase_progress(
                    phase="model_update_skipped",
                    episode=episode,
                    step=time_step,
                    episode_total=episodes,
                    step_total=episode_step_total,
                    global_step_total=global_step_total,
                    rewards=rewards,
                )

            observations = [o for o in next_observations]
            if self._entity_interface_mode:
                self._entity_current_payload = self._entity_next_payload
                self._entity_current_info = self._entity_step_info
                self._entity_next_payload = None
                self._entity_step_info = {}

            # Reduce system monitoring frequency
            cpu_usage = None
            ram_usage = None
            if self.system_metrics_enabled and (
                self.global_step % self.system_metrics_interval == 0
            ):
                cpu_usage = psutil.cpu_percent()
                ram_usage = psutil.virtual_memory().percent

            # PyTorch-specific GPU memory tracking (kept only PyTorch measurement)
            if (
                self.system_metrics_enabled
                and (self.global_step % self.system_metrics_interval == 0)
                and torch.cuda.is_available()
            ):
                gpu_mem_allocated = torch.cuda.memory_allocated() / 1024**2  # Convert to MB
                gpu_mem_reserved = torch.cuda.memory_reserved() / 1024**2  # Reserved for caching
            else:
                gpu_mem_allocated = None
                gpu_mem_reserved = None

            # Step duration calculation
            step_duration = time.perf_counter() - step_start_time
            normal_step_duration = max(0.0, step_duration - model_update_duration)
            if timing is not None:
                timing.observe(runtime_profile_metrics, step_duration, model_update_duration)
            self._enforce_resource_guards(
                phase="step_end",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
            )
            self._enforce_step_duration_guard(
                step_duration=normal_step_duration,
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=rewards,
            )
            self._write_phase_progress(
                phase="step_finalize_start",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=rewards,
                extra={
                    "step_duration_seconds": round(float(step_duration), 6),
                    "normal_step_duration_seconds": round(float(normal_step_duration), 6),
                    "update_duration_seconds": round(float(model_update_duration), 6),
                },
            )
            if should_profile_step:
                runtime_profile_metrics["Runtime/step_seconds"] = step_duration
                runtime_profile_metrics["Runtime/normal_step_seconds"] = normal_step_duration
                runtime_profile_metrics["Runtime/update_seconds"] = model_update_duration
                runtime_profile_metrics["Runtime/step_perf_seconds"] = (
                    time.perf_counter() - step_profile_start_time
                )
            should_log_step = self._should_log_step(self.global_step) or should_profile_step
            if should_log_step and (metrics_active(mlflow) or self.local_metrics_logger):
                diagnostics_start_time = time.perf_counter()
                metrics = {f"Agent_{i}_Reward": reward for i, reward in enumerate(rewards)}
                if cpu_usage is not None:
                    metrics["CPU_Usage"] = cpu_usage
                    metrics["RAM_Usage"] = ram_usage
                if gpu_mem_allocated is not None:
                    metrics["GPU_PyTorch_Allocated_MB"] = gpu_mem_allocated
                    metrics["GPU_PyTorch_Reserved_MB"] = gpu_mem_reserved
                metrics["Step_Duration"] = step_duration
                if should_profile_step:
                    metrics.update(runtime_profile_metrics)
                metrics.update(self._collect_model_status_metrics())
                metrics.update(self._build_action_diagnostic_metrics(actions, step_observations))
                metrics.update(self._build_reward_component_metrics())
                metrics.update(self._consume_model_training_metrics())
                if should_profile_step:
                    metrics["Runtime/diagnostics_build_seconds"] = (
                        time.perf_counter() - diagnostics_start_time
                    )

                if metrics_active(mlflow):
                    mlflow.log_metrics(metrics, step=self.global_step)
                elif self.local_metrics_logger:
                    self.local_metrics_logger.log(metrics, self.global_step)

            now = time.monotonic()
            if now >= next_log_at:
                logger.info(
                    "{} episode {}/{} | step {}/{} | last step {:.2f}s",
                    phase_name,
                    episode + 1,
                    episodes,
                    time_step + 1,
                    episode_step_total,
                    step_duration,
                )
                next_log_at = now + progress_log_interval

            self._write_phase_progress(
                phase="step_end",
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=rewards,
                extra={
                    "step_duration_seconds": round(float(step_duration), 6),
                    "normal_step_duration_seconds": round(float(normal_step_duration), 6),
                    "update_duration_seconds": round(float(model_update_duration), 6),
                },
            )
            self._write_step_progress(
                episode=episode,
                step=time_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=rewards,
                step_duration=step_duration,
                normal_step_duration=normal_step_duration,
                update_duration=model_update_duration,
            )

            time_step += 1

        if track_collectors:
            if parallel_training:
                collector.finish_remaining_steps(collector_guard_context)
            collector.finish_episode(time_step)
            if episode + 1 == episodes - int(bool(deterministic_finish)):
                collector.close()
        if transition_log is not None:
            transition_log.finish()
        if audit:
            audit.finish()
        if recorder is not None and not recorder.written:
            raise ValueError("BAU episode ended before the requested handover")
        if comparison:
            comparison.finish(self)
        if annual:
            from algorithms.runtime.annual_service_replay import finish_annual_replay

            finish_annual_replay(self.model, self.env)
        if timing is not None:
            timing.totals["model_end"] = 0.0
        on_episode_end = getattr(self.model, "on_episode_end", None)
        if callable(on_episode_end):
            episode_boundary_step = max(time_step - 1, 0)
            self._write_phase_progress(
                phase="model_episode_end_start",
                episode=episode,
                step=episode_boundary_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=last_rewards,
                force=True,
            )
            set_training_progress = getattr(
                self.model,
                "set_training_progress_callback",
                None,
            )

            def report_boundary_training_progress(
                payload: Mapping[str, Any],
            ) -> None:
                details = dict(payload)
                training_phase = str(details.pop("phase", "model_episode_end_training"))
                self._write_phase_progress(
                    phase=training_phase,
                    episode=episode,
                    step=episode_boundary_step,
                    episode_total=episodes,
                    step_total=episode_step_total,
                    global_step_total=global_step_total,
                    rewards=last_rewards,
                    force=True,
                    extra=details,
                )

            if callable(set_training_progress):
                set_training_progress(report_boundary_training_progress)
            hook_start = time.perf_counter() if timing is not None else 0.0
            try:
                call_hook(
                    self.model,
                    "on_episode_end",
                    stream="evaluation" if episode_deterministic else "learning",
                    episode=episode,
                    training=not episode_deterministic,
                )
            finally:
                if callable(set_training_progress):
                    set_training_progress(None)
            if timing is not None:
                timing.totals["model_end"] = time.perf_counter() - hook_start
            self._write_phase_progress(
                phase="model_episode_end_complete",
                episode=episode,
                step=episode_boundary_step,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                rewards=last_rewards,
                force=True,
            )
        objective = getattr(self.model, "episode_objective", None)
        if callable(objective):
            self._episode_execution_history[-1].update(objective())
        boundary_training_metrics = self._consume_model_training_metrics()
        if boundary_training_metrics:
            if metrics_active(mlflow):
                mlflow.log_metrics(boundary_training_metrics, step=self.global_step)
            elif self.local_metrics_logger:
                self.local_metrics_logger.log(
                    boundary_training_metrics,
                    self.global_step,
                )

        self._write_phase_progress(
            phase="episode_export_start",
            episode=episode,
            step=max(time_step - 1, 0),
            episode_total=episodes,
            step_total=episode_step_total,
            global_step_total=global_step_total,
            rewards=last_rewards,
        )
        self._export_episode_kpis_if_needed(
            export_this_episode,
            episode=episode,
            is_final_episode=episode + 1 >= episodes,
        )
        self._at_episode_boundary = True
        self._next_episode = episode + 1
        if not episode_deterministic and episode + 1 == episodes - int(bool(deterministic_finish)):
            self._final_training_checkpoint = self.checkpoint_manager.save_final(
                self.model, self.learning_step if parallel_training else self.global_step
            )
        self.checkpoint_manager.save_episode_end(
            self.model,
            step=self.learning_step if parallel_training else self.global_step,
            episode=episode,
            deterministic=episode_deterministic,
        )
        self._write_phase_progress(
            phase="episode_export_end",
            episode=episode,
            step=max(time_step - 1, 0),
            episode_total=episodes,
            step_total=episode_step_total,
            global_step_total=global_step_total,
            rewards=last_rewards,
        )

        if self.progress_updates_enabled and time_step > 0:
            self.progress_tracker.update(
                episode=episode,
                step=time_step - 1,
                global_step=self.global_step,
                rewards=last_rewards,
                episode_total=episodes,
                step_total=episode_step_total,
                global_step_total=global_step_total,
                status="finalizing" if episode + 1 >= episodes else "running",
                extra={
                    "phase": "episode_end",
                    **self._runtime_resource_snapshot(),
                },
            )

        rewards_summary = episode_rewards.summary()
        overall_rewards.observe(rewards_summary["sum"])

        # Log episode statistics
        episode_metrics = score.finish(self, episode) if score is not None else {}

        for i in range(len(rewards_summary["sum"])):
            episode_metrics[f"Agent_{i}_Episode_Reward_Sum"] = rewards_summary["sum"][i]
            episode_metrics[f"Agent_{i}_Episode_Reward_Mean"] = rewards_summary["mean"][i]
            episode_metrics[f"Agent_{i}_Episode_Reward_Min"] = rewards_summary["min"][i]
            episode_metrics[f"Agent_{i}_Episode_Reward_Max"] = rewards_summary["max"][i]

        episode_duration = time.time() - start_episode_time
        episode_metrics["Episode_Duration"] = episode_duration
        if timing is not None:
            episode_metrics.update(timing.metrics())
        if episode_evidence is not None:
            episode_metrics.update(episode_evidence.metrics())
            audit_timer = getattr(audit.view, "audit_timer", None)
            if audit_timer is not None:
                episode_metrics.update(audit_timer.metrics())
        if metrics_active(mlflow):
            mlflow.log_metrics(episode_metrics, step=episode)
        elif self.local_metrics_logger:
            self.local_metrics_logger.log(episode_metrics, episode)

        logger.info(
            "Completed {} episode {}/{} in {:.2f}s",
            phase_name,
            episode + 1,
            episodes,
            episode_duration,
        )

    overall_rewards_summary = overall_rewards.summary()

    # Log overall statistics
    overall_metrics = {}

    for i in range(len(overall_rewards_summary["sum"])):
        overall_metrics[f"Agent_{i}_Overall_Reward_Sum"] = overall_rewards_summary["sum"][i]
        overall_metrics[f"Agent_{i}_Overall_Reward_Mean"] = overall_rewards_summary["mean"][i]
        overall_metrics[f"Agent_{i}_Overall_Reward_Min"] = overall_rewards_summary["min"][i]
        overall_metrics[f"Agent_{i}_Overall_Reward_Max"] = overall_rewards_summary["max"][i]

    if metrics_active(mlflow):
        mlflow.log_metrics(overall_metrics)
    elif self.local_metrics_logger:
        # Use -1 to denote aggregate metrics when logging locally.
        self.local_metrics_logger.log(overall_metrics, -1)
    self._cancel_stall_watchdog()
    self._close_stall_watchdog_file()
