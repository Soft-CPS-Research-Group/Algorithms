"""Run the thesis policy and its optional two-timescale community coordinator."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from algorithms.configuration.agents import TIMARLHierarchyConfig, timarl_reward_penalties
from algorithms.runtime.entity_forecasts import entity_deliveries
from algorithms.ti_marl.contracts.models import ActionDecision
from algorithms.ti_marl.learning.community_signal import CommunitySignal, CoordinatorContext
from algorithms.ti_marl.runtime.forecasts import (
    BLOCK_SECONDS,
    HORIZON,
    AlignedBounds,
    AlignedWindowInputs,
    ForecastInputs,
    IssuedForecastArchive,
    OperatingSnapshot,
    SiteOutlook,
    load_native_calibration,
    policy_forecast_series,
    reservation_envelopes,
)


class OperatingControl:
    """Add forecasts and the optional coordinator around the common typed lifecycle."""

    def __init__(self, config):
        super().__init__(config)
        hyper = config["algorithm"]["hyperparameters"]
        run_name = str((config.get("metadata") or {}).get("run_name", ""))
        self._reuse_signal_snapshot = self._integrated_fast or bool(
            re.fullmatch(r"tm312-lab-gpu-reuse-7220[34](?:-e[345])?", run_name)
        )
        self.manager = None
        self._site_policy_prepared = False
        self._coordinator_policy_ready = False
        self.forecasts = None
        self.reservation_error = hyper.get("reservation_error_kw")
        self.adaptive_reservation_error = hyper.get("adaptive_reservation_error")
        self.metered_export_reserve = hyper.get("metered_export_reserve", False)
        archive_path = hyper.get("issued_forecasts_path")
        self._default_archive_path = archive_path
        self._recent_archives = {}
        self.archive = self._episode_archive(archive_path)
        self.archive_only = False
        self._default_calibration_path = hyper.get("native_forecast_calibration_path")
        self._native_calibration_path = self._default_calibration_path
        self.native_margins, self.startup_demand, self.programme_curves = load_native_calibration(
            self._native_calibration_path, include_programme_bounds=True
        )
        default_reward = "thesis_common_reward_v1" if self.thesis_method else "environment"
        self.reward_profile = hyper.get("operating_reward", default_reward)
        self.reference_sites = hyper.get("reference_sites")
        self._reference_sites_checked = False
        self.reward_penalties = timarl_reward_penalties(
            hyper.get("reward_penalties", {}), self.reward_profile
        )
        self.realised_reward = None
        if hyper.get("hierarchy") is not None:
            if self.method_variant != "V5-Choice-Critic":
                raise ValueError("Community coordination requires V5-Choice-Critic")
            settings = TIMARLHierarchyConfig.model_validate(hyper["hierarchy"]).model_dump()
            self.forecast_sharing_sites = settings["forecast_sharing_sites"]
            width = hyper.get("actor", {}).get("d_model", 128)
            self.manager = CommunitySignal(
                settings,
                width,
                self.device,
                self.seed,
                hyper.get("gamma", 0.99),
                hyper.get("discount_timebase_seconds") or 3600.0,
            )
            self.requires_deterministic_transition_observation = True
        self.bootstrap_manager = 0.0
        self._community_episode_index = None
        self._initialise_calendar(config.get("simulator", {}).get("dataset_path"))
        if self.reward_profile != "environment":
            from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

            self.interval_reward_feedback = SoftCPSRewardFeedback(
                measure_ev_excess=self.reward_penalties.ev_excess_kwh > 0,
                measure_terminal_stock=self.reward_penalties.stationary_terminal_deficit_kwh > 0,
            ).transition_info
            self.requires_deterministic_transition_observation = True

    def _episode_archive(self, path):
        if not path:
            return None
        key = Path(path).resolve()
        archive = self._recent_archives.pop(key, None)
        if archive is None:
            archive = IssuedForecastArchive(key)
        else:
            archive.refresh()
        # Retain two offset indexes for successive or alternating inputs
        # without retaining every dataset of a large calendar.
        if len(self._recent_archives) == 2:
            del self._recent_archives[next(iter(self._recent_archives))]
        self._recent_archives[key] = archive
        return archive

    def _initialise_calendar(self, path):
        self.calendar = None
        if self.manager and path and Path(path).is_file() and Path(path).suffix == ".json":
            schema = json.loads(Path(path).read_text())
            if schema.get("start_date") and schema.get("timezone"):
                zone = ZoneInfo(schema["timezone"])
                first = datetime.fromisoformat(schema["start_date"])
                if first.tzinfo is None:
                    first = first.replace(tzinfo=zone)
                self.calendar = (first.timestamp(), zone)

    def _market_day(self, seconds):
        if self.calendar is None:
            return math.floor(seconds / 86400)
        origin, zone = self.calendar
        return datetime.fromtimestamp(origin + seconds, zone).date()

    def attach_environment(self, **kwargs):
        if (kwargs["metadata"].get("community_episode") or {}).get("interface_paths"):
            self.compiler = self.compiler.for_community(kwargs["metadata"])
        super().attach_environment(**kwargs)
        if not self.thesis_method:
            return
        metadata = kwargs["metadata"]
        episode = metadata.get("community_episode")
        calibration = (episode or {}).get("native_forecast_calibration_path") or getattr(
            self, "_default_calibration_path", None
        )
        calibration_changed = calibration != getattr(self, "_native_calibration_path", None)
        if calibration_changed:
            self.native_margins, self.startup_demand, self.programme_curves = load_native_calibration(
                calibration, include_programme_bounds=True
            )
            self._native_calibration_path = calibration
        if episode is not None and episode["calendar_episode"] != self._community_episode_index:
            self._community_episode_index = episode["calendar_episode"]
            self._reference_sites_checked = False
            self.reference_sites = self.config["algorithm"]["hyperparameters"].get("reference_sites")
            self._initialise_calendar(episode["dataset_path"])
            self.compiler.reset_runtime_state(new_environment=True)
        path = (metadata.get("confirmation_forecasts_path")
                or (episode or {}).get("issued_forecasts_path") or self._default_archive_path)
        self.archive_only = bool(metadata.get("confirmation_forecasts_path"))
        if (Path(path).resolve() if path else None) != getattr(self.archive, "path", None) or episode is not None:
            self.archive = self._episode_archive(path)
        seconds = float(metadata["seconds_per_time_step"])
        if self.manager and (
            seconds > BLOCK_SECONDS or not math.isclose(BLOCK_SECONDS % seconds, 0)
        ):
            raise ValueError("Local decision steps must divide the 15-minute coordinator period")
        if self.manager and self.manager.matched and not math.isclose(seconds, BLOCK_SECONDS):
            raise ValueError("The matched learned coordinators require 15-minute decisions")
        if calibration_changed or self.forecasts is None or seconds != self.forecasts.step_seconds:
            self.forecasts = self._new_forecasts(seconds)

    def _new_forecasts(self, seconds):
        # A calibration-only controller can bind before it has an actor.
        actor = getattr(self, "actor", None)
        inputs = ForecastInputs
        if getattr(self, "aligned_forecast_grid", False):
            from algorithms.ti_marl.experiments.forecast_grid import AlignedForecastInputs

            inputs = AlignedForecastInputs
        return inputs(
            seconds, metered_export_reserve=self.metered_export_reserve,
            adaptive_reservation_error=self.adaptive_reservation_error,
            frozen_calibration=not (self.adaptive_reservation_error or self.metered_export_reserve),
            initial_demand_kw=getattr(self, "startup_demand", None),
            programme_meter_curves=getattr(self, "programme_curves", None),
            rolling_service_reserve=getattr(actor, "rolling_service_reserve", False),
        )

    def on_episode_start(self, *, episode, training):
        if self.manager and self.manager.phase == "coordinator":
            if not self._site_policy_prepared:
                raise RuntimeError("The TI-MARL coordinator requires a prepared site-policy checkpoint")
            if not training and not self._coordinator_policy_ready:
                raise RuntimeError("Learned coordinator evaluation requires a trained coordinator checkpoint")
        super().on_episode_start(episode=episode, training=training)
        self._thesis_discount = 1.0
        self._thesis_episode_return = 0.0
        self._thesis_intervals = 0
        self._thesis_no_actions = 0
        self._thesis_supervised = 0
        self._thesis_decision_seconds = []
        self._thesis_site_attempts = 0
        self._thesis_site_budgets_reached = 0
        if self.forecasts:
            self.forecasts = self._new_forecasts(self.forecasts.step_seconds)
        if self.manager:
            if self.manager.phase == "coordinator" and training:
                self.actor.order_seed = self.critic.order_seed = 0
            self.manager.reset()
            self.bootstrap_manager = 0.0

    def _prepare_outlook(self, snapshot, payload, info):
        if isinstance(snapshot, OperatingSnapshot):
            return snapshot
        start = (info or {}).get("episode_start_time_step", 0)
        dataset_step = start + snapshot.time_step
        now = dataset_step * self.forecasts.step_seconds
        meta = payload.get("meta", {})
        archive_only = getattr(self, "archive_only", False)
        live = {} if archive_only else meta.get("ti_marl_forecasts", {})
        records = self.forecasts.live.at(now, self.archive, live)
        # The exogenous demand is for t. SoftCPS tags the PV meter with the
        # endogenous time step, usually t-1. Exclude reset-time or untagged PV
        # from residuals: no completed physical interval is certified there.
        decision_step, metered_step = meta.get("time_step"), meta.get("endogenous_time_step")
        # A confirmation publication already contains the observed disturbances.
        forecast_disturbances = None if archive_only else meta.get("algorithms_forecast_disturbances")
        if forecast_disturbances is not None and forecast_disturbances.get("time_step") != dataset_step:
            raise ValueError("Forecast disturbances do not match the dataset step")
        pv_lag_steps = None
        if decision_step is not None and metered_step is not None and decision_step > 0:
            pv_lag_steps = decision_step - metered_step
        pv_lag_steps = getattr(self.compiler, "pv_measurement_lag_steps", pv_lag_steps)
        settled_meters = (
            meta.get("temporal_semantics", {}).get("realized_measurements") == "t_minus_1_settled"
        )
        # The codec tracks the active building table, including reordering at admission.
        windows = {}
        if not archive_only and "forecasts" in payload:
            windows = entity_deliveries(
                payload, self.codec.building_names, now, self.forecasts.step_seconds,
                aligned=getattr(self.forecasts, "aligned_entity_arrays", False) is True,
            )
        # A workspace belongs to just this decision. Unaligned and incomplete
        # deliveries keep their scalar fallback, even in a mixed community.
        workspace = {}
        if windows and snapshot.constraints and isinstance(self.forecasts, AlignedWindowInputs):
            workspace["aligned_bounds"] = AlignedBounds()
        enriched = self.forecasts.snapshot(
            snapshot, records, now, error_kw=self.reservation_error, entity_windows=windows,
            load_lag_steps=int(settled_meters), pv_lag_steps=1 if settled_meters else pv_lag_steps,
            forecast_disturbances=forecast_disturbances,
            native_margins=getattr(self, "native_margins", None),
            day_ahead_tariff=None if archive_only else meta.get("algorithms_day_ahead_tariff"),
            native_policy_price_only=getattr(self.compiler, "native_policy_price_only", False),
            **workspace,
        )
        bounds = reservation_envelopes(
            enriched, self.compiler.interface_registry, self.reservation_error,
            frozen_calibration=self.forecasts.frozen_calibration,
            **workspace,
        )
        decision_background = None
        if (metered_step is not None and not settled_meters
                and not getattr(self, "requires_public_service_contracts", False)):
            record = meta.get("algorithms_decision_background")
            decision_background = {}
            if isinstance(record, Mapping) and record.get("time_step") == snapshot.time_step:
                rows = record.get("signed_kw")
                if isinstance(rows, Mapping):
                    decision_background = {
                        site: {key: value for key, value in rows[site].items()
                               if key in {"total", "L1", "L2", "L3"}
                               and isinstance(value, (int, float)) and math.isfinite(value)}
                        for site in snapshot.agent_ids if isinstance(rows.get(site), Mapping)
                    }
        return replace(
            enriched, reservation_envelopes=bounds, decision_background_kw=decision_background,
        )

    def _signal_snapshot(self, snapshot, training):
        if self.manager is None:
            return snapshot
        peak = self.manager.peak
        day = self._market_day(snapshot.clock_seconds)
        measured = peak.peak if day == peak.day else 0.0
        # The successor already carries the next decision's signal. Always
        # refresh visibility and call the manager, even during a held block.
        # Require identical immutable values (including the sign of zero)
        # and site order before retaining the snapshot and its cached hash.
        reuse = getattr(self, "_reuse_signal_snapshot", False)
        same_peak = reuse and snapshot.measured_peak_kw is measured
        current = snapshot if same_peak else replace(snapshot, measured_peak_kw=measured)
        visible = self._coordinator_snapshot(current)
        curves = self.manager.curves_for(visible, training)
        if same_peak and snapshot.incentive == ():
            prior = snapshot.incentives_by_site
            if type(prior) is dict and tuple(prior) == tuple(curves) and all(
                prior[site] is curve and isinstance(curve, tuple)
                for site, curve in curves.items()
            ):
                return snapshot
        # Do not alias the manager's mutable per-block dictionary.
        return replace(current, incentive=(), incentives_by_site=dict(curves) if reuse else curves)

    def _coordinator_snapshot(self, snapshot):
        sharing = self.forecast_sharing_sites
        sites = tuple(
            site for site in snapshot.agent_ids
            if any(
                part.scope == "community" and part.valid and part.policy_input
                and part.use not in {"trace_only", "excluded"}
                for part in snapshot.parts_for(site)
            )
        )
        by_site = {row.site: row for row in snapshot.outlooks}
        empty_values, empty_quality = (0.0,) * HORIZON, (0,) * HORIZON
        outlooks = []
        for site in sites:
            row = by_site.get(site)
            if row is None:
                values, quality = (empty_values,) * 3, (empty_quality,) * 3
            else:
                values, quality = policy_forecast_series(row)
                values = tuple(channel[:HORIZON] for channel in values)
                quality = tuple(channel[:HORIZON] for channel in quality)
                if sharing is not None and site not in sharing:
                    values = (values[0], empty_values, empty_values)
                    quality = (quality[0], empty_quality, empty_quality)
            outlooks.append(SiteOutlook(site, values, quality))
        return CoordinatorContext(sites, tuple(outlooks), snapshot.clock_seconds, snapshot.measured_peak_kw)

    def set_entity_observation_context(self, *, observation_payload, info=None):
        super().set_entity_observation_context(observation_payload=observation_payload, info=info)
        if self.thesis_method:
            current = self._prepare_outlook(self._current_snapshot, observation_payload, info)
            if not self._reference_sites_checked:
                initial_sites = len(current.agent_ids)
                if not initial_sites:
                    raise ValueError("TI-MARL requires a non-empty initial community")
                if self.reference_sites is not None and self.reference_sites != initial_sites:
                    raise ValueError(f"TI-MARL reference_sites must match the initial population ({initial_sites})")
                self.reference_sites = initial_sites
                self._reference_sites_checked = True
            self._current_snapshot = self._signal_snapshot(
                current, self._current_episode_is_training
            )

    def set_entity_transition_context(
        self, *, observation_payload, next_observation_payload, info=None
    ):
        super().set_entity_transition_context(
            observation_payload=observation_payload,
            next_observation_payload=next_observation_payload,
            info=info,
        )
        self.realised_reward = None
        if self.thesis_method:
            self._next_snapshot = self._prepare_outlook(
                self._next_snapshot, next_observation_payload, info
            )

    def predict(self, observations, deterministic=None, *, context=None):
        if self.manager and self.manager.phase == "coordinator":
            deterministic = True
        return super().predict(observations, deterministic, context=context)

    def operating_request_exceedance(self, env, actions):
        if self.reward_profile != "thesis_common_reward_v1" or self._pending is None:
            return None
        from algorithms.runtime.action_audit import measure_requested_exceedance

        return measure_requested_exceedance(
            env, self._pending["snapshot"], self.codec.building_names, self.codec.action_names, actions
        )

    def _real_reward(self, current, rewards):
        if self.reward_profile == "environment":
            return super()._thesis_rewards(current, rewards)[0]
        from algorithms.ti_marl.learning.operating_reward import operating_reward

        if self.realised_reward is not None:
            return self.realised_reward
        info = dict(self._transition_info)
        if self._pending is not None:
            from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
            from algorithms.ti_marl.runtime.reward_feedback import merge_reward_evidence

            traces = self._pending["prefix_traces"]
            for site, trace in traces.items():
                if trace.supervised and not self._pending["reservations"][site].get("verified"):
                    raise ValueError(f"Unverified supervised command at {site}")
            terms = info.get("thesis_reward_terms", {})
            # The wrapper audit observes the actual submitted vector. The typed
            # controller output supplies the same boundary when no audit ran.
            if terms.get("proposal_exceedance_kwh") is None:
                submitted = []
                for bundle in self._pending["final_bundles"]:
                    if traces[bundle.agent_id].unresolved:
                        # The entity adapter fills absent simulator slots with
                        # zero. These slots are no policy decision in the trace.
                        commands = {decision.group_id: decision for decision in bundle.decisions}
                        bundle = replace(
                            bundle,
                            decisions=tuple(
                                commands.get(
                                    group.group_id, ActionDecision(group.group_id, "IDLE", 0.0, 0)
                                )
                                for group in current.groups_for(bundle.agent_id)
                            ),
                        )
                    submitted.append(bundle)
                violations = [
                    prelimit_exceedance_kwh(
                        current,
                        bundle,
                        step_seconds=self.forecasts.step_seconds,
                        declared=self.compiler.interface_registry.for_agent(
                            bundle.agent_id
                        ).constraints,
                    )
                    for bundle in submitted
                ]
                if all(value is not None for value in violations):
                    info["thesis_reward_terms"] = merge_reward_evidence(
                        terms, {"proposal_exceedance_kwh": math.fsum(violations)}
                    )
        result = operating_reward(
            info,
            reference_sites=self.reference_sites,
            profile=self.reward_profile,
            penalties=self.reward_penalties,
        )
        self._latest_diagnostics["TI_MARL/reward_terms_unavailable"] = len(result.missing_terms)
        components = dict(info.get("reward_components", {}))
        components["thesis"] = {
            "profile": result.profile,
            "value": result.value,
            "terms": result.terms,
            "missing_terms": result.missing_terms,
        }
        self._transition_info["reward_components"] = components
        self.realised_reward = result.value
        if hasattr(self, "_thesis_discount"):
            self._thesis_episode_return += self._thesis_discount * result.value
            self._thesis_discount *= self.learner.gamma_reference ** (
                self._interval_duration_seconds() / self.learner.timebase
            )
            self._thesis_intervals += 1
            if self._pending is not None:
                self._thesis_no_actions += sum(trace.unresolved for trace in traces.values())
                self._thesis_supervised += sum(trace.supervised for trace in traces.values())
                duration = self._pending.get("decision_seconds")
                if duration is not None:
                    self._thesis_decision_seconds.append(duration)
                reservations = self._pending["reservations"].values()
                self._thesis_site_attempts += len(reservations)
                self._thesis_site_budgets_reached += sum(bool(r.get("site_budget_reached")) for r in reservations)
        return self.realised_reward

    def episode_objective(self):
        if self.reward_profile != "thesis_common_reward_v1" or not self._thesis_intervals:
            return {}
        return {
            "thesis_discounted_return": self._thesis_episode_return,
            "thesis_reward_intervals": self._thesis_intervals,
            "thesis_reference_sites": self.reference_sites,
            "thesis_no_action_site_decisions": self._thesis_no_actions,
            "thesis_supervised_site_decisions": self._thesis_supervised,
            "thesis_site_attempts": self._thesis_site_attempts,
            "thesis_site_budgets_reached": self._thesis_site_budgets_reached,
            **self._episode_decision_timing(),
            **{
                f"thesis_native_net_{side}_{metric}": sum(
                    int(getattr(meter, metric)[i]) for meter in self.forecasts.net_meters.values()
                )
                for i, side in enumerate(("import", "export")) for metric in ("checked", "misses")
                if self.forecasts is not None and self.forecasts.net_meters is not None
            },
        }

    def _episode_decision_timing(self):
        seconds = self._thesis_decision_seconds
        if not seconds:
            return {}
        p50, p95, p99 = map(float, np.quantile(seconds, [0.5, 0.95, 0.99]))
        return {
            "thesis_decision_count": len(seconds),
            "thesis_complete_budgets_reached": sum(duration >= 10.0 for duration in seconds),
            "thesis_decision_seconds_p50": p50,
            "thesis_decision_seconds_p95": p95,
            "thesis_decision_seconds_p99": p99,
            "thesis_decision_seconds_max": max(seconds),
        }

    def _thesis_rewards(self, current, rewards):
        real = self._real_reward(current, rewards)
        if self.manager is None or self.manager.phase != "local":
            return real, {}
        native = self._transition_info.get("thesis_market_settlement")
        if native is None:
            rows = self._transition_info["reward_components"]["per_agent"]
            if len(rows) != len(current.agent_ids):
                raise ValueError("Missing member settlement for the local training incentive")
            imports = {
                site: row["community_grid_import_energy"]
                for site, row in zip(current.agent_ids, rows, strict=True)
            }
        else:
            self._validate_settlement_sites(current, native)
            imports = {site: row["grid_import_kwh"] for site, row in native.items()}
        site_curves = getattr(current, "incentives_by_site", {})
        common = getattr(current, "incentive", ()) or (0.0,)
        adjustments = {}
        for site in current.agent_ids:
            imported = float(imports[site])
            if not math.isfinite(imported) or imported < 0:
                raise ValueError(f"Invalid settled member import for {site}")
            adjustments[site] = -site_curves.get(site, common)[0] * imported / self.reference_sites
        return real, adjustments

    @staticmethod
    def _validate_settlement_sites(current, settlement):
        if settlement.keys() != set(current.agent_ids):
            raise ValueError("Native interval settlement differs from the active sites")

    def _advance_manager(self, rewards, *, training, terminated, truncated):
        # Settlement belongs to the action just executed. Assign it before
        # selecting the next block's signal, including at midnight.
        current = self._pending["snapshot"]
        native = self._transition_info.get("thesis_market_settlement")
        if native is None:
            community = self._transition_info["reward_components"]["community"]
            kwh = float(community["community_grid_import_after_settlement"])
            exported = float(community["community_grid_export_after_settlement"])
        else:
            self._validate_settlement_sites(current, native)
            kwh = math.fsum(row["grid_import_kwh"] for row in native.values())
            exported = math.fsum(row["grid_export_kwh"] for row in native.values())
        seconds = self._interval_duration_seconds()
        rise = self.manager.peak.observe(
            current.clock_seconds,
            seconds,
            kwh,
            exported,
            day=self._market_day(current.clock_seconds),
        )
        if training and self.manager.phase == "coordinator":
            realised = (
                self._real_reward(current, rewards)
                - self.manager.peak_weight * rise / self.reference_sites
            )
            self.manager.observe_reward(realised, seconds)
        future = self._next_snapshot
        sample_next = (
            training and not terminated and (not truncated or self.manager.phase == "local")
        )
        self._next_snapshot = self._signal_snapshot(future, sample_next)
        if truncated and not terminated and self.manager.phase == "coordinator":
            self.bootstrap_manager = self.manager.value_for(self._coordinator_snapshot(self._next_snapshot))
        adjustments = [curve[0] for curve in current.incentives_by_site.values()]
        self._latest_diagnostics.update(
            {
                "TI_MARL/community_peak_kw": self.manager.peak.peak,
                "TI_MARL/active_adjustment_eur_kwh": (
                    math.fsum(adjustments) / len(adjustments) if adjustments else 0.0
                ),
                "TI_MARL/external_import_kwh": kwh,
            }
        )

    def update(
        self, observations, actions, rewards, next_observations, terminated, truncated, **kwargs
    ):
        if self.manager is not None:
            self._advance_manager(
                rewards, training=True, terminated=terminated, truncated=truncated
            )
            if self.manager.phase == "coordinator":
                # In stage two the local actors and critics stay frozen.
                return super().observe_transition(
                    observations, actions, rewards, next_observations, terminated, truncated
                )
        result = super().update(
            observations, actions, rewards, next_observations, terminated, truncated, **kwargs
        )
        self._record_site_preparation()
        return result

    def _record_site_preparation(self):
        if (self.manager and self.manager.per_site and self.manager.phase == "local"
                and self._latest_training_metrics.get("TI_MARL/train_incentivised_updates", 0) > 0):
            self._site_policy_prepared = True

    def observe_transition(
        self, observations, actions, rewards, next_observations, terminated, truncated
    ):
        if self.thesis_method and self.reward_profile != "environment":
            self._real_reward(self._pending["snapshot"], rewards)
        if self.manager is not None:
            self._advance_manager(
                rewards, training=False, terminated=terminated, truncated=truncated
            )
        return super().observe_transition(
            observations, actions, rewards, next_observations, terminated, truncated
        )

    def on_episode_end(self, *, episode, training):
        super().on_episode_end(
            episode=episode,
            training=training and not (self.manager and self.manager.phase == "coordinator"),
        )
        if training:
            self._record_site_preparation()
        if self.manager and training and self.manager.phase == "coordinator":
            metrics = self.manager.finish(self.bootstrap_manager)
            if metrics:
                self._coordinator_policy_ready = True
                self._latest_training_metrics.update(metrics)

    def load_checkpoint(self, checkpoint_path):
        frozen = self.manager is not None and self.manager.phase == "coordinator"
        restore = self.restore_rollout
        if frozen:
            self.restore_rollout = False
        try:
            super().load_checkpoint(checkpoint_path)
        finally:
            self.restore_rollout = restore

    def _extra_policy_state(self):
        reference = {"reference_sites": self.reference_sites}
        if self._site_policy_prepared:
            reference["site_policy_prepared_with_independent_curves"] = True
        if self.manager is None:
            return reference
        return {
            **reference,
            "manager": self.manager.network.state_dict(),
            "manager_optimizer": self.manager.optimizer.state_dict(),
            "manager_rng": self.manager.rng.bit_generator.state,
            "curve_knots": self.manager.knots,
            "max_adjustment_eur_kwh": self.manager.bound,
            "signal": self.manager.kind,
            "per_site": self.manager.per_site,
            "training_phase": self.manager.phase,
            "coordinator_policy_ready": self._coordinator_policy_ready,
        }

    def _extra_model_state(self):
        if self.manager is None:
            return {}
        return {**self._extra_deployment_state(), "manager": self.manager.network.state_dict()}

    @property
    def evaluation_policy_state(self):
        return self._operating_policy_state if self.thesis_method else None

    def _operating_policy_state(self):
        # Forecasts and bindings are paired inputs, with their own content hashes.
        # Paths change between seasonal blocks even when the actor is identical.
        settings = dict(self.config["algorithm"]["hyperparameters"])
        for key in ("issued_forecasts_path", "native_forecast_calibration_path", "typed_interfaces_dir", "simulator_bindings_path", "require_cuda"):
            settings.pop(key, None)
        settings["evaluation_order_seed"] = self.evaluation_order_seed
        state = {"actor." + name: value for name, value in self.actor.state_dict().items()}
        if self.manager is not None:
            for name, value in self._extra_deployment_state()["manager_actor"].items():
                state["coordinator." + name] = value
        return settings, state

    def _extra_deployment_state(self):
        if self.manager is None:
            return {}
        return {
            "signal": self.manager.kind,
            "per_site": self.manager.per_site,
            "curve_knots": self.manager.knots,
            "max_adjustment_eur_kwh": self.manager.bound,
            "manager_actor": {
                key: value
                for key, value in self.manager.network.state_dict().items()
                if not key.startswith("value.")
            },
        }

    def _restore_extra_policy_state(self, state):
        state = dict(state)
        restored_reference = state.pop("reference_sites", None)
        self._site_policy_prepared = state.pop("site_policy_prepared_with_independent_curves", False) is True
        if self.reference_sites is None and self.restore_rollout:
            self.reference_sites = restored_reference
        if self.manager is None:
            return super()._restore_extra_policy_state(state)
        if self.manager.phase == "coordinator":
            self.learner.rollout.clear()
        if not state or self.manager.kind in {"neutral", "rule"}:
            return
        if state.get("per_site", False) != self.manager.per_site:
            if state["training_phase"] == "local":
                if self.manager.bound != state["max_adjustment_eur_kwh"]:
                    raise ValueError("Incompatible community incentive curve in checkpoint")
                return  # Reuse the prepared site actor and fit a different coordinator.
            raise ValueError("Checkpoint was trained with a different community coordinator")
        if (
            state["curve_knots"] != self.manager.knots
            or state["max_adjustment_eur_kwh"] != self.manager.bound
        ):
            raise ValueError("Incompatible community incentive curve in checkpoint")
        self.manager.network.load_state_dict(state["manager"])
        self._coordinator_policy_ready = state.get("coordinator_policy_ready", state["training_phase"] == "coordinator")
        if self.restore_optimizers and self.manager.phase == state["training_phase"]:
            self.manager.optimizer.load_state_dict(state["manager_optimizer"])
        self.manager.rng.bit_generator.state = state["manager_rng"]
