"""One continuous minimum-service MILP for each restricted Stage 4 site."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from algorithms.agents.total_oracle_replay_policy import TotalOracleReplayPolicy
from algorithms.oracles.citylearn_total_energy import (
    _dataset_root,
    build_citylearn_total_energy_problem,
)
from algorithms.oracles.rolling_energy import update_measured_problem
from algorithms.oracles.total_energy_milp import solve_minimum_service_schedule
from algorithms.runtime.annual_service_replay import AnnualServiceReplay
from algorithms.runtime.atomic import atomic_json, file_hash


def _annual_inputs(policy):
    forecast = policy.forecast
    root = _dataset_root(forecast.schema_path, forecast.schema)
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest.get("initial_state") != "bau"
        or manifest.get("steps_15min") != policy.horizon_steps
        or set(manifest.get("sites", ())) != set(policy._owners)
        or manifest.get("period", [])[:1] != ["2025-01-01 00:00:00+00:00"]
        or manifest.get("period", [])[-1:] != ["2025-12-31 23:45:00+00:00"]
    ):
        raise ValueError(
            "The annual reference requires the fixed community and its 2025 BAU origin"
        )
    registry = root / policy.settings.restricted_sites_file
    sites = pd.read_csv(registry, usecols=["site_id"])["site_id"].tolist()
    declared = manifest["conditions"]["restricted_limits"]["sites"]
    if (
        not sites
        or len(sites) != declared
        or len(set(sites)) != len(sites)
        or not set(sites).issubset(policy._owners)
    ):
        raise ValueError(
            "The restricted-site registry disagrees with the Stage 4 community manifest"
        )
    return (
        root,
        sites,
        {
            "dataset": manifest["name"],
            "schema_sha256": forecast.schema_sha256,
            "restricted_sites_sha256": file_hash(registry),
            "model_intervals": policy.horizon_steps,
            "configured_replay_intervals": policy.end - policy.start,
            "initial_state": "measured_community_bau",
        },
    )


def _site_problem(policy, observations, root, site, record):
    forecast = policy.forecast
    built = build_citylearn_total_energy_problem(
        schema_path=forecast.schema_path,
        effective_schema=forecast.schema,
        start_time_step=0,
        end_time_step=policy.horizon_steps,
        episode_end_time_step=policy.horizon_steps,
        settlement="individual",
        physics="simulator_linear",
        building_ids=[site],
        problem_id=f"{record['dataset']}::{site}::annual-service",
    )
    if built.diagnostics.runtime_drift_initial_soc_ev_session_ids:
        raise ValueError("The annual input lacks observed initial energy for a future EV session")
    unresolved = set(built.diagnostics.omitted_boundary_deferrable_cycle_ids)
    unresolved.update(built.diagnostics.restricted_deferrable_cycle_ids)
    unresolved.difference_update(policy._resolved_at_boundary, policy._started)
    if unresolved:
        raise ValueError(
            "An appliance request crosses the annual input boundary without a resolved service window"
        )
    problem = built.problem
    if len(problem.electrical_services) != 1:
        raise ValueError("A restricted site needs a declared electrical service")
    service = problem.electrical_services[0]
    rating_source = forecast.schema["buildings"][site]["electrical_service"].get(
        "available_grid_power"
    )
    if rating_source:
        path = root / rating_source
        series = pd.read_parquet(path, columns=[site])[site].to_numpy(dtype=float)
        if len(series) < problem.horizon:
            raise ValueError(f"{site}: available_grid_power does not cover the model year")
        values = series[: problem.horizon]
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"{site}: invalid available_grid_power rating")
        service = replace(service, available_grid_power_kw=tuple(values))
        record["available_grid_power_sha256"] = file_hash(path)
    record["import_rating_source"] = (
        rating_source or "schema.electrical_service.limits.total.import_kw"
    )
    cycles = tuple(
        replace(cycle, allow_service_shortfall=cycle.must_run)
        for cycle in problem.deferrable_cycles
        if cycle.cycle_id not in policy._resolved_at_boundary
    )
    problem = replace(problem, deferrable_cycles=cycles, electrical_services=(service,))
    storage, ev = policy._measured(problem, observations)
    started = {key: entry for key, entry in policy._started.items() if entry[1].building_id == site}
    problem, running = update_measured_problem(
        problem,
        storage_energy=storage,
        ev_energy=ev,
        started_cycles=started,
        now=0,
        terminal_storage_soc=0.0,
        numerical_margin=False,
    )
    # The annual service-only protocol has no artificial end-of-year stock target.
    # A discharge-only physical reserve still binds each battery withdrawal.
    problem = replace(
        problem,
        stationary_storage=tuple(
            replace(asset, final_energy_min_kwh=0.0) if asset.reserve_is_discharge_only else asset
            for asset in problem.stationary_storage
        ),
    )
    policy.annual_replay[site] = AnnualServiceReplay(
        problem,
        set(built.diagnostics.right_truncated_ev_session_ids),
        running,
        policy._resolved_at_boundary,
        forecast.schema["buildings"][site].get("chargers") or {},
    )
    record.update(
        problem_sha256=hashlib.sha256(problem.to_json(indent=None).encode()).hexdigest(),
        observed_storage_kwh={name: energy for (_, name), (energy, _) in storage.items()},
        observed_connected_ev_kwh={name: energy for (_, name), (energy, _) in ev.items()},
        carried_running_programmes=sorted(running),
        ev_sessions=len(problem.ev_sessions),
        censored_connections=len(built.diagnostics.right_truncated_ev_session_ids),
        mandatory_programmes=len(policy.annual_replay[site].programmes),
        runtime_rating_evidence=policy.annual_replay[site].ratings,
    )
    return problem, running


def _site_replay(policy, site, problem, schedule, running):
    running_actions = {c.action_name for c in problem.deferrable_cycles if c.cycle_id in running}
    if running_actions:
        schedule = replace(
            schedule,
            series=tuple(
                replace(series, values=(0.0, *series.values[1:]))
                if series.action_name in running_actions
                else series
                for series in schedule.series
            ),
        )
    converter = TotalOracleReplayPolicy({}, schedule=schedule)
    index = policy._owners[site]
    attachment = {
        field: [policy._attachment[field][index]]
        for field in ("observation_names", "action_names", "action_space", "observation_space")
    }
    converter.attach_environment(
        **attachment, metadata={**policy._attachment["metadata"], "building_names": [site]}
    )
    return converter


def plan_year(policy, observations):
    root, sites, source = _annual_inputs(policy)
    for site in sites:
        record = {
            **source,
            "site": site,
            "service_phase_status": "unavailable",
            "model_minimum_certified": False,
            "minimum_service_shortfall_kwh": None,
            "service_shortfall_incumbent_kwh": None,
            "service_lower_bound_kwh": None,
            "replay_policy": "BAU",
            "replay_verified": False,
            "replay_status": "indeterminate",
            "replay_evidence": {"missing_evidence": ["annual_replay_incomplete"]},
        }
        try:
            problem, running = _site_problem(policy, observations, root, site, record)
            result = solve_minimum_service_schedule(problem, policy.options)
            record.update(
                service_phase_status=result.service_phase_status,
                solver_message=result.solver.message,
                model_minimum_certified=result.minimum_service_shortfall_kwh is not None,
                minimum_service_shortfall_kwh=result.minimum_service_shortfall_kwh,
                service_shortfall_incumbent_kwh=result.service_phase_shortfall_incumbent_kwh,
                service_lower_bound_kwh=result.service_phase_lower_bound_kwh,
            )
            if result.schedule is not None:
                # Replay binding can fail even when the mathematical minimum is certified.
                policy.annual_plans[site] = _site_replay(
                    policy, site, problem, result.schedule, running
                )
                record["replay_policy"] = "service_incumbent"
        except (ValueError, KeyError, OSError) as exc:
            record["error"] = str(exc)
        policy.annual_records.append(record)
        if policy.annual_result_path is not None:
            atomic_json(policy.annual_result_path, policy.annual_records)
