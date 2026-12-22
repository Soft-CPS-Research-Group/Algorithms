"""Annual Stage 4 site schedules with separate combined and EV-only objectives."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from algorithms.agents.total_oracle_replay_policy import TotalOracleReplayPolicy
from algorithms.oracles.citylearn_total_energy import (
    _dataset_root,
    build_citylearn_total_energy_problem,
)
from algorithms.oracles.perfect_foresight_milp import SemanticSchedule
from algorithms.oracles.rolling_energy import update_measured_problem
from algorithms.oracles.total_energy_milp import solve_minimum_service_schedule
from algorithms.runtime.annual_service_replay import AnnualServiceReplay
from algorithms.runtime.atomic import atomic_json, file_hash

_DAILY_SERVICE_BLOCK_STEPS = 96
_SOLVE_FIELDS = (
    "service_phase_status", "solver_message", "model_minimum_certified",
    "minimum_service_shortfall_kwh", "service_shortfall_incumbent_kwh",
    "service_lower_bound_kwh", "independent_service_blocks",
)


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
    objective = policy.settings.annual_objective
    if objective == "ev_deficit":
        if len(policy._owners) != 30 or len(sites) != 18:
            raise ValueError("Stage 4 requires 30 sites including the 18 restricted sites")
        if not policy.annual_origin.get("bau_origin_verified"):
            raise ValueError("Annual EV deficit requires a verified BAU reset")
        # The registry describes changes to ratings, not the population to score.
        sites = list(policy._owners)
    return (
        root,
        sites,
        {
            "annual_objective": objective,
            "dataset": manifest["name"],
            "schema_sha256": forecast.schema_sha256,
            "restricted_sites_sha256": file_hash(registry),
            "model_intervals": policy.horizon_steps,
            "configured_replay_intervals": policy.end - policy.start,
            **policy.annual_origin,
        },
    )


def _annual_conditions(problem, objective):
    """Apply the terminal condition after substituting measured boundary energies."""
    if objective == "ev_deficit":
        return replace(
            problem,
            deferrable_cycles=tuple(
                replace(c, allow_service_shortfall=False) for c in problem.deferrable_cycles
            ),
            stationary_storage=tuple(
                replace(asset, final_energy_min_kwh=asset.initial_energy_kwh)
                for asset in problem.stationary_storage
            ),
            metadata={
                **problem.metadata,
                "annual_objective": objective,
                "stationary_model": "final energy at least the measured initial energy per battery",
                "programme_start_check": "current_step",
            },
        )
    return replace(
        problem,
        stationary_storage=tuple(
            replace(asset, final_energy_min_kwh=0.0) if asset.reserve_is_discharge_only else asset
            for asset in problem.stationary_storage
        ),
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
    problem = _annual_conditions(problem, policy.settings.annual_objective)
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


def _independent_service_blocks(problem, block_steps=_DAILY_SERVICE_BLOCK_STEPS):
    """Split only where no session, programme or stationary state crosses the cut."""
    if problem.stationary_storage or problem.horizon <= block_steps:
        return [(0, problem.horizon)]
    crosses_cut = np.zeros(problem.horizon + 1, dtype=bool)
    for session in problem.ev_sessions:
        crosses_cut[session.start_time_step + 1 : session.end_time_step + 1] = True
    for cycle in problem.deferrable_cycles:
        end = cycle.latest_start_time_step + len(cycle.load_profile_kwh)
        crosses_cut[cycle.earliest_start_time_step + 1 : end] = True
    safe = np.flatnonzero(~crosses_cut)
    proposed = np.arange(block_steps, problem.horizon, block_steps)
    cuts = sorted({0, problem.horizon, *map(int, safe[np.searchsorted(safe, proposed)])})
    return list(zip(cuts[:-1], cuts[1:]))


def _service_block(problem, start, stop):
    return replace(
        problem,
        price_eur_per_kwh=problem.price_eur_per_kwh[start:stop],
        base_net_load_kwh=problem.base_net_load_kwh[:, start:stop],
        ev_sessions=tuple(
            replace(
                session, start_time_step=session.start_time_step - start,
                end_time_step=session.end_time_step - start,
            )
            for session in problem.ev_sessions if start <= session.start_time_step < stop
        ),
        deferrable_cycles=tuple(
            replace(
                cycle, earliest_start_time_step=cycle.earliest_start_time_step - start,
                latest_start_time_step=cycle.latest_start_time_step - start,
            )
            for cycle in problem.deferrable_cycles if start <= cycle.earliest_start_time_step < stop
        ),
        electrical_services=tuple(
            replace(service, available_grid_power_kw=service.available_grid_power_kw[start:stop])
            for service in problem.electrical_services
        ),
        import_reserve_kw=problem.import_reserve_kw[start:stop],
        export_reserve_kw=problem.export_reserve_kw[start:stop],
        import_budget_kw=problem.import_budget_kw[start:stop],
    )


def _join_site_schedule(problem, plans, programme_starts):
    series = {}
    power = {}
    for start, stop, schedule in plans:
        for action in schedule.series:
            key = action.building_id, action.action_name
            if key not in series:
                series[key] = action, np.zeros(problem.horizon)
            series[key][1][start:stop] = action.values
        for building, actions in schedule.metadata["action_power_limits_kw"].items():
            for action, limits in actions.items():
                combined = power.setdefault(building, {}).setdefault(action, {})
                for name, value in limits.items():
                    combined[name] = max(combined.get(name, 0.0), value)
    return SemanticSchedule(
        problem_id=problem.problem_id,
        horizon=problem.horizon,
        timestep_hours=problem.timestep_hours,
        series=tuple(replace(action, values=tuple(values)) for action, values in series.values()),
        metadata={
            **problem.metadata,
            "formulation": "minimum_site_service_milp",
            "requires_citylearn_replay": True,
            "action_power_limits_kw": power,
            "annual_programme_starts": programme_starts,
        },
    )


def _solve_site_service(problem, options, record, *, block_steps=_DAILY_SERVICE_BLOCK_STEPS):
    blocks = _independent_service_blocks(problem, block_steps)
    record["independent_service_blocks"] = blocks
    if len(blocks) == 1:
        result = solve_minimum_service_schedule(problem, options)
        record.update(
            service_phase_status=result.service_phase_status,
            solver_message=result.solver.message,
            model_minimum_certified=result.minimum_service_shortfall_kwh is not None,
            minimum_service_shortfall_kwh=result.minimum_service_shortfall_kwh,
            service_shortfall_incumbent_kwh=result.service_phase_shortfall_incumbent_kwh,
            service_lower_bound_kwh=result.service_phase_lower_bound_kwh,
        )
        if result.schedule is None:
            return None
        return replace(
            result.schedule,
            metadata={
                **result.schedule.metadata,
                "annual_programme_starts": dict(result.selected_deferrable_starts),
            },
        )

    deadline = None if options.time_limit_seconds is None else monotonic() + options.time_limit_seconds
    lower_bound = 0.0
    incumbent = 0.0
    status = "optimal"
    plans = []
    programme_starts = {}
    for start, stop in blocks:
        remaining = None if deadline is None else max(0.0, deadline - monotonic())
        if remaining == 0:
            status = "limit_reached"
            break
        result = solve_minimum_service_schedule(
            _service_block(problem, start, stop),
            replace(options, time_limit_seconds=remaining),
        )
        if result.service_phase_status == "infeasible":
            record.update(service_phase_status="infeasible", solver_message=result.solver.message)
            return None
        if status == "optimal" and result.minimum_service_shortfall_kwh is None:
            status = result.service_phase_status
        lower_bound += max(0.0, result.service_phase_lower_bound_kwh or 0.0)
        if result.schedule is not None:
            plans.append((start, stop, result.schedule))
            programme_starts.update({
                cycle: None if step is None else start + step
                for cycle, step in result.selected_deferrable_starts.items()
            })
            incumbent += result.service_phase_shortfall_incumbent_kwh

    full_plan = len(plans) == len(blocks)
    certified = status == "optimal" and full_plan
    record.update(
        service_phase_status=status,
        solver_message=f"Solved {len(plans)} of {len(blocks)} independent blocks with a feasible plan",
        model_minimum_certified=certified,
        minimum_service_shortfall_kwh=incumbent if certified else None,
        service_shortfall_incumbent_kwh=incumbent if full_plan else None,
        service_lower_bound_kwh=lower_bound,
    )
    return _join_site_schedule(problem, plans, programme_starts) if full_plan else None


def _json_digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _plan_runtime():
    from citylearn import __version__ as simulator_version

    from algorithms.export.entity_policy import runtime_digest

    return {"algorithms": runtime_digest(), "simulator": simulator_version,
            "highspy": version("highspy"), "scipy": version("scipy"), "numpy": version("numpy")}


def _cached_site_plan(problem, options, record, directory, runtime):
    """Keep a complete incumbent and its original solver evidence for a restarted native replay."""
    from fcntl import LOCK_EX, flock

    key = _json_digest({
        "format": "annual-site-service-plan-v1", "runtime": runtime, "options": asdict(options),
        "problem_sha256": record["problem_sha256"],
    })
    path = directory / f"{key}.json"
    # A terminated process releases the lock, leaving only complete atomic entries.
    try:
        lock = path.with_suffix(".lock").open("a")
        try:
            flock(lock, LOCK_EX)
        except OSError:
            lock.close()
            raise
    except OSError as exc:
        record["plan_cache_error"] = str(exc)
        return _solve_site_service(problem, options, record)
    with lock:
        if path.exists():
            try:
                envelope = json.loads(path.read_text())
                payload = envelope["payload"]
                if envelope["key"] != key or envelope["sha256"] != _json_digest(payload):
                    raise ValueError("Invalid annual plan cache checksum")
                schedule = SemanticSchedule.from_dict(payload["schedule"])
                solver = payload["solver"]
                if (
                    set(solver) != set(_SOLVE_FIELDS)
                    or schedule.problem_id != problem.problem_id
                    or schedule.horizon != problem.horizon
                    or schedule.timestep_hours != problem.timestep_hours
                    or any(series.building_id not in problem.building_ids for series in schedule.series)
                ):
                    raise ValueError("Cached plan does not match the annual service problem")
            except (ValueError, KeyError, TypeError):
                record["replaced_invalid_plan_cache"] = True
            except OSError as exc:
                record["plan_cache_error"] = str(exc)
            else:
                record.update(solver, plan_source="cache", plan_cache_sha256=envelope["sha256"])
                return schedule
        schedule = _solve_site_service(problem, options, record)
        if schedule is not None:
            payload = {"schedule": schedule.to_dict(), "solver": {name: record[name] for name in _SOLVE_FIELDS}}
            digest = _json_digest(payload)
            record["plan_source"] = "solver"
            try:
                atomic_json(path, {"key": key, "sha256": digest, "payload": payload})
            except OSError as exc:
                record["plan_cache_error"] = str(exc)
            else:
                record["plan_cache_sha256"] = digest
        return schedule


def plan_year(policy, observations):
    root, sites, source = _annual_inputs(policy)
    cache_dir = policy.settings.annual_plan_cache_dir
    cache = Path(cache_dir).expanduser() if cache_dir else None
    if cache is not None:
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            source["plan_cache_error"] = str(exc)
            cache = None
        else:
            runtime = _plan_runtime()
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
            if cache is None:
                schedule = _solve_site_service(problem, policy.options, record)
            else:
                schedule = _cached_site_plan(problem, policy.options, record, cache, runtime)
            if schedule is not None:
                # Replay binding can fail even when the mathematical minimum is certified.
                policy.annual_plans[site] = _site_replay(
                    policy, site, problem, schedule, running
                )
                policy.annual_replay[site].planned_starts = schedule.metadata.get(
                    "annual_programme_starts"
                )
                record["replay_policy"] = "service_incumbent"
        except (ValueError, KeyError, OSError) as exc:
            record["error"] = str(exc)
        policy.annual_records.append(record)
        if policy.annual_result_path is not None:
            atomic_json(policy.annual_result_path, policy.annual_records)
