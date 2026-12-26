"""Bounded perfect forecasts and measured-state updates for the community MILP.

The data provider may cache Parquet files, but its extraction boundary returns
only [now, now + horizon). No weekly solution or other controller is consulted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from algorithms.oracles.citylearn_total_energy import (
    _connected_intervals,
    build_citylearn_total_energy_problem,
)
from algorithms.oracles.total_energy_milp import DeferrableCycle, TotalEnergyProblem


def _paired_week_requests(problem: TotalEnergyProblem, scored: int, deadlines: Mapping[str, int]):
    """Score only deadlines in the week. The next day must honour its open requests."""
    if not 0 < scored < problem.horizon:
        raise ValueError("A paired week needs a scored interval and a continuation")
    cycles = []
    for cycle in problem.deferrable_cycles:
        if cycle.earliest_start_time_step >= scored:
            continue
        if cycle.cycle_id not in deadlines:
            raise ValueError(f"Missing programme deadline for {cycle.cycle_id}")
        deadline = deadlines[cycle.cycle_id]
        latest = min(cycle.latest_start_time_step, deadline - len(cycle.load_profile_kwh) + 1)
        if latest < cycle.earliest_start_time_step:
            raise ValueError(f"No executable start by the deadline for {cycle.cycle_id}")
        cycles.append(replace(
            cycle, latest_start_time_step=latest,
            allow_service_shortfall=cycle.must_run and deadline < scored,
        ))
    return replace(
        problem,
        ev_sessions=tuple(
            replace(s, allow_departure_shortfall=s.allow_departure_shortfall and s.end_time_step < scored)
            for s in problem.ev_sessions if s.start_time_step < scored
        ),
        deferrable_cycles=tuple(cycles),
        metadata={
            **problem.metadata,
            "scored_week_steps": scored,
            "programme_deadlines": {c.cycle_id: deadlines[c.cycle_id] for c in cycles},
        },
    )


class BoundedDatasetForecast:
    """Perfect foresight restricted at the data boundary, not after optimization."""

    def __init__(
        self, schema_path: str | Path, building_ids=None, *, physics="conservative", weekly=False,
        continuation_hours=0, simulator_config=None,
    ):
        self.weekly = weekly
        self.continuation_hours = continuation_hours
        self.physics = physics
        self.schema_path = Path(schema_path).resolve()
        payload = self.schema_path.read_bytes()
        self.schema_sha256 = hashlib.sha256(payload).hexdigest()
        from algorithms.runtime.simulator import _apply_simulation_schema_overlays

        self.schema = _apply_simulation_schema_overlays(json.loads(payload), simulator_config)
        self.building_ids = building_ids
        self.timestep_hours = float(self.schema["seconds_per_time_step"]) / 3600.0
        self._cache: dict[Path, pd.DataFrame] = {}
        self._kinds: dict[str, str] = {}
        self._charger_files: dict[tuple[str, str], str] = {}
        for bid, building in self.schema["buildings"].items():
            if not building.get("include", True):
                continue
            for field in ("energy_simulation", "pricing"):
                self._kinds[str(building[field])] = "series"
            for cid, charger in (building.get("chargers") or {}).items():
                filename = str(charger["charger_simulation"])
                self._kinds[filename] = "series"
                self._charger_files[(bid, f"electric_vehicle_storage_{cid}")] = filename
            for appliance in (building.get("deferrable_appliances") or {}).values():
                self._kinds[str(appliance["cycle_profiles_file"])] = "profiles"
                self._kinds[str(appliance["flexibility_schedule_file"])] = "requests"

    def problem(
        self, start: int, end: int, *, episode_end: int | None = None,
        scored_week_steps: int | None = None,
    ) -> TotalEnergyProblem:
        limit = (168 + self.continuation_hours) if self.weekly else 24
        if start < 0 or end <= start or (end - start) * self.timestep_hours > limit + 1e-9:
            raise ValueError(f"A forecast must cover a positive window of at most {limit} hours.")
        if episode_end is not None and (not self.weekly or episode_end < end):
            raise ValueError("Invalid weekly episode boundary.")
        visible: dict[str, pd.DataFrame] = {}

        def read_window(root: Path, filename: Any) -> pd.DataFrame:
            filename = str(filename)
            if filename in visible:
                return visible[filename]
            path = (root / filename).resolve()
            if path not in self._cache:
                self._cache[path] = pd.read_parquet(path)
            source = self._cache[path]
            kind = self._kinds[filename]
            if kind == "series":
                if end > len(source):
                    raise ValueError(f"Forecast exceeds available data: {filename}")
                frame = source.iloc[start:end].reset_index(drop=True)
            elif kind == "requests":
                # Retain past/pending requests, never requests first available
                # beyond the forecast. Completed cycles are removed by state.
                frame = source.loc[
                    (source.earliest_start_time_step < end)
                    & (source.latest_start_time_step >= start)
                ].copy()
                frame["earliest_start_time_step"] -= start
                frame["latest_start_time_step"] -= start
            else:
                frame = source  # Static equipment profiles, not future events.
            visible[filename] = frame
            return frame

        built = build_citylearn_total_energy_problem(
            schema_path=self.schema_path,
            effective_schema=self.schema,
            start_time_step=0,
            end_time_step=end - start,
            settlement="community",
            building_ids=self.building_ids,
            read_data=read_window,
            episode_end_time_step=None if episode_end is None else episode_end - start,
            physics=self.physics,
        )
        problem = built.problem
        if self.weekly and built.diagnostics.runtime_drift_initial_soc_ev_session_ids:
            raise ValueError("Weekly oracle requires known arrival SOC for future EV sessions.")
        at_episode_end = episode_end == end
        open_at_episode_end = (
            set(built.diagnostics.right_truncated_ev_session_ids) if at_episode_end else set()
        )
        sessions = []
        continuing_sessions = []
        for session in problem.ev_sessions:
            filename = self._charger_files[(session.building_id, session.action_name)]
            frame = visible[filename]
            if self.weekly and start > 0 and session.start_time_step == 0:
                source = self._cache[(Path(built.diagnostics.dataset_root) / filename).resolve()]
                cut = source.iloc[start - 1 : start + 1]
                if any(a == 0 and b == 2 for a, b, _ in _connected_intervals(cut)):
                    continuing_sessions.append(session.session_id)
            if session.session_id in open_at_episode_end:
                # The last evaluation interval has no departure for this EV.
                # Keep the physical energy floor without a service deficit.
                sessions.append(replace(session, allow_departure_shortfall=False))
                continue
            # At a rolling horizon its announced target also acts as a reserve
            # for a future departure so that charging is not deferred repeatedly.
            row = frame.iloc[session.end_time_step if self.weekly else session.start_time_step]
            raw_target = float(row["electric_vehicle_required_soc_departure"])
            if self.physics == "simulator_linear":
                raw_target = np.float32(raw_target)
                if raw_target > 1:
                    raw_target = raw_target / np.float32(100)
            target = raw_target / 100.0 if raw_target > 1.0 else raw_target
            if not np.isfinite(target) or not 0 <= target <= 1:
                raise ValueError("Forecast EV target is missing or outside [0, 1].")
            sessions.append(
                replace(
                    session,
                    required_final_energy_kwh=max(
                        session.minimum_energy_kwh, session.capacity_kwh * target
                    ),
                )
            )
        problem = replace(
            problem,
            problem_id=f"milp-{'weekly' if self.weekly else 'mpc'}::{start}_{end}",
            ev_sessions=tuple(sessions),
            metadata={
                **problem.metadata,
                "source_start_time_step": start,
                "source_end_time_step_exclusive": end,
                "continuing_ev_sessions_at_boundary": continuing_sessions,
                "terminal_ev_policy": (
                    "departures_within_episode" if at_episode_end else "announced_user_target"
                ),
                "forecast": f"perfect_dataset_values_bounded_to_{limit}h",
                "global_optimum_claim": False,
            },
        )
        if scored_week_steps is None:
            return problem
        if not self.weekly or not self.continuation_hours or not at_episode_end:
            raise ValueError("Expected a complete paired week with continuation")
        deadlines = {}
        for bid in problem.building_ids:
            devices = self.schema["buildings"][bid].get("deferrable_appliances") or {}
            for aid, appliance in devices.items():
                frame = visible[str(appliance["flexibility_schedule_file"])]
                # read_window shifts start windows only. Deadlines are still absolute.
                for row in frame.itertuples(index=False):
                    deadlines[f"{bid}::{aid}::{row.cycle_id}"] = int(row.deadline_time_step) - start
        return _paired_week_requests(problem, scored_week_steps, deadlines)


def update_measured_problem(
    problem: TotalEnergyProblem,
    *,
    storage_energy: Mapping[tuple[str, str], tuple[float, float]],
    ev_energy: Mapping[tuple[str, str], tuple[float, float]],
    started_cycles: Mapping[str, tuple[int, DeferrableCycle]],
    now: int,
    terminal_storage_soc: float,
    numerical_margin: bool = True,
) -> tuple[TotalEnergyProblem, set[str]]:
    """Carry observed energy and committed appliance tails into a new solve."""
    margin = numerical_margin and problem.metadata.get("physics") == "simulator_linear"
    storage = []
    # Float32 simulator SOC can undershoot a planned terminal state through
    # round-off. Reserve 0.1 Wh in multi-step plans; accept 0.01 Wh of
    # final-step numerical tolerance instead of declaring that state infeasible.
    for asset in problem.stationary_storage:
        energy, physical_capacity = storage_energy[(asset.building_id, asset.action_name)]
        if not np.isfinite(energy) or not 0.0 <= energy <= physical_capacity + 1e-5:
            raise ValueError("Observed stationary energy is outside physical bounds.")
        storage.append(
            replace(
                asset,
                initial_energy_kwh=energy,
                capacity_kwh=max(asset.capacity_kwh, energy),
                final_energy_min_kwh=max(
                    asset.minimum_energy_kwh,
                    terminal_storage_soc * physical_capacity
                    + ((1e-4 if problem.horizon > 1 else -1e-5) if margin else 0.0),
                ),
            )
        )
    sessions = []
    for session in problem.ev_sessions:
        if margin:
            session = replace(
                session,
                required_final_energy_kwh=min(
                    session.capacity_kwh, session.required_final_energy_kwh + 1e-4
                ),
            )
        if session.start_time_step == 0:
            energy, physical_capacity = ev_energy[(session.building_id, session.action_name)]
            if abs(physical_capacity - session.capacity_kwh) > 1e-4:
                raise ValueError("Connected EV capacity differs from the forecast identity.")
            if not np.isfinite(energy) or not 0.0 <= energy <= physical_capacity + 1e-5:
                raise ValueError("Observed EV energy is outside physical bounds.")
            session = replace(session, initial_energy_kwh=energy)
        sessions.append(session)
    cycles = [c for c in problem.deferrable_cycles if c.cycle_id not in started_cycles]
    running_actions: set[str] = set()
    for cycle_id, (started_at, cycle) in started_cycles.items():
        elapsed = now - started_at
        if elapsed < 0:
            raise ValueError("A committed appliance cycle cannot start in the future.")
        tail = cycle.load_profile_kwh[elapsed : elapsed + problem.horizon]
        if not tail:
            continue
        # A forced tail retains the device's phase and occupancy, including
        # zero-power steps. The policy suppresses its synthetic start trigger.
        cycles.append(
            replace(
                cycle,
                earliest_start_time_step=0,
                latest_start_time_step=0,
                load_profile_kwh=tail,
                must_run=True,
                allow_service_shortfall=False,
            )
        )
        running_actions.add(cycle_id)
    return replace(
        problem,
        stationary_storage=tuple(storage),
        ev_sessions=tuple(sessions),
        deferrable_cycles=tuple(cycles),
        metadata={
            **problem.metadata,
            "terminal_storage_soc": terminal_storage_soc,
            "terminal_ev_policy": problem.metadata.get("terminal_ev_policy", "announced_user_target"),
            "measured_state": True,
            "carried_running_programmes": sorted(running_actions),
            "stationary_model": "measured initial energy, declared physics profile, fixed terminal SOC reserve",
            "numerical_service_margin_kwh": (1e-4 if margin else 0.0),
            "community_observations_used": problem.settlement == "community",
        },
    ), running_actions
