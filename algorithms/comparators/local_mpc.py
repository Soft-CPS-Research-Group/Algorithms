"""Site-wise receding-horizon MILP using measured state and received forecasts."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.parquet as pq

from algorithms.agents.base_agent import BaseAgent
from algorithms.agents.milp_policy import MILPPolicy
from algorithms.comparators.mpc_data import ForecastBoundary, calendar_origin, pv_scale
from algorithms.comparators.mpc_inventory import (
    MissingMeasurement,
    SiteUnavailable,
    current_declarations,
    ev_connections,
    local_fault,
    measurement,
    missing_pv_channel,
    service_limits,
    site_schema,
    unavailable_devices,
)
from algorithms.comparators.mpc_operating_profile import OperatingProfiles
from algorithms.comparators.nominal_forecasts import build_nominal_mpc_archive
from algorithms.comparators.observed_view import announced_runtime_status
from algorithms.configuration.comparators import LocalMPCSettings
from algorithms.configuration.forecasts import forecast_requests
from algorithms.oracles.citylearn_contract import UnsupportedEquipmentModel
from algorithms.oracles.citylearn_total_energy import (
    _dataset_root,
    _parse_profile,
    _phase,
    build_citylearn_total_energy_problem,
)
from algorithms.oracles.programme_admission import _net_energy_bounds
from algorithms.oracles.rolling_energy import BoundedDatasetForecast
from algorithms.oracles.total_energy_milp import (
    DeferrableCycle,
    EVSession,
    StorageAsset,
    TotalEnergyProblem,
)
from algorithms.runtime.atomic import atomic_json
from algorithms.ti_marl.runtime.forecasts import IssuedForecastArchive
from algorithms.ti_marl.runtime.issued_forecasts import JoinedForecast

ObservationRows = list[npt.NDArray[np.float64]]
EntityIndices = dict[str, tuple[dict[str, int], dict[str, int]]]
RunningCycles = dict[str, tuple[int, DeferrableCycle]]


@dataclass
class _MipGapSummary:
    """Relative economic gaps for feasible plans, including time-limited incumbents."""

    count: int = 0
    unavailable: int = 0
    mean: float | None = None
    maximum: float | None = None

    def add(self, gap: float | None) -> None:
        if gap is None or not math.isfinite(gap) or gap < 0:
            self.unavailable += 1
            return
        self.count += 1
        self.mean = gap if self.mean is None else self.mean + (gap - self.mean) / self.count
        self.maximum = gap if self.maximum is None else max(self.maximum, gap)


class SiteMPC(MILPPolicy):
    """Reuse the oracle's service-first objectives and CityLearn action conversion."""

    declaration: dict[str, Any] | None
    allow_programme_shortfall = True

    def __init__(
        self,
        config: dict[str, Any],
        site: str,
        settings: LocalMPCSettings,
        site_forecast: Callable[[str, int], dict[str, Any] | None],
        forecast: BoundedDatasetForecast,
        boundary: ForecastBoundary,
        operating_profiles: OperatingProfiles | None = None,
    ) -> None:
        self.site, self.forecast, self.boundary = site, forecast, boundary
        self.local_settings, self.site_forecast = settings, site_forecast
        self.operating_profiles = operating_profiles
        self.decision_counts: Counter[str] = Counter()
        self.failed_solves = 0
        self.mip_gap = _MipGapSummary()
        super().__init__(
            {
                **config,
                "algorithm": {
                    "hyperparameters": {
                        "time_limit_seconds": settings.time_limit_seconds,
                        "mip_relative_gap": settings.mip_relative_gap,
                        "solver_threads": settings.solver_threads,
                        "terminal_storage_soc": settings.terminal_storage_soc,
                    },
                },
            }
        )
        self.options = replace(self.options, warm_start_economic=settings.warm_start_economic)
        if self.forecast.timestep_hours != 0.25:
            raise ValueError("The thesis LocalMPC requires 15-minute CityLearn intervals")

    def _make_forecast(self, *args: Any, **kwargs: Any) -> BoundedDatasetForecast:
        return self.forecast

    def _initial_inventory(self) -> list[dict[str, str]]:
        # The first numerical solve binds the current action layout.
        return []

    def _artifact_sites(self) -> tuple[str, ...]:
        return (self.site,)

    def attach_environment(self, **kwargs: Any) -> None:
        self._attachment = kwargs
        self.actions = tuple(kwargs["action_names"][0])
        space = kwargs["action_space"][0]
        if (
            len(set(self.actions)) != len(self.actions)
            or len(space.low) != len(self.actions)
            or np.any(space.low > 0)
            or np.any(space.high < 0)
        ):
            raise ValueError(f"Invalid local action layout or no neutral command for {self.site}")
        self._indices = [{name: i for i, name in enumerate(kwargs["observation_names"][0])}]
        self._owners = {self.site: 0}
        self.live: LiveObservation | None = None
        self.current_limits: dict[str, Any] | None = None
        self.limit_sources: dict[str, str] = {}
        self.mounted_contract = (
            (kwargs["metadata"].get("entity_specs") or {})
            .get("published_service_contracts", {})
            .get(self.site, {})
        )
        self.current_pv_bounds_kw: tuple[float, float] | None = None

    def _value(
        self, observations: ObservationRows, bid: str, namespace: str, asset: str, *fields: str
    ) -> float:
        if self.live is None:
            raise SiteUnavailable("missing current entity observation")
        for field in fields:
            if (value := self.live.read(namespace, f"{bid}/{asset}", field)) is not None:
                return value
        raise SiteUnavailable(f"missing {namespace}/{bid}/{asset}/{fields}")

    def _measured(
        self, problem: TotalEnergyProblem, observations: ObservationRows
    ) -> tuple[
        dict[tuple[str, str], tuple[float, float]], dict[tuple[str, str], tuple[float, float]]
    ]:
        devices: list[StorageAsset | EVSession] = [
            *problem.stationary_storage,
            *problem.ev_sessions,
        ]
        for item in devices:
            if item.action_name == "electrical_storage":
                capacity = self._value(
                    observations, self.site, "storage", item.action_name, "capacity_kwh"
                )
            else:
                capacity = self._value(
                    observations,
                    self.site,
                    "charger",
                    item.action_name.removeprefix("electric_vehicle_storage_"),
                    "connected_ev_battery_capacity_kwh",
                )
            if not math.isclose(capacity, item.capacity_kwh, rel_tol=1e-6, abs_tol=1e-5):
                raise SiteUnavailable(
                    f"observed capacity disagrees with the model for {item.action_name}"
                )
        return super()._measured(problem, observations)

    @staticmethod
    def _soc(value: float) -> float:
        if not -1e-6 <= value <= 1 + 1e-6:
            raise SiteUnavailable("current SOC is outside [0, 1]")
        return MILPPolicy._soc(value)

    def predict(
        self,
        observations: ObservationRows,
        deterministic: bool | None = None,
        *,
        context: Any = None,
    ) -> list[list[float]]:
        self.current_limits = None
        self.limit_sources = {}
        self.current_pv_bounds_kw = None
        try:
            if not self.actions:
                return self._neutral("no active controls")
            if self.live is None:
                raise SiteUnavailable("current entity observation unavailable")
            robustness = self.forecast.schema.get("robustness") or {}
            if (
                robustness.get("enabled")
                and self.live.status is None
                and (robustness.get("agent_observation_contract") or {}).get("mode", "known_faults")
                == "known_faults"
            ):
                raise SiteUnavailable("missing published fault status")
            fault = self.live.fault(self.site)
            if fault:
                raise SiteUnavailable(fault)
            if self.declaration is None:
                raise SiteUnavailable(f"missing declaration for {self.site}")
            outage = self.live.read("building", self.site, "power_outage")
            if outage is None and (self.declaration.get("power_outage") or {}).get(
                "simulate_power_outage"
            ):
                raise SiteUnavailable("missing current grid-outage measurement")
            if outage is not None and outage > 0.5:
                raise SiteUnavailable("grid outage")
            return super().predict(observations, deterministic=True)
        except (SiteUnavailable, UnsupportedEquipmentModel) as exc:
            return self._neutral(str(exc))

    def _record(self, row: dict[str, Any]) -> None:
        if self.local_settings.decision_log == "summary":
            solver = row.get("solver") or {}
            reason = row.get("reason")
            status = solver.get("status")
            if status is None:
                status = (
                    "no_active_controls" if reason == "no active controls" else "neutral_request"
                )
            self.decision_counts[status] += 1
            if row.get("failed") or (solver and not solver.get("has_solution")):
                self.failed_solves += 1
            elif solver:
                self.mip_gap.add(solver.get("mip_gap"))
            return
        super()._record(
            {
                **row,
                "site": self.site,
                "horizon_boundary": self.local_settings.horizon_boundary,
                "action_names": list(self.actions),
                "topology_version": getattr(self.live, "version", None),
                "service_limits_kw": self.current_limits,
                "service_rating_sources": self.limit_sources,
                "future_import_rating_assumption": (
                    "persist_current_published_rating"
                    if self.limit_sources.get("grid_import") == "current_available_grid_power"
                    else None
                ),
                "current_pv_bounds_kw": self.current_pv_bounds_kw,
                "unavailable_devices": sorted(
                    name
                    for name in (self.live.unavailable if self.live is not None else ())
                    if name.startswith(f"{self.site}/")
                ),
            }
        )

    def _no_plan(self, row: dict[str, Any]) -> list[list[float]]:
        return self._neutral("solver returned no feasible plan", row)

    def _neutral(self, reason: str, diagnostic: dict[str, Any] | None = None) -> list[list[float]]:
        actions = [[0.0] * len(self.actions)]
        self._record(
            {
                "episode": self._episode,
                "step": self._step,
                "site": self.site,
                "source_start": self.start + self._step,
                **(diagnostic or {}),
                "decision": "neutral_request",
                "reason": reason,
                "actions": actions,
            }
        )
        self._step += 1
        return actions

    def _decision_end(self, now: int) -> int:
        # The end of a scored window is not information available to this controller.
        return self.boundary.decision_end(self.site, now, self.horizon_steps)

    def _describe_forecast(self) -> str:
        return f"site_mpc_{self.local_settings.demand_and_solar}_load_and_pv"

    def _local(self, *names: str) -> float:
        if self.live is None:
            raise SiteUnavailable("missing current entity observation")
        for name in names:
            if name.startswith("district__"):
                value = self.live.district(name.removeprefix("district__"))
            else:
                value = self.live.read("building", self.site, name)
            if value is not None:
                return value
        raise SiteUnavailable(f"missing current {names} for {self.site}")

    def _source(self, root: Path, filename: str) -> pd.DataFrame:
        supplied = getattr(self, "serving_tables", None)
        if supplied is not None:
            if filename not in supplied:
                raise SiteUnavailable(f"Missing announced appliance data: {filename}")
            table = supplied[filename]
            return pd.DataFrame.from_records(table["rows"], columns=table["columns"])
        path = (root / filename).resolve()
        if path not in self.forecast._cache:
            columns = None
            if self.declaration and filename == self.declaration.get("energy_simulation"):
                fields = pq.ParquetFile(path).schema_arrow.names
                columns = [
                    field for field in ("non_shiftable_load", "solar_generation") if field in fields
                ]
            self.forecast._cache[path] = pd.read_parquet(path, columns=columns)
        return self.forecast._cache[path]

    def _request_frame(
        self,
        aid: str,
        declaration: dict[str, Any],
        definition: dict[str, Any],
        root: Path,
        now: int,
        observations: ObservationRows,
        running: RunningCycles,
        *,
        end: int | None = None,
    ) -> pd.DataFrame:
        """Resolve the programme currently announced and restore a confirmed running tail."""

        def read(field: str) -> float:
            return self._value(observations, self.site, "deferrable_appliance", aid, field)

        columns = [
            "cycle_id",
            "profile_id",
            "earliest_start_time_step",
            "latest_start_time_step",
            "must_run",
        ]
        empty = pd.DataFrame(columns=columns)
        is_running = read("running") > 0.5
        if not is_running and read("pending") <= 0.5:
            return empty
        # Use only the request currently announced by the site. A profile
        # lookup cannot introduce an unseen arrival or a future programme.
        schedule = self._source(root, declaration["flexibility_schedule_file"])
        settled_meters = getattr(getattr(self, "live", None), "settled_meters", False)
        step_hours = 0.25
        duration = read("cycle_duration_steps")
        remaining = int(read("remaining_duration_steps")) if is_running else 0
        if settled_meters and is_running:
            # Running rows report zero time to latest start, even for an early
            # start. Recover the actual start from the announced running tail.
            started = now - (duration - remaining)
            deadline = round(read("hours_until_deadline") / step_hours)
            match = schedule.loc[
                (schedule.earliest_start_time_step <= started)
                & (schedule.latest_start_time_step >= started)
                & ((schedule.deadline_time_step - now).clip(lower=0) == deadline)
            ]
        else:
            if settled_meters:
                last = now + round(read("hours_until_latest_start") / step_hours)
                first = last - round(read("start_window_width_hours") / step_hours)
            else:
                first = int(read("earliest_start_time_step"))
                last = int(read("latest_start_time_step"))
            if not is_running and (first > now or last < now):
                return empty
            same_start = schedule.earliest_start_time_step == first
            if settled_meters:
                deadline = now + round(read("hours_until_deadline") / step_hours)
                # The public window ends at the last feasible start in this
                # episode. Its catalogue entry can have a later start limit.
                match = schedule.loc[
                    same_start
                    & (schedule.deadline_time_step == deadline)
                    & (schedule.latest_start_time_step >= last)
                ]
            else:
                match = schedule.loc[same_start & (schedule.latest_start_time_step == last)]
        trace = getattr(self, "serving_evidence", None)
        if trace is not None:
            key = declaration["flexibility_schedule_file"]
            table = trace.setdefault(key, {"columns": list(schedule.columns), "rows": []})
            for row in match.to_dict(orient="records"):
                if row not in table["rows"]:
                    table["rows"].append(row)
        if len(match) != 1:
            raise SiteUnavailable(f"no unique model for the observed request on {aid}")
        request = match.iloc[0]
        profiles = self._source(root, declaration["cycle_profiles_file"])
        if trace is not None:
            trace[declaration["cycle_profiles_file"]] = {
                "columns": list(profiles.columns),
                "rows": profiles.to_dict(orient="records"),
            }
        match_profile = profiles.loc[profiles.profile_id.astype(str) == str(request.profile_id)]
        if len(match_profile) != 1:
            raise SiteUnavailable(f"missing declared load profile for {aid}")
        profile = _parse_profile(match_profile.iloc[0].load_profile)
        if len(profile) != duration or not math.isclose(
            sum(profile), read("cycle_energy_kwh"), rel_tol=1e-5, abs_tol=1e-5
        ):
            raise SiteUnavailable(f"observed cycle differs from the declared model for {aid}")
        if is_running:
            tail = profile[-remaining:] if 0 < remaining <= len(profile) else ()
            energy_now = (
                read("current_step_power_kw") * step_hours
                if settled_meters
                else read("current_step_energy_kwh")
            )
            if (
                not tail
                or not math.isclose(
                    sum(tail), read("remaining_energy_kwh"), rel_tol=1e-5, abs_tol=1e-5
                )
                or not math.isclose(tail[0], energy_now, rel_tol=1e-5, abs_tol=1e-5)
            ):
                raise SiteUnavailable(f"unconfirmed remaining load profile for {aid}")
            key = f"{self.site}::{aid}::{request.cycle_id}"
            phase = _phase(
                (declaration.get("attributes") or {}).get("phase_connection"),
                default_split=definition["electrical_service"].get("default_split", "balanced"),
            )
            running[key] = (
                now,
                DeferrableCycle(
                    key,
                    self.site,
                    f"deferrable_appliance_{aid}",
                    0,
                    0,
                    tail,
                    phase_connection=phase,
                ),
            )
            return empty
        earliest = max(first - now, int(read("can_start") <= 0.5))
        if earliest > last - now:
            return empty
        return pd.DataFrame(
            [
                [
                    request.cycle_id,
                    request.profile_id,
                    earliest,
                    last - now,
                    read("must_run") > 0.5 and (end is None or last < end),
                ]
            ],
            columns=columns,
        )

    def _programme_only_nowcast(self, problem, running):
        """Use the latest settled load when a single mandatory start is near its phase limit."""
        if running or len(problem.electrical_services) != 1:
            return problem
        ready = [
            c for c in problem.deferrable_cycles if c.must_run and c.earliest_start_time_step == 0
        ]
        if len(ready) != 1:
            return problem
        observed = self.live.read("building", self.site, "non_shiftable_load")
        profile = np.asarray(ready[0].load_profile_kwh)
        if observed is None or observed < 0 or len(profile) > problem.horizon:
            return problem
        lo, hi = _net_energy_bounds(problem.electrical_services[0], 0, problem.timestep_hours)
        prior = problem.base_net_load_kwh[0, : len(profile)] + profile
        candidate = observed + profile
        if np.max(prior) <= hi or np.max(candidate) > hi or np.min(candidate) < lo:
            return problem
        base = problem.base_net_load_kwh.copy()
        base[0, : len(profile)] = observed
        # The persistence check applies to a start now. A later start must
        # pass its own check against the measurements then available.
        cycles = tuple(
            replace(c, latest_start_time_step=0) if c is ready[0] else c
            for c in problem.deferrable_cycles
        )
        return replace(problem, base_net_load_kwh=base, deferrable_cycles=cycles)

    def _build_problem(
        self, now: int, end: int, observations: ObservationRows
    ) -> TotalEnergyProblem:
        if self.live is None or self.declaration is None:
            raise SiteUnavailable("missing current observation or declaration")
        live: LiveObservation = self.live
        stage = self.local_settings
        forecast = self.site_forecast(self.site, now * 900)
        if forecast is None:
            raise SiteUnavailable(f"No forecast has arrived for {self.site} at interval {now}")
        if forecast.get("mpc_candidate") != stage.forecast_candidate:
            raise ValueError(
                f"{self.site}: forecast archive does not match the configured MPC candidate {stage.forecast_candidate!r}"
            )
        size = end - now
        schema = site_schema(
            self.forecast.schema, self.site, {self.site: self.declaration}, self.actions
        )
        definition = schema["buildings"][self.site]
        definition["electrical_service"], self.limit_sources = service_limits(
            definition.get("electrical_service"),
            self.mounted_contract,
            lambda key: live.read("building", self.site, key),
        )
        self.current_limits = definition["electrical_service"]["limits"]
        load_now = None if live.settled_meters else self._local("non_shiftable_load")
        # Zero-capacity placeholders describe sites awaiting commissioning. Use only
        # the currently attached nameplate, including its acknowledged overrides.
        attached = live.has_pv(self.site)
        if attached and not definition.get("pv"):
            raise SiteUnavailable("attached PV without a declared physical model")
        try:
            scale = pv_scale(definition.get("pv")) if attached else 0.0
        except ValueError as exc:
            raise SiteUnavailable(f"{self.site}: {exc}") from exc
        pv_active = scale > 0
        # Both the issued and perfect readers supply physical kWh to the numerical model.
        panel = definition.pop("pv", None)
        solar = None if live.settled_meters else live.current_solar(self.site)
        pv_now = abs(solar or 0.0)
        if not pv_active and pv_now > 1e-5:
            raise SiteUnavailable("measured PV generation without an attached PV model")
        pv_upper_kw = pv_now / self.forecast.timestep_hours
        if pv_active and solar is None:
            nameplate = (panel.get("attributes") or {}).get("nominal_power")
            if nameplate is None or nameplate <= 0:
                raise SiteUnavailable("missing generation and no confirmed PV nameplate")
            pv_upper_kw = float(nameplate)
        self.current_pv_bounds_kw = (pv_now / self.forecast.timestep_hours, pv_upper_kw)
        price_now = self._local("electricity_pricing", "district__electricity_pricing")
        active_targets: dict[str, tuple[float, int]] = {}
        # Cloned devices may share a source profile or connection file. Their
        # current connections and announced requests are still independent.
        charger = {}
        for cid, declaration in definition["chargers"].items():
            handle = f"current:charger:{cid}"
            charger[handle] = cid
            definition["chargers"][cid] = {**declaration, "charger_simulation": handle}
        appliance = {}
        for aid, declaration in definition["deferrable_appliances"].items():
            handle = f"current:appliance:{aid}"
            appliance[handle] = (aid, declaration)
            definition["deferrable_appliances"][aid] = {
                **declaration,
                "flexibility_schedule_file": handle,
            }
        running: RunningCycles = {}
        passive_frame = None

        def received(channel: str, current: float | None, scale: float) -> list[float]:
            sources = forecast.contributors if isinstance(forecast, JoinedForecast) else (forecast,)
            if any(
                row["interval_seconds"] != 900 or row["valid_from_seconds"] % 900 for row in sources
            ):
                raise ValueError("LocalMPC requires forecasts on the 15-minute grid")
            values = [] if current is None else [current]
            # A regular delivery is a contiguous slice on the same UTC grid.
            # Keep the per-interval path for holes and source-specific EV arrivals.
            if not (channel == "expected_arrivals_kw" and isinstance(forecast, JoinedForecast)):
                first = now + len(values) - int(forecast["valid_from_seconds"] // 900)
                stop = first + end - now - len(values)
                samples = forecast.get(channel, ())
                if 0 <= first < stop <= len(samples):
                    window = np.asarray(samples[first:stop], dtype=float)
                    if np.isfinite(window).all() and not (window == live.missing).any():
                        values.extend((window * scale).tolist())
                        return values
            for t in range(now + len(values), end):
                source = forecast
                if channel == "expected_arrivals_kw" and isinstance(forecast, JoinedForecast):
                    # The expected arrivals accompany the load revision selected for this delivery.
                    delivery = t - int(forecast["valid_from_seconds"] // 900)
                    load_sources = forecast.source_ids[1]
                    source_id = load_sources[delivery] if 0 <= delivery < len(load_sources) else 0
                    if not source_id:
                        raise SiteUnavailable(
                            f"{self.site}: missing load forecast for interval {t}"
                        )
                    source = forecast.contributors[source_id - 1]
                ix = math.floor(
                    (900 * t - source["valid_from_seconds"]) / source["interval_seconds"]
                )
                samples = source.get(channel, ())
                if ix < 0 or ix >= len(samples) or samples[ix] is None:
                    raise SiteUnavailable(
                        f"{self.site}: received {channel} does not cover interval {t}"
                    )
                value = scale * float(samples[ix])
                if not math.isfinite(value) or samples[ix] == live.missing:
                    raise SiteUnavailable(
                        f"{self.site}: nonfinite {channel} forecast for interval {t}"
                    )
                values.append(value)
            return values

        def reader(root: Path, filename: Any) -> pd.DataFrame:
            nonlocal passive_frame
            name = str(filename)
            if name == str(definition["energy_simulation"]):
                if stage.demand_and_solar == "perfect" and not (
                    stage.mpc_window_inputs_path and forecast.get("actual_future")
                ):
                    data = self.boundary.perfect(
                        self.site, self._source(root, name), now, end, scale
                    )
                    if not live.settled_meters:
                        data.loc[0, ["non_shiftable_load", "solar_generation"]] = [load_now, pv_now]
                    if (
                        stage.forecast_candidate == "four_matching_days_with_ev"
                        and "expected_arrivals_kw" not in forecast
                    ):
                        raise ValueError(
                            "Perfect LocalMPC requires a reissued EV-augmented forecast "
                            "with a separate expected_arrivals_kw curve"
                        )
                else:
                    # An entity window stops at the episode boundary. Only the perfect
                    # benchmark can use the existing measured continuation beyond it.
                    if stage.demand_and_solar == "perfect" and self.end + 1 < end:
                        offset = self.end + 1 - now
                        if any(
                            None in forecast[k][offset:size]
                            for k in ("non_shiftable_kw", "solar_kw")
                        ):
                            tail = self.boundary.perfect(
                                self.site, self._source(root, name), self.end + 1, end, scale
                            )
                            for key, column in (
                                ("non_shiftable_kw", "non_shiftable_load"),
                                ("solar_kw", "solar_generation"),
                            ):
                                forecast[key][offset:size] = (tail[column] * 4).tolist()
                    data = pd.DataFrame(
                        {
                            "non_shiftable_load": received("non_shiftable_kw", load_now, 0.25),
                            "solar_generation": received(
                                "solar_kw", None if live.settled_meters else pv_now, 0.25
                            )
                            if pv_active
                            else np.zeros(size),
                        }
                    )
                # The current EVs are modelled individually. Both forecast arms
                # also see the same anticipated demand from future arrivals.
                # Older issued-only archives already included it in demand.
                if "expected_arrivals_kw" in forecast:
                    expected = received("expected_arrivals_kw", 0.0, 0.25)
                    if (
                        stage.forecast_candidate != "four_matching_days_with_ev"
                        or min(expected) < 0
                    ):
                        raise ValueError(
                            f"{self.site}: invalid expected EV arrivals for this forecast"
                        )
                    data["non_shiftable_load"] += expected
                passive_frame = data
                return passive_frame
            if name == str(definition["pricing"]):
                return pd.DataFrame(
                    {"electricity_pricing": received("price_eur_per_kwh", price_now, 1)}
                )
            if name in charger:
                identifier = charger[name]

                def meter(field: str) -> float:
                    return self._value(observations, self.site, "charger", identifier, field)

                states = np.zeros(size, dtype=int)
                ids = [""] * size
                soc = np.full(size, np.nan)
                targets = np.full(size, np.nan)
                columns = {
                    "electric_vehicle_charger_state": states,
                    "electric_vehicle_id": ids,
                    "electric_vehicle_current_soc": soc,
                    "electric_vehicle_required_soc_departure": targets,
                }
                connected = meter("connected_state") > 0.5
                if connected != (f"{self.site}/{identifier}" in live.connections):
                    raise SiteUnavailable(f"inconsistent connection for {identifier}")
                if connected:
                    # Only the identity in the current, observed connection is used.
                    # Position and target come from telemetry, never future charger rows.
                    current_id = live.connections.get(f"{self.site}/{identifier}")
                    if not (schema.get("electric_vehicles_def") or {}).get(current_id):
                        raise SiteUnavailable(
                            f"missing model or observed EV identity for {identifier}"
                        )
                    until = meter("connected_ev_departure_time_step")
                    if until < 0:
                        # A connected vehicle can have a departure outside the visible
                        # schedule. Keep this port idle and optimise the other assets.
                        return pd.DataFrame(columns)
                    remaining_steps = int(math.ceil(until))
                    stop = min(size, max(1, remaining_steps))
                    states[:stop] = 1
                    ids[:stop] = [current_id] * stop
                    soc[:stop] = meter("connected_ev_soc")
                    target = self._soc(meter("connected_ev_required_soc_departure"))
                    targets[:stop] = target
                    active_targets[f"electric_vehicle_storage_{identifier}"] = (
                        target,
                        max(0, remaining_steps - size),
                    )
                return pd.DataFrame(columns)
            if name in appliance:
                aid, declaration = appliance[name]
                return self._request_frame(
                    aid, declaration, definition, root, now, observations, running, end=end
                )
            data = self._source(root, name)
            trace = getattr(self, "serving_evidence", None)
            if trace is not None:
                trace[name] = {
                    "columns": list(data.columns),
                    "rows": data.to_dict(orient="records"),
                }
            return data

        root_override = (
            self.forecast.schema_path.parent if hasattr(self, "serving_tables") else None
        )
        problem = build_citylearn_total_energy_problem(
            schema_path=self.forecast.schema_path,
            effective_schema=schema,
            data_root=root_override,
            start_time_step=0,
            end_time_step=size,
            settlement="individual",
            building_ids=[self.site],
            read_data=reader,
            physics=self.settings.physics,
        ).problem
        if (
            stage.use_recent_load_for_programmes
            and live.settled_meters
            and not (charger or pv_active or problem.stationary_storage)
        ):
            problem = self._programme_only_nowcast(problem, running)
        self._started = running  # Reconciled from measured execution, including after faults.

        # SoftCPS available_* already incorporates latent SOC and grid headroom.
        # The MILP applies those constraints to the operating measurements itself.
        def port_limit(kind: str, identifier: str, field: str, declared: float) -> float:
            if f"{self.site}/{identifier}" in live.unavailable:
                return 0.0
            rating = live.read(kind, f"{self.site}/{identifier}", field)
            if rating is not None and rating < 0:
                raise SiteUnavailable(f"invalid {field} for {identifier}")
            return min(rating, declared) if rating is not None else declared

        storage = tuple(
            replace(
                asset,
                first_charge_kw=port_limit(
                    "storage", asset.action_name, "nominal_power_kw", asset.max_charge_kw
                ),
                first_discharge_kw=port_limit(
                    "storage", asset.action_name, "nominal_power_kw", asset.max_discharge_kw
                ),
            )
            for asset in problem.stationary_storage
        )
        sessions = []
        for session in problem.ev_sessions:
            identifier = session.action_name.removeprefix("electric_vehicle_storage_")
            target, steps_after_horizon = active_targets[session.action_name]
            # A later departure is not due at the planning boundary. Reserve
            # only what even full-rate later charging cannot supply. This
            # optimistic bound needs no forecast beyond the next 24 hours.
            later_capacity = (
                steps_after_horizon
                * problem.timestep_hours
                * session.max_charge_kw
                * session.charge_efficiency
            )
            sessions.append(
                replace(
                    session,
                    first_charge_kw=port_limit(
                        "charger", identifier, "max_charging_power_kw", session.max_charge_kw
                    ),
                    first_discharge_kw=port_limit(
                        "charger", identifier, "max_discharging_power_kw", session.max_discharge_kw
                    ),
                    required_final_energy_kwh=max(
                        session.minimum_energy_kwh,
                        session.capacity_kwh * target - later_capacity,
                    ),
                )
            )
        if passive_frame is None:
            raise RuntimeError("The site problem did not request its passive load")
        profiles = self.operating_profiles
        operating_limits = {}
        if profiles is not None:
            import_reserve, export_reserve, budget = profiles.curves(self.site, now, size)
            operating_limits = {
                "reserve_slack_eur_per_kwh": profiles.reserve_penalty,
                "protect_first_reserve": not live.settled_meters,
                "import_budget_kw": tuple(budget),
                "import_excess_eur_per_kwh": profiles.peak_penalty,
                "import_excess_bands_kw": profiles.peak_bands,
            }
            if live.settled_meters:
                # The calibrated residual refers to net load, not PV alone.
                self.current_pv_bounds_kw = None
        else:
            # The legacy profile reserves simultaneous primitive errors.
            margin = forecast.get("calibration_error_kw")
            if margin is None:
                if stage.forecast_error_kw is None:
                    raise ValueError("LocalMPC needs frozen preparation errors for load and PV")
                margin = (stage.forecast_error_kw, stage.forecast_error_kw)
            error_load, error_pv = (max(float(x), stage.forecast_error_kw or 0.0) for x in margin)
            if not pv_active:
                error_pv = 0.0
            load = (
                np.asarray(passive_frame["non_shiftable_load"], dtype=float)
                / problem.timestep_hours
            )
            pv = np.asarray(passive_frame["solar_generation"], dtype=float) / problem.timestep_hours
            import_reserve = error_load + np.minimum(pv, error_pv)
            export_reserve = error_pv + np.minimum(load, error_load)
            if live.settled_meters:
                self.current_pv_bounds_kw = (max(0.0, pv[0] - error_pv), pv[0] + error_pv)
            if stage.reserve_slack_eur_per_kwh is not None:
                operating_limits = {
                    "reserve_slack_eur_per_kwh": stage.reserve_slack_eur_per_kwh,
                    "protect_first_reserve": not live.settled_meters,
                }
        if not live.settled_meters:
            import_reserve[0] = 0.0
            export_reserve[0] = self.current_pv_bounds_kw[1] - self.current_pv_bounds_kw[0]
        service_protection = {}
        if stage.protect_service_deadlines:
            if len(sessions) > 1:
                # Value the accepted minimum when simultaneously connected EVs
                # compete. Credit any charging still possible beyond the horizon.
                service_protection["ev_service_floor_kwh"] = {
                    s.session_id: s.required_final_energy_kwh - 0.05 * s.capacity_kwh
                    for s in sessions
                    if s.required_final_energy_kwh - 0.05 * s.capacity_kwh > s.minimum_energy_kwh
                }
                if stage.prioritize_earlier_ev_departures:
                    latest = max(s.end_time_step for s in sessions)
                    floors = service_protection["ev_service_floor_kwh"]
                    service_protection["ev_service_floor_weights"] = {
                        s.session_id: 6.0
                        for s in sessions
                        if s.session_id in floors and s.end_time_step < latest
                    }
                    for session in sessions:
                        if session.session_id in service_protection["ev_service_floor_weights"]:
                            floors[session.session_id] = min(
                                session.required_final_energy_kwh,
                                floors[session.session_id] + 0.25,
                            )
            service_protection["programme_deadline_buffer_steps"] = 2
        return replace(
            problem,
            stationary_storage=storage,
            ev_sessions=tuple(sessions),
            import_reserve_kw=tuple(import_reserve),
            export_reserve_kw=tuple(export_reserve),
            metadata={
                **problem.metadata,
                "source_start_time_step": now,
                "source_end_time_step_exclusive": end,
                "forecast": self._describe_forecast(),
                "forecast_candidate": stage.forecast_candidate,
                **service_protection,
            },
            **operating_limits,
        )


class LiveObservation:
    """Retain only this decision's agent-facing measurements; never use simulator internals."""

    def __init__(
        self,
        payload: dict[str, Any],
        tables: dict[str, Any],
        indices: EntityIndices,
        missing: float | None,
    ) -> None:
        self.values = payload.get("tables", {})
        self.indices = indices
        self.missing = missing
        self.connections = ev_connections(tables, payload.get("edges", {}))
        meta = payload.get("meta", {})
        self.settled_meters = (
            meta.get("temporal_semantics", {}).get("realized_measurements") == "t_minus_1_settled"
        )
        self.version = meta.get("topology_version")
        status = meta.get("runtime_status")
        self.status = announced_runtime_status(status) if status is not None else None
        self.unavailable = unavailable_devices(self.status or {})
        self.missing_pv_sites = {
            row.get("building_id") or str(row.get("target_id") or "").split("/")[0]
            for channel in ("sensor_channels", "value_quality")
            for row in (self.status or {}).get(channel, ())
            if missing_pv_channel(row)
            and not str(row.get("target_feature") or "").startswith("pv_surplus_")
        }

    def read(self, kind: str, entity: str, field: str) -> float | None:
        rows, columns = self.indices.get(kind, ({}, {}))
        if entity not in rows or field not in columns or kind not in self.values:
            return None
        try:
            raw = self.values[kind][rows[entity]][columns[field]]
            return measurement(raw, field, self.missing)
        except (IndexError, TypeError) as exc:
            raise SiteUnavailable(f"incomplete {kind}/{entity}/{field} measurement") from exc

    def has_pv(self, site: str) -> bool:
        rows, _ = self.indices.get("pv", ({}, {}))
        return any(identifier.startswith(f"{site}/") for identifier in rows)

    def current_solar(self, site: str) -> float | None:
        if site in self.missing_pv_sites:
            return None
        try:
            # pv_power_kw describes the previous endogenous interval in SoftCPS.
            return self.read("building", site, "solar_generation")
        except MissingMeasurement:
            return None

    def district(self, field: str) -> float | None:
        rows, _ = self.indices.get("district", ({}, {}))
        if not rows:
            return None
        return self.read("district", next(iter(rows)), field)

    def fault(self, site: str) -> str | None:
        evs = {ev for cid, ev in self.connections.items() if cid.startswith(f"{site}/")}
        return local_fault(self.status or {}, site, evs, self.unavailable)


class LocalMPC(BaseAgent):
    """Give each site's solver only its own raw CityLearn observation and archive view."""

    requires_public_service_contracts = True
    requires_entity_observation_context = True
    supports_dynamic_topology = True
    requires_final_pipeline_stage = True
    _use_raw_observations = True

    def __init__(
        self, config: dict[str, Any], *, archive=None, forecast=None, serving_lengths=None
    ) -> None:
        super().__init__()
        self.config = config
        self.settings = LocalMPCSettings.model_validate(config["algorithm"]["hyperparameters"])
        self._forecast_workspace = None
        self.calendar_origin: str | None = None
        self._issue_time: int | None = None
        self._calibration_cutoff: int | None = None
        self._frozen_errors: dict[str, tuple[float, ...]] = {}
        self._issued_records: dict[str, dict[str, Any]] = {}
        self.sites: dict[str, SiteMPC] = {}
        self.log_dir: Path | None = None
        simulator = config["simulator"]
        self.forecast = (
            forecast
            if forecast is not None
            else BoundedDatasetForecast(
                simulator["dataset_path"],
                simulator_config={
                    **simulator,
                    "building_ids": None,
                },
            )
        )
        self.boundary = ForecastBoundary(
            self.forecast.schema_path,
            self.forecast.schema,
            simulator,
            self.settings,
            serving_lengths=serving_lengths,
        )
        self.archive = archive if archive is not None else self._load_forecast_archive()
        self.operating_profiles = None
        if self.settings.mpc_operating_profile_path:
            root = _dataset_root(self.forecast.schema_path, self.forecast.schema)
            origin = calendar_origin(self.forecast.schema, root)
            self.operating_profiles = OperatingProfiles(
                self.settings.mpc_operating_profile_path, origin
            )
        self.order: tuple[str, ...] = ()
        self.tables: dict[str, Any] = {}
        self.indices: EntityIndices = {}
        self.episode = 0

    def _load_forecast_archive(self):
        if self.settings.mpc_window_inputs_path:
            from algorithms.comparators.mpc_windows import MPCWindows

            if (self.config.get("experiment_protocol") or {}).get("phase") == "confirmation":
                raise ValueError("Confirmation requires a released Predictor archive")
            return MPCWindows(
                self.forecast.schema_path,
                self.forecast.schema,
                self.settings.mpc_window_inputs_path,
                observed=bool(forecast_requests([self.config["algorithm"]])),
                perfect_boundary=self.boundary
                if self.settings.demand_and_solar == "perfect"
                else None,
            )
        assert self.settings.issued_forecasts_path is not None
        path = Path(self.settings.issued_forecasts_path)
        if not path.name.endswith(".nominal-mpc-forecasts.json"):
            return IssuedForecastArchive(path)

        workspace = TemporaryDirectory(prefix="nominal-mpc-forecasts-")
        try:
            target = Path(workspace.name) / "mpc-issued.jsonl"
            build_nominal_mpc_archive(path, target, self.settings.forecast_candidate)
            archive = IssuedForecastArchive(target)
        except BaseException:
            workspace.cleanup()
            raise
        self._forecast_workspace = workspace
        return archive

    def _site_forecast(self, site: str, now: int) -> dict[str, Any] | None:
        # A delivery lookup scans all site timelines. All decisions at this clock share it.
        if self._issue_time != now:
            self._issued_records = self.archive.at(now)
            self._issue_time = now
        record = self._issued_records.get(site)
        if self._calibration_cutoff is None:
            self._calibration_cutoff = now
        if record is None:
            return None
        sources = record.contributors if isinstance(record, JoinedForecast) else (record,)
        for source in sources:
            if "mpc_calendar_origin_utc" in source:
                if self.calendar_origin is None:
                    root = _dataset_root(self.forecast.schema_path, self.forecast.schema)
                    self.calendar_origin = calendar_origin(self.forecast.schema, root).isoformat()
                if source["mpc_calendar_origin_utc"] != self.calendar_origin:
                    raise ValueError(
                        f"{site}: issued MPC archive belongs to a different UTC calendar"
                    )
            if ("calibration_error_kw" in source) != ("calibration_error_kw" in record):
                raise ValueError(f"{site}: inconsistent calibration in joined MPC deliveries")
            if ("expected_arrivals_kw" in source) != ("expected_arrivals_kw" in record):
                raise ValueError(
                    f"{site}: incompatible EV arrival conventions in joined MPC deliveries"
                )
            if "calibration_error_kw" in source:
                errors = tuple(float(v) for v in source["calibration_error_kw"])
                cutoff = float(source.get("calibration_end_seconds", math.inf))
                if (
                    len(errors) != 2
                    or not all(math.isfinite(v) and v >= 0 for v in errors)
                    or not math.isfinite(cutoff)
                    or cutoff > min(self._calibration_cutoff, source["issued_at_seconds"])
                    or self._frozen_errors.setdefault(site, errors) != errors
                ):
                    raise ValueError(f"{site}: invalid or changing preparation calibration")
        return record

    def prepare_training(
        self, output_dir: str | Path, context: dict[str, Any] | None = None
    ) -> None:
        self.log_dir = Path(output_dir)
        if self.settings.decision_log == "summary":
            return
        for index, unit in enumerate(self.sites.values()):
            unit.prepare_training(self.log_dir / f"site-{index}")

    def attach_environment(self, *, metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if metadata is None:
            raise ValueError("LocalMPC requires entity metadata")
        self._attachment = {"metadata": metadata, **kwargs}
        names = tuple(metadata["building_names"])
        if (
            metadata.get("interface") != "entity"
            or metadata.get("seconds_per_time_step") != 900
            or len(set(names)) != len(names)
            or any(len(v) != len(names) for v in kwargs.values())
        ):
            raise ValueError(
                "LocalMPC requires unique site IDs and one 15-minute entity layout per site"
            )
        declarations = current_declarations(
            self.forecast.schema, metadata.get("applied_topology_changes", ())
        )
        tables = metadata["entity_specs"]["tables"]
        indices = {
            k: (
                {x: i for i, x in enumerate(spec.get("ids", ()))},
                {x: i for i, x in enumerate(spec.get("features", ()))},
            )
            for k, spec in tables.items()
        }
        sites = dict(self.sites)
        if self.operating_profiles is not None:
            missing = set(names) - self.operating_profiles.sites.keys()
            if missing:
                raise ValueError(f"Missing MPC operating profiles for {sorted(missing)}")
        for i, name in enumerate(names):
            if name in sites:
                unit = copy(sites[name])
            else:
                unit = SiteMPC(
                    self.config,
                    name,
                    self.settings,
                    self._site_forecast,
                    self.forecast,
                    self.boundary,
                    self.operating_profiles,
                )
                if self.log_dir is not None and self.settings.decision_log == "full":
                    unit.prepare_training(self.log_dir / f"site-{len(sites)}")
            unit.attach_environment(
                **{k: [v[i]] for k, v in kwargs.items()},
                metadata={**metadata, "building_names": [name]},
            )

            unit.declaration = declarations.get(name)

            unit._started = {}  # The first observation in the new layout restores any running tail.
            unit._episode = self.episode
            sites[name] = unit
        self.order, self.sites, self.tables, self.indices = names, sites, tables, indices

    def snapshot_topology_state(
        self,
    ) -> tuple[tuple[str, ...], dict[str, SiteMPC], dict[str, Any], EntityIndices]:
        return self.order, self.sites, self.tables, self.indices

    def restore_topology_state(
        self, snapshot: tuple[tuple[str, ...], dict[str, SiteMPC], dict[str, Any], EntityIndices]
    ) -> None:
        self.order, self.sites, self.tables, self.indices = snapshot

    def set_entity_observation_context(
        self, *, observation_payload: dict[str, Any], info: dict[str, Any] | None = None
    ) -> None:
        start = (info or {}).get("episode_start_time_step", 0)
        observed = getattr(self.archive, "observed", False)
        if observed:
            now = (start + observation_payload["meta"]["time_step"]) * 900
            self._issued_records = self.archive.from_observation(
                observation_payload, self.order, now
            )
            self._issue_time = now
        samples = getattr(self, "_export_references", None)
        capture = (
            samples is not None
            and len(samples) < self._export_reference_limit
            and self.settings.demand_and_solar == "issued"
        )
        for unit in self.sites.values():
            unit.serving_evidence = {} if capture else None
        if capture:
            from algorithms.export.entity_policy import pack_deliveries

            step = observation_payload["meta"]["time_step"]
            # Replay consumes the calibrated delivery below. Do not retain a
            # second copy of every raw window in the exported reference.
            frame_payload = observation_payload
            if observed:
                frame_payload = dict(observation_payload)
                frame_payload.pop("forecasts")
                frame_payload["meta"] = dict(observation_payload["meta"])
                frame_payload["meta"].pop("forecast_observations")
            self._export_mpc_frame = {
                "payload": frame_payload,
                "episode_start_time_step": start,
                "issued": pack_deliveries(
                    self._issued_records if observed else self.archive.at((start + step) * 900)
                ),
                "appliance_tables": {
                    site: self.sites[site].serving_evidence for site in self.order
                },
            }
        missing = (self.forecast.schema.get("robustness") or {}).get(
            "missing_replacement_value", -9999.0
        )
        live = LiveObservation(observation_payload, self.tables, self.indices, missing)
        for name in self.order:
            unit = self.sites[name]
            unit.live = live
            if info and "episode_start_time_step" in info:
                unit.start = int(info["episode_start_time_step"])

    def set_episode_context(self, **kwargs: Any) -> None:
        for name in self.order:
            self.sites[name].set_episode_context(**kwargs)

    def on_episode_start(self, *, episode: int, training: bool) -> None:
        self.episode = episode
        self._issue_time = self._calibration_cutoff = None
        self._issued_records.clear()
        for unit in self.sites.values():
            unit.live = None
            unit.decision_counts.clear()
            unit.failed_solves = 0
            unit.mip_gap = _MipGapSummary()
            unit.on_episode_start(episode=episode, training=training)

    def on_episode_end(self, *, episode: int, training: bool) -> None:
        if self.settings.decision_log == "summary" and self.log_dir is not None and not training:
            atomic_json(
                self.log_dir / "mpc-decision-summary.json",
                {
                    "episode": episode,
                    "sites": {
                        name: {
                            "outcomes": dict(unit.decision_counts),
                            "failed_solves": unit.failed_solves,
                            "mip_gap": asdict(unit.mip_gap),
                        }
                        for name, unit in self.sites.items()
                    },
                },
            )

    def predict(
        self,
        observations: ObservationRows,
        deterministic: bool | None = None,
        *,
        context: Any = None,
    ) -> list[list[float]]:
        return [
            self.sites[name].predict([row], deterministic=True)[0]
            for name, row in zip(self.order, observations, strict=True)
        ]

    def update(self, *args: Any, **kwargs: Any) -> None:
        return None

    def export_artifacts(
        self, output_dir: str | Path, context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        artifacts = []
        for index, name in enumerate(self.sites):
            folder = f"site-{index}"
            result = self.sites[name].export_artifacts(Path(output_dir) / folder)
            for entry in result["artifacts"]:
                config = entry.get("config", {})
                artifacts.append(
                    {
                        **entry,
                        "agent_index": index,
                        "path": f"{folder}/{entry['path']}",
                        "config": {
                            **config,
                            "auxiliary_paths": [
                                f"{folder}/{path}" for path in config.get("auxiliary_paths", [])
                            ],
                        },
                    }
                )
        return {
            "format": "rule_based",
            "artifacts": artifacts,
            "deployable": False,
            "runtime_only_reason": "requires observed site state, issued forecasts and the MILP solver",
        }
