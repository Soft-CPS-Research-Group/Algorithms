"""Site-wise receding-horizon MILP using measured state and received forecasts."""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from algorithms.agents.base_agent import BaseAgent
from algorithms.agents.milp_policy import MILPPolicy
from algorithms.comparators.mpc_inventory import (
    SiteUnavailable,
    current_declarations,
    ev_connections,
    local_fault,
    measurement,
    service_limits,
    site_schema,
    unavailable_devices,
)
from algorithms.configuration.comparators import LocalMPCSettings
from algorithms.oracles.citylearn_contract import UnsupportedEquipmentModel
from algorithms.oracles.citylearn_total_energy import (
    _parse_profile,
    _phase,
    build_citylearn_total_energy_problem,
)
from algorithms.oracles.rolling_energy import BoundedDatasetForecast
from algorithms.oracles.total_energy_milp import (
    DeferrableCycle,
    EVSession,
    StorageAsset,
    TotalEnergyProblem,
)
from algorithms.ti_marl.runtime.forecasts import IssuedForecastArchive

ObservationRows = list[npt.NDArray[np.float64]]
EntityIndices = dict[str, tuple[dict[str, int], dict[str, int]]]
RunningCycles = dict[str, tuple[int, DeferrableCycle]]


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
    ) -> None:
        self.site, self.forecast = site, forecast
        self.local_settings, self.site_forecast = settings, site_forecast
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
        self.dynamic = kwargs["metadata"].get("topology_mode") == "dynamic"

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
        super()._record(
            {
                **row,
                "site": self.site,
                "action_names": list(self.actions),
                "topology_version": getattr(self.live, "version", None),
                "service_limits_kw": self.current_limits,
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
        return now + self.horizon_steps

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
        path = (root / filename).resolve()
        if path not in self.forecast._cache:
            self.forecast._cache[path] = pd.read_parquet(path)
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
        first, last = (
            int(read("earliest_start_time_step")),
            int(read("latest_start_time_step")),
        )
        if not is_running and (first > now or last < now):
            return empty
        # Use only the request currently announced by the site. A profile
        # lookup cannot introduce an unseen arrival or a future programme.
        schedule = self._source(root, declaration["flexibility_schedule_file"])
        match = schedule.loc[
            (schedule.earliest_start_time_step == first) & (schedule.latest_start_time_step == last)
        ]
        if len(match) != 1:
            raise SiteUnavailable(f"no unique model for the observed request on {aid}")
        request = match.iloc[0]
        profiles = self._source(root, declaration["cycle_profiles_file"])
        match_profile = profiles.loc[profiles.profile_id.astype(str) == str(request.profile_id)]
        if len(match_profile) != 1:
            raise SiteUnavailable(f"missing declared load profile for {aid}")
        profile = _parse_profile(match_profile.iloc[0].load_profile)
        if len(profile) != read("cycle_duration_steps") or not math.isclose(
            sum(profile), read("cycle_energy_kwh"), rel_tol=1e-5, abs_tol=1e-5
        ):
            raise SiteUnavailable(f"observed cycle differs from the declared model for {aid}")
        if is_running:
            remaining = int(read("remaining_duration_steps"))
            tail = profile[-remaining:] if 0 < remaining <= len(profile) else ()
            if (
                not tail
                or not math.isclose(
                    sum(tail), read("remaining_energy_kwh"), rel_tol=1e-5, abs_tol=1e-5
                )
                or not math.isclose(
                    tail[0], read("current_step_energy_kwh"), rel_tol=1e-5, abs_tol=1e-5
                )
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
        definition["electrical_service"] = service_limits(
            definition.get("electrical_service"),
            lambda key: live.read("building", self.site, key),
            required=self.dynamic,
        )
        self.current_limits = definition["electrical_service"]["limits"]
        load_now = self._local("non_shiftable_load")
        pv_active = live.has_pv(self.site)
        solar = live.read("building", self.site, "solar_generation")
        if solar is None:
            power = live.read("building", self.site, "pv_power_kw")
            if power is None and pv_active:
                raise SiteUnavailable(f"missing current PV generation for {self.site}")
            solar = (power or 0.0) * self.forecast.timestep_hours
        pv_now = abs(solar)
        if not pv_active and pv_now > 1e-5:
            raise SiteUnavailable("measured PV generation without an attached PV model")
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

        def received(channel: str, current: float, scale: float) -> list[float]:
            if forecast["interval_seconds"] != 900:
                raise ValueError("LocalMPC requires forecasts on the 15-minute grid")
            values = [current]
            for t in range(now + 1, end):
                ix = math.floor(
                    (900 * t - forecast["valid_from_seconds"]) / forecast["interval_seconds"]
                )
                samples = forecast.get(channel, ())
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
                if stage.demand_and_solar == "perfect":
                    fields = ["non_shiftable_load"]
                    if pv_active:
                        fields.append("solar_generation")
                    data = (
                        self._source(root, name).iloc[now:end][fields].reset_index(drop=True).copy()
                    )
                    if len(data) != size:
                        raise ValueError(
                            f"{self.site}: perfect demand and solar need the entire 24-hour horizon after interval {now}"
                        )
                    if not pv_active:
                        data["solar_generation"] = 0.0
                    data.loc[0, ["non_shiftable_load", "solar_generation"]] = [load_now, pv_now]
                    passive_frame = data
                    return data
                passive_frame = pd.DataFrame(
                    {
                        "non_shiftable_load": received("non_shiftable_kw", load_now, 0.25),
                        "solar_generation": received("solar_kw", pv_now, 0.25)
                        if pv_active
                        else np.zeros(size),
                    }
                )
                return passive_frame
            if name == str(definition["pricing"]):
                return pd.DataFrame(
                    {"electricity_pricing": received("price_eur_per_kwh", price_now, 1)}
                )
            if name in charger:
                identifier = charger[name]

                def meter(field: str) -> float:
                    return self._value(observations, self.site, "charger", identifier, field)

                data = pd.DataFrame(
                    {
                        "electric_vehicle_charger_state": np.zeros(size, dtype=int),
                        "electric_vehicle_id": [""] * size,
                        "electric_vehicle_current_soc": np.full(size, np.nan),
                        "electric_vehicle_required_soc_departure": np.full(size, np.nan),
                    }
                )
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
                        raise SiteUnavailable(
                            f"Cannot identify the announced EV and departure on {identifier}"
                        )
                    remaining_steps = int(math.ceil(until))
                    final = min(size - 1, remaining_steps - 1)
                    final = max(0, final)
                    data.loc[:final, "electric_vehicle_charger_state"] = 1
                    data.loc[:final, "electric_vehicle_id"] = current_id
                    data.loc[:final, "electric_vehicle_current_soc"] = meter("connected_ev_soc")
                    target = self._soc(meter("connected_ev_required_soc_departure"))
                    data.loc[:final, "electric_vehicle_required_soc_departure"] = target
                    active_targets[f"electric_vehicle_storage_{identifier}"] = (
                        target,
                        max(0, remaining_steps - size),
                    )
                return data
            if name in appliance:
                aid, declaration = appliance[name]
                return self._request_frame(
                    aid, declaration, definition, root, now, observations, running, end=end
                )
            return self._source(root, name)

        problem = build_citylearn_total_energy_problem(
            schema_path=self.forecast.schema_path,
            effective_schema=schema,
            start_time_step=0,
            end_time_step=size,
            settlement="individual",
            building_ids=[self.site],
            read_data=reader,
            physics=self.settings.physics,
        ).problem
        self._started = running  # Reconciled from measured execution, including after faults.

        # The raw caller's forecast error applies to total power. Allocate it
        # to phases by the same split as the passive load. The present interval
        # uses the measured balance, so restore its declared limits in the solver.
        def available(kind: str, identifier: str, direction: str) -> float:
            if f"{self.site}/{identifier}" in live.unavailable:
                return 0.0
            value = self._value(
                observations, self.site, kind, identifier, f"available_{direction}_power_kw"
            )
            if value < 0:
                raise SiteUnavailable(f"invalid {direction} capability for {identifier}")
            can_act = self._value(observations, self.site, kind, identifier, f"can_{direction}")
            return value if can_act > 0.5 else 0.0

        storage = tuple(
            replace(
                asset,
                first_charge_kw=available("storage", asset.action_name, "charge"),
                first_discharge_kw=available("storage", asset.action_name, "discharge"),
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
                    first_charge_kw=available("charger", identifier, "charge"),
                    first_discharge_kw=available("charger", identifier, "discharge"),
                    required_final_energy_kwh=max(
                        session.minimum_energy_kwh,
                        session.capacity_kwh * target - later_capacity,
                    ),
                )
            )
        # A separate nonnegative envelope for each primitive matches the
        # reservation constructor. In darkness PV cannot fall below zero.
        margin = forecast.get("calibration_error_kw")
        if margin is None:
            if stage.forecast_error_kw is None:
                raise ValueError("LocalMPC needs frozen preparation errors for load and PV")
            margin = (stage.forecast_error_kw, stage.forecast_error_kw)
        if passive_frame is None:
            raise RuntimeError("The site problem did not request its passive load")
        error_load, error_pv = (max(float(x), stage.forecast_error_kw or 0.0) for x in margin)
        load = np.asarray(passive_frame["non_shiftable_load"], dtype=float) / problem.timestep_hours
        pv = np.asarray(passive_frame["solar_generation"], dtype=float) / problem.timestep_hours
        import_reserve = error_load + np.minimum(pv, error_pv)
        export_reserve = error_pv + np.minimum(load, error_load)
        import_reserve[0] = export_reserve[0] = 0.0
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
            },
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
        self.version = meta.get("topology_version")
        self.status = meta.get("runtime_status")
        self.unavailable = unavailable_devices(self.status or {})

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

    requires_entity_observation_context = True
    supports_dynamic_topology = True
    requires_final_pipeline_stage = True
    _use_raw_observations = True

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.settings = LocalMPCSettings.model_validate(config["algorithm"]["hyperparameters"])
        self.archive = IssuedForecastArchive(self.settings.issued_forecasts_path)
        self._issue_time: int | None = None
        self._calibration_cutoff: int | None = None
        self._frozen_errors: dict[str, tuple[float, ...]] = {}
        self._issued_records: dict[str, dict[str, Any]] = {}
        self.sites: dict[str, SiteMPC] = {}
        self.log_dir: Path | None = None
        simulator = config["simulator"]
        self.forecast = BoundedDatasetForecast(
            simulator["dataset_path"],
            simulator_config={
                **simulator,
                "building_ids": None,
            },
        )
        self.order: tuple[str, ...] = ()
        self.tables: dict[str, Any] = {}
        self.indices: EntityIndices = {}
        self.episode = 0

    def _site_forecast(self, site: str, now: int) -> dict[str, Any] | None:
        # A delivery lookup scans all site timelines. All decisions at this clock share it.
        if self._issue_time != now:
            self._issued_records = self.archive.at(now)
            self._issue_time = now
        record = self._issued_records.get(site)
        if self._calibration_cutoff is None:
            self._calibration_cutoff = now
        if record is not None and "calibration_error_kw" in record:
            errors = tuple(float(v) for v in record["calibration_error_kw"])
            cutoff = float(record.get("calibration_end_seconds", math.inf))
            if (
                len(errors) != 2
                or not all(math.isfinite(v) and v >= 0 for v in errors)
                or not math.isfinite(cutoff)
                or cutoff > min(self._calibration_cutoff, record["issued_at_seconds"])
                or self._frozen_errors.setdefault(site, errors) != errors
            ):
                raise ValueError(f"{site}: invalid or changing preparation calibration")
        return record

    def prepare_training(
        self, output_dir: str | Path, context: dict[str, Any] | None = None
    ) -> None:
        self.log_dir = Path(output_dir)
        for index, unit in enumerate(self.sites.values()):
            unit.prepare_training(self.log_dir / f"site-{index}")

    def attach_environment(self, *, metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if metadata is None:
            raise ValueError("LocalMPC requires entity metadata")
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
        for i, name in enumerate(names):
            if name in sites:
                unit = copy(sites[name])
            else:
                unit = SiteMPC(self.config, name, self.settings, self._site_forecast, self.forecast)
                if self.log_dir is not None:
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
        for unit in self.sites.values():
            unit.live = None
            unit.on_episode_start(episode=episode, training=training)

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
