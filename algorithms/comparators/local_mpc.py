"""Site-wise receding-horizon MILP using measured state and received forecasts."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.agents.base_agent import BaseAgent
from algorithms.agents.milp_policy import MILPPolicy
from algorithms.configuration.comparators import LocalMPCSettings
from algorithms.oracles.citylearn_total_energy import (
    build_citylearn_total_energy_problem,
)
from algorithms.ti_marl.runtime.forecasts import IssuedForecastArchive


class SiteMPC(MILPPolicy):
    """Reuse the oracle's service-first objectives and CityLearn action conversion."""

    def __init__(self, config, site, settings, archive):
        self.local_settings, self.archive = settings, archive
        super().__init__(
            {
                **config,
                "simulator": {**config["simulator"], "building_ids": [site]},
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
        self.site = site

    def _decision_end(self, now):
        # The end of a scored window is not information available to this controller.
        return now + self.horizon_steps

    def _describe_forecast(self):
        return f"site_mpc_{self.local_settings.demand_and_solar}_load_and_pv"

    def _local(self, row, *names):
        indices = self._indices[0]
        for name in names:
            candidates = [
                i
                for k, i in indices.items()
                if k == name
                or (k.startswith(f"building::{self.site}::") and k.endswith(f"::{name}"))
            ]
            if len(candidates) == 1:
                value = float(row[candidates[0]])
                if math.isfinite(value):
                    return value
        raise ValueError(f"LocalMPC needs a current {names} measurement for {self.site}")

    def _build_problem(self, now, end, observations):
        stage = self.local_settings
        forecast = self.archive.at(now * 900).get(self.site)
        if forecast is None:
            raise ValueError(f"No forecast has arrived for {self.site} at interval {now}")
        if forecast.get("mpc_candidate") != stage.forecast_candidate:
            raise ValueError(
                f"{self.site}: forecast archive does not match the configured MPC candidate {stage.forecast_candidate!r}"
            )
        size = end - now
        measured = observations[0]
        definition = self.forecast.schema["buildings"][self.site]
        load_now = self._local(measured, "non_shiftable_load")
        try:
            pv_now = abs(self._local(measured, "solar_generation"))
        except ValueError:
            pv_now = self._local(measured, "pv_power_kw") / 4
        price_now = self._local(measured, "electricity_pricing", "district__electricity_pricing")
        active_targets = {}
        charger = {
            str(v["charger_simulation"]): k for k, v in (definition.get("chargers") or {}).items()
        }
        appliance = {
            str(v["flexibility_schedule_file"]): k
            for k, v in (definition.get("deferrable_appliances") or {}).items()
        }

        def received(channel, current, scale):
            if forecast["interval_seconds"] != 900:
                raise ValueError("LocalMPC requires forecasts on the 15-minute grid")
            values = [current]
            for t in range(now + 1, end):
                ix = math.floor(
                    (900 * t - forecast["valid_from_seconds"]) / forecast["interval_seconds"]
                )
                samples = forecast.get(channel, ())
                if ix < 0 or ix >= len(samples) or samples[ix] is None:
                    raise ValueError(f"{self.site}: received {channel} does not cover interval {t}")
                value = scale * float(samples[ix])
                if not math.isfinite(value):
                    raise ValueError(f"{self.site}: nonfinite {channel} forecast for interval {t}")
                values.append(value)
            return values

        def source(root, filename):
            path = (root / filename).resolve()
            if path not in self.forecast._cache:
                self.forecast._cache[path] = pd.read_parquet(path)
            return self.forecast._cache[path]

        def reader(root, filename):
            name = str(filename)
            if name == str(definition["energy_simulation"]):
                if stage.demand_and_solar == "perfect":
                    fields = ["non_shiftable_load", "solar_generation"]
                    data = source(root, name).iloc[now:end][fields].reset_index(drop=True).copy()
                    if len(data) != size:
                        raise ValueError(
                            f"{self.site}: perfect demand and solar need the entire 24-hour horizon after interval {now}"
                        )
                    data.loc[0, fields] = [load_now, pv_now]
                    return data
                return pd.DataFrame(
                    {
                        "non_shiftable_load": received("non_shiftable_kw", load_now, 0.25),
                        "solar_generation": received("solar_kw", pv_now, 0.25),
                    }
                )
            if name == str(definition["pricing"]):
                return pd.DataFrame(
                    {"electricity_pricing": received("price_eur_per_kwh", price_now, 1)}
                )
            if name in charger:
                identifier = charger[name]

                def meter(field):
                    return self._value(observations, self.site, "charger", identifier, field)

                data = pd.DataFrame(
                    {
                        "electric_vehicle_charger_state": np.zeros(size, dtype=int),
                        "electric_vehicle_id": [""] * size,
                        "electric_vehicle_current_soc": np.full(size, np.nan),
                        "electric_vehicle_required_soc_departure": np.full(size, np.nan),
                    }
                )
                if meter("connected_state") > 0.5:
                    # Only the identity in the current, observed connection is used.
                    # Position and target come from telemetry, never future charger rows.
                    current_id = source(root, name).iloc[now]["electric_vehicle_id"]
                    until = meter("connected_ev_departure_time_step")
                    if not isinstance(current_id, str) or not current_id or until < 0:
                        raise ValueError(
                            f"Cannot identify the announced EV and departure on {identifier}"
                        )
                    final = min(size - 1, int(math.ceil(until)) - 1)
                    final = max(0, final)
                    data.loc[:final, "electric_vehicle_charger_state"] = 1
                    data.loc[:final, "electric_vehicle_id"] = current_id
                    data.loc[:final, "electric_vehicle_current_soc"] = meter("connected_ev_soc")
                    target = self._soc(meter("connected_ev_required_soc_departure"))
                    data.loc[:final, "electric_vehicle_required_soc_departure"] = target
                    active_targets[f"electric_vehicle_storage_{identifier}"] = target
                return data
            if name in appliance:
                schedule = source(root, name)
                available = schedule.loc[
                    (schedule.earliest_start_time_step <= now)
                    & (schedule.latest_start_time_step >= now)
                ].copy()
                pending = self._value(
                    observations, self.site, "deferrable_appliance", appliance[name], "pending"
                )
                if pending <= 0.5:
                    return available.iloc[:0]
                if len(available) != 1:
                    raise ValueError(f"Cannot resolve the active request on {appliance[name]}")
                available["earliest_start_time_step"] -= now
                available["latest_start_time_step"] -= now
                return available
            return source(root, name)

        problem = build_citylearn_total_energy_problem(
            schema_path=self.forecast.schema_path,
            effective_schema=self.forecast.schema,
            start_time_step=0,
            end_time_step=size,
            settlement="individual",
            building_ids=[self.site],
            read_data=reader,
            physics=self.settings.physics,
        ).problem
        # The raw caller's forecast error applies to total power. Allocate it
        # to phases by the same split as the passive load. The present interval
        # uses the measured balance, so restore its declared limits in the solver.
        sessions = tuple(
            replace(
                session,
                required_final_energy_kwh=max(
                    session.minimum_energy_kwh,
                    session.capacity_kwh * active_targets[session.action_name],
                ),
            )
            for session in problem.ev_sessions
        )
        return replace(
            problem,
            ev_sessions=sessions,
            future_passive_error_kw=stage.forecast_error_kw,
            metadata={
                **problem.metadata,
                "source_start_time_step": now,
                "source_end_time_step_exclusive": end,
                "forecast": self._describe_forecast(),
                "forecast_candidate": stage.forecast_candidate,
            },
        )


class LocalMPC(BaseAgent):
    """Give each site's solver only its own raw CityLearn observation and archive view."""

    requires_final_pipeline_stage = True
    _use_raw_observations = True

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.settings = LocalMPCSettings.model_validate(config["algorithm"]["hyperparameters"])
        self.archive = IssuedForecastArchive(self.settings.issued_forecasts_path)
        self.sites = {}
        self.log_dir = None

    def prepare_training(self, output_dir, context=None):
        self.log_dir = Path(output_dir)

    def attach_environment(self, *, metadata, **kwargs):
        names = metadata["building_names"]
        for i, name in enumerate(names):
            if name not in self.sites:
                unit = SiteMPC(self.config, name, self.settings, self.archive)
                if self.log_dir is not None:
                    unit.prepare_training(self.log_dir / f"site-{i}")
                self.sites[name] = unit
            self.sites[name].attach_environment(
                **{k: [v[i]] for k, v in kwargs.items()},
                metadata={**metadata, "building_names": [name]},
            )
        self.order = tuple(names)

    def set_episode_context(self, **kwargs):
        for unit in self.sites.values():
            unit.set_episode_context(**kwargs)

    def on_episode_start(self, *, episode, training):
        for unit in self.sites.values():
            unit.on_episode_start(episode=episode, training=training)

    def predict(self, observations, deterministic=None, *, context=None):
        return [
            self.sites[name].predict([row], deterministic=True)[0]
            for name, row in zip(self.order, observations, strict=True)
        ]

    def update(self, *args, **kwargs):
        return None

    def export_artifacts(self, output_dir, context=None):
        artifacts = []
        for index, name in enumerate(self.order):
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
