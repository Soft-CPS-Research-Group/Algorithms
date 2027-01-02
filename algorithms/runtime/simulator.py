"""Shared simulator service extracted from the original job entry point."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import yaml
from loguru import logger

from algorithms.configuration.forecasts import forecast_requests, simulator_forecasts
from algorithms.contracts import SimulatorStep
from algorithms.registry import ENCODED_OBSERVATION_ALGORITHMS
from algorithms.runtime.entity_forecasts import steps_for, with_published_prices
from algorithms.runtime.forecast_publication import disturbed
from algorithms.runtime.inputs import unique_object, validate_inputs


def _market_calendar(env, schema):
    settings = schema.get("derived_forecasts") or {}
    return (
        getattr(env, "seconds_per_time_step", None) == 900
        and schema.get("seconds_per_time_step") == 900
        and settings.get("price_source") == "publication_aware_day_ahead_market_input"
        and settings.get("price_unpublished_fallback") == "daily_persistence"
        and settings.get("price_publication_time_local")
        and schema.get("timezone")
        and (schema.get("start_date") or (schema.get("time_axis") or {}).get("calendar_file"))
    )


class SimulatorAdapter:
    """Normalize the environment boundary, independently of the learner."""

    def __init__(self, env: Any):
        self.env = env
        self._forecast_causes = None
        self._day_ahead_tariff = None
        self.profile_env_step = False
        self.last_env_step_seconds = None

    def reset(self, **kwargs: Any) -> tuple[Any, Mapping[str, Any]]:
        value = self.env.reset(**kwargs)
        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], Mapping):
            return self._with_decision_evidence(value[0]), value[1]
        return self._with_decision_evidence(value), {}

    def step(self, actions: Any) -> SimulatorStep:
        # Keep elapsed execution time out of the simulated interval and info.
        started = time.perf_counter() if self.profile_env_step else None
        value = self.env.step(actions)
        self.last_env_step_seconds = time.perf_counter() - started if started is not None else None
        if not isinstance(value, tuple) or len(value) not in (4, 5):
            raise ValueError(
                "Simulator step must return observations, rewards, termination flags and info"
            )
        if len(value) == 5:
            observations, rewards, terminated, truncated, info = value
        else:
            observations, rewards, done, info = value
            info = info or {}
            truncated = bool(info.get("TimeLimit.truncated", False))
            terminated = bool(done) and not truncated
        info = dict(info or {})
        duration = info.get("duration_seconds", getattr(self.env, "seconds_per_time_step", None))
        duration = float(duration) if duration is not None else None
        if duration is not None and (not np.isfinite(duration) or duration <= 0):
            raise ValueError("Simulator step duration_seconds must be finite and positive")
        return SimulatorStep(
            self._with_decision_evidence(observations),
            rewards,
            bool(terminated),
            bool(truncated),
            info,
            duration,
        )

    def _with_decision_evidence(self, observations):
        if not isinstance(observations, Mapping):
            return observations
        meta = observations.get("meta", {})
        if meta.get("spec_version") != "entity_v1":
            return observations
        env = getattr(self.env, "unwrapped", self.env)
        # SoftCPS 3.0.1 omits the facts-only status when robustness monitoring
        # is off. Restore it for typed consumers without adding observation columns.
        entity_service = getattr(env, "_entity_service", None)
        runtime_status = getattr(entity_service, "_runtime_status_payload", None)
        if "runtime_status" not in meta and callable(runtime_status):
            observations = {**observations, "meta": {**meta, "runtime_status": runtime_status()}}
        observations = self._with_connected_sessions(observations)
        meta = observations.get("meta", {})
        forecast_config = meta.get("forecast_config") or {}
        schema = getattr(env, "schema", None)
        schema = schema if isinstance(schema, Mapping) else {}
        forecasts = observations.get("forecasts")
        received = (
            forecasts is not None
            and (meta.get("forecast_observations") or {}).get("disturbances_applied") is True
        )
        # A second market overlay could restore a disconnected site's prices.
        if (
            not received
            and (forecasts is None or "price_per_kwh" in forecasts)
            and forecast_config.get("price_source") == "publication_aware_day_ahead_market_input"
            and _market_calendar(env, schema)
        ):
            from algorithms.runtime.day_ahead_tariff import DayAheadTariff

            if self._day_ahead_tariff is None:
                self._day_ahead_tariff = DayAheadTariff(schema, env.root_directory)
            start = env.episode_tracker.episode_start_time_step
            issue = start + meta["time_step"]
            sites = (b.name for b in env.buildings)
            if forecasts is None:
                # Preserve the original board for existing policies.
                board = self._day_ahead_tariff.at(issue, sites)
                meta = {**meta, "algorithms_day_ahead_tariff": board}
                observations = {**observations, "meta": meta}
            else:
                steps = forecasts["price_per_kwh"].shape[1]
                board = self._day_ahead_tariff.at(issue, sites, steps=steps)
                observations = with_published_prices(observations, env.buildings, board)
        disturbance = None if received else self._forecast_disturbances(env, meta)
        if disturbance is not None:
            meta = {**meta, "algorithms_forecast_disturbances": disturbance}
            observations = {**observations, "meta": meta}
        if meta.get("temporal_semantics", {}).get("realized_measurements") == "t_minus_1_settled":
            return observations
        step = meta.get("time_step")
        if "endogenous_time_step" not in meta or step is None:
            return observations
        buildings = getattr(env, "buildings", ())
        signed_kw = {}
        for building in buildings:
            if (
                not getattr(building, "electrical_service_enabled", False)
                or getattr(building, "time_step", None) != step
            ):
                continue
            ops = getattr(building, "_ops_service", None)
            estimate = getattr(ops, "_estimate_non_controllable_base_power", None)
            if not callable(estimate):
                continue
            # The dispatch uses this same baseline before inserting the
            # requested charger, storage and programme-start commands.
            try:
                reading = estimate()
            except (ArithmeticError, IndexError, KeyError, TypeError, ValueError) as error:
                logger.debug(
                    "Decision-time passive power unavailable for {}: {}", building.name, error
                )
                continue
            if not isinstance(reading, tuple) or len(reading) != 2:
                continue
            total, phases = reading
            signed_kw[str(building.name)] = {
                **(phases if isinstance(phases, Mapping) else {}),
                "total": total,
            }
        evidence = {"time_step": step, "signed_kw": signed_kw}
        return {**observations, "meta": {**meta, "algorithms_decision_background": evidence}}

    def _forecast_disturbances(self, env, meta):
        service = getattr(env, "_robustness_service", None)
        if not getattr(service, "enabled", False) or not service._module_enabled("forecast"):
            return None
        step = service._global_time_step()
        fields = (
            "event_id",
            "target_type",
            "target_id",
            "target_feature",
            "mode",
            "value",
            "std",
            "min_value",
            "max_value",
        )
        events = [
            {key: getattr(event, key) for key in fields}
            for event in service._active_events(step)
            if event.module == "forecast"
        ]
        if not events:
            return None
        if self._forecast_causes is None:
            self._forecast_causes = self._read_forecast_causes(env, service.events_file)
        for event in events:
            event["cause_id"] = self._forecast_causes.get(event["event_id"])
        tables = env.entity_specs["tables"]
        districts = tables.get("district", {}).get("ids", ())
        config = meta.get("forecast_config", {})
        return {
            "time_step": step,
            "seed": service.random_seed,
            "district_id": str(districts[0]) if districts else "district_0",
            "price_horizon_steps": config.get("price_horizon_steps", (1, 2, 3)),
            "building_price_forecast": any(
                name.startswith(("electricity_pricing_predicted_", "forecast_price_next_"))
                for name in tables.get("building", {}).get("features", ())
            ),
            "native_baselines": self._forecast_baselines(env, meta, tables),
            "events": events,
        }

    @staticmethod
    def _read_forecast_causes(env, events_file):
        # SoftCPS 2.2 retains the feature events but drops the optional common
        # cause identifier when parsing the dataset.
        if not events_file:
            return {}
        import pandas as pd

        path = Path(events_file).expanduser()
        if not path.is_absolute():
            path = Path(getattr(env, "root_directory", "") or "") / path
        columns = ["event_id", "cause_id"]
        if path.suffix.lower() in {".parquet", ".pq"}:
            table = pd.read_parquet(path)
        else:
            table = pd.read_csv(path, keep_default_na=False, usecols=lambda name: name in columns)
        if "cause_id" not in table:
            return {}
        return {
            str(event).strip(): str(cause).strip()
            for event, cause in table[columns].itertuples(index=False, name=None)
            if pd.notna(cause) and str(cause).strip()
        }

    @staticmethod
    def _forecast_baselines(env, meta, tables):
        from algorithms.ti_marl.runtime.forecast_disturbances import native_baselines

        # SoftCPS returns copies of these same-step observation buffers, then
        # applies events to the copies. Read only the causal forecast columns
        # needed for replay of the selected outlook.
        entity_service = getattr(env, "_entity_service", None)
        if entity_service is None or meta.get("time_step") != getattr(env, "time_step", None):
            return {}
        return native_baselines(entity_service, tables, meta.get("forecast_config", {}))

    def _with_connected_sessions(self, observations):
        """Attach current SoftCPS session identities for the typed service ledger."""
        env = getattr(self.env, "unwrapped", self.env)
        if (
            not isinstance(observations, Mapping)
            or getattr(env, "topology_mode", None) != "dynamic"
        ):
            return observations
        meta = observations.get("meta", {})
        topology = getattr(env, "_topology_service", None)
        step = meta.get("time_step")
        if step is None or topology is None or "runtime_status" not in meta:
            return observations
        sessions = {}
        for site in topology.active_member_ids_at(step):
            for name, charger in topology.active_chargers_at(step, site).items():
                if charger.connected_electric_vehicle is None:
                    continue
                history = getattr(charger.charger_simulation, "electric_vehicle_session_id", None)
                session = (
                    history[step] if history is not None and 0 <= step < len(history) else None
                )
                if (
                    isinstance(session, str)
                    and session.strip()
                    and session.strip().lower() != "nan"
                ):
                    sessions[f"{site}/{name}"] = session.strip()
        return {**observations, "meta": {**meta, "algorithms_connected_ev_sessions": sessions}}

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()

    def close_after_error(self) -> None:
        """Keep the original failure if closing a partially used environment also fails."""
        try:
            self.close()
        except Exception:
            logger.exception("Simulator cleanup failed while handling an earlier error")


def published_service_contracts(buildings):
    """Extract commissioned site/phase kW from public SoftCPS building metadata."""
    phases_by_name = {
        label: phase
        for index, phase in enumerate(("L1", "L2", "L3"), start=1)
        for label in (phase.lower(), f"phase_{index}")
    }
    contracts = {}
    for building in buildings:
        service = building.get("electrical_service") or {}
        if not service or not building.get("name"):
            continue
        limits = service.get("limits") or {}
        site = {}
        for direction in ("import", "export"):
            key = direction + "_kw"
            total = (limits.get("total") or {}).get(key)
            if total is not None:
                site["grid_" + direction] = {"unit": "kW", "max": float(total)}
            phases = {
                phases_by_name[str(phase).strip().lower()]: float(row[key])
                for phase, row in (limits.get("per_phase") or {}).items()
                if row and row.get(key) is not None
            }
            if phases:
                site["phase_" + direction] = {"unit": "kW", "max": phases}
        # A file reference names a variable contract. It does not publish the
        # rate at this decision or grant a controller access to its future.
        site["variable_import"] = bool(service.get("available_grid_power"))
        contracts[str(building["name"])] = site
    return contracts


def _community_market_overlay(simulator_cfg: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(simulator_cfg, Mapping):
        return None
    community_market = simulator_cfg.get("community_market")
    if not isinstance(community_market, Mapping):
        return None

    overlay = dict(community_market)
    if overlay.get("intra_community_sell_ratio") is None:
        overlay["intra_community_sell_ratio"] = overlay.get("local_price_ratio_to_grid_import", 0.8)
    return overlay


def _load_electrical_service_overrides(
    simulator_cfg: Mapping[str, Any] | None,
) -> dict[str, Mapping[str, Any]]:
    """Load an explicit simulation-only electrical-service scenario overlay.

    The source dataset remains immutable.  These values describe an experimental
    or deployment contract and are deliberately kept outside the public dataset
    schema so provenance cannot be confused with measured dataset metadata.
    """

    if not isinstance(simulator_cfg, Mapping):
        return {}
    raw_path = simulator_cfg.get("electrical_service_overrides_path")
    if raw_path in (None, ""):
        return {}

    path = Path(str(raw_path)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Electrical-service overrides not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Unable to load electrical-service overrides: {path}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("Electrical-service overrides must be a mapping")
    if str(payload.get("version", "")) != "electrical_service_overrides_v1":
        raise ValueError(
            "Electrical-service overrides require version='electrical_service_overrides_v1'"
        )
    buildings = payload.get("buildings")
    if not isinstance(buildings, Mapping) or not buildings:
        raise ValueError("Electrical-service overrides require a non-empty buildings mapping")

    result: dict[str, Mapping[str, Any]] = {}
    for raw_agent_id, raw_service in buildings.items():
        agent_id = str(raw_agent_id)
        if not isinstance(raw_service, Mapping) or not raw_service:
            raise ValueError(
                f"Electrical-service override for {agent_id!r} must be a non-empty mapping"
            )
        result[agent_id] = deepcopy(dict(raw_service))
    return result


def _apply_simulation_schema_overlays(
    payload: dict[str, Any],
    simulator_cfg: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Apply declared scenario overlays to an in-memory schema copy only."""

    if not isinstance(simulator_cfg, Mapping):
        return payload
    buildings = payload.get("buildings")
    if not isinstance(buildings, Mapping):
        if simulator_cfg.get("building_ids") or simulator_cfg.get(
            "electrical_service_overrides_path"
        ):
            raise ValueError("Schema overlays require a buildings mapping")
        return payload

    mutable_buildings = dict(buildings)
    for agent_id, service in _load_electrical_service_overrides(simulator_cfg).items():
        if agent_id not in mutable_buildings:
            raise ValueError(
                f"Electrical-service override references unknown building {agent_id!r}"
            )
        building = deepcopy(dict(mutable_buildings[agent_id] or {}))
        existing = building.get("electrical_service")
        if existing not in (None, {}) and existing != service:
            raise ValueError(
                f"Electrical-service override refuses to replace dataset limits for {agent_id!r}"
            )
        building["electrical_service"] = deepcopy(dict(service))
        mutable_buildings[agent_id] = building

    raw_ids = simulator_cfg.get("building_ids")
    if raw_ids is not None:
        selected = [str(item) for item in raw_ids]
        if not selected:
            raise ValueError("simulator.building_ids must not be empty")
        if len(selected) != len(set(selected)):
            raise ValueError("simulator.building_ids must contain unique IDs")
        unknown = [agent_id for agent_id in selected if agent_id not in mutable_buildings]
        if unknown:
            raise ValueError(
                "simulator.building_ids contains unknown buildings: " + ", ".join(unknown)
            )
        mutable_buildings = {agent_id: mutable_buildings[agent_id] for agent_id in selected}

    payload["buildings"] = mutable_buildings
    if simulator_cfg.get("terminal_observation_padding") is not None:
        payload["terminal_observation_padding"] = bool(
            simulator_cfg["terminal_observation_padding"]
        )
    return payload


def _resolve_citylearn_schema_input(
    dataset_path_value: Any,
    simulator_cfg: Mapping[str, Any] | None = None,
) -> Any:
    """Prefer local schema payloads to avoid remote dataset-index lookups.

    CityLearn may query remote dataset registries when receiving a string schema
    identifier/path. If the provided path exists locally, loading and passing the
    JSON payload avoids those external calls (important on restricted HPC nodes).
    """
    if not isinstance(dataset_path_value, str):
        return dataset_path_value

    candidate = Path(dataset_path_value)
    if not candidate.exists():
        return dataset_path_value

    try:
        with candidate.open("r", encoding="utf-8") as handle:
            payload = json.load(handle, object_pairs_hook=unique_object)
    except (OSError, json.JSONDecodeError):
        return dataset_path_value

    if isinstance(payload, dict):
        # Prefer the schema directory for portability, but preserve an explicit
        # relative root when it demonstrably resolves local dataset assets. This
        # is required for canonical variant schemas stored under ``schemas/``
        # with ``root_directory: ..``. Absolute or stale copied paths still
        # fall back to the directory containing the local schema.
        local_root = candidate.resolve().parent
        declared_root = payload.get("root_directory")
        if isinstance(declared_root, str) and declared_root.strip():
            declared_path = Path(declared_root).expanduser()
            if not declared_path.is_absolute():
                resolved_declared_root = (local_root / declared_path).resolve()
                referenced_files = []
                for building in (payload.get("buildings") or {}).values():
                    if not isinstance(building, Mapping):
                        continue
                    for key in ("energy_simulation", "weather", "pricing", "carbon_intensity"):
                        value = building.get(key)
                        if isinstance(value, str) and value.strip():
                            referenced_files.append(value)
                if any(
                    (resolved_declared_root / relative).is_file() for relative in referenced_files
                ):
                    local_root = resolved_declared_root
        payload["root_directory"] = str(local_root)
        community_market = _community_market_overlay(simulator_cfg)
        if community_market is not None:
            payload["community_market"] = community_market
        return _apply_simulation_schema_overlays(payload, simulator_cfg)

    return dataset_path_value


def _resolve_agent_observation_dimensions(wrapper: Any, algorithm_name: Optional[str]) -> list[int]:
    """Resolve the observation dimensions seen by the agent, after preprocessing.

    The wrapper owns preprocessing, but neural agents build networks before the
    first rollout. For agents that consume encoded observations, use the encoded
    observation shape exposed by the wrapper's encoder method without changing
    wrapper behavior.
    """
    fallback = list(getattr(wrapper, "observation_dimension", []) or [])
    if str(algorithm_name or "").strip() not in ENCODED_OBSERVATION_ALGORITHMS:
        return fallback

    get_encoded = getattr(wrapper, "get_encoded_observations", None)
    if not callable(get_encoded):
        return fallback

    observation_space = list(getattr(wrapper, "observation_space", []) or [])
    observation_names = list(getattr(wrapper, "observation_names", []) or [])
    dimensions: list[int] = []

    try:
        for index, space in enumerate(observation_space):
            if hasattr(space, "low"):
                sample = np.asarray(space.low, dtype=np.float64).reshape(-1)
            elif index < len(observation_names):
                sample = np.zeros(len(observation_names[index]), dtype=np.float64)
            else:
                sample = np.array([], dtype=np.float64)

            encoded = np.asarray(get_encoded(index, sample), dtype=np.float64).reshape(-1)
            dimensions.append(int(encoded.shape[0]))
    except (ValueError, TypeError, IndexError, KeyError) as exc:
        raise ValueError(
            f"Could not resolve encoded observation dimensions for {algorithm_name}: {exc}"
        ) from exc

    return dimensions if dimensions else fallback


def _validate_dynamic_entity_schema_input(
    schema_input: Any,
    *,
    interface: str,
    topology_mode: str,
) -> None:
    """Fail fast when dynamic entity mode is requested with incompatible schema payload."""
    if (
        str(interface).strip().lower() != "entity"
        or str(topology_mode).strip().lower() != "dynamic"
    ):
        return

    if not isinstance(schema_input, dict):
        raise ValueError(
            "simulator.interface='entity' with simulator.topology_mode='dynamic' requires a local JSON schema payload."
        )

    schema_interface = str(schema_input.get("interface", "")).strip().lower()
    if schema_interface and schema_interface != "entity":
        raise ValueError("Dynamic topology schema must declare interface='entity'.")

    topology_events = schema_input.get("topology_events")
    if not isinstance(topology_events, list):
        raise ValueError("Dynamic topology schema must include a topology_events list.")


def create_environment(config, simulation_data_dir, *, env_factory=None):
    """Construct the environment once, with the same settings for jobs and preflight."""
    if env_factory is None:
        from citylearn.citylearn import CityLearnEnv

        env_factory = CityLearnEnv
    from reward_function.registry import REWARD_FUNCTION_MAP, get_available_reward_function_names

    simulator_cfg = config["simulator"]
    export_cfg = simulator_cfg.get("export", {})
    reward_key = simulator_cfg["reward_function"]
    reward_cls = REWARD_FUNCTION_MAP.get(reward_key)
    if reward_cls is None:
        raise ValueError(
            f"Unsupported reward function {reward_key!r}; available: {get_available_reward_function_names()}"
        )
    schema_input = _resolve_citylearn_schema_input(simulator_cfg["dataset_path"], simulator_cfg)
    interface_mode = simulator_cfg.get("interface", "flat")
    topology_mode = simulator_cfg.get("topology_mode", "static")
    _validate_dynamic_entity_schema_input(
        schema_input, interface=interface_mode, topology_mode=topology_mode
    )
    validate_inputs(config, schema_input)
    path_info = {"simulation_data_dir": simulation_data_dir}
    env_kwargs = {
        "schema": schema_input,
        "central_agent": simulator_cfg["central_agent"],
        "interface": interface_mode,
        "topology_mode": topology_mode,
        "reward_function": reward_cls,
        "offline": True,
        "render_mode": export_cfg.get("mode", "none"),
        "export_kpis_on_episode_end": export_cfg.get("export_kpis_on_episode_end", False),
        "export_only_final_episode": export_cfg.get("final_episode_only", True),
        "render_directory": str(path_info["simulation_data_dir"]),
    }
    if simulator_cfg.get("random_seed") is not None:
        env_kwargs["random_seed"] = int(simulator_cfg["random_seed"])
    reward_function_kwargs = simulator_cfg.get("reward_function_kwargs")
    if isinstance(reward_function_kwargs, dict) and reward_function_kwargs:
        env_kwargs["reward_function_kwargs"] = reward_function_kwargs
    if export_cfg.get("session_name"):
        env_kwargs["render_session_name"] = export_cfg["session_name"]

    for key in ("simulation_start_time_step", "simulation_end_time_step", "episode_time_steps"):
        value = simulator_cfg.get(key)
        if value is not None:
            env_kwargs[key] = value

    pipeline = config.get("pipeline") or []
    forecasts = simulator_forecasts(pipeline, interface_mode)
    # Dataset defaults must not opt an agent in, especially to perfect observations.
    if isinstance(schema_input, dict) and "forecast_observations" in schema_input:
        env_kwargs["schema"] = {
            k: v for k, v in schema_input.items() if k != "forecast_observations"
        }
    if forecasts is None:
        return env_factory(**env_kwargs)
    env = env_factory(**env_kwargs, forecast_observations=forecasts)
    try:
        if "forecasts" not in env.entity_specs:
            raise RuntimeError("Entity forecasts require the matching Simulator checkout")
        for request in forecast_requests(pipeline).values():
            steps_for(request.hours, env.seconds_per_time_step)
        schema = getattr(env, "schema", None) or {}
        if (
            "price_per_kwh" in forecasts["signals"]
            and isinstance(schema, Mapping)
            and disturbed(schema)
            and _market_calendar(env, schema)
        ):
            from algorithms.runtime.day_ahead_tariff import DayAheadTariff

            # Only the release clock crosses the boundary. The simulator reads
            # its own prices and applies reception faults after publication.
            releases = DayAheadTariff(schema, env.root_directory).releases
            if schema.get("terminal_observation_padding"):
                end = env.episode_tracker.simulation_end_time_step
                if end == len(releases):
                    # The simulator repeats the last price for the terminal state.
                    # Never publish that synthetic row as a future delivery.
                    releases = np.append(releases, end)
            env.set_forecast_price_release_steps(releases)
    except Exception:
        env.close()
        raise
    return env
