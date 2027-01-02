"""Utilities to adapt CityLearn entity payloads to per-building agent views."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from gymnasium import spaces
from loguru import logger


class _ObservationValueLookup:
    """Lazy name lookup over one observation vector for cached encoder layouts."""

    def __init__(self, observation: np.ndarray, index_by_name: Mapping[str, int]):
        self._observation = observation
        self._index_by_name = index_by_name

    def get(self, name: str, default: float = 0.0) -> float:
        index = self._index_by_name.get(str(name))
        if index is None or index >= len(self._observation):
            return default
        try:
            value = float(self._observation[index])
        except (TypeError, ValueError):
            return 0.0
        if np.isnan(value) or np.isinf(value):
            return 0.0
        return value


class EntityContractAdapter:
    """Convert entity observations/actions to algorithm-friendly per-building structures."""

    batch_entity_transfer = False

    _SUPPORTED_ENCODING_PROFILES = {
        "minmax_space",
        "maddpg_v1",
        "maddpg_v2_compact",
        "maddpg_v3_operational",
        "maddpg_v3_realtime",
        "maddpg_v4_operational",
        "building_local_v1",
        "cc_level1",
        "cc_level2",
    }
    _MADDPG_STYLE_PROFILES = {
        "maddpg_v1",
        "maddpg_v2_compact",
        "maddpg_v3_operational",
        "maddpg_v3_realtime",
        "maddpg_v4_operational",
        "building_local_v1",
        "cc_level1",
        "cc_level2",
    }

    _LEGACY_CHARGER_ALIASES = {
        "electric_vehicle_charger_state": "connected_state",
        "electric_vehicle_soc": "connected_ev_soc",
        "electric_vehicle_required_soc_departure": "connected_ev_required_soc_departure",
        "electric_vehicle_departure_time": "connected_ev_departure_time_step",
    }

    @staticmethod
    def _remove_suffix(value: str, suffix: str) -> str:
        text = str(value)
        return text[: -len(suffix)] if suffix and text.endswith(suffix) else text

    def __init__(
        self,
        env: Any,
        *,
        normalization_enabled: bool,
        clip: bool,
        encoding_profile: str = "minmax_space",
    ):
        self.env = env
        self.normalization_enabled = bool(normalization_enabled)
        self.clip = bool(clip)
        self.encoding_profile = str(encoding_profile or "minmax_space").strip().lower()
        if self.encoding_profile not in self._SUPPORTED_ENCODING_PROFILES:
            logger.warning(
                "Unsupported entity encoding profile '{}'; falling back to 'minmax_space'.",
                self.encoding_profile,
            )
            self.encoding_profile = "minmax_space"
        self.seconds_per_time_step = self._safe_scalar(
            getattr(getattr(env, "unwrapped", env), "seconds_per_time_step", 3600.0),
            default=3600.0,
        )
        if self.seconds_per_time_step <= 0.0:
            self.seconds_per_time_step = 3600.0
        self.steps_per_day = max(1.0, 86400.0 / self.seconds_per_time_step)
        self.topology_version: Optional[int] = None

        self._building_ids: List[str] = []
        self._district_features: List[str] = []
        self._building_features: List[str] = []
        self._charger_features: List[str] = []
        self._storage_features: List[str] = []
        self._pv_features: List[str] = []
        self._ev_features: List[str] = []
        self._deferrable_features: List[str] = []
        self._charger_ids: List[str] = []
        self._storage_ids: List[str] = []
        self._pv_ids: List[str] = []
        self._deferrable_ids: List[str] = []

        self._building_action_features: List[str] = []
        self._charger_action_features: List[str] = []
        self._deferrable_action_features: List[str] = []
        self._building_action_ids: List[str] = []
        self._charger_action_ids: List[str] = []
        self._deferrable_action_ids: List[str] = []
        self._building_action_col_by_name: Dict[str, int] = {}
        self._charger_action_col_by_name: Dict[str, int] = {}
        self._deferrable_action_col_by_name: Dict[str, int] = {}
        self._charger_row_by_id: Dict[str, int] = {}
        self._deferrable_row_by_id: Dict[str, int] = {}
        self._charger_action_row_by_id: Dict[str, int] = {}
        self._deferrable_action_row_by_id: Dict[str, int] = {}
        self._table_lows: Dict[str, np.ndarray] = {}
        self._table_highs: Dict[str, np.ndarray] = {}
        self._building_asset_rows: Dict[str, List[List[int]]] = {}
        self._charger_feature_col: Dict[str, int] = {}
        self._entity_action_layout_cache_key: Optional[Tuple[Any, ...]] = None
        self._entity_action_routes: List[List[Tuple[int, str, int, int]]] = []

        self._latest_observation_origins: List[List[Tuple[str, str]]] = []
        self._latest_encoded_observation_names: List[List[str]] = []
        self._maddpg_encoded_layout_cache: Dict[int, Dict[str, Any]] = {}
        self._cached_observation_names: List[List[str]] = []
        self._cached_observation_spaces: List[spaces.Box] = []
        self._cached_observation_origins: List[List[Tuple[str, str]]] = []
        self._cached_alias_sources: List[List[Tuple[str, int]]] = []
        self._cached_observation_sources: List[List[Tuple[Any, ...]]] = []
        self._cached_observation_source_groups: List[Dict[str, Any]] = []
        self._transfer_plan = None
        self._warned_invalid_bounds: set[str] = set()

    @staticmethod
    def _safe_scalar(value: Any, default: float = 0.0) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return float(default)
        if np.isnan(parsed) or np.isinf(parsed):
            return float(default)
        return parsed

    @staticmethod
    def _as_2d(array_like: Any) -> np.ndarray:
        arr = np.asarray(array_like, dtype=np.float64)
        if arr.ndim == 1:
            return arr.reshape(1, -1)
        return arr

    @staticmethod
    def _table_spaces_from_observation_space(observation_space: Any) -> Mapping[str, Any]:
        if hasattr(observation_space, "spaces"):
            tables = observation_space.spaces.get("tables")
            if hasattr(tables, "spaces"):
                return tables.spaces
        return {}

    @staticmethod
    def _edge_targets(edge_array: Any, source_index: int) -> List[int]:
        arr = np.asarray(edge_array, dtype=np.int64)
        if arr.size == 0:
            return []
        if arr.ndim != 2 or arr.shape[1] < 2:
            return []

        rows = arr[arr[:, 0] == int(source_index)]
        if rows.size == 0:
            return []
        return sorted(int(v) for v in rows[:, 1].tolist())

    @staticmethod
    def _charger_ev_row_map(
        pair_array: Any,
        mask_array: Any,
    ) -> Dict[int, int]:
        pairs = np.asarray(pair_array, dtype=np.int64)
        mask = np.asarray(mask_array, dtype=np.float64)
        mapping: Dict[int, int] = {}

        if pairs.ndim != 2 or pairs.shape[1] < 2:
            return mapping

        for idx in range(min(pairs.shape[0], mask.shape[0])):
            if mask[idx] > 0.5:
                mapping[int(pairs[idx, 0])] = int(pairs[idx, 1])

        return mapping

    @staticmethod
    def _compile_observation_source_group(
        sources: Sequence[Tuple[Any, ...]],
        alias_sources: Sequence[Tuple[str, int]],
    ) -> Dict[str, Any]:
        table_acc: Dict[str, Dict[str, List[int]]] = {}
        ev_acc: Dict[str, Dict[str, List[int]]] = {}
        constant_positions: List[int] = []
        constant_values: List[float] = []

        for position, source in enumerate(sources):
            kind = str(source[0])
            if kind == "constant":
                constant_positions.append(position)
                constant_values.append(float(source[1]))
            elif kind == "table":
                _, table_name, row, col = source
                group = table_acc.setdefault(
                    str(table_name),
                    {"positions": [], "rows": [], "cols": []},
                )
                group["positions"].append(position)
                group["rows"].append(int(row))
                group["cols"].append(int(col))
            elif kind == "ev_context":
                _, context_label, charger_row, col = source
                group = ev_acc.setdefault(
                    str(context_label),
                    {"positions": [], "charger_rows": [], "cols": []},
                )
                group["positions"].append(position)
                group["charger_rows"].append(int(charger_row))
                group["cols"].append(int(col))

        table_groups = {
            table_name: {
                "positions": np.asarray(group["positions"], dtype=np.int64),
                "rows": np.asarray(group["rows"], dtype=np.int64),
                "cols": np.asarray(group["cols"], dtype=np.int64),
            }
            for table_name, group in table_acc.items()
        }
        ev_groups = {
            context_label: {
                "positions": np.asarray(group["positions"], dtype=np.int64),
                "charger_rows": np.asarray(group["charger_rows"], dtype=np.int64),
                "cols": np.asarray(group["cols"], dtype=np.int64),
            }
            for context_label, group in ev_acc.items()
        }

        base_size = len(sources)
        alias_positions = np.asarray(
            [base_size + idx for idx in range(len(alias_sources))],
            dtype=np.int64,
        )
        alias_source_indices = np.asarray(
            [int(source_idx) for _alias_name, source_idx in alias_sources],
            dtype=np.int64,
        )

        return {
            "size": base_size + len(alias_sources),
            "table_groups": table_groups,
            "ev_groups": ev_groups,
            "constant_positions": np.asarray(constant_positions, dtype=np.int64),
            "constant_values": np.asarray(constant_values, dtype=np.float64),
            "alias_positions": alias_positions,
            "alias_source_indices": alias_source_indices,
        }

    def _compile_transfer_plan(self):
        """Flatten only the existing per-building routes, never the live readings."""
        flat, slices = [], []
        for sources, aliases in zip(
            self._cached_observation_sources, self._cached_alias_sources, strict=True
        ):
            start = len(flat)
            flat.extend(sources)
            # Aliases refer to base features of this building. Repeat their
            # source so they occupy exactly the same trailing positions.
            flat.extend(sources[index] for _, index in aliases)
            slices.append(slice(start, len(flat)))
        plan = self._compile_observation_source_group(flat, ())
        for group in plan["ev_groups"].values():
            chargers, inverse = np.unique(group.pop("charger_rows"), return_inverse=True)
            group["chargers"] = chargers.tolist()
            group["inverse"] = inverse.reshape(-1)
        return plan, slices

    @staticmethod
    def _observation_values_from_source_group(
        source_group: Mapping[str, Any],
        *,
        table_lookup: Mapping[str, np.ndarray],
        charger_connected_ev: Mapping[int, int],
        charger_incoming_ev: Mapping[int, int],
    ) -> np.ndarray:
        values = np.zeros(int(source_group.get("size", 0)), dtype=np.float64)

        constant_positions = source_group.get("constant_positions")
        constant_values = source_group.get("constant_values")
        if constant_positions is not None and len(constant_positions):
            values[constant_positions] = constant_values

        for table_name, group in (source_group.get("table_groups") or {}).items():
            table = table_lookup.get(str(table_name))
            if table is None or table.ndim != 2 or table.size == 0:
                continue

            rows = group["rows"]
            cols = group["cols"]
            positions = group["positions"]
            valid = (
                (rows >= 0)
                & (cols >= 0)
                & (rows < table.shape[0])
                & (cols < table.shape[1])
            )
            if np.any(valid):
                raw_values = table[rows[valid], cols[valid]]
                values[positions[valid]] = np.nan_to_num(
                    raw_values,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )

        ev_table = table_lookup.get("ev")
        if ev_table is not None and ev_table.ndim == 2 and ev_table.size:
            for context_label, group in (source_group.get("ev_groups") or {}).items():
                ev_row_map = (
                    charger_connected_ev
                    if str(context_label) == "connected_ev"
                    else charger_incoming_ev
                )
                if "chargers" in group:
                    # The vehicle can move between chargers without a topology
                    # change. Resolve the current masked edge once per charger.
                    rows = np.fromiter(
                        (ev_row_map.get(charger, -1) for charger in group["chargers"]),
                        dtype=np.int64,
                        count=len(group["chargers"]),
                    )[group["inverse"]]
                    cols = group["cols"]
                    valid = (
                        (rows >= 0)
                        & (rows < ev_table.shape[0])
                        & (cols >= 0)
                        & (cols < ev_table.shape[1])
                    )
                    readings = ev_table[rows[valid], cols[valid]]
                    values[group["positions"][valid]] = np.where(np.isfinite(readings), readings, 0.0)
                    continue
                for position, charger_row, col in zip(
                    group["positions"],
                    group["charger_rows"],
                    group["cols"],
                ):
                    ev_row = ev_row_map.get(int(charger_row))
                    if (
                        ev_row is not None
                        and 0 <= int(ev_row) < ev_table.shape[0]
                        and 0 <= int(col) < ev_table.shape[1]
                    ):
                        value = ev_table[int(ev_row), int(col)]
                        values[int(position)] = EntityContractAdapter._safe_scalar(value, 0.0)

        alias_positions = source_group.get("alias_positions")
        alias_source_indices = source_group.get("alias_source_indices")
        if alias_positions is not None and len(alias_positions):
            valid = (
                (alias_source_indices >= 0)
                & (alias_source_indices < values.shape[0])
                & (alias_positions >= 0)
                & (alias_positions < values.shape[0])
            )
            if np.any(valid):
                values[alias_positions[valid]] = values[alias_source_indices[valid]]

        return values

    @staticmethod
    def _parse_topology_version(observation_payload: Mapping[str, Any]) -> int:
        meta = observation_payload.get("meta", {}) if isinstance(observation_payload, Mapping) else {}
        try:
            return int(meta.get("topology_version", 0))
        except (TypeError, ValueError):
            return 0

    def needs_rebuild(self, observation_payload: Mapping[str, Any]) -> bool:
        current_version = self._parse_topology_version(observation_payload)
        return self.topology_version is None or current_version != self.topology_version

    def rebuild_layout(self, observation_payload: Mapping[str, Any]) -> None:
        specs = self.env.entity_specs
        table_specs = specs.get("tables", {})
        action_specs = specs.get("actions", {})

        self._building_ids = list(table_specs.get("building", {}).get("ids", []))
        self._district_features = list(table_specs.get("district", {}).get("features", []))
        self._building_features = list(table_specs.get("building", {}).get("features", []))
        self._charger_features = list(table_specs.get("charger", {}).get("features", []))
        self._storage_features = list(table_specs.get("storage", {}).get("features", []))
        self._pv_features = list(table_specs.get("pv", {}).get("features", []))
        self._ev_features = list(table_specs.get("ev", {}).get("features", []))
        self._deferrable_features = list(table_specs.get("deferrable_appliance", {}).get("features", []))

        self._charger_ids = list(table_specs.get("charger", {}).get("ids", []))
        self._storage_ids = list(table_specs.get("storage", {}).get("ids", []))
        self._pv_ids = list(table_specs.get("pv", {}).get("ids", []))
        self._deferrable_ids = list(table_specs.get("deferrable_appliance", {}).get("ids", []))
        self._charger_row_by_id = {entity_id: row for row, entity_id in enumerate(self._charger_ids)}
        self._deferrable_row_by_id = {entity_id: row for row, entity_id in enumerate(self._deferrable_ids)}
        self._charger_feature_col = {name: idx for idx, name in enumerate(self._charger_features)}

        table_spaces = self._table_spaces_from_observation_space(self.env.observation_space)
        self._table_lows = {}
        self._table_highs = {}
        for table_name in (
            "district",
            "building",
            "charger",
            "storage",
            "pv",
            "ev",
            "deferrable_appliance",
        ):
            table_space = table_spaces.get(table_name)
            low = getattr(table_space, "low", [])
            high = getattr(table_space, "high", [])
            self._table_lows[table_name] = self._as_2d(low)
            self._table_highs[table_name] = self._as_2d(high)

        edges = observation_payload.get("edges", {}) if isinstance(observation_payload, Mapping) else {}
        self._building_asset_rows = {
            "charger": [
                self._edge_targets(edges.get("building_to_charger", []), building_index)
                for building_index in range(len(self._building_ids))
            ],
            "storage": [
                self._edge_targets(edges.get("building_to_storage", []), building_index)
                for building_index in range(len(self._building_ids))
            ],
            "pv": [
                self._edge_targets(edges.get("building_to_pv", []), building_index)
                for building_index in range(len(self._building_ids))
            ],
            "deferrable_appliance": [
                self._edge_targets(edges.get("building_to_deferrable_appliance", []), building_index)
                for building_index in range(len(self._building_ids))
            ],
        }

        self._building_action_features = list(action_specs.get("building", {}).get("features", []))
        self._charger_action_features = list(action_specs.get("charger", {}).get("features", []))
        self._deferrable_action_features = list(action_specs.get("deferrable_appliance", {}).get("features", []))
        self._building_action_ids = list(action_specs.get("building", {}).get("ids", self._building_ids))
        self._charger_action_ids = list(action_specs.get("charger", {}).get("ids", self._charger_ids))
        self._deferrable_action_ids = list(
            action_specs.get("deferrable_appliance", {}).get("ids", self._deferrable_ids)
        )
        self._building_action_col_by_name = {
            name: idx for idx, name in enumerate(self._building_action_features)
        }
        self._charger_action_col_by_name = {
            name: idx for idx, name in enumerate(self._charger_action_features)
        }
        self._deferrable_action_col_by_name = {
            name: idx for idx, name in enumerate(self._deferrable_action_features)
        }
        self._charger_action_row_by_id = {
            entity_id: row for row, entity_id in enumerate(self._charger_action_ids)
        }
        self._deferrable_action_row_by_id = {
            entity_id: row for row, entity_id in enumerate(self._deferrable_action_ids)
        }

        self.topology_version = self._parse_topology_version(observation_payload)
        self._maddpg_encoded_layout_cache = {}
        self._cached_observation_names = []
        self._cached_observation_spaces = []
        self._cached_observation_origins = []
        self._cached_alias_sources = []
        self._cached_observation_sources = []
        self._cached_observation_source_groups = []
        self._transfer_plan = None
        self._entity_action_layout_cache_key = None
        self._entity_action_routes = []

    def to_agent_observations(
        self,
        observation_payload: Mapping[str, Any],
    ) -> Tuple[List[np.ndarray], List[List[str]], List[spaces.Box]]:
        if self.needs_rebuild(observation_payload):
            self.rebuild_layout(observation_payload)

        tables = observation_payload.get("tables", {})
        edges = observation_payload.get("edges", {})
        district_table = self._as_2d(tables.get("district", []))
        building_table = self._as_2d(tables.get("building", []))
        charger_table = self._as_2d(tables.get("charger", []))
        storage_table = self._as_2d(tables.get("storage", []))
        pv_table = self._as_2d(tables.get("pv", []))
        ev_table = self._as_2d(tables.get("ev", []))
        deferrable_table = self._as_2d(tables.get("deferrable_appliance", []))

        charger_connected_ev = self._charger_ev_row_map(
            edges.get("charger_to_ev_connected", []),
            edges.get("charger_to_ev_connected_mask", []),
        )
        charger_incoming_ev = self._charger_ev_row_map(
            edges.get("charger_to_ev_incoming", []),
            edges.get("charger_to_ev_incoming_mask", []),
        )
        table_lookup = {
            "district": district_table,
            "building": building_table,
            "charger": charger_table,
            "storage": storage_table,
            "pv": pv_table,
            "ev": ev_table,
            "deferrable_appliance": deferrable_table,
        }

        observations: List[np.ndarray] = []
        observation_names: List[List[str]] = []
        observation_spaces: List[spaces.Box] = []
        observation_origins: List[List[Tuple[str, str]]] = []
        collect_layout = (
            len(self._cached_observation_names) != len(self._building_ids)
            or len(self._cached_observation_sources) != len(self._building_ids)
        )
        if self.batch_entity_transfer and not collect_layout:
            if self._transfer_plan is None:
                self._transfer_plan = self._compile_transfer_plan()
                self._cached_observation_source_groups = []
            plan, slices = self._transfer_plan
            values = self._observation_values_from_source_group(
                plan,
                table_lookup=table_lookup,
                charger_connected_ev=charger_connected_ev,
                charger_incoming_ev=charger_incoming_ev,
            )
            # Each consumer retains an independent array for its site.
            observations = [values[section].copy() for section in slices]
            self._latest_observation_origins = self._cached_observation_origins
            return observations, self._cached_observation_names, self._cached_observation_spaces
        if not collect_layout and len(self._cached_observation_source_groups) != len(self._building_ids):
            # Switching the option off restores the original per-building
            # plans without rebuilding the topology from a later observation.
            self._cached_observation_source_groups = [
                self._compile_observation_source_group(sources, aliases)
                for sources, aliases in zip(
                    self._cached_observation_sources, self._cached_alias_sources, strict=True
                )
            ]
            self._transfer_plan = None
        if collect_layout:
            self._transfer_plan = None
            district_low = self._table_lows.get("district", np.zeros_like(district_table))
            district_high = self._table_highs.get("district", np.zeros_like(district_table))
            building_low = self._table_lows.get("building", np.zeros_like(building_table))
            building_high = self._table_highs.get("building", np.zeros_like(building_table))
            charger_low = self._table_lows.get("charger", np.zeros_like(charger_table))
            charger_high = self._table_highs.get("charger", np.zeros_like(charger_table))
            storage_low = self._table_lows.get("storage", np.zeros_like(storage_table))
            storage_high = self._table_highs.get("storage", np.zeros_like(storage_table))
            pv_low = self._table_lows.get("pv", np.zeros_like(pv_table))
            pv_high = self._table_highs.get("pv", np.zeros_like(pv_table))
            ev_low = self._table_lows.get("ev", np.zeros_like(ev_table))
            ev_high = self._table_highs.get("ev", np.zeros_like(ev_table))
            deferrable_low = self._table_lows.get("deferrable_appliance", np.zeros_like(deferrable_table))
            deferrable_high = self._table_highs.get("deferrable_appliance", np.zeros_like(deferrable_table))

        for building_index, building_id in enumerate(self._building_ids):
            names: List[str] = []
            values: List[float] = []
            lows: List[float] = []
            highs: List[float] = []
            origins: List[Tuple[str, str]] = []
            alias_sources: List[Tuple[str, int]] = []
            feature_sources: List[Tuple[Any, ...]] = []

            if not collect_layout:
                observations.append(
                    self._observation_values_from_source_group(
                        self._cached_observation_source_groups[building_index],
                        table_lookup=table_lookup,
                        charger_connected_ev=charger_connected_ev,
                        charger_incoming_ev=charger_incoming_ev,
                    )
                )
                continue

            def add_feature(
                name: str,
                value: float,
                low: float,
                high: float,
                origin: Tuple[str, str],
                source: Optional[Tuple[Any, ...]] = None,
            ):
                values.append(self._safe_scalar(value, 0.0))
                if collect_layout:
                    names.append(str(name))
                    lows.append(self._safe_scalar(low, -1.0e6))
                    highs.append(self._safe_scalar(high, 1.0e6))
                    origins.append(origin)
                    if source is not None:
                        feature_sources.append(source)

            for col, feature in enumerate(self._district_features):
                add_feature(
                    f"district__{feature}",
                    district_table[0, col] if district_table.shape[1] > col else 0.0,
                    district_low[0, col] if district_low.shape[1] > col else -1.0e6,
                    district_high[0, col] if district_high.shape[1] > col else 1.0e6,
                    ("district", feature),
                    ("table", "district", 0, col),
                )

            for col, feature in enumerate(self._building_features):
                add_feature(
                    feature,
                    building_table[building_index, col] if building_table.shape[1] > col and building_table.shape[0] > building_index else 0.0,
                    building_low[building_index, col] if building_low.shape[1] > col and building_low.shape[0] > building_index else -1.0e6,
                    building_high[building_index, col] if building_high.shape[1] > col and building_high.shape[0] > building_index else 1.0e6,
                    ("building", feature),
                    ("table", "building", building_index, col),
                )

            building_chargers = self._building_asset_rows.get("charger", [[] for _ in self._building_ids])[building_index]
            building_storages = self._building_asset_rows.get("storage", [[] for _ in self._building_ids])[building_index]
            building_pvs = self._building_asset_rows.get("pv", [[] for _ in self._building_ids])[building_index]
            building_deferrables = self._building_asset_rows.get(
                "deferrable_appliance",
                [[] for _ in self._building_ids],
            )[building_index]

            for row in building_storages:
                storage_id = self._storage_ids[row] if row < len(self._storage_ids) else f"storage_{row}"
                for col, feature in enumerate(self._storage_features):
                    add_feature(
                        f"storage::{storage_id}::{feature}",
                        storage_table[row, col] if storage_table.shape[0] > row and storage_table.shape[1] > col else 0.0,
                        storage_low[row, col] if storage_low.shape[0] > row and storage_low.shape[1] > col else -1.0e6,
                        storage_high[row, col] if storage_high.shape[0] > row and storage_high.shape[1] > col else 1.0e6,
                        ("storage", feature),
                        ("table", "storage", row, col),
                    )

            for row in building_pvs:
                pv_id = self._pv_ids[row] if row < len(self._pv_ids) else f"pv_{row}"
                for col, feature in enumerate(self._pv_features):
                    add_feature(
                        f"pv::{pv_id}::{feature}",
                        pv_table[row, col] if pv_table.shape[0] > row and pv_table.shape[1] > col else 0.0,
                        pv_low[row, col] if pv_low.shape[0] > row and pv_low.shape[1] > col else -1.0e6,
                        pv_high[row, col] if pv_high.shape[0] > row and pv_high.shape[1] > col else 1.0e6,
                        ("pv", feature),
                        ("table", "pv", row, col),
                    )

            for row in building_deferrables:
                appliance_id = (
                    self._deferrable_ids[row]
                    if row < len(self._deferrable_ids)
                    else f"deferrable_appliance_{row}"
                )
                for col, feature in enumerate(self._deferrable_features):
                    add_feature(
                        f"deferrable_appliance::{appliance_id}::{feature}",
                        deferrable_table[row, col] if deferrable_table.shape[0] > row and deferrable_table.shape[1] > col else 0.0,
                        deferrable_low[row, col] if deferrable_low.shape[0] > row and deferrable_low.shape[1] > col else -1.0e6,
                        deferrable_high[row, col] if deferrable_high.shape[0] > row and deferrable_high.shape[1] > col else 1.0e6,
                        ("deferrable_appliance", feature),
                        ("table", "deferrable_appliance", row, col),
                    )

            for row in building_chargers:
                charger_id = self._charger_ids[row] if row < len(self._charger_ids) else f"charger_{row}"
                for col, feature in enumerate(self._charger_features):
                    add_feature(
                        f"charger::{charger_id}::{feature}",
                        charger_table[row, col] if charger_table.shape[0] > row and charger_table.shape[1] > col else 0.0,
                        charger_low[row, col] if charger_low.shape[0] > row and charger_low.shape[1] > col else -1.0e6,
                        charger_high[row, col] if charger_high.shape[0] > row and charger_high.shape[1] > col else 1.0e6,
                        ("charger", feature),
                        ("table", "charger", row, col),
                    )

                def add_ev_context_features(context_label: str, ev_row: Optional[int]) -> None:
                    fallback_row = row if ev_table.shape[0] > row else 0
                    for col, feature in enumerate(self._ev_features):
                        value = 0.0
                        low_value = -1.0e6
                        high_value = 1.0e6

                        if ev_row is not None and ev_table.shape[0] > ev_row and ev_table.shape[1] > col:
                            value = ev_table[ev_row, col]
                        if ev_low.shape[0] > fallback_row and ev_low.shape[1] > col:
                            low_value = ev_low[fallback_row, col]
                        if ev_high.shape[0] > fallback_row and ev_high.shape[1] > col:
                            high_value = ev_high[fallback_row, col]

                        add_feature(
                            f"charger::{charger_id}::{context_label}::{feature}",
                            value,
                            low_value,
                            high_value,
                            ("ev", feature),
                            ("ev_context", context_label, row, col),
                        )

                connected_ev_row = charger_connected_ev.get(row)
                add_ev_context_features("connected_ev", connected_ev_row)

                incoming_ev_row = charger_incoming_ev.get(row)
                add_ev_context_features("incoming_ev", incoming_ev_row)

            # Operational counters per building.
            add_feature(
                "active_chargers_count",
                float(len(building_chargers)),
                0.0,
                float(max(len(self._charger_ids), 1)),
                ("meta", "active_chargers_count"),
                ("constant", float(len(building_chargers))),
            )
            add_feature(
                "active_storages_count",
                float(len(building_storages)),
                0.0,
                float(max(len(self._storage_ids), 1)),
                ("meta", "active_storages_count"),
                ("constant", float(len(building_storages))),
            )
            add_feature(
                "active_pvs_count",
                float(len(building_pvs)),
                0.0,
                float(max(len(self._pv_ids), 1)),
                ("meta", "active_pvs_count"),
                ("constant", float(len(building_pvs))),
            )
            add_feature(
                "active_deferrable_appliances_count",
                float(len(building_deferrables)),
                0.0,
                float(max(len(self._deferrable_ids), 1)),
                ("meta", "active_deferrable_appliances_count"),
                ("constant", float(len(building_deferrables))),
            )

            # RBC compatibility aliases from first connected charger if available.
            if building_chargers:
                first_row = building_chargers[0]
                for legacy_name, source_feature in self._LEGACY_CHARGER_ALIASES.items():
                    source_col = self._charger_feature_col.get(source_feature)
                    if source_col is None:
                        continue
                    add_feature(
                        legacy_name,
                        charger_table[first_row, source_col] if charger_table.shape[0] > first_row and charger_table.shape[1] > source_col else 0.0,
                        charger_low[first_row, source_col] if charger_low.shape[0] > first_row and charger_low.shape[1] > source_col else 0.0,
                        charger_high[first_row, source_col] if charger_high.shape[0] > first_row and charger_high.shape[1] > source_col else 1.0,
                        ("charger", source_feature),
                        ("table", "charger", first_row, source_col),
                    )
            else:
                add_feature("electric_vehicle_charger_state", 0.0, 0.0, 1.0, ("charger", "connected_state"), ("constant", 0.0))
                add_feature("electric_vehicle_soc", 0.0, 0.0, 100.0, ("charger", "connected_ev_soc"), ("constant", 0.0))
                add_feature(
                    "electric_vehicle_required_soc_departure",
                    0.0,
                    0.0,
                    100.0,
                    ("charger", "connected_ev_required_soc_departure"),
                    ("constant", 0.0),
                )
                add_feature(
                    "electric_vehicle_departure_time",
                    0.0,
                    0.0,
                    24.0,
                    ("charger", "connected_ev_departure_time_step"),
                    ("constant", 0.0),
                )

            add_feature(
                "electric_vehicle_is_flexible",
                1.0,
                0.0,
                1.0,
                ("meta", "electric_vehicle_is_flexible"),
                ("constant", 1.0),
            )

            if collect_layout:
                if "minute" not in names and "minutes" in names:
                    minute_idx = names.index("minutes")
                    alias_sources.append(("minute", minute_idx))
                    add_feature(
                        "minute",
                        values[minute_idx],
                        lows[minute_idx],
                        highs[minute_idx],
                        origins[minute_idx],
                    )

                if "solar_generation" not in names and "pv_power_kw" in names:
                    pv_idx = names.index("pv_power_kw")
                    alias_sources.append(("solar_generation", pv_idx))
                    add_feature(
                        "solar_generation",
                        values[pv_idx],
                        lows[pv_idx],
                        highs[pv_idx],
                        origins[pv_idx],
                    )

            obs_vector = np.asarray(values, dtype=np.float64)

            observations.append(obs_vector)
            if collect_layout:
                low_vector = np.asarray(lows, dtype=np.float64)
                high_vector = np.asarray(highs, dtype=np.float64)
                observation_names.append(names)
                observation_spaces.append(
                    spaces.Box(
                        low=low_vector.astype(np.float32),
                        high=high_vector.astype(np.float32),
                        dtype=np.float32,
                    )
                )
                observation_origins.append(origins)
                if len(self._cached_alias_sources) < len(self._building_ids):
                    self._cached_alias_sources.append(alias_sources)
                if len(self._cached_observation_sources) < len(self._building_ids):
                    self._cached_observation_sources.append(feature_sources)
                if (
                    not self.batch_entity_transfer
                    and len(self._cached_observation_source_groups) < len(self._building_ids)
                ):
                    self._cached_observation_source_groups.append(
                        self._compile_observation_source_group(
                            feature_sources,
                            alias_sources,
                        )
                    )

        if collect_layout:
            self._cached_observation_names = observation_names
            self._cached_observation_spaces = observation_spaces
            self._cached_observation_origins = observation_origins

        self._latest_observation_origins = self._cached_observation_origins
        return observations, self._cached_observation_names, self._cached_observation_spaces

    def to_agent_encoded_observations(
        self,
        observation_payload: Mapping[str, Any],
    ) -> Tuple[List[np.ndarray], List[List[str]], List[spaces.Box]]:
        observations, observation_names, observation_spaces = self.to_agent_observations(
            observation_payload
        )
        packed = self.normalize_batch(observations, observation_spaces)
        if packed is not None:
            return packed, observation_names, observation_spaces
        encoded_observations = [
            self.normalize_observation(
                agent_index=agent_index,
                observation=observation,
                observation_names=observation_names[agent_index]
                if agent_index < len(observation_names)
                else [],
                observation_space=observation_spaces[agent_index]
                if agent_index < len(observation_spaces)
                else spaces.Box(
                    low=np.full(len(observation), -1.0e6, dtype=np.float32),
                    high=np.full(len(observation), 1.0e6, dtype=np.float32),
                    dtype=np.float32,
                ),
            )
            for agent_index, observation in enumerate(observations)
        ]
        return encoded_observations, observation_names, observation_spaces

    def normalize_batch(
        self, observations: Sequence[np.ndarray], observation_spaces: Sequence[spaces.Box]
    ) -> Optional[List[np.ndarray]]:
        """Normalize independent, possibly unequal entity rows in one NumPy pass.

        Leave specialised encoders, unusual shapes and invalid-bound warnings
        to the row implementation. Never retain a view of a simulator buffer.
        """
        if (
            len(observations) < 2
            or len(observations) != len(observation_spaces)
            or (self.normalization_enabled and self.encoding_profile != "minmax_space")
            or any(
                type(row) is not np.ndarray or row.ndim != 1 or row.dtype.kind != "f"
                for row in observations
            )
        ):
            return None
        values = np.concatenate(observations, dtype=np.float64)
        if self.normalization_enabled:
            if any(
                not isinstance(space, spaces.Box)
                or row.shape != space.low.shape
                or row.shape != space.high.shape
                for row, space in zip(observations, observation_spaces, strict=True)
            ):
                return None
            low = np.concatenate([space.low for space in observation_spaces], dtype=np.float64)
            high = np.concatenate([space.high for space in observation_spaces], dtype=np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                width = high - low
            if not np.all(np.isfinite(width) & (width > 0.0)):
                return None
            values -= low
            values /= width
            if self.clip:
                np.clip(values, 0.0, 1.0, out=values)
        np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        rows = []
        start = 0
        for row in observations:
            end = start + len(row)
            rows.append(values[start:end].copy())
            start = end
        return rows

    def normalize_observation(
        self,
        agent_index: int,
        observation: Sequence[float],
        observation_names: Sequence[str],
        observation_space: spaces.Box,
    ) -> np.ndarray:
        values = np.asarray(observation, dtype=np.float64)

        if not self.normalization_enabled:
            return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

        if self.encoding_profile in self._MADDPG_STYLE_PROFILES:
            layout_cache = self._maddpg_encoded_layout_cache.get(agent_index)
            cache_names = tuple(str(name) for name in observation_names)
            if (
                layout_cache is not None
                and layout_cache.get("raw_names") == cache_names
                and layout_cache.get("profile") == self.encoding_profile
            ):
                compiled_ops = layout_cache.get("compiled_ops")
                if compiled_ops is not None:
                    return self._execute_maddpg_compiled_plan(values, layout_cache)

                encoded, _ = self._encode_maddpg_v1(
                    observation=values,
                    observation_names=observation_names,
                    observation_space=observation_space,
                    collect_names=False,
                    keep_names=layout_cache.get("encoded_name_set"),
                    raw_name_index_pairs=layout_cache.get("candidate_raw_name_index_pairs"),
                    value_name_index_pairs=layout_cache.get("value_name_index_pairs"),
                    value_name_to_index=layout_cache.get("value_name_to_index"),
                )
                return encoded

            encoded, encoded_names = self._encode_maddpg_v1(
                observation=values,
                observation_names=observation_names,
                observation_space=observation_space,
                collect_names=True,
            )
            keep_indices = None
            if self.encoding_profile != "maddpg_v1":
                keep_indices = [
                    idx
                    for idx, name in enumerate(encoded_names)
                    if self._is_maddpg_profile_feature(name, self.encoding_profile)
                ]
                encoded = encoded[keep_indices]
                encoded_names = [encoded_names[idx] for idx in keep_indices]
                keep_indices = np.asarray(keep_indices, dtype=np.int64)
            while len(self._latest_encoded_observation_names) <= agent_index:
                self._latest_encoded_observation_names.append([])
            self._latest_encoded_observation_names[agent_index] = encoded_names
            value_name_index_pairs = [(name, idx) for idx, name in enumerate(cache_names)]
            candidate_raw_name_set = self._candidate_raw_names_for_encoded_profile(
                observation_names,
                set(encoded_names),
            )
            compiled_ops = self._build_maddpg_compiled_plan(
                observation_names=cache_names,
                observation_space=observation_space,
                profile=self.encoding_profile,
            )
            compiled_vectors = self._split_maddpg_compiled_ops(compiled_ops)
            self._maddpg_encoded_layout_cache[agent_index] = {
                "raw_names": cache_names,
                "profile": self.encoding_profile,
                "encoded_names": encoded_names,
                "encoded_name_set": set(encoded_names),
                "candidate_raw_name_set": candidate_raw_name_set,
                "candidate_raw_name_index_pairs": [
                    (name, idx)
                    for name, idx in value_name_index_pairs
                    if name in candidate_raw_name_set
                ],
                "value_name_index_pairs": value_name_index_pairs,
                "value_name_to_index": dict(value_name_index_pairs),
                "keep_indices": keep_indices,
                "compiled_ops": compiled_ops,
                "compiled_vectors": compiled_vectors,
            }
            return encoded

        low = np.asarray(observation_space.low, dtype=np.float64)
        high = np.asarray(observation_space.high, dtype=np.float64)
        denominator = high - low

        valid = np.isfinite(low) & np.isfinite(high) & np.isfinite(denominator) & (denominator > 0.0)
        normalized = values.copy()

        if np.any(valid):
            normalized[valid] = (values[valid] - low[valid]) / denominator[valid]
            if self.clip:
                normalized[valid] = np.clip(normalized[valid], 0.0, 1.0)

        if np.any(~valid):
            origins = self._latest_observation_origins[agent_index] if agent_index < len(self._latest_observation_origins) else []
            for idx in np.where(~valid)[0].tolist():
                if idx < len(origins):
                    warning_key = f"{origins[idx][0]}.{origins[idx][1]}"
                elif idx < len(observation_names):
                    warning_key = str(observation_names[idx])
                else:
                    warning_key = f"feature_{idx}"

                if warning_key in self._warned_invalid_bounds:
                    continue

                self._warned_invalid_bounds.add(warning_key)
                logger.warning(
                    "Entity normalization fallback: invalid bounds for feature '{}' (passthrough applied).",
                    warning_key,
                )

        return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)

    def encoded_observation_names(self, observation_names: Sequence[Sequence[str]]) -> List[List[str]]:
        if self.encoding_profile not in self._MADDPG_STYLE_PROFILES:
            return [[str(name) for name in group] for group in observation_names]

        encoded_names: List[List[str]] = []
        for group in observation_names:
            names = self._maddpg_v1_encoded_names(group)
            if self.encoding_profile != "maddpg_v1":
                names = [name for name in names if self._is_maddpg_profile_feature(name, self.encoding_profile)]
            encoded_names.append(names)
        return encoded_names

    def _build_maddpg_compiled_plan(
        self,
        *,
        observation_names: Sequence[str],
        observation_space: spaces.Box,
        profile: str,
    ) -> List[Tuple[Any, ...]]:
        low = np.asarray(observation_space.low, dtype=np.float64)
        high = np.asarray(observation_space.high, dtype=np.float64)
        value_name_to_index = {str(name): idx for idx, name in enumerate(observation_names)}
        forecast_scaling_enabled = profile == "maddpg_v4_operational"
        if forecast_scaling_enabled:
            forecast_price_low, forecast_price_high = self._forecast_price_reference_bounds(
                low=low,
                high=high,
                value_name_to_index=value_name_to_index,
            )
        else:
            forecast_price_low, forecast_price_high = 0.0, 1.0
        ops: List[Tuple[Any, ...]] = []
        emitted_time_of_day = False

        def keep(name: str) -> bool:
            return profile == "maddpg_v1" or self._is_maddpg_profile_feature(name, profile)

        def append(output_name: str, op: Tuple[Any, ...]) -> None:
            if keep(output_name):
                ops.append(op)

        for index, raw_name in enumerate(observation_names):
            name = str(raw_name)
            lo = self._safe_scalar(low[index], -1.0e6)
            hi = self._safe_scalar(high[index], 1.0e6)

            if name.startswith("electric_vehicle_") or name in {"minute", "solar_generation"}:
                continue

            if name.startswith("district__"):
                feature = name.split("__", 1)[1]
                if feature == "topology_version":
                    continue

                if feature == "month":
                    append("district__month_sin", ("cyclic_sin", index, 12.0, 1.0))
                    append("district__month_cos", ("cyclic_cos", index, 12.0, 1.0))
                    continue

                if feature == "day_type":
                    append("district__day_type_sin", ("cyclic_sin", index, 7.0, 1.0))
                    append("district__day_type_cos", ("cyclic_cos", index, 7.0, 1.0))
                    append("district__is_weekend", ("is_weekend", index))
                    continue

                if feature in {"hour", "minutes", "seconds"}:
                    if not emitted_time_of_day:
                        hour_idx = value_name_to_index.get("district__hour")
                        minute_idx = value_name_to_index.get("district__minutes")
                        second_idx = value_name_to_index.get("district__seconds")
                        append("district__time_of_day_sin", ("time_of_day_sin", hour_idx, minute_idx, second_idx))
                        append("district__time_of_day_cos", ("time_of_day_cos", hour_idx, minute_idx, second_idx))
                        emitted_time_of_day = True
                    continue

            if self._is_binary_feature(name):
                append(name, ("binary", index))
                continue

            if self._is_soc_feature(name):
                append(name, ("soc_fraction", index))
                if name.endswith("connected_ev_required_soc_departure"):
                    soc_name = self._replace_last_feature(name, "connected_ev_soc")
                    capacity_name = self._replace_last_feature(name, "connected_ev_battery_capacity_kwh")
                    energy_to_required_name = self._replace_last_feature(name, "energy_to_required_soc_kwh")
                    charge_power_name = self._replace_last_feature(name, "available_charge_power_kw")
                    if charge_power_name not in value_name_to_index:
                        charge_power_name = self._replace_last_feature(name, "max_charging_power_kw")
                    efficiency_name = self._replace_last_feature(name, "charger_efficiency_ratio")
                    append(
                        self._replace_last_feature(name, "connected_ev_soc_deficit"),
                        ("soc_deficit", index, value_name_to_index.get(soc_name)),
                    )
                    append(
                        self._replace_last_feature(name, "connected_ev_soc_surplus"),
                        ("soc_surplus", index, value_name_to_index.get(soc_name)),
                    )
                    append(
                        self._replace_last_feature(name, "connected_ev_soc_error_signed"),
                        ("soc_error_signed", index, value_name_to_index.get(soc_name)),
                    )
                    append(
                        self._replace_last_feature(name, "max_charge_to_required_soc_action_normalized"),
                        (
                            "ev_charge_to_required_action",
                            index,
                            value_name_to_index.get(soc_name),
                            value_name_to_index.get(capacity_name),
                            value_name_to_index.get(energy_to_required_name),
                            value_name_to_index.get(charge_power_name),
                            value_name_to_index.get(efficiency_name),
                        ),
                    )
                if name.endswith("incoming_ev_required_soc_departure"):
                    soc_name = self._replace_last_feature(name, "incoming_ev_estimated_soc_arrival")
                    append(
                        self._replace_last_feature(name, "incoming_ev_soc_deficit"),
                        ("soc_deficit", index, value_name_to_index.get(soc_name)),
                    )
                    append(
                        self._replace_last_feature(name, "incoming_ev_soc_surplus"),
                        ("soc_surplus", index, value_name_to_index.get(soc_name)),
                    )
                    append(
                        self._replace_last_feature(name, "incoming_ev_soc_error_signed"),
                        ("soc_error_signed", index, value_name_to_index.get(soc_name)),
                    )
                continue

            if name.endswith("connected_ev_departure_time_step"):
                append(self._replace_last_feature(name, "connected_ev_hours_until_departure"), ("steps_until_hours24", index))
                append(self._replace_last_feature(name, "connected_ev_departure_available"), ("nonnegative_available", index))
                append(self._replace_last_feature(name, "connected_ev_departure_urgency_24h"), ("steps_until_urgency24", index))
                continue

            if name.endswith("incoming_ev_estimated_arrival_time_step"):
                append(self._replace_last_feature(name, "incoming_ev_hours_until_arrival"), ("steps_until_hours24", index))
                append(self._replace_last_feature(name, "incoming_ev_arrival_available"), ("nonnegative_available", index))
                append(self._replace_last_feature(name, "incoming_ev_arrival_urgency_24h"), ("steps_until_urgency24", index))
                continue

            if name.endswith("incoming_ev_departure_time_step"):
                append(self._replace_last_feature(name, "incoming_ev_hours_until_departure_from_time_step"), ("steps_until_hours24", index))
                append(self._replace_last_feature(name, "incoming_ev_departure_available"), ("nonnegative_available", index))
                append(self._replace_last_feature(name, "incoming_ev_departure_urgency_24h"), ("steps_until_urgency24", index))
                continue

            if name.startswith("deferrable_appliance::") and name.endswith("_time_step"):
                base = self._remove_suffix(name, "_time_step")
                append(f"{base}_time_of_day_sin", ("step_time_sin", index))
                append(f"{base}_time_of_day_cos", ("step_time_cos", index))
                append(f"{base}_available", ("nonnegative_available", index))
                continue

            if "hours_until_" in name:
                append(f"{name}_24h", ("hours24", index))
                continue

            if name.endswith("slack_steps") or name.endswith("cycle_duration_steps") or name.endswith("remaining_duration_steps"):
                append(f"{name}_day_ratio", ("steps_day_ratio", index))
                continue

            if name.endswith("remaining_energy_kwh"):
                append(
                    f"{name}_cycle_ratio",
                    ("cycle_ratio", index, value_name_to_index.get(self._replace_last_feature(name, "cycle_energy_kwh"))),
                )
                continue

            if name.endswith("current_step_energy_kwh"):
                append(
                    f"{name}_cycle_ratio",
                    ("cycle_ratio", index, value_name_to_index.get(self._replace_last_feature(name, "cycle_energy_kwh"))),
                )
                continue

            if name.endswith("cycle_peak_step_offset_ratio"):
                append(name, ("clip_signed_unit", index))
                continue

            if name.endswith("_ratio") or name.endswith("priority"):
                append(name, ("clip_unit_nonnegative", index))
                continue

            if name.endswith("last_charged_kwh") or name.endswith("electricity_consumption_kwh") or name == "net_electricity_consumption":
                append(name, ("signed_by_bounds", index, lo, hi))
                continue

            if forecast_scaling_enabled and "forecast_price_" in name:
                append(
                    name,
                    ("minmax", index, forecast_price_low, forecast_price_high),
                )
                continue

            if "headroom_kw" in name:
                append(name, ("headroom_ratio", index, name, lo, hi))
                continue

            if name.endswith("constraint_violation_kwh"):
                append(name, ("positive_by_high", index, hi, 0.5))
                continue

            if name.endswith("_kwh_step"):
                append(name, ("step_energy_ratio", index, name, lo, hi))
                continue

            if (
                name.endswith("energy_to_required_soc_kwh")
                or name.endswith("energy_to_full_kwh")
                or name.endswith("energy_available_kwh")
            ):
                append(name, ("energy_capacity_ratio", index, name, hi))
                continue

            if "battery_capacity_kwh" in name or name.endswith("capacity_kwh"):
                append(name, ("positive_by_high", index, hi, 100.0))
                continue

            if (
                name.endswith("nominal_power_kw")
                or name.endswith("max_charging_power_kw")
                or name.endswith("max_discharging_power_kw")
            ):
                append(name, ("positive_by_high", index, hi, 22.0))
                continue

            if forecast_scaling_enabled and "forecast_" in name and name.endswith("_kw"):
                append(name, ("forecast_power_ratio", index, name, lo, hi))
                continue

            if name.endswith("_power_kw") or name.endswith("slack_kw"):
                append(name, ("power_ratio", index, name, lo, hi))
                continue

            if "relative_humidity" in name:
                append(name, ("scale_clip", index, 100.0, 0.0, 1.0))
                continue

            if "solar_irradiance" in name:
                append(name, ("scale_clip", index, 1000.0, 0.0, 1.0))
                continue

            append(name, ("minmax", index, lo, hi))

        return ops

    @staticmethod
    def _split_maddpg_compiled_ops(ops: Sequence[Tuple[Any, ...]]) -> Dict[str, Any]:
        scalar_ops: List[Tuple[int, Tuple[Any, ...]]] = []
        minmax_output_indices: List[int] = []
        minmax_input_indices: List[int] = []
        minmax_lows: List[float] = []
        minmax_denominators: List[float] = []
        minmax_valid: List[bool] = []

        for output_index, op in enumerate(ops):
            if op[0] != "minmax":
                scalar_ops.append((output_index, op))
                continue

            _, input_index, low, high = op
            denominator = float(high) - float(low)
            valid = (
                np.isfinite(low)
                and np.isfinite(high)
                and np.isfinite(denominator)
                and denominator > 0.0
            )
            minmax_output_indices.append(output_index)
            minmax_input_indices.append(int(input_index))
            minmax_lows.append(float(low))
            minmax_denominators.append(float(denominator) if valid else 1.0)
            minmax_valid.append(bool(valid))

        return {
            "scalar_ops": scalar_ops,
            "minmax_output_indices": np.asarray(minmax_output_indices, dtype=np.int64),
            "minmax_input_indices": np.asarray(minmax_input_indices, dtype=np.int64),
            "minmax_lows": np.asarray(minmax_lows, dtype=np.float64),
            "minmax_denominators": np.asarray(minmax_denominators, dtype=np.float64),
            "minmax_valid": np.asarray(minmax_valid, dtype=bool),
        }

    def _execute_maddpg_compiled_plan(
        self,
        observation: np.ndarray,
        layout_cache: Mapping[str, Any],
    ) -> np.ndarray:
        ops = layout_cache.get("compiled_ops") or []
        vectors = layout_cache.get("compiled_vectors") or {}
        value_name_to_index = layout_cache.get("value_name_to_index") or {}
        values_by_name = _ObservationValueLookup(observation, value_name_to_index)
        encoded = np.empty(len(ops), dtype=np.float64)
        steps_per_day = self.steps_per_day
        seconds_per_time_step = self.seconds_per_time_step

        minmax_output_indices = vectors.get("minmax_output_indices")
        minmax_input_indices = vectors.get("minmax_input_indices")
        if minmax_output_indices is not None and len(minmax_output_indices):
            minmax_values = np.asarray(observation[minmax_input_indices], dtype=np.float64)
            minmax_values = np.nan_to_num(minmax_values, nan=0.0, posinf=0.0, neginf=0.0)
            minmax_valid = vectors["minmax_valid"]
            minmax_encoded = np.zeros(len(minmax_output_indices), dtype=np.float64)
            if np.any(minmax_valid):
                minmax_encoded[minmax_valid] = np.clip(
                    (
                        minmax_values[minmax_valid]
                        - vectors["minmax_lows"][minmax_valid]
                    )
                    / vectors["minmax_denominators"][minmax_valid],
                    0.0,
                    1.0,
                )
            encoded[minmax_output_indices] = minmax_encoded
        scalar_ops = vectors.get("scalar_ops")
        if scalar_ops is None:
            scalar_ops = list(enumerate(ops))

        def value_at(index: Optional[int], default: float = 0.0) -> float:
            if index is None or index >= len(observation):
                return default
            try:
                value = float(observation[index])
            except (TypeError, ValueError):
                return default
            if np.isnan(value) or np.isinf(value):
                return default
            return value

        def cyclic(value: float, *, period: float, offset: float) -> Tuple[float, float]:
            angle = 2.0 * np.pi * ((value - offset) % period) / period
            return float(np.sin(angle)), float(np.cos(angle))

        for output_index, op in scalar_ops:
            kind = op[0]

            if kind == "binary":
                encoded[output_index] = 1.0 if value_at(op[1]) > 0.5 else 0.0
            elif kind == "soc_fraction":
                value = value_at(op[1])
                if value < 0.0:
                    encoded[output_index] = 0.0
                else:
                    if value > 1.5:
                        value /= 100.0
                    encoded[output_index] = float(np.clip(value, 0.0, 1.0))
            elif kind == "soc_deficit":
                required = self._soc_fraction(value_at(op[1]))
                soc = self._soc_fraction(value_at(op[2], value_at(op[1])))
                encoded[output_index] = max(required - soc, 0.0)
            elif kind == "soc_surplus":
                required = self._soc_fraction(value_at(op[1]))
                soc = self._soc_fraction(value_at(op[2], value_at(op[1])))
                encoded[output_index] = max(soc - required, 0.0)
            elif kind == "soc_error_signed":
                required = self._soc_fraction(value_at(op[1]))
                soc = self._soc_fraction(value_at(op[2], value_at(op[1])))
                encoded[output_index] = float(np.clip(required - soc, -1.0, 1.0))
            elif kind == "ev_charge_to_required_action":
                encoded[output_index] = self._ev_charge_to_required_action(
                    required_soc=value_at(op[1]),
                    current_soc=value_at(op[2], value_at(op[1])),
                    capacity_kwh=value_at(op[3]),
                    energy_to_required_kwh=value_at(op[4]),
                    charge_power_kw=value_at(op[5]),
                    efficiency=value_at(op[6], 1.0),
                )
            elif kind == "cyclic_sin":
                encoded[output_index] = cyclic(value_at(op[1]), period=op[2], offset=op[3])[0]
            elif kind == "cyclic_cos":
                encoded[output_index] = cyclic(value_at(op[1]), period=op[2], offset=op[3])[1]
            elif kind == "is_weekend":
                encoded[output_index] = 1.0 if int(round(value_at(op[1]))) in {6, 7} else 0.0
            elif kind in {"time_of_day_sin", "time_of_day_cos"}:
                hour = value_at(op[1])
                minute = value_at(op[2])
                second = value_at(op[3])
                seconds_of_day = (hour % 24.0) * 3600.0 + minute * 60.0 + second
                pair = cyclic(seconds_of_day, period=86400.0, offset=0.0)
                encoded[output_index] = pair[0] if kind == "time_of_day_sin" else pair[1]
            elif kind == "steps_until_hours24":
                value = value_at(op[1])
                hours = 24.0 if value < 0.0 else value * seconds_per_time_step / 3600.0
                encoded[output_index] = float(np.clip(hours, 0.0, 24.0) / 24.0)
            elif kind == "steps_until_urgency24":
                value = value_at(op[1])
                hours = 24.0 if value < 0.0 else value * seconds_per_time_step / 3600.0
                encoded[output_index] = float(1.0 - np.clip(hours, 0.0, 24.0) / 24.0)
            elif kind == "nonnegative_available":
                encoded[output_index] = 1.0 if value_at(op[1]) >= 0.0 else 0.0
            elif kind in {"step_time_sin", "step_time_cos"}:
                value = value_at(op[1])
                if value < 0.0:
                    encoded[output_index] = 0.0
                else:
                    pair = cyclic(value % steps_per_day, period=steps_per_day, offset=0.0)
                    encoded[output_index] = pair[0] if kind == "step_time_sin" else pair[1]
            elif kind == "hours24":
                encoded[output_index] = float(np.clip(value_at(op[1]), 0.0, 24.0) / 24.0)
            elif kind == "steps_day_ratio":
                value = value_at(op[1])
                encoded[output_index] = 0.0 if value < 0.0 else float(np.clip(value / steps_per_day, 0.0, 1.0))
            elif kind == "cycle_ratio":
                numerator = value_at(op[1])
                denominator = value_at(op[2])
                encoded[output_index] = self._safe_ratio(numerator, denominator, default=0.0)
            elif kind == "clip_signed_unit":
                encoded[output_index] = float(np.clip(value_at(op[1]), -1.0, 1.0))
            elif kind == "clip_unit_nonnegative":
                value = value_at(op[1])
                encoded[output_index] = 0.0 if value < 0.0 else float(np.clip(value, 0.0, 1.0))
            elif kind == "signed_by_bounds":
                encoded[output_index] = self._signed_by_bounds(value_at(op[1]), op[2], op[3])
            elif kind == "headroom_ratio":
                encoded[output_index] = self._headroom_ratio(name=op[2], value=value_at(op[1]), low=op[3], high=op[4])
            elif kind == "positive_by_high":
                encoded[output_index] = self._positive_by_high(value_at(op[1]), op[2], fallback=op[3])
            elif kind == "step_energy_ratio":
                encoded[output_index] = self._step_energy_ratio(
                    name=op[2],
                    value=value_at(op[1]),
                    low=op[3],
                    high=op[4],
                    values_by_name=values_by_name,
                )
            elif kind == "energy_capacity_ratio":
                encoded[output_index] = self._energy_capacity_ratio(
                    name=op[2],
                    value=value_at(op[1]),
                    high=op[3],
                    values_by_name=values_by_name,
                )
            elif kind == "power_ratio":
                encoded[output_index] = self._power_ratio(
                    name=op[2],
                    value=value_at(op[1]),
                    low=op[3],
                    high=op[4],
                    values_by_name=values_by_name,
                )
            elif kind == "forecast_power_ratio":
                encoded[output_index] = self._forecast_power_ratio(
                    name=op[2],
                    value=value_at(op[1]),
                    low=op[3],
                    high=op[4],
                    values_by_name=values_by_name,
                )
            elif kind == "scale_clip":
                encoded[output_index] = float(np.clip(value_at(op[1]) / op[2], op[3], op[4]))
            else:
                encoded[output_index] = self._minmax(value_at(op[1]), op[2], op[3])

        return encoded

    def _encode_maddpg_v1(
        self,
        *,
        observation: np.ndarray,
        observation_names: Sequence[str],
        observation_space: spaces.Box,
        collect_names: bool = True,
        keep_names: Optional[set[str]] = None,
        raw_name_index_pairs: Optional[Sequence[Tuple[str, int]]] = None,
        value_name_index_pairs: Optional[Sequence[Tuple[str, int]]] = None,
        value_name_to_index: Optional[Mapping[str, int]] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        low = np.asarray(observation_space.low, dtype=np.float64)
        high = np.asarray(observation_space.high, dtype=np.float64)
        forecast_scaling_enabled = self.encoding_profile == "maddpg_v4_operational"
        if forecast_scaling_enabled:
            forecast_price_low, forecast_price_high = self._forecast_price_reference_bounds(
                low=low,
                high=high,
                value_name_to_index={str(name): idx for idx, name in enumerate(observation_names)},
            )
        else:
            forecast_price_low, forecast_price_high = 0.0, 1.0
        if value_name_index_pairs is None:
            value_name_index_pairs = [
                (str(name), index) for index, name in enumerate(observation_names)
            ]
        if raw_name_index_pairs is None:
            raw_name_index_pairs = value_name_index_pairs
        if value_name_to_index is not None:
            values_by_name = _ObservationValueLookup(observation, value_name_to_index)
        else:
            values_by_name = {
                name: self._safe_scalar(observation[index], 0.0)
                for name, index in value_name_index_pairs
            }

        encoded: List[float] = []
        encoded_names: List[str] = []
        emitted_time_of_day = False

        def append(name: str, value: float) -> None:
            if keep_names is not None and name not in keep_names:
                return
            if collect_names:
                encoded_names.append(name)
            encoded.append(float(value))

        for name, index in raw_name_index_pairs:
            value = self._safe_scalar(observation[index], 0.0)
            lo = self._safe_scalar(low[index], -1.0e6)
            hi = self._safe_scalar(high[index], 1.0e6)

            # These aliases are generated only for legacy RBC compatibility.
            # The profile keeps the simulator/entity EV observations instead.
            if name.startswith("electric_vehicle_"):
                continue
            if name in {"minute", "solar_generation"}:
                continue

            if name.startswith("district__"):
                feature = name.split("__", 1)[1]
                if feature == "topology_version":
                    continue

                if feature == "month":
                    sin_value, cos_value = self._cyclic_pair(value, period=12.0, offset=1.0)
                    append("district__month_sin", sin_value)
                    append("district__month_cos", cos_value)
                    continue

                if feature == "day_type":
                    sin_value, cos_value = self._cyclic_pair(value, period=7.0, offset=1.0)
                    append("district__day_type_sin", sin_value)
                    append("district__day_type_cos", cos_value)
                    append("district__is_weekend", 1.0 if int(round(value)) in {6, 7} else 0.0)
                    continue

                if feature in {"hour", "minutes", "seconds"}:
                    if not emitted_time_of_day:
                        time_sin, time_cos = self._time_of_day_pair(values_by_name)
                        append("district__time_of_day_sin", time_sin)
                        append("district__time_of_day_cos", time_cos)
                        emitted_time_of_day = True
                    continue

            if self._is_binary_feature(name):
                append(name, self._binary(value))
                continue

            if self._is_soc_feature(name):
                append(name, self._soc_fraction(value))
                if name.endswith("connected_ev_required_soc_departure"):
                    soc_name = self._replace_last_feature(name, "connected_ev_soc")
                    soc = self._soc_fraction(values_by_name.get(soc_name, value))
                    required = self._soc_fraction(value)
                    capacity_name = self._replace_last_feature(name, "connected_ev_battery_capacity_kwh")
                    energy_to_required_name = self._replace_last_feature(name, "energy_to_required_soc_kwh")
                    charge_power_name = self._replace_last_feature(name, "available_charge_power_kw")
                    if charge_power_name not in values_by_name:
                        charge_power_name = self._replace_last_feature(name, "max_charging_power_kw")
                    efficiency_name = self._replace_last_feature(name, "charger_efficiency_ratio")
                    append(self._replace_last_feature(name, "connected_ev_soc_deficit"), max(required - soc, 0.0))
                    append(self._replace_last_feature(name, "connected_ev_soc_surplus"), max(soc - required, 0.0))
                    append(
                        self._replace_last_feature(name, "connected_ev_soc_error_signed"),
                        float(np.clip(required - soc, -1.0, 1.0)),
                    )
                    append(
                        self._replace_last_feature(name, "max_charge_to_required_soc_action_normalized"),
                        self._ev_charge_to_required_action(
                            required_soc=value,
                            current_soc=values_by_name.get(soc_name, value),
                            capacity_kwh=values_by_name.get(capacity_name, 0.0),
                            energy_to_required_kwh=values_by_name.get(energy_to_required_name, 0.0),
                            charge_power_kw=values_by_name.get(charge_power_name, 0.0),
                            efficiency=values_by_name.get(efficiency_name, 1.0),
                        ),
                    )
                if name.endswith("incoming_ev_required_soc_departure"):
                    soc_name = self._replace_last_feature(name, "incoming_ev_estimated_soc_arrival")
                    soc = self._soc_fraction(values_by_name.get(soc_name, value))
                    required = self._soc_fraction(value)
                    append(self._replace_last_feature(name, "incoming_ev_soc_deficit"), max(required - soc, 0.0))
                    append(self._replace_last_feature(name, "incoming_ev_soc_surplus"), max(soc - required, 0.0))
                    append(
                        self._replace_last_feature(name, "incoming_ev_soc_error_signed"),
                        float(np.clip(required - soc, -1.0, 1.0)),
                    )
                continue

            if name.endswith("connected_ev_departure_time_step"):
                hours = self._steps_until_to_hours(value)
                append(self._replace_last_feature(name, "connected_ev_hours_until_departure"), self._hours_24(hours))
                append(self._replace_last_feature(name, "connected_ev_departure_available"), 1.0 if value >= 0.0 else 0.0)
                append(self._replace_last_feature(name, "connected_ev_departure_urgency_24h"), self._urgency_24(hours))
                continue

            if name.endswith("incoming_ev_estimated_arrival_time_step"):
                hours = self._steps_until_to_hours(value)
                append(self._replace_last_feature(name, "incoming_ev_hours_until_arrival"), self._hours_24(hours))
                append(self._replace_last_feature(name, "incoming_ev_arrival_available"), 1.0 if value >= 0.0 else 0.0)
                append(self._replace_last_feature(name, "incoming_ev_arrival_urgency_24h"), self._urgency_24(hours))
                continue

            if name.endswith("incoming_ev_departure_time_step"):
                hours = self._steps_until_to_hours(value)
                append(self._replace_last_feature(name, "incoming_ev_hours_until_departure_from_time_step"), self._hours_24(hours))
                append(self._replace_last_feature(name, "incoming_ev_departure_available"), 1.0 if value >= 0.0 else 0.0)
                append(self._replace_last_feature(name, "incoming_ev_departure_urgency_24h"), self._urgency_24(hours))
                continue

            if name.startswith("deferrable_appliance::") and name.endswith("_time_step"):
                available = 1.0 if value >= 0.0 else 0.0
                sin_value, cos_value = self._step_time_of_day_pair(value)
                base = self._remove_suffix(name, "_time_step")
                append(f"{base}_time_of_day_sin", sin_value)
                append(f"{base}_time_of_day_cos", cos_value)
                append(f"{base}_available", available)
                continue

            if "hours_until_" in name:
                append(f"{name}_24h", self._hours_24(value))
                continue

            if name.endswith("slack_steps") or name.endswith("cycle_duration_steps") or name.endswith("remaining_duration_steps"):
                append(f"{name}_day_ratio", self._steps_day_ratio(value))
                continue

            if name.endswith("remaining_energy_kwh"):
                cycle_energy = values_by_name.get(self._replace_last_feature(name, "cycle_energy_kwh"), 0.0)
                append(f"{name}_cycle_ratio", self._safe_ratio(value, cycle_energy, default=0.0))
                continue

            if name.endswith("current_step_energy_kwh"):
                cycle_energy = values_by_name.get(self._replace_last_feature(name, "cycle_energy_kwh"), 0.0)
                append(f"{name}_cycle_ratio", self._safe_ratio(value, cycle_energy, default=0.0))
                continue

            if name.endswith("cycle_peak_step_offset_ratio"):
                append(name, float(np.clip(value, -1.0, 1.0)))
                continue

            if name.endswith("_ratio") or name.endswith("priority"):
                append(name, 0.0 if value < 0.0 else float(np.clip(value, 0.0, 1.0)))
                continue

            if name.endswith("last_charged_kwh") or name.endswith("electricity_consumption_kwh") or name == "net_electricity_consumption":
                append(name, self._signed_by_bounds(value, lo, hi))
                continue

            if forecast_scaling_enabled and "forecast_price_" in name:
                append(name, self._minmax(value, forecast_price_low, forecast_price_high))
                continue

            if "headroom_kw" in name:
                append(name, self._headroom_ratio(name=name, value=value, low=lo, high=hi))
                continue

            if name.endswith("constraint_violation_kwh"):
                append(name, self._positive_by_high(value, hi, fallback=0.5))
                continue

            if name.endswith("_kwh_step"):
                append(
                    name,
                    self._step_energy_ratio(
                        name=name,
                        value=value,
                        low=lo,
                        high=hi,
                        values_by_name=values_by_name,
                    ),
                )
                continue

            if (
                name.endswith("energy_to_required_soc_kwh")
                or name.endswith("energy_to_full_kwh")
                or name.endswith("energy_available_kwh")
            ):
                append(
                    name,
                    self._energy_capacity_ratio(
                        name=name,
                        value=value,
                        high=hi,
                        values_by_name=values_by_name,
                    ),
                )
                continue

            if "battery_capacity_kwh" in name or name.endswith("capacity_kwh"):
                append(name, self._positive_by_high(value, hi, fallback=100.0))
                continue

            if (
                name.endswith("nominal_power_kw")
                or name.endswith("max_charging_power_kw")
                or name.endswith("max_discharging_power_kw")
            ):
                append(name, self._positive_by_high(value, hi, fallback=22.0))
                continue

            if forecast_scaling_enabled and "forecast_" in name and name.endswith("_kw"):
                append(
                    name,
                    self._forecast_power_ratio(
                        name=name,
                        value=value,
                        low=lo,
                        high=hi,
                        values_by_name=values_by_name,
                    ),
                )
                continue

            if name.endswith("_power_kw") or name.endswith("slack_kw"):
                append(
                    name,
                    self._power_ratio(
                        name=name,
                        value=value,
                        low=lo,
                        high=hi,
                        values_by_name=values_by_name,
                    ),
                )
                continue

            if "relative_humidity" in name:
                append(name, float(np.clip(value / 100.0, 0.0, 1.0)))
                continue

            if "solar_irradiance" in name:
                append(name, float(np.clip(value / 1000.0, 0.0, 1.0)))
                continue

            append(name, self._minmax(value, lo, hi))

        return np.asarray(encoded, dtype=np.float64), encoded_names

    def _candidate_raw_names_for_encoded_profile(
        self,
        observation_names: Sequence[str],
        encoded_name_set: set[str],
    ) -> set[str]:
        """Find raw names that can emit at least one kept encoded feature."""
        candidates: set[str] = set()
        for raw_name in observation_names:
            name = str(raw_name)
            possible_outputs = self._maddpg_v1_encoded_names([name])
            if any(output_name in encoded_name_set for output_name in possible_outputs):
                candidates.add(name)
        return candidates

    def _maddpg_v1_encoded_names(self, observation_names: Sequence[str]) -> List[str]:
        names: List[str] = []
        emitted_time_of_day = False

        def append(name: str) -> None:
            names.append(name)

        for raw_name in observation_names:
            name = str(raw_name)

            if name.startswith("electric_vehicle_"):
                continue
            if name in {"minute", "solar_generation"}:
                continue

            if name.startswith("district__"):
                feature = name.split("__", 1)[1]
                if feature == "topology_version":
                    continue

                if feature == "month":
                    append("district__month_sin")
                    append("district__month_cos")
                    continue
                if feature == "day_type":
                    append("district__day_type_sin")
                    append("district__day_type_cos")
                    append("district__is_weekend")
                    continue
                if feature in {"hour", "minutes", "seconds"}:
                    if not emitted_time_of_day:
                        append("district__time_of_day_sin")
                        append("district__time_of_day_cos")
                        emitted_time_of_day = True
                    continue

            if self._is_soc_feature(name):
                append(name)
                if name.endswith("connected_ev_required_soc_departure"):
                    append(self._replace_last_feature(name, "connected_ev_soc_deficit"))
                    append(self._replace_last_feature(name, "connected_ev_soc_surplus"))
                    append(self._replace_last_feature(name, "connected_ev_soc_error_signed"))
                    append(self._replace_last_feature(name, "max_charge_to_required_soc_action_normalized"))
                if name.endswith("incoming_ev_required_soc_departure"):
                    append(self._replace_last_feature(name, "incoming_ev_soc_deficit"))
                    append(self._replace_last_feature(name, "incoming_ev_soc_surplus"))
                    append(self._replace_last_feature(name, "incoming_ev_soc_error_signed"))
                continue

            if name.endswith("connected_ev_departure_time_step"):
                append(self._replace_last_feature(name, "connected_ev_hours_until_departure"))
                append(self._replace_last_feature(name, "connected_ev_departure_available"))
                append(self._replace_last_feature(name, "connected_ev_departure_urgency_24h"))
                continue

            if name.endswith("incoming_ev_estimated_arrival_time_step"):
                append(self._replace_last_feature(name, "incoming_ev_hours_until_arrival"))
                append(self._replace_last_feature(name, "incoming_ev_arrival_available"))
                append(self._replace_last_feature(name, "incoming_ev_arrival_urgency_24h"))
                continue

            if name.endswith("incoming_ev_departure_time_step"):
                append(self._replace_last_feature(name, "incoming_ev_hours_until_departure_from_time_step"))
                append(self._replace_last_feature(name, "incoming_ev_departure_available"))
                append(self._replace_last_feature(name, "incoming_ev_departure_urgency_24h"))
                continue

            if name.startswith("deferrable_appliance::") and name.endswith("_time_step"):
                base = self._remove_suffix(name, "_time_step")
                append(f"{base}_time_of_day_sin")
                append(f"{base}_time_of_day_cos")
                append(f"{base}_available")
                continue

            if "hours_until_" in name:
                append(f"{name}_24h")
                continue

            if name.endswith("slack_steps") or name.endswith("cycle_duration_steps") or name.endswith("remaining_duration_steps"):
                append(f"{name}_day_ratio")
                continue

            if name.endswith("remaining_energy_kwh") or name.endswith("current_step_energy_kwh"):
                append(f"{name}_cycle_ratio")
                continue

            append(name)

        return names

    @classmethod
    def _is_maddpg_profile_feature(cls, name: str, profile: str) -> bool:
        if profile == "maddpg_v2_compact":
            return cls._is_maddpg_v2_compact_feature(name)
        if profile == "maddpg_v3_operational":
            return cls._is_maddpg_v3_operational_feature(name, include_forecast_features=True)
        if profile == "maddpg_v4_operational":
            return cls._is_maddpg_v3_operational_feature(name, include_forecast_features=True)
        if profile == "maddpg_v3_realtime":
            return cls._is_maddpg_v3_operational_feature(name, include_forecast_features=False)
        if profile == "building_local_v1":
            return cls._is_building_local_v1_feature(name)
        if profile == "cc_level1":
            return cls._is_cc_level1_feature(name)
        if profile == "cc_level2":
            return cls._is_cc_level2_feature(name)
        return True

    @classmethod
    def _is_building_local_v1_feature(cls, name: str) -> bool:
        """Keep operational building state while enforcing a local boundary.

        Weather, calendar and tariff signals are public exogenous broadcasts
        and remain available.  Current and forecast community aggregates are
        excluded, while the building's own load/PV forecasts, device state and
        electrical headroom remain observable.
        """

        if "community" in name.casefold():
            return False
        return cls._is_maddpg_v3_operational_feature(
            name,
            include_forecast_features=True,
        )

    @classmethod
    def _is_maddpg_v2_compact_feature(cls, name: str) -> bool:
        """Keep the compact MADDPG observation set.

        v2 keeps decision-relevant local/global state and removes semantic
        duplicates introduced by dense entity bundles, especially power/energy
        pairs, legacy topology counters, and equivalent EV timing features.
        """

        feature = cls._feature_tail_from_encoded_name(name)

        if name.startswith("electric_vehicle_"):
            return False

        if name.startswith("district__"):
            return cls._is_maddpg_v2_compact_district_feature(feature)

        if feature in {
            "active_chargers_count",
            "active_storages_count",
            "active_pvs_count",
            "active_deferrable_appliances_count",
            "electricity_consumption_kwh",
            "electrical_storage_soc",
            "electrical_storage_soc_ratio",
            "net_electricity_consumption",
            "non_shiftable_load",
            "pv_power_kw",
            "bess_power_kw",
            "bess_energy_kwh_step",
        }:
            return False

        if cls._is_redundant_energy_step_feature(feature):
            return False

        if name.startswith("pv::"):
            return feature in {
                "generation_capacity_factor_ratio",
                "generation_power_kw",
                "installed_power_kw",
            }

        if name.startswith("storage::"):
            return feature in {
                "soc",
                "soc_min_ratio",
                "energy_available_kwh",
                "energy_to_full_kwh",
                "capacity_kwh",
                "degraded_capacity_kwh",
                "nominal_power_kw",
                "max_charge_power_kw",
                "max_discharge_power_kw",
                "min_charge_power_kw",
                "min_discharge_power_kw",
                "current_efficiency_ratio",
                "round_trip_efficiency_ratio",
                "one_way_efficiency_ratio",
                "phase_connection_L1",
                "phase_connection_L2",
                "phase_connection_L3",
            }

        if name.startswith("charger::"):
            return cls._is_maddpg_v2_compact_charger_feature(feature)

        if name.startswith("deferrable_appliance::"):
            return cls._is_maddpg_v2_compact_deferrable_feature(feature)

        return True

    @classmethod
    def _is_maddpg_v3_operational_feature(
        cls,
        name: str,
        *,
        include_forecast_features: bool,
    ) -> bool:
        """Keep a compact operational observation set.

        v3 keeps the v2 core plus simulator entity features that reduce
        guesswork for controllers: feasible action capacity, EV/deferrable
        deadline pressure, and last-action feedback. The realtime variant
        drops simulator-derived perfect forecasts while preserving current
        state, feasibility, and feedback features.
        """

        feature = cls._feature_tail_from_encoded_name(name)

        if name.startswith("electric_vehicle_"):
            return False

        if name.startswith("district__"):
            return cls._is_maddpg_v3_operational_district_feature(
                feature,
                include_forecast_features=include_forecast_features,
            )

        if name.startswith("storage::"):
            return cls._is_maddpg_v3_operational_storage_feature(feature)

        if name.startswith("charger::"):
            return cls._is_maddpg_v3_operational_charger_feature(feature)

        if name.startswith("deferrable_appliance::"):
            return cls._is_maddpg_v3_operational_deferrable_feature(feature)

        if feature.startswith("forecast_"):
            return include_forecast_features

        return cls._is_maddpg_v2_compact_feature(name)

    @classmethod
    def _is_maddpg_v3_operational_district_feature(
        cls,
        feature: str,
        *,
        include_forecast_features: bool,
    ) -> bool:
        if feature.startswith("forecast_"):
            return include_forecast_features

        if cls._is_maddpg_v2_compact_district_feature(feature):
            return True

        if "_energy_kwh_step" in feature:
            return False

        if feature.startswith("community_"):
            return (
                feature.endswith("_power_kw")
                or feature.endswith("_headroom_kw")
                or feature.endswith("_capacity_kw")
                or feature.endswith("_available_power_kw")
                or feature.endswith("_slack_kw")
                or feature.endswith("_ratio")
            )

        return False

    @classmethod
    def _is_maddpg_v3_operational_storage_feature(cls, feature: str) -> bool:
        if cls._is_maddpg_v2_compact_feature(f"storage::x::{feature}"):
            return True

        return feature in {
            "can_charge",
            "can_discharge",
            "available_charge_power_kw",
            "available_discharge_power_kw",
            "available_charge_action_normalized",
            "available_discharge_action_normalized",
            "charge_headroom_ratio",
            "discharge_available_ratio",
            "usable_soc_ratio",
            "last_requested_action_normalized",
            "last_limited_action_normalized",
            "last_requested_power_kw",
            "last_limited_power_kw",
            "last_applied_power_kw",
            "last_projection_error_kw",
            "applied_energy_prev_15m_kwh",
            "applied_power_mean_prev_15m_kw",
            "time_since_last_nonzero_action_hours",
            "time_since_last_nonzero_action_hours_24h",
            "clip_reason_availability",
            "clip_reason_soc_min",
            "clip_reason_soc_max",
            "clip_reason_soc_limit",
            "clip_reason_power_limit",
            "clip_reason_headroom",
            "clip_reason_building_headroom",
            "clip_reason_phase_headroom",
            "clip_reason_export_headroom",
            "clip_reason_outage",
            "clip_reason_offline",
        }

    @classmethod
    def _is_maddpg_v3_operational_charger_feature(cls, feature: str) -> bool:
        if cls._is_maddpg_v2_compact_charger_feature(feature):
            return True

        return feature in {
            "hours_until_departure_24h",
            "time_until_departure_ratio",
            "connected_ev_soc_surplus",
            "connected_ev_soc_error_signed",
            "max_charge_to_required_soc_action_normalized",
            "incoming_ev_soc_surplus",
            "incoming_ev_soc_error_signed",
            "can_charge",
            "can_discharge",
            "available_charge_power_kw",
            "available_discharge_power_kw",
            "available_charge_action_normalized",
            "available_discharge_action_normalized",
            "max_deliverable_energy_until_departure_kwh",
            "departure_energy_margin_kwh",
            "departure_feasibility_ratio",
            "min_required_action_normalized",
            "last_requested_action_normalized",
            "last_limited_action_normalized",
            "last_requested_power_kw",
            "last_limited_power_kw",
            "last_applied_power_kw",
            "last_projection_error_kw",
            "applied_energy_prev_15m_kwh",
            "applied_power_mean_prev_15m_kw",
            "time_since_last_nonzero_action_hours",
            "time_since_last_nonzero_action_hours_24h",
            "clip_reason_availability",
            "clip_reason_no_ev",
            "clip_reason_soc_min",
            "clip_reason_soc_max",
            "clip_reason_soc_limit",
            "clip_reason_power_limit",
            "clip_reason_headroom",
            "clip_reason_building_headroom",
            "clip_reason_phase_headroom",
            "clip_reason_export_headroom",
            "clip_reason_outage",
            "clip_reason_deferrable_window",
            "clip_reason_not_v2g",
        }

    @classmethod
    def _is_maddpg_v3_operational_deferrable_feature(cls, feature: str) -> bool:
        if cls._is_maddpg_v2_compact_deferrable_feature(feature):
            return True

        return feature in {
            "must_start_now",
            "remaining_duration_hours",
            "cycle_remaining_fraction_ratio",
            "hours_until_earliest_start_24h",
            "start_window_width_hours",
            "start_power_kw",
            "start_energy_kwh_step",
            "last_start_requested",
            "last_start_applied",
            "start_blocked",
            "clip_reason_availability",
            "clip_reason_power_limit",
            "clip_reason_soc_limit",
            "clip_reason_building_headroom",
            "clip_reason_phase_headroom",
            "clip_reason_export_headroom",
            "clip_reason_outage",
            "clip_reason_deferrable_window",
            "clip_reason_not_pending",
            "clip_reason_already_running",
            "clip_reason_too_early",
            "clip_reason_too_late",
            "clip_reason_infeasible",
        }

    @classmethod
    def _is_cc_level1_feature(cls, name: str) -> bool:
        """Keep features relevant for community coordinator level 1.

        CC Level 1 focuses on minimal community-level aggregations and
        coordination signals: time, pricing, carbon, and community power/energy.
        """
        feature = cls._feature_tail_from_encoded_name(name)

        # Filter out legacy EV aliases
        if name.startswith("electric_vehicle_"):
            return False

        # Only keep specific district-level features
        if name.startswith("district__"):
            return cls._is_cc_level1_district_feature(feature)

        # Filter out all other features (building-level, entity-specific, etc.)
        return False

    @classmethod
    def _is_cc_level1_district_feature(cls, feature: str) -> bool:
        """District-level features for community coordinator level 1.
        
        Minimal set: encoded time (cyclic), pricing, carbon, community power aggregations.
        Pre-encodes temporal features so agent receives cyclic transformations.
        """
        # Keep encoded temporal features (NOT raw month/day_type/hour)
        if feature in {
            "month_sin",
            "month_cos",
            "day_type_sin",
            "day_type_cos",
            "is_weekend",
            "time_of_day_sin",
            "time_of_day_cos",
        }:
            return True

        # Keep pricing signals
        if feature in {
            "electricity_pricing",
            "electricity_pricing_predicted_1",
            "electricity_pricing_predicted_2",
            "electricity_pricing_predicted_3",
        }:
            return True

        # Keep carbon intensity
        if feature == "carbon_intensity":
            return True

        # Keep specific community power aggregations (NOT energy _kwh_step)
        if feature in {
            "community_net_power_kw",
            "community_import_power_kw",
            "community_export_power_kw",
            "community_pv_power_kw",
            "community_building_headroom_kw",
        }:
            return True

        # Filter out everything else (including _energy_kwh_step variants)
        return False

    @classmethod
    def _is_cc_level2_feature(cls, name: str) -> bool:
        """Features for community coordinator level 2 (per-building price signals).

        6 per-building features:
          - storage::soc                           battery SoC [0, 1]
          - pv::generation_power_kw                local PV output [0, 1]
          - net_power_kw                           net consumption [-1, 1] (signed)
          - charger::*::connected_state            EV connected {0, 1}
          - charger::*::connected_ev_soc_deficit   max(required-soc, 0) [0, 1]
          - charger::*::connected_ev_departure_urgency_24h  1-hours/24 [0, 1]

        District features include the cc_level1 contract plus the causal
        one-step and three-step community-net history used for ramp control.
        Buildings without chargers receive 0.0 for EV features.
        """
        feature = cls._feature_tail_from_encoded_name(name)

        # Exclude legacy RBC charger aliases (electric_vehicle_* prefix).
        if name.startswith("electric_vehicle_"):
            return False

        if name.startswith("district__"):
            if feature in {
                "community_net_prev_1_kwh_step",
                "community_net_prev_3_mean_kwh_step",
            }:
                return True
            return cls._is_cc_level1_district_feature(feature)

        if name.startswith("storage::"):
            return feature == "soc"

        if name.startswith("pv::"):
            return feature == "generation_power_kw"

        if feature == "net_power_kw":
            return True

        if name.startswith("charger::"):
            return feature in {
                "connected_state",
                "connected_ev_soc_deficit",
                "connected_ev_departure_urgency_24h",
            }

        return False

    @staticmethod
    def _feature_tail_from_encoded_name(name: str) -> str:
        if "::" in name:
            return name.split("::")[-1]
        if name.startswith("district__"):
            return name.split("__", 1)[1]
        return name

    @staticmethod
    def _is_redundant_energy_step_feature(feature: str) -> bool:
        return (
            feature.endswith("_energy_kwh_step")
            or "_energy_prev_" in feature
            or feature.endswith("_energy_prev_1_kwh_step")
            or feature.endswith("_energy_prev_3_mean_kwh_step")
            or feature.endswith("current_step_energy_kwh_cycle_ratio")
        )

    @staticmethod
    def _is_maddpg_v2_compact_district_feature(feature: str) -> bool:
        if feature in {
            "active_buildings_count",
            "active_chargers_count",
            "active_evs_count",
            "outdoor_relative_humidity",
            "outdoor_relative_humidity_predicted_1",
            "outdoor_relative_humidity_predicted_2",
            "outdoor_relative_humidity_predicted_3",
        }:
            return False

        if "_energy_kwh_step" in feature or "_prev_" in feature:
            return False

        return feature in {
            "month_sin",
            "month_cos",
            "day_type_sin",
            "day_type_cos",
            "is_weekend",
            "time_of_day_sin",
            "time_of_day_cos",
            "carbon_intensity",
            "electricity_pricing",
            "electricity_pricing_predicted_1",
            "electricity_pricing_predicted_2",
            "electricity_pricing_predicted_3",
            "outdoor_dry_bulb_temperature",
            "outdoor_dry_bulb_temperature_predicted_1",
            "outdoor_dry_bulb_temperature_predicted_2",
            "outdoor_dry_bulb_temperature_predicted_3",
            "diffuse_solar_irradiance",
            "diffuse_solar_irradiance_predicted_1",
            "diffuse_solar_irradiance_predicted_2",
            "diffuse_solar_irradiance_predicted_3",
            "direct_solar_irradiance",
            "direct_solar_irradiance_predicted_1",
            "direct_solar_irradiance_predicted_2",
            "direct_solar_irradiance_predicted_3",
            "community_net_power_kw",
            "community_import_power_kw",
            "community_export_power_kw",
            "community_pv_power_kw",
            "community_ev_power_kw",
            "community_bess_power_kw",
            "community_building_headroom_kw",
            "community_building_export_headroom_kw",
            "community_phase_headroom_kw",
            "community_phase_export_headroom_kw",
        }

    @staticmethod
    def _is_maddpg_v2_compact_charger_feature(feature: str) -> bool:
        if feature in {
            "last_charged_kwh",
            "commanded_power_kw",
            "applied_energy_kwh_step",
            "avg_power_to_departure_kw",
            "time_until_departure_ratio",
            "hours_until_departure_24h",
            "incoming_ev_time_until_departure_ratio",
            "incoming_ev_hours_until_departure_24h",
            "connected_ev_hours_until_departure",
            "incoming_ev_hours_until_arrival",
            "incoming_ev_hours_until_departure_from_time_step",
            "connected_ev::soc_ratio",
            "connected_ev::soc_max_ratio",
            "connected_ev::soc_min_ratio",
            "connected_ev::depth_of_discharge_ratio",
            "connected_ev::energy_available_kwh",
            "connected_ev::energy_to_full_kwh",
            "incoming_ev::soc_ratio",
            "incoming_ev::soc_max_ratio",
            "incoming_ev::soc_min_ratio",
            "incoming_ev::depth_of_discharge_ratio",
            "incoming_ev::energy_available_kwh",
            "incoming_ev::energy_to_full_kwh",
        }:
            return False

        return feature in {
            "connected_state",
            "incoming_state",
            "applied_power_kw",
            "charging_slack_kw",
            "charging_priority_ratio",
            "required_average_power_kw",
            "energy_to_required_soc_kwh",
            "connected_ev_soc",
            "connected_ev_required_soc_departure",
            "connected_ev_soc_deficit",
            "connected_ev_departure_available",
            "connected_ev_departure_urgency_24h",
            "connected_ev_battery_capacity_kwh",
            "connected_ev::soc",
            "connected_ev::battery_capacity_kwh",
            "incoming_ev_estimated_soc_arrival",
            "incoming_ev_required_soc_departure",
            "incoming_ev_soc_deficit",
            "incoming_ev_arrival_available",
            "incoming_ev_arrival_urgency_24h",
            "incoming_ev_departure_available",
            "incoming_ev_departure_urgency_24h",
            "incoming_ev::soc",
            "incoming_ev::battery_capacity_kwh",
            "max_charging_power_kw",
            "max_discharging_power_kw",
            "min_charging_power_kw",
            "min_discharging_power_kw",
            "charger_efficiency_ratio",
            "charge_efficiency_at_max_ratio",
            "discharge_efficiency_at_max_ratio",
            "phase_connection_L1",
            "phase_connection_L2",
            "phase_connection_L3",
        }

    @staticmethod
    def _is_maddpg_v2_compact_deferrable_feature(feature: str) -> bool:
        if feature in {
            "earliest_start_time_of_day_sin",
            "earliest_start_time_of_day_cos",
            "earliest_start_available",
            "latest_start_time_of_day_sin",
            "latest_start_time_of_day_cos",
            "latest_start_available",
            "deadline_time_of_day_sin",
            "deadline_time_of_day_cos",
            "deadline_available",
            "slack_steps_day_ratio",
            "cycle_energy_kwh",
            "current_step_energy_kwh_cycle_ratio",
        }:
            return False

        return feature in {
            "pending",
            "running",
            "can_start",
            "must_run",
            "deadline_missed",
            "priority",
            "urgency_ratio",
            "slack_ratio",
            "hours_until_deadline_24h",
            "hours_until_latest_start_24h",
            "remaining_duration_steps_day_ratio",
            "remaining_energy_kwh_cycle_ratio",
            "remaining_average_power_kw",
            "current_step_power_kw",
            "cycle_duration_steps_day_ratio",
            "cycle_average_power_kw",
            "cycle_peak_power_kw",
            "cycle_load_factor_ratio",
            "cycle_peak_step_offset_ratio",
        }

    @staticmethod
    def _replace_last_feature(name: str, replacement: str) -> str:
        if "::" in name:
            parts = name.split("::")
            parts[-1] = replacement
            return "::".join(parts)

        prefixes = (
            "connected_electric_vehicle_at_charger_",
            "incoming_electric_vehicle_at_charger_",
            "electric_vehicle_",
        )
        for prefix in prefixes:
            if name.startswith(prefix):
                return f"{prefix}{replacement}"
        return replacement

    @staticmethod
    def _cyclic_pair(value: float, *, period: float, offset: float = 0.0) -> Tuple[float, float]:
        angle = 2.0 * np.pi * ((float(value) - offset) % period) / period
        return float(np.sin(angle)), float(np.cos(angle))

    def _time_of_day_pair(self, values_by_name: Mapping[str, float]) -> Tuple[float, float]:
        hour = self._safe_scalar(values_by_name.get("district__hour", 0.0), 0.0)
        minute = self._safe_scalar(values_by_name.get("district__minutes", 0.0), 0.0)
        second = self._safe_scalar(values_by_name.get("district__seconds", 0.0), 0.0)
        seconds_of_day = (hour % 24.0) * 3600.0 + minute * 60.0 + second
        return self._cyclic_pair(seconds_of_day, period=86400.0)

    def _step_time_of_day_pair(self, value: float) -> Tuple[float, float]:
        if value < 0.0:
            return 0.0, 0.0
        step_of_day = value % self.steps_per_day
        return self._cyclic_pair(step_of_day, period=self.steps_per_day)

    def _steps_until_to_hours(self, value: float) -> float:
        if value < 0.0:
            return 24.0
        return value * self.seconds_per_time_step / 3600.0

    @staticmethod
    def _hours_24(value: float) -> float:
        return float(np.clip(value, 0.0, 24.0) / 24.0)

    @staticmethod
    def _urgency_24(value: float) -> float:
        return float(1.0 - np.clip(value, 0.0, 24.0) / 24.0)

    def _steps_day_ratio(self, value: float) -> float:
        if value < 0.0:
            return 0.0
        return float(np.clip(value / self.steps_per_day, 0.0, 1.0))

    @staticmethod
    def _binary(value: float) -> float:
        return 1.0 if value > 0.5 else 0.0

    @staticmethod
    def _is_binary_feature(name: str) -> bool:
        binary_tokens = (
            "connected_state",
            "incoming_state",
            "pending",
            "running",
            "can_start",
            "can_charge",
            "can_discharge",
            "deadline_missed",
            "must_run",
            "must_start_now",
            "start_blocked",
            "last_start_requested",
            "last_start_applied",
            "is_flexible",
        )
        if any(token in name for token in binary_tokens):
            return True
        if "clip_reason_" in name:
            return True
        if name.endswith("_available"):
            return True
        return "one_hot" in name or name.endswith("_L1") or name.endswith("_L2") or name.endswith("_L3")

    @staticmethod
    def _is_soc_feature(name: str) -> bool:
        soc_tokens = (
            "connected_ev_soc",
            "connected_ev_required_soc_departure",
            "incoming_ev_estimated_soc_arrival",
            "incoming_ev_required_soc_departure",
            "::soc",
            "electric_vehicle_soc",
            "electric_vehicle_required_soc_departure",
        )
        return any(token in name for token in soc_tokens)

    @staticmethod
    def _soc_fraction(value: float) -> float:
        if value < 0.0:
            return 0.0
        if value > 1.5:
            value /= 100.0
        return float(np.clip(value, 0.0, 1.0))

    @staticmethod
    def _safe_ratio(numerator: float, denominator: float, *, default: float = 0.0) -> float:
        if denominator <= 0.0:
            return float(default)
        return float(np.clip(numerator / denominator, 0.0, 1.0))

    @staticmethod
    def _minmax(value: float, low: float, high: float) -> float:
        denominator = high - low
        if not np.isfinite(low) or not np.isfinite(high) or not np.isfinite(denominator) or denominator <= 0.0:
            return 0.0
        return float(np.clip((value - low) / denominator, 0.0, 1.0))

    @staticmethod
    def _positive_by_high(value: float, high: float, *, fallback: float) -> float:
        scale = high if np.isfinite(high) and 0.0 < high < 1.0e5 else fallback
        return float(np.clip(value / scale, 0.0, 1.0))

    @staticmethod
    def _reasonable_bound_scale(low: float, high: float, *, signed: bool, max_abs: float) -> Optional[float]:
        if not np.isfinite(low) or not np.isfinite(high):
            return None
        if max(abs(low), abs(high)) >= max_abs:
            return None
        if signed:
            scale = max(abs(low), abs(high), 1.0)
        else:
            scale = max(high, 1.0)
        return float(scale) if scale > 0.0 else None

    @staticmethod
    def _forecast_price_reference_bounds(
        *,
        low: np.ndarray,
        high: np.ndarray,
        value_name_to_index: Mapping[str, int],
    ) -> Tuple[float, float]:
        """Use a real tariff feature to scale derived price forecasts.

        Derived forecast columns deliberately expose permissive simulator
        bounds (typically ``[-1e6, 1e6]``).  Generic min-max encoding therefore
        collapses every realistic price to approximately 0.5.  The legacy
        predicted/current tariff features carry dataset-calibrated bounds and
        define the same physical unit, so they are a stable scaling reference.
        """

        reference_names = (
            "district__electricity_pricing_predicted_1",
            "district__electricity_pricing",
        )
        for reference_name in reference_names:
            index = value_name_to_index.get(reference_name)
            if index is None or index >= len(low) or index >= len(high):
                continue
            lo = float(low[index])
            hi = float(high[index])
            denominator = hi - lo
            if (
                np.isfinite(lo)
                and np.isfinite(hi)
                and np.isfinite(denominator)
                and denominator > 0.0
                and max(abs(lo), abs(hi)) < 1.0e4
            ):
                return lo, hi
        return 0.0, 1.0

    @staticmethod
    def _is_signed_power_name(name: str) -> bool:
        signed_tokens = (
            "net_power_kw",
            "bess_power_kw",
            "storage_power_kw",
            "commanded_power_kw",
            "applied_power_kw",
            "slack_kw",
        )
        return any(token in name for token in signed_tokens)

    @staticmethod
    def _is_signed_step_energy_name(name: str) -> bool:
        signed_tokens = (
            "net_energy",
            "bess_energy",
            "storage_energy",
            "applied_energy",
        )
        return any(token in name for token in signed_tokens)

    def _power_scale(
        self,
        *,
        name: str,
        low: float,
        high: float,
        values_by_name: Mapping[str, float],
        signed: bool,
    ) -> float:
        bounded = self._reasonable_bound_scale(low, high, signed=signed, max_abs=1.0e4)
        if bounded is not None:
            return bounded

        if name.startswith("district__community_"):
            active_buildings = self._safe_scalar(
                values_by_name.get("district__active_buildings_count", 0.0),
                0.0,
            )
            return max(active_buildings, 1.0) * 25.0

        if name.startswith("charger::"):
            max_charge = self._safe_scalar(
                values_by_name.get(self._replace_last_feature(name, "max_charging_power_kw"), 0.0),
                0.0,
            )
            max_discharge = self._safe_scalar(
                values_by_name.get(self._replace_last_feature(name, "max_discharging_power_kw"), 0.0),
                0.0,
            )
            return max(max_charge, max_discharge, 22.0)

        if name.startswith("storage::"):
            nominal = self._safe_scalar(
                values_by_name.get(self._replace_last_feature(name, "nominal_power_kw"), 0.0),
                0.0,
            )
            max_charge = self._safe_scalar(
                values_by_name.get(self._replace_last_feature(name, "max_charge_power_kw"), 0.0),
                0.0,
            )
            max_discharge = self._safe_scalar(
                values_by_name.get(self._replace_last_feature(name, "max_discharge_power_kw"), 0.0),
                0.0,
            )
            return max(nominal, max_charge, max_discharge, 5.0)

        if name.startswith("pv::"):
            installed = self._safe_scalar(
                values_by_name.get(self._replace_last_feature(name, "installed_power_kw"), 0.0),
                0.0,
            )
            return max(installed, 1.0)

        return 25.0

    def _power_ratio(
        self,
        *,
        name: str,
        value: float,
        low: float,
        high: float,
        values_by_name: Mapping[str, float],
    ) -> float:
        signed = self._is_signed_power_name(name)
        scale = self._power_scale(
            name=name,
            low=low,
            high=high,
            values_by_name=values_by_name,
            signed=signed,
        )
        if signed:
            return float(np.clip(value / scale, -1.0, 1.0))
        return float(np.clip(value / scale, 0.0, 1.0))

    def _forecast_power_ratio(
        self,
        *,
        name: str,
        value: float,
        low: float,
        high: float,
        values_by_name: Mapping[str, float],
    ) -> float:
        """Encode derived kW forecasts without changing legacy V3 profiles."""

        signed = "forecast_net_" in name or "forecast_community_net_" in name
        bounded = self._reasonable_bound_scale(low, high, signed=signed, max_abs=1.0e4)
        if bounded is not None:
            scale = bounded
        elif "forecast_community_" in name:
            active_buildings = self._safe_scalar(
                values_by_name.get("district__active_buildings_count", 0.0),
                0.0,
            )
            scale = max(active_buildings, 1.0) * 25.0
        else:
            scale = 25.0

        if signed:
            return float(np.clip(value / scale, -1.0, 1.0))
        return float(np.clip(value / scale, 0.0, 1.0))

    def _step_energy_ratio(
        self,
        *,
        name: str,
        value: float,
        low: float,
        high: float,
        values_by_name: Mapping[str, float],
    ) -> float:
        signed = self._is_signed_step_energy_name(name)
        bounded = self._reasonable_bound_scale(low, high, signed=signed, max_abs=1.0e4)
        if bounded is not None:
            scale = bounded
        else:
            power_scale = self._power_scale(
                name=name,
                low=low,
                high=high,
                values_by_name=values_by_name,
                signed=signed,
            )
            scale = max(power_scale * self.seconds_per_time_step / 3600.0, 1.0e-6)

        if signed:
            return float(np.clip(value / scale, -1.0, 1.0))
        return float(np.clip(value / scale, 0.0, 1.0))

    def _energy_capacity_ratio(
        self,
        *,
        name: str,
        value: float,
        high: float,
        values_by_name: Mapping[str, float],
    ) -> float:
        capacity_candidates = (
            self._replace_last_feature(name, "battery_capacity_kwh"),
            self._replace_last_feature(name, "connected_ev_battery_capacity_kwh"),
            self._replace_last_feature(name, "capacity_kwh"),
        )
        for candidate in capacity_candidates:
            capacity = self._safe_scalar(values_by_name.get(candidate, 0.0), 0.0)
            if capacity > 0.0:
                return float(np.clip(value / capacity, 0.0, 1.0))

        return self._positive_by_high(value, high, fallback=100.0)

    def _ev_charge_to_required_action(
        self,
        *,
        required_soc: float,
        current_soc: float,
        capacity_kwh: float,
        energy_to_required_kwh: float,
        charge_power_kw: float,
        efficiency: float,
    ) -> float:
        required = self._soc_fraction(required_soc)
        current = self._soc_fraction(current_soc)
        deficit_fraction = max(required - current, 0.0)
        if deficit_fraction <= 0.0:
            return 0.0

        capacity = self._safe_scalar(capacity_kwh, 0.0)
        energy = self._safe_scalar(energy_to_required_kwh, 0.0)
        if energy <= 0.0 and capacity > 0.0:
            energy = deficit_fraction * capacity
        if energy <= 0.0:
            return float(np.clip(deficit_fraction, 0.0, 1.0))

        power = self._safe_scalar(charge_power_kw, 0.0)
        eff = self._safe_scalar(efficiency, 1.0)
        if eff <= 0.0:
            eff = 1.0
        deliverable_this_step = power * eff * self.seconds_per_time_step / 3600.0
        if deliverable_this_step <= 1.0e-6:
            return float(np.clip(deficit_fraction, 0.0, 1.0))

        return float(np.clip(energy / deliverable_this_step, 0.0, 1.0))

    @staticmethod
    def _signed_by_bounds(value: float, low: float, high: float) -> float:
        finite_bounds = np.isfinite(low) and np.isfinite(high) and max(abs(low), abs(high)) < 1.0e5
        scale = max(abs(low), abs(high), 1.0) if finite_bounds else max(abs(value), 1.0)
        return float(np.clip(value / scale, -1.0, 1.0))

    @staticmethod
    def _headroom_ratio(*, name: str, value: float, low: float, high: float) -> float:
        finite_bounds = np.isfinite(low) and np.isfinite(high) and max(abs(low), abs(high)) < 1.0e5
        if finite_bounds:
            scale = max(abs(low), abs(high), 1.0)
        elif "phase_" in name:
            scale = 25.0
        else:
            scale = 100.0
        return float(np.clip(value / scale, -1.0, 1.0))

    @staticmethod
    def _charger_rows_by_building(charger_ids: Sequence[str]) -> Dict[str, List[int]]:
        mapping: Dict[str, List[int]] = {}
        for row, charger_id in enumerate(charger_ids):
            if not isinstance(charger_id, str) or "/" not in charger_id:
                continue
            building_name = charger_id.split("/", 1)[0]
            mapping.setdefault(building_name, []).append(row)
        return mapping

    @staticmethod
    def _entity_rows_by_building(entity_ids: Sequence[str]) -> Dict[str, List[int]]:
        mapping: Dict[str, List[int]] = {}
        for row, entity_id in enumerate(entity_ids):
            if not isinstance(entity_id, str) or "/" not in entity_id:
                continue
            building_name = entity_id.split("/", 1)[0]
            mapping.setdefault(building_name, []).append(row)
        return mapping

    def _match_charger_row(
        self,
        *,
        building_name: str,
        candidate: str,
        allowed_rows: Sequence[int],
    ) -> Optional[int]:
        raw = str(candidate or "").strip()
        if not raw:
            return None

        normalized = raw
        if normalized.startswith("charger::"):
            normalized = normalized[len("charger::") :]

        candidates: List[str] = [normalized]
        if "/" not in normalized:
            candidates.insert(0, f"{building_name}/{normalized}")
        elif normalized.startswith(f"{building_name}/"):
            suffix = normalized[len(building_name) + 1 :]
            if suffix:
                candidates.append(suffix)

        allowed = set(int(row) for row in allowed_rows)
        row_by_id = self._charger_action_row_by_id or self._charger_row_by_id
        for charger_id in candidates:
            row = row_by_id.get(charger_id)
            if row is None:
                continue
            if allowed and row not in allowed:
                continue
            return int(row)

        return None

    def _resolve_charger_action_target(
        self,
        *,
        action_name: str,
        building_name: str,
        building_charger_rows: Sequence[int],
    ) -> Tuple[Optional[int], Optional[str]]:
        action = str(action_name or "").strip()
        if not action or not self._charger_action_features:
            return None, None

        if action in self._charger_action_col_by_name:
            if len(building_charger_rows) == 1:
                return int(building_charger_rows[0]), action
            return None, None

        for feature in self._charger_action_features:
            prefix = f"{feature}_"
            if action.startswith(prefix):
                row = self._match_charger_row(
                    building_name=building_name,
                    candidate=action[len(prefix) :],
                    allowed_rows=building_charger_rows,
                )
                if row is not None:
                    return row, feature

            suffix_token = f"::{feature}"
            if action.endswith(suffix_token):
                charger_ref = action[: -len(suffix_token)]
                if charger_ref.startswith("charger::"):
                    charger_ref = charger_ref[len("charger::") :]

                row = self._match_charger_row(
                    building_name=building_name,
                    candidate=charger_ref,
                    allowed_rows=building_charger_rows,
                )
                if row is not None:
                    return row, feature

        if len(building_charger_rows) == 1:
            for feature in self._charger_action_features:
                if feature in action:
                    return int(building_charger_rows[0]), feature

        return None, None

    def _match_deferrable_row(
        self,
        *,
        building_name: str,
        candidate: str,
        allowed_rows: Sequence[int],
    ) -> Optional[int]:
        raw = str(candidate or "").strip()
        if not raw:
            return None

        normalized = raw
        for prefix in ("deferrable_appliance::", "deferrable_appliance_"):
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]

        candidates: List[str] = [normalized]
        if "/" not in normalized:
            candidates.insert(0, f"{building_name}/{normalized}")
        elif normalized.startswith(f"{building_name}/"):
            suffix = normalized[len(building_name) + 1 :]
            if suffix:
                candidates.append(suffix)

        allowed = set(int(row) for row in allowed_rows)
        row_by_id = self._deferrable_action_row_by_id or self._deferrable_row_by_id
        for appliance_id in candidates:
            row = row_by_id.get(appliance_id)
            if row is None:
                continue
            if allowed and row not in allowed:
                continue
            return int(row)

        return None

    def _resolve_deferrable_action_target(
        self,
        *,
        action_name: str,
        building_name: str,
        building_deferrable_rows: Sequence[int],
    ) -> Tuple[Optional[int], Optional[str]]:
        action = str(action_name or "").strip()
        if not action or not self._deferrable_action_features:
            return None, None

        if action in self._deferrable_action_col_by_name:
            if len(building_deferrable_rows) == 1:
                return int(building_deferrable_rows[0]), action
            return None, None

        for feature in self._deferrable_action_features:
            prefix = f"{feature}_"
            if action.startswith(prefix):
                row = self._match_deferrable_row(
                    building_name=building_name,
                    candidate=action[len(prefix) :],
                    allowed_rows=building_deferrable_rows,
                )
                if row is not None:
                    return row, feature

            namespace_prefix = "deferrable_appliance_"
            if action.startswith(namespace_prefix):
                row = self._match_deferrable_row(
                    building_name=building_name,
                    candidate=action[len(namespace_prefix) :],
                    allowed_rows=building_deferrable_rows,
                )
                if row is not None:
                    return row, feature

            suffix_token = f"::{feature}"
            if action.endswith(suffix_token):
                appliance_ref = action[: -len(suffix_token)]
                if appliance_ref.startswith("deferrable_appliance::"):
                    appliance_ref = appliance_ref[len("deferrable_appliance::") :]

                row = self._match_deferrable_row(
                    building_name=building_name,
                    candidate=appliance_ref,
                    allowed_rows=building_deferrable_rows,
                )
                if row is not None:
                    return row, feature

        if len(building_deferrable_rows) == 1:
            for feature in self._deferrable_action_features:
                if feature in action or "deferrable_appliance" in action:
                    return int(building_deferrable_rows[0]), feature

        return None, None

    def _entity_action_cache_key(self, action_names: Sequence[Sequence[str]]) -> Tuple[Any, ...]:
        return (
            tuple(self._building_action_ids),
            tuple(self._charger_action_ids),
            tuple(self._deferrable_action_ids),
            tuple(self._building_action_features),
            tuple(self._charger_action_features),
            tuple(self._deferrable_action_features),
            tuple(tuple(str(name) for name in names) for names in action_names),
        )

    def _build_entity_action_routes(
        self,
        action_names: Sequence[Sequence[str]],
    ) -> List[List[Tuple[int, str, int, int]]]:
        charger_rows_by_building = self._charger_rows_by_building(self._charger_action_ids)
        deferrable_rows_by_building = self._entity_rows_by_building(self._deferrable_action_ids)

        routes_by_building: List[List[Tuple[int, str, int, int]]] = []
        for building_index, names in enumerate(action_names):
            building_routes: List[Tuple[int, str, int, int]] = []
            if building_index >= len(self._building_action_ids):
                routes_by_building.append(building_routes)
                continue

            building_name = self._building_action_ids[building_index]
            building_charger_rows = charger_rows_by_building.get(building_name, [])
            building_deferrable_rows = deferrable_rows_by_building.get(building_name, [])

            for position, action_name in enumerate(names):
                action_name_text = str(action_name)
                if action_name_text in self._building_action_col_by_name:
                    col = self._building_action_col_by_name[action_name_text]
                    building_routes.append((position, "building", building_index, col))
                    continue

                charger_row, charger_feature = self._resolve_charger_action_target(
                    action_name=action_name_text,
                    building_name=building_name,
                    building_charger_rows=building_charger_rows,
                )
                if charger_row is None or charger_feature is None:
                    continue
                charger_col = self._charger_action_col_by_name.get(charger_feature)
                if charger_col is not None:
                    building_routes.append((position, "charger", charger_row, charger_col))

            for position, action_name in enumerate(names):
                deferrable_row, deferrable_feature = self._resolve_deferrable_action_target(
                    action_name=str(action_name),
                    building_name=building_name,
                    building_deferrable_rows=building_deferrable_rows,
                )
                if deferrable_row is None or deferrable_feature is None:
                    continue
                deferrable_col = self._deferrable_action_col_by_name.get(deferrable_feature)
                if deferrable_col is not None:
                    building_routes.append((position, "deferrable_appliance", deferrable_row, deferrable_col))

            routes_by_building.append(building_routes)

        return routes_by_building

    def to_entity_actions(
        self,
        actions: Sequence[Sequence[float]],
        action_names: Sequence[Sequence[str]],
    ) -> Mapping[str, Any]:
        if not self._building_action_ids and hasattr(self.env, "entity_specs"):
            action_specs = self.env.entity_specs.get("actions", {})
            self._building_action_features = list(action_specs.get("building", {}).get("features", []))
            self._charger_action_features = list(action_specs.get("charger", {}).get("features", []))
            self._deferrable_action_features = list(
                action_specs.get("deferrable_appliance", {}).get("features", [])
            )
            self._building_action_ids = list(action_specs.get("building", {}).get("ids", []))
            self._charger_action_ids = list(action_specs.get("charger", {}).get("ids", []))
            self._deferrable_action_ids = list(action_specs.get("deferrable_appliance", {}).get("ids", []))
            self._building_action_col_by_name = {
                name: idx for idx, name in enumerate(self._building_action_features)
            }
            self._charger_action_col_by_name = {
                name: idx for idx, name in enumerate(self._charger_action_features)
            }
            self._deferrable_action_col_by_name = {
                name: idx for idx, name in enumerate(self._deferrable_action_features)
            }
            self._charger_action_row_by_id = {
                entity_id: row for row, entity_id in enumerate(self._charger_action_ids)
            }
            self._deferrable_action_row_by_id = {
                entity_id: row for row, entity_id in enumerate(self._deferrable_action_ids)
            }

        building_table = np.zeros(
            (len(self._building_action_ids), len(self._building_action_features)),
            dtype=np.float64,
        )
        charger_table = np.zeros(
            (len(self._charger_action_ids), len(self._charger_action_features)),
            dtype=np.float64,
        )
        deferrable_table = np.zeros(
            (len(self._deferrable_action_ids), len(self._deferrable_action_features)),
            dtype=np.float64,
        )

        cache_key = self._entity_action_cache_key(action_names)
        if self._entity_action_layout_cache_key != cache_key:
            self._entity_action_routes = self._build_entity_action_routes(action_names)
            self._entity_action_layout_cache_key = cache_key

        for building_index, building_actions in enumerate(actions):
            if building_index >= len(self._entity_action_routes):
                continue

            if (
                self.batch_entity_transfer
                and type(building_actions) is list
                and all(type(v) is float and math.isfinite(v) for v in building_actions)
            ):
                # The wrapper already produced finite Python floats after clipping.
                action_values = building_actions
            else:
                action_values = np.asarray(building_actions, dtype=np.float64).reshape(-1)
                if action_values.size > 0:
                    action_values = np.nan_to_num(action_values, nan=0.0, posinf=0.0, neginf=0.0)

            for position, table_name, row, col in self._entity_action_routes[building_index]:
                value = float(action_values[position]) if position < len(action_values) else 0.0
                if table_name == "building":
                    building_table[row, col] = value
                elif table_name == "charger":
                    charger_table[row, col] = value
                elif table_name == "deferrable_appliance":
                    deferrable_table[row, col] = value

        return {
            "tables": {
                "building": building_table,
                "charger": charger_table,
                "deferrable_appliance": deferrable_table,
            }
        }
