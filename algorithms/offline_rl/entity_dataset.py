"""Dataset loader for the entity-interface offline-RL dataset.

Each call to ``EntityOfflineDataset`` loads all parquet files from a directory,
filters rows to a single agent group (identified by ``obs_dim`` and
``action_dim``), and wraps them in a ``torch.utils.data.Dataset`` suitable for
IQL / CQL training.

Observation standardisation
----------------------------
A per-feature ``ObservationStandardiser`` is fit on the *training* split only
and applied to both splits.  This prevents test-set leakage.

Train / val split
-----------------
Split is by *seed*, not by row.  One or more seeds are held out as the
validation set — this ensures the val agent never saw a training seed's
environment draw.

Usage example
-------------
::

    from algorithms.offline_rl.entity_dataset import EntityOfflineDataset, load_entity_dataset

    train_ds, val_ds, spec = load_entity_dataset(
        data_dir=Path("datasets/offline_rl/rbcsmart_entity"),
        obs_dim=706,
        action_dim=2,
        val_seeds=[31],
    )
    obs, actions, rewards, next_obs, dones = train_ds[0]
"""

from __future__ import annotations

import dataclasses

import hashlib
import json
import math
from functools import cache, partial
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from algorithms.offline_rl.bc_dataset import ObservationStandardiser
from algorithms.offline_rl.entity_schema import (
    ACTION_PREFIX,
    NEXT_OBS_PREFIX,
    OBS_PREFIX,
    AgentGroupSpec,
    action_name_from_col,
    obs_name_from_col,
)

try:
    import pyarrow.dataset as arrow_dataset
    import pyarrow.parquet as pq
    import pandas as pd
except ImportError as e:  # pragma: no cover
    raise ImportError("pyarrow and pandas are required for EntityOfflineDataset.") from e


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------


def _discover_group_columns(
    df,
    *,
    obs_dim: int,
    action_dim: int,
) -> Tuple[List[str], List[str]]:
    """Return (obs_cols, action_cols) for a given group.

    Takes the first row belonging to this group and finds all non-NaN obs
    and action columns — those are exactly the columns for this group.

    .. deprecated::
        Prefer :func:`_discover_group_cols_from_schema` which avoids
        loading the full wide-sparse DataFrame.
    """
    mask = (df["obs_dim"] == obs_dim) & (df["action_dim"] == action_dim)
    if not mask.any():
        raise ValueError(
            f"No rows found for group (obs_dim={obs_dim}, action_dim={action_dim}). "
            "Check your data_dir and group parameters."
        )
    sample = df[mask].iloc[0]

    all_obs = sorted(c for c in df.columns if c.startswith(OBS_PREFIX))
    all_act = sorted(c for c in df.columns if c.startswith(ACTION_PREFIX))

    obs_cols = [c for c in all_obs if not pd.isna(sample[c])]
    act_cols = [c for c in all_act if not pd.isna(sample[c])]

    if len(obs_cols) != obs_dim:
        raise ValueError(
            f"Expected {obs_dim} obs columns for group ({obs_dim},{action_dim}), "
            f"got {len(obs_cols)}."
        )
    if len(act_cols) != action_dim:
        raise ValueError(
            f"Expected {action_dim} action columns for group ({obs_dim},{action_dim}), "
            f"got {len(act_cols)}."
        )
    return obs_cols, act_cols


# ---------------------------------------------------------------------------
# Core dataset
# ---------------------------------------------------------------------------


class EntityOfflineDataset(Dataset):
    """A ``Dataset`` over transitions for a single agent group.

    Parameters
    ----------
    obs:
        Float32 tensor ``(N, obs_dim)``.
    actions:
        Float32 tensor ``(N, action_dim)``.
    rewards:
        Float32 tensor ``(N,)``.
    next_obs:
        Float32 tensor ``(N, obs_dim)``.
    dones:
        Float32 tensor ``(N,)``.  1.0 on termination. A time-limit truncation still bootstraps.
    """

    def __init__(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        super().__init__()
        n = obs.shape[0]
        assert actions.shape[0] == n
        assert rewards.shape[0] == n
        assert next_obs.shape[0] == n
        assert dones.shape[0] == n
        self._obs = obs
        self._actions = actions
        self._rewards = rewards
        self._next_obs = next_obs
        self._dones = dones

    def __len__(self) -> int:
        return self._obs.shape[0]

    def __getitem__(self, idx: int):
        return (
            self._obs[idx],
            self._actions[idx],
            self._rewards[idx],
            self._next_obs[idx],
            self._dones[idx],
        )

    @property
    def obs_dim(self) -> int:
        return int(self._obs.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self._actions.shape[1])


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------


def _discover_group_cols_from_schema(
    parquet_files: List[Path],
    *,
    obs_dim: int,
    action_dim: int,
    building_id: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """Collect named channels across the cohort, including sparse later batches."""
    obs_cols, act_cols = set(), set()
    for path in parquet_files:
        dataset = arrow_dataset.dataset(path, format="parquet")
        columns = [c for c in dataset.schema.names if c.startswith((OBS_PREFIX, ACTION_PREFIX))]
        selection = (arrow_dataset.field("obs_dim") == obs_dim) & (
            arrow_dataset.field("action_dim") == action_dim
        )
        if building_id is not None:
            selection &= arrow_dataset.field("building_id") == building_id
        for batch in dataset.to_batches(
            columns=columns, filter=selection, batch_size=4096,
            batch_readahead=1, fragment_readahead=1,
        ):
            if not batch.num_rows:
                continue
            present = batch.to_pandas().notna().any()
            obs_cols.update(c for c in columns if c.startswith(OBS_PREFIX) and present[c])
            act_cols.update(c for c in columns if c.startswith(ACTION_PREFIX) and present[c])
            if len(obs_cols) > obs_dim or len(act_cols) > action_dim:
                raise ValueError(f"Conflicting named layouts for cohort ({obs_dim}, {action_dim}) in {path}")
    if len(obs_cols) != obs_dim or len(act_cols) != action_dim:
        raise ValueError(f"No rows with a complete layout for group (obs_dim={obs_dim}, action_dim={action_dim})")
    return sorted(obs_cols), sorted(act_cols)


CohortSplit = Tuple[EntityOfflineDataset, EntityOfflineDataset, AgentGroupSpec, ObservationStandardiser]


AUX_COLUMNS = (
    "reward", "base_reward", "building_id", "source_step", "duration_seconds",
    "ramp_abs_kw", "has_previous_executed_interval", "building_net_energy_kwh",
)
NORMALISATION_COLUMNS = ("reward", "building_id", "source_step", "duration_seconds")


def _positive_median(values, what) -> float:
    values = np.asarray(values, dtype=np.float64)
    positive = values[np.isfinite(values) & (values > 0)]
    if not len(positive):
        raise ValueError(f"No positive training {what} to scale the ramping term")
    return float(np.median(positive))


def _cohort_reward_scale(base) -> tuple[float, str]:
    # Same rule as the Core-30 derivation: median, then P75, then mean of positives.
    values = np.abs(np.asarray(base, dtype=np.float64))
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing or non-finite training reward values")
    for value, rule in ((np.median(values), "median_absolute"),
                        (np.quantile(values, 0.75), "p75_absolute_after_zero_median")):
        if value > 0:
            return float(value), rule
    positive = values[values > 0]
    if len(positive):
        return float(positive.mean()), "mean_positive_absolute_after_zero_median_and_p75"
    raise ValueError("Cohort has no non-zero training reward")


def _member_power_change(frame):
    power = frame["building_net_energy_kwh"].to_numpy(np.float64) * 3600.0 / frame["duration_seconds"].to_numpy(np.float64)
    ordered = frame.assign(_power=power).sort_values(["file", "building_id", "source_step"])
    keys = [ordered["file"], ordered["building_id"]]
    change = ordered.groupby(keys)["_power"].diff()
    adjacent = ordered.groupby(keys)["source_step"].diff().eq(1)
    change = change.where(adjacent).abs()
    return change.reindex(frame.index).to_numpy(np.float64)


def _ramp_relabel(frames, weight, terms):
    """r = b - w * s_r * (|dP| / s_d [+ |dp_i| / s_p]) with training-only scales.

    ``dP`` is the community net-power change of the executed interval and ``dp_i``
    the member's own; the first interval of a window has no change.
    """
    train = frames["train"]
    base_column = "base_reward" if train["base_reward"].notna().all() else "reward"
    s_r, rule = _cohort_reward_scale(train[base_column])
    unique = train.drop_duplicates(["file", "source_step"])
    community = unique["ramp_abs_kw"].where(unique["has_previous_executed_interval"].astype(bool))
    s_d = _positive_median(community, "community ramp")
    record = {"weight": float(weight), "terms": terms, "base_column": base_column,
              "reward_scale": s_r, "reward_scale_rule": rule, "community_ramp_scale_kw": s_d,
              "community_rule": "median positive |dP| over unique training intervals"}
    member_scale = None
    if terms == "community_and_member":
        member_scale = _positive_median(_member_power_change(train), "member ramp")
        record["member_ramp_scale_kw"] = member_scale
        record["member_rule"] = "median positive |dp_i| over this cohort's training rows"
    out = {}
    for name, frame in frames.items():
        ramp = frame["ramp_abs_kw"].to_numpy(np.float64)
        ramp = np.where(frame["has_previous_executed_interval"].astype(bool).to_numpy(), ramp, 0.0)
        penalty = ramp / s_d
        if member_scale is not None:
            penalty = penalty + np.nan_to_num(_member_power_change(frame), nan=0.0) / member_scale
        out[name] = frame[base_column].to_numpy(np.float64) - weight * s_r * penalty
        if not np.isfinite(out[name]).all():
            raise ValueError("Relabelled reward is non-finite")
    return out, record


def _daily_return_range(rows) -> dict:
    """Training-only factor H / (max R - min R) over complete member-days."""
    durations = rows["duration_seconds"].astype(float)
    if durations.nunique() != 1:
        raise ValueError("Reward normalisation needs one interval length")
    steps = int(round(86400.0 / float(durations.iloc[0])))
    rows = rows.assign(day=rows["source_step"].astype(np.int64) // steps)
    days = rows.groupby(["file", "building_id", "day"])["reward"].agg(["sum", "size"])
    complete = days[days["size"] == steps]
    if len(complete) < 2:
        raise ValueError("Reward normalisation needs at least two complete training member-days")
    spread = float(complete["sum"].max() - complete["sum"].min())
    if not np.isfinite(spread) or spread <= 0:
        raise ValueError("Training daily returns have no spread")
    return {
        "method": "daily_return_range",
        "factor": steps / spread,
        "steps_per_day": steps,
        "complete_member_days": int(len(complete)),
        "daily_return_min": float(complete["sum"].min()),
        "daily_return_max": float(complete["sum"].max()),
        "daily_return_std": float(complete["sum"].std(ddof=0)),
    }


def cohort_dataset_loader(
    data_dir: Path, obs_dim: int, action_dim: int,
    train_data_seeds: Optional[Sequence[int]], val_seeds: Optional[Sequence[int]],
    building_id: Optional[str] = None, time_limits: dict[int, int] | None = None,
    reward_normalisation: str = "none", ramp_weight: float = 0.0, ramp_terms: str = "community_and_member",
    masked_features: Sequence[str] = (),
) -> Callable[[], CohortSplit]:
    """Read and standardise once per cohort, on the first optimiser seed that needs it."""
    return cache(partial(
        load_entity_dataset, data_dir, obs_dim=obs_dim, action_dim=action_dim,
        train_data_seeds=train_data_seeds, val_seeds=val_seeds, standardise=True, building_id=building_id, time_limits=time_limits,
        reward_normalisation=reward_normalisation, ramp_weight=ramp_weight, ramp_terms=ramp_terms,
        masked_features=tuple(masked_features),
    ))


def _file_seed(path: Path) -> int:
    # Core-30 splits a seed by collection policy and time window.
    seed = path.stem.split("_", 2)[1]
    if not seed.isdecimal():
        raise ValueError(f"Expected seed_<number>[_<shard>].parquet, got {path.name}")
    return int(seed)


def validate_collection_contract(data_dir: Path, expected: dict | None, schema_path=None) -> None:
    if not expected:
        return
    path = data_dir / "manifest.json"
    if not path.is_file():
        raise ValueError(f"Missing collection manifest for the requested protocol: {path}")
    actual = json.loads(path.read_text())
    # Earlier manifests identify the schema by digest but omit its time resolution.
    if "seconds_per_time_step" not in actual and schema_path and Path(schema_path).is_file():
        source = Path(schema_path).read_bytes()
        if hashlib.sha256(source).hexdigest()[:16] == actual.get("schema_hash"):
            actual["seconds_per_time_step"] = json.loads(source).get("seconds_per_time_step", 3600)
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(
                f"Collection {path} declares {key}={actual.get(key)!r}, expected {value!r}"
            )


def select_entity_seed_files(
    data_dir: Path,
    train_data_seeds: Optional[Sequence[int]],
    val_seeds: Optional[Sequence[int]],
) -> List[Path]:
    """Resolve the same cohort inputs for preflight and training, without reading transitions."""
    parquet_files = sorted(data_dir.glob("seed_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No seed_*.parquet files found in {data_dir}")

    available = {_file_seed(path) for path in parquet_files}
    if val_seeds and set(val_seeds).difference(available):
        raise ValueError("Missing parquet for a requested validation seed")
    if train_data_seeds is not None:
        if not train_data_seeds or not val_seeds or set(train_data_seeds).intersection(val_seeds):
            raise ValueError("Explicit training and validation seeds must be disjoint and nonempty")
        selected = set(train_data_seeds).union(val_seeds)
        if selected.difference(available):
            raise ValueError(f"Missing seed parquets: {sorted(selected.difference(available))}")
        parquet_files = [path for path in parquet_files if _file_seed(path) in selected]

    return parquet_files


def member_training_groups(files: Sequence[Path]) -> list[dict]:
    """Discover stable member IDs from collection records, independently of row order."""
    groups = {}
    for path in files:
        table = pq.ParquetFile(path)
        if "building_id" not in table.schema_arrow.names:
            raise ValueError(f"Per-member training requires a building_id column in {path}")
        keys = table.read(columns=["building_id", "obs_dim", "action_dim"]).to_pandas().drop_duplicates()
        for member, obs, act in keys.itertuples(index=False, name=None):
            if not isinstance(member, str) or not member:
                raise ValueError(f"Missing building_id in {path}")
            if act > 0 and groups.setdefault(member, (int(obs), int(act))) != (obs, act):
                raise ValueError(f"Inconsistent dimensions for member {member} in {path}")
    if not groups:
        raise ValueError("No controllable members in the offline dataset")
    return [dict(building_id=member, obs_dim=obs, action_dim=act)
            for member, (obs, act) in sorted(groups.items())]


def load_entity_dataset(
    data_dir: Path,
    *,
    obs_dim: int,
    action_dim: int,
    val_seeds: Optional[Sequence[int]] = None,
    train_data_seeds: Optional[Sequence[int]] = None,
    building_id: Optional[str] = None,
    time_limits: dict[int, int] | None = None,
    reward_scale: float = 1.0,
    standardise: bool = True,
    device: str = "cpu",
    reward_normalisation: str = "none",
    ramp_weight: float = 0.0,
    ramp_terms: str = "community_and_member",
    masked_features: Sequence[str] = (),
) -> Tuple[EntityOfflineDataset, EntityOfflineDataset, AgentGroupSpec, ObservationStandardiser]:
    """Load parquet files and return (train_dataset, val_dataset, spec, standardiser).

    Parameters
    ----------
    data_dir:
        Directory containing ``seed_N.parquet`` files.
    obs_dim, action_dim:
        Target agent group.
    val_seeds:
        Seeds to hold out as validation.  Default: last seed in directory.
    train_data_seeds:
        Optional explicit training partition. Only the named training and validation files are read.
    reward_scale:
        Multiply rewards by this factor (e.g. to normalise magnitude).
    reward_normalisation:
        ``"daily_return_range"`` multiplies rewards by ``H / (max R - min R)``, where R
        are the undiscounted returns of complete member-days in the training partition
        of this cohort and H is the number of intervals per day (as the IQL paper does
        with the return range of 1000-step episodes). Validation rows use the same factor.
    standardise:
        If True, fit ``ObservationStandardiser`` on training obs and apply to both.
    device:
        Torch device for returned tensors.
    masked_features:
        Observation features the policy must not use, for example the controller's own
        previous command. Names absent from this group are ignored. Their standardised
        value is 0 in training and, through the saved standardiser, in inference.
    """
    parquet_files = select_entity_seed_files(Path(data_dir), train_data_seeds, val_seeds)

    selection = (arrow_dataset.field("obs_dim") == obs_dim) & (arrow_dataset.field("action_dim") == action_dim)
    if building_id is not None:
        selection &= arrow_dataset.field("building_id") == building_id

    # Count by file before allocating either partition. Multiple shards can belong
    # to one seed, and some seeds contain no rows for this particular layout.
    sources = []
    for path in parquet_files:
        dataset = arrow_dataset.dataset(path, format="parquet")
        rows = dataset.count_rows(filter=selection)
        if rows:
            sources.append((path, _file_seed(path), dataset, rows))
    found_seeds = {seed for _, seed, _, _ in sources}
    missing = (set(train_data_seeds or ()) | set(val_seeds or ())) - found_seeds
    if missing:
        raise ValueError(f"No rows for group ({obs_dim}, {action_dim}), member {building_id}, seeds {sorted(missing)}")
    if not sources:
        raise ValueError(f"No rows for group ({obs_dim}, {action_dim}) in {data_dir}")

    held_out = {max(found_seeds)} if val_seeds is None else set(val_seeds)
    sizes = {"train": 0, "validation": 0}
    for _, seed, _, rows in sources:
        sizes["validation" if seed in held_out else "train"] += rows
    for partition, size in sizes.items():
        if not size:
            raise ValueError(f"{partition.capitalize()} split is empty. Validation seeds={sorted(held_out)}")

    # Column-major arrays preserve the earlier pandas/NumPy feature reductions.
    # Only one Arrow batch and the two final float32 partitions need to be resident.
    arrays = {
        partition: (
            np.empty((n, obs_dim), dtype=np.float32, order="F"),
            np.empty((n, action_dim), dtype=np.float32, order="F"),
            np.empty(n, dtype=np.float32),
            np.empty((n, obs_dim), dtype=np.float32, order="F"),
            np.empty(n, dtype=np.float32),
        )
        for partition, n in sizes.items()
    }
    positions = dict.fromkeys(sizes, 0)
    cohort_columns = None
    if reward_normalisation not in {"none", "daily_return_range"}:
        raise ValueError(f"Unknown reward normalisation {reward_normalisation!r}")
    if ramp_terms not in {"community", "community_and_member"}:
        raise ValueError(f"Unknown ramp terms {ramp_terms!r}")
    if not np.isfinite(ramp_weight) or ramp_weight < 0:
        raise ValueError("ramp_weight must be finite and non-negative")
    relabel = ramp_weight > 0
    aux = {"train": [], "validation": []} if (relabel or reward_normalisation != "none") else None
    aux_columns = AUX_COLUMNS if relabel else NORMALISATION_COLUMNS
    for path, seed, dataset, rows in sources:
        columns = _discover_group_cols_from_schema([path], obs_dim=obs_dim, action_dim=action_dim, building_id=building_id)
        if cohort_columns is not None and columns != cohort_columns:
            raise ValueError(f"Named cohort layout differs in {path}")
        cohort_columns = columns
        obs_cols, act_cols = columns
        next_cols = [NEXT_OBS_PREFIX + c[len(OBS_PREFIX):] for c in obs_cols]
        horizon = (time_limits or {}).get(seed)
        meta = ["seed", "reward", "terminated", "truncated"]
        if horizon is not None:
            meta.append("timestep")
        if aux is not None:
            meta += [c for c in aux_columns if c not in meta]
        partition = "validation" if seed in held_out else "train"
        obs, actions, rewards, next_obs, dones = arrays[partition]
        start = positions[partition]
        expected_end = start + rows
        for batch in dataset.to_batches(
            columns=meta + obs_cols + act_cols + next_cols,
            filter=selection, batch_size=4096, batch_readahead=1, fragment_readahead=1,
        ):
            if not batch.num_rows:
                continue
            frame = batch.to_pandas()
            if not frame["seed"].eq(seed).all():
                raise ValueError(f"Transition seed differs from parquet filename: {path}")
            if horizon is not None:
                # A recorded window cutoff bootstraps from its last observation.
                cutoff = frame["timestep"].eq(horizon - 1)
                if not frame["timestep"].between(0, horizon - 1).all():
                    raise ValueError(f"{path} does not match the declared {horizon}-transition window")
                if frame.loc[cutoff, next_cols].isna().all(axis=1).any():
                    raise ValueError(f"Missing next observation at the time limit in {path}")
                frame.loc[cutoff, "terminated"] = 0
            end = start + len(frame)
            if end > expected_end:
                raise ValueError(f"Transition row count changed while reading {path}")
            # Absent entity features and actions are recorded as NaN.
            obs[start:end] = frame[obs_cols].fillna(0.0).to_numpy(dtype=np.float32)
            next_obs[start:end] = frame[next_cols].fillna(0.0).to_numpy(dtype=np.float32)
            actions[start:end] = frame[act_cols].fillna(0.0).to_numpy(dtype=np.float32)
            rewards[start:end] = frame["reward"].to_numpy(dtype=np.float32) * float(reward_scale)
            if aux is not None:
                part = frame[list(aux_columns)].copy()
                part["file"] = str(path)
                aux[partition].append(part)
            dones[start:end] = frame["terminated"].to_numpy(dtype=np.float32)
            start = end
        if start != expected_end:
            raise ValueError(f"Transition row count changed while reading {path}")
        positions[partition] = start

    normalisation = None
    if aux is not None:
        frames = {name: pd.concat(parts, ignore_index=True) for name, parts in aux.items()}
        record = {}
        if relabel:
            relabelled, record["ramp_relabel"] = _ramp_relabel(frames, ramp_weight, ramp_terms)
            for name, values in relabelled.items():
                arrays[name][2][:] = values.astype(np.float32) * float(reward_scale)
                frames[name]["reward"] = values
        if reward_normalisation != "none":
            record.update(_daily_return_range(frames["train"]))
            for partition in arrays.values():
                partition[2][:] *= np.float32(record["factor"])
        normalisation = record
    obs_names = [obs_name_from_col(c) for c in obs_cols]
    spec = AgentGroupSpec(
        obs_dim=obs_dim, action_dim=action_dim, obs_names=obs_names,
        action_names=[action_name_from_col(c) for c in act_cols],
        reward_normalisation=normalisation,
    )
    fit_obs = arrays["train"][0] if standardise else np.zeros((1, obs_dim), dtype=np.float32)
    standardiser = ObservationStandardiser.fit(fit_obs, feature_names=obs_names)
    standardiser = dataclasses.replace(standardiser, masked_features=[n for n in obs_names if n in set(masked_features)])
    masked_columns = [obs_names.index(n) for n in standardiser.masked_features]
    splits = []
    for obs, actions, rewards, next_obs, dones in arrays.values():
        for features in (obs, next_obs):
            if standardise:
                features -= standardiser.mean
                features /= standardiser.std
            features[:, masked_columns] = 0.0
        splits.append(EntityOfflineDataset(*(
            torch.from_numpy(a).to(device) for a in (obs, actions, rewards, next_obs, dones)
        )))
    return splits[0], splits[1], spec, standardiser
