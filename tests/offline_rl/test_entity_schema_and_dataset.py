"""Tests for entity_schema.py and entity_dataset.py."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest
import torch

from algorithms.offline_rl.entity_schema import (
    ACTION_PREFIX,
    META_COLUMNS,
    NEXT_OBS_PREFIX,
    OBS_PREFIX,
    AgentGroupSpec,
    AGENT_GROUPS,
    action_columns,
    action_name_from_col,
    next_obs_col,
    obs_columns,
    obs_name_from_col,
)
from algorithms.offline_rl.entity_dataset import (
    EntityOfflineDataset,
    _discover_group_columns,
    load_entity_dataset,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_synthetic_df(
    *,
    n_steps: int = 20,
    seed: int = 1,
    episode: int = 0,
    groups: List[Tuple[int, int]] = None,
) -> pd.DataFrame:
    """Build a minimal wide-format DataFrame like collect_rbcsmart_dataset produces."""
    if groups is None:
        groups = [(4, 1), (6, 2)]

    rng = np.random.default_rng(seed * 1000 + episode)
    rows = []
    for step in range(n_steps):
        for agent_idx, (obs_d, act_d) in enumerate(groups):
            obs_names = [f"obs_feat_{i}" for i in range(obs_d)]
            act_names = [f"act_{i}" for i in range(act_d)]

            row = {
                "seed": seed,
                "episode": episode,
                "timestep": step,
                "agent_idx": agent_idx,
                "obs_dim": obs_d,
                "action_dim": act_d,
                "reward": float(rng.normal(-0.02, 0.01)),
                "terminated": 0,
                "truncated": int(step == n_steps - 1),
            }
            # Obs columns for this group
            obs_vals = rng.uniform(-1.0, 1.0, size=obs_d)
            for name, val in zip(obs_names, obs_vals):
                row[f"{OBS_PREFIX}{name}"] = float(val)
            # Action columns for this group
            act_vals = rng.uniform(0.0, 1.0, size=act_d)
            for name, val in zip(act_names, act_vals):
                row[f"{ACTION_PREFIX}{name}"] = float(val)
            # Next-obs columns
            next_obs_vals = rng.uniform(-1.0, 1.0, size=obs_d)
            for name, val in zip(obs_names, next_obs_vals):
                row[f"{NEXT_OBS_PREFIX}{name}"] = float(val)
            rows.append(row)

    df = pd.DataFrame(rows)
    # Fill NaN for columns belonging to other groups
    df = df.fillna(value=float("nan"))
    return df


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="snappy")


# ---------------------------------------------------------------------------
# entity_schema tests
# ---------------------------------------------------------------------------


def test_obs_col_prefix_constant():
    assert OBS_PREFIX == "obs__"


def test_action_col_prefix_constant():
    assert ACTION_PREFIX == "action__"


def test_next_obs_col_prefix_constant():
    assert NEXT_OBS_PREFIX == "next_obs__"


def test_meta_columns_tuple():
    assert "seed" in META_COLUMNS
    assert "reward" in META_COLUMNS
    assert "agent_idx" in META_COLUMNS


def test_agent_groups_known():
    assert (627, 1) in AGENT_GROUPS
    assert (706, 2) in AGENT_GROUPS
    assert (749, 3) in AGENT_GROUPS
    assert (785, 3) in AGENT_GROUPS


def test_obs_columns_filter():
    cols = ["obs__a", "action__b", "next_obs__c", "seed", "obs__d"]
    result = obs_columns(cols)
    assert result == ["obs__a", "obs__d"]


def test_action_columns_filter():
    cols = ["obs__a", "action__b", "action__c", "next_obs__x"]
    result = action_columns(cols)
    assert result == ["action__b", "action__c"]


def test_obs_name_from_col_strips_prefix():
    assert obs_name_from_col("obs__district__hour") == "district__hour"


def test_action_name_from_col_strips_prefix():
    assert action_name_from_col("action__electrical_storage") == "electrical_storage"


def test_next_obs_col_converts_prefix():
    assert next_obs_col("obs__district__hour") == "next_obs__district__hour"


def test_agent_group_spec_key():
    spec = AgentGroupSpec(obs_dim=706, action_dim=2, obs_names=[], action_names=[])
    assert spec.group_key == "obs706_act2"


def test_agent_group_spec_immutable():
    spec = AgentGroupSpec(obs_dim=627, action_dim=1)
    with pytest.raises(Exception):
        spec.obs_dim = 999


# ---------------------------------------------------------------------------
# entity_dataset tests
# ---------------------------------------------------------------------------


def test_discover_group_columns_correct():
    df = _make_synthetic_df(groups=[(4, 1), (6, 2)])
    obs_cols, act_cols = _discover_group_columns(df, obs_dim=4, action_dim=1)
    assert len(obs_cols) == 4
    assert len(act_cols) == 1
    assert all(c.startswith(OBS_PREFIX) for c in obs_cols)
    assert all(c.startswith(ACTION_PREFIX) for c in act_cols)


def test_discover_group_columns_second_group():
    df = _make_synthetic_df(groups=[(4, 1), (6, 2)])
    obs_cols, act_cols = _discover_group_columns(df, obs_dim=6, action_dim=2)
    assert len(obs_cols) == 6
    assert len(act_cols) == 2


def test_discover_group_columns_raises_on_missing_group():
    df = _make_synthetic_df(groups=[(4, 1)])
    with pytest.raises(ValueError, match="No rows found"):
        _discover_group_columns(df, obs_dim=999, action_dim=1)


def test_entity_offline_dataset_len():
    n = 50
    obs_d, act_d = 4, 1
    obs = torch.randn(n, obs_d)
    acts = torch.randn(n, act_d)
    rewards = torch.randn(n)
    next_obs = torch.randn(n, obs_d)
    dones = torch.zeros(n)
    ds = EntityOfflineDataset(obs, acts, rewards, next_obs, dones)
    assert len(ds) == n


def test_entity_offline_dataset_getitem_shapes():
    n, obs_d, act_d = 30, 6, 2
    obs = torch.randn(n, obs_d)
    acts = torch.randn(n, act_d)
    rewards = torch.randn(n)
    next_obs = torch.randn(n, obs_d)
    dones = torch.zeros(n)
    ds = EntityOfflineDataset(obs, acts, rewards, next_obs, dones)
    o, a, r, no, d = ds[0]
    assert o.shape == (obs_d,)
    assert a.shape == (act_d,)
    assert r.shape == ()
    assert no.shape == (obs_d,)
    assert d.shape == ()


def test_entity_offline_dataset_dim_properties():
    obs_d, act_d = 4, 2
    ds = EntityOfflineDataset(
        obs=torch.randn(10, obs_d),
        actions=torch.randn(10, act_d),
        rewards=torch.randn(10),
        next_obs=torch.randn(10, obs_d),
        dones=torch.zeros(10),
    )
    assert ds.obs_dim == obs_d
    assert ds.action_dim == act_d


def test_load_entity_dataset_returns_correct_shapes():
    groups = [(4, 1), (6, 2)]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # Two seeds (1 and 2), val = seed 2
        for s in [1, 2]:
            df = _make_synthetic_df(seed=s, n_steps=20, groups=groups)
            _write_parquet(df, tmp / f"seed_{s}.parquet")

        train_ds, val_ds, spec, standardiser = load_entity_dataset(
            tmp, obs_dim=4, action_dim=1, val_seeds=[2]
        )

    # seed 1 has 20 steps, 1 agent in group (4,1) → 20 train rows
    assert len(train_ds) == 20
    # seed 2 has 20 steps, 1 agent in group (4,1) → 20 val rows
    assert len(val_ds) == 20
    assert train_ds.obs_dim == 4
    assert train_ds.action_dim == 1
    assert spec.obs_dim == 4
    assert spec.action_dim == 1
    assert len(spec.obs_names) == 4
    assert len(spec.action_names) == 1


def test_load_entity_dataset_train_val_split_by_seed():
    groups = [(4, 1)]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for s in [10, 20, 30]:
            df = _make_synthetic_df(seed=s, n_steps=10, groups=groups)
            _write_parquet(df, tmp / f"seed_{s}.parquet")

        train_ds, val_ds, _, _ = load_entity_dataset(
            tmp, obs_dim=4, action_dim=1, val_seeds=[30]
        )
    # 2 seeds in train (20 rows each), 1 in val (10 rows)
    assert len(train_ds) == 20
    assert len(val_ds) == 10


def test_load_entity_dataset_standardiser_fit_on_train():
    """Standardiser mean should match training obs mean, not combined mean."""
    groups = [(4, 1)]
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # Seed 1 obs mean ≈ 0.5; seed 2 obs mean ≈ -0.5
        for s, lo, hi in [(1, 0.0, 1.0), (2, -1.0, 0.0)]:
            rows = []
            for step in range(20):
                obs_vals = rng.uniform(lo, hi, size=4)
                row = {
                    "seed": s, "episode": 0, "timestep": step, "agent_idx": 0,
                    "obs_dim": 4, "action_dim": 1,
                    "reward": -0.01, "terminated": 0, "truncated": int(step == 19),
                }
                for i, v in enumerate(obs_vals):
                    row[f"{OBS_PREFIX}obs_feat_{i}"] = float(v)
                    row[f"{NEXT_OBS_PREFIX}obs_feat_{i}"] = float(v)
                row[f"{ACTION_PREFIX}act_0"] = float(rng.uniform(0, 1))
                rows.append(row)
            df = pd.DataFrame(rows)
            _write_parquet(df, tmp / f"seed_{s}.parquet")

        _, _, _, std = load_entity_dataset(
            tmp, obs_dim=4, action_dim=1, val_seeds=[2], standardise=True
        )
    # Standardiser should be fit on seed 1 only (training split)
    assert std.mean[0] == pytest.approx(0.5, abs=0.15)


def test_load_entity_dataset_no_files_raises():
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(FileNotFoundError, match="No seed_"):
            load_entity_dataset(Path(tmpdir), obs_dim=4, action_dim=1)


def test_load_entity_dataset_wrong_group_raises():
    groups = [(4, 1)]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        df = _make_synthetic_df(seed=1, groups=groups, n_steps=5)
        _write_parquet(df, tmp / "seed_1.parquet")
        with pytest.raises(ValueError):
            load_entity_dataset(tmp, obs_dim=999, action_dim=1)


def test_load_entity_dataset_reward_scale():
    groups = [(4, 1)]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for s in [1, 2]:
            df = _make_synthetic_df(seed=s, n_steps=10, groups=groups)
            _write_parquet(df, tmp / f"seed_{s}.parquet")

        train_no_scale, _, _, _ = load_entity_dataset(
            tmp, obs_dim=4, action_dim=1, val_seeds=[2], reward_scale=1.0, standardise=False
        )
        train_scaled, _, _, _ = load_entity_dataset(
            tmp, obs_dim=4, action_dim=1, val_seeds=[2], reward_scale=10.0, standardise=False
        )

    # Scaled rewards should be 10x unscaled
    _, _, r_base, _, _ = train_no_scale[0]
    _, _, r_scaled, _, _ = train_scaled[0]
    assert r_scaled.item() == pytest.approx(r_base.item() * 10.0, rel=1e-5)


def test_explicit_seed_split_excludes_unseen_data(tmp_path):
    for seed, steps in [(22, 3), (31, 5), (200, 7)]:
        _write_parquet(_make_synthetic_df(seed=seed, n_steps=steps, groups=[(4, 1)]),
                       tmp_path / f"seed_{seed}.parquet")
    train, val, *_ = load_entity_dataset(tmp_path, obs_dim=4, action_dim=1,
                                         train_data_seeds=[22], val_seeds=[31])
    assert (len(train), len(val)) == (3, 5)
    with pytest.raises(ValueError, match="disjoint"):
        load_entity_dataset(tmp_path, obs_dim=4, action_dim=1,
                            train_data_seeds=[22, 31], val_seeds=[31])


@pytest.mark.parametrize("method", ["IQLEntityAgent", "CQLEntityAgent"])
def test_job_prepares_and_selects_best_initialisation(tmp_path, method, monkeypatch):
    from unittest.mock import Mock
    from algorithms.offline_rl import entity_dataset

    read_data = Mock(wraps=entity_dataset.load_entity_dataset)
    monkeypatch.setattr(entity_dataset, "load_entity_dataset", read_data)
    import json
    from algorithms.offline_rl.cql_entity_agent import CQLEntityAgent
    from algorithms.offline_rl.iql_entity_agent import IQLEntityAgent

    for seed in [22, 31]:
        _write_parquet(
            _make_synthetic_df(seed=seed, n_steps=8, groups=[(4, 1)]),
            tmp_path / f"seed_{seed}.parquet",
        )
    preparation = {
        "dataset_path": str(tmp_path),
        "groups": [{"obs_dim": 4, "action_dim": 1}],
        "train_data_seeds": [22],
        "val_seeds": [31],
        "optimizer_seeds": [4, 7],
        "parameters": {
            "gradient_steps": 1,
            "eval_every_n_steps": 1,
            "hidden_layers": [4],
            "batch_size": 2,
        },
    }
    cls = {"IQLEntityAgent": IQLEntityAgent, "CQLEntityAgent": CQLEntityAgent}[method]
    agent = cls(config={"algorithm": {"hyperparameters": {"offline_training": preparation}}})
    output_dir = tmp_path / "model"
    agent.prepare_training(output_dir)
    group_dir = output_dir / "obs4_act1"
    summary = json.loads((group_dir / "multi_seed_summary.json").read_text())
    read_data.assert_called_once()
    assert summary["seeds"] == [4, 7]
    scores = summary["per_seed"]
    assert all(np.isfinite(entry["best_val_policy_mse"]) for entry in scores)
    best = min(scores, key=lambda entry: (entry["best_val_policy_mse"], entry["seed"]))
    weights = torch.load(group_dir / f"seed_{best['seed']}" / "policy.pt", weights_only=True)
    for key, actual in agent._policy_map[(4, 1)].state_dict().items():
        torch.testing.assert_close(actual, weights[key])


def test_cohort_can_first_appear_in_later_parquet_row_group(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    for seed in [22, 31]:
        frame = _make_synthetic_df(seed=seed, n_steps=2)
        table = pa.Table.from_pandas(frame.sort_values("obs_dim"), preserve_index=False)
        pq.write_table(table, tmp_path / f"seed_{seed}.parquet", row_group_size=2)
    train, val, group, _ = load_entity_dataset(
        tmp_path, obs_dim=6, action_dim=2, train_data_seeds=[22], val_seeds=[31]
    )
    assert (len(train), len(val)) == (2, 2)
    assert (len(group.obs_names), len(group.action_names)) == (6, 2)


def test_collector_rejects_completed_daily_data_for_an_annual_request(tmp_path):
    import json
    import subprocess
    import sys

    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"seconds_per_time_step": 900}))
    (tmp_path / ".collect.done").write_text("{}")
    (tmp_path / "manifest.json").write_text(json.dumps({"episode_time_steps": 96}))
    result = subprocess.run(
        [sys.executable, "-m", "scripts.collect_rbcsmart_dataset", "--schema", str(schema),
         "--output-dir", str(tmp_path), "--episode-steps", "35040", "--episodes", "1"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "different protocol" in result.stderr
    assert (tmp_path / ".collect.done").exists()


def test_offline_preflight_requires_the_held_out_seed(tmp_path):
    from algorithms.agents.environment_validation import validate_offline_cohort

    (tmp_path / "seed_22.parquet").touch()
    stage = {"hyperparameters": {"offline_training": {
        "dataset_path": str(tmp_path), "train_data_seeds": [22], "val_seeds": [31],
    }}}
    with pytest.raises(ValueError, match="validation seed"):
        validate_offline_cohort(stage, None)


def test_shards_keep_members_and_bootstrap_at_time_limits(tmp_path):
    for seed in (22, 23):
        for shard in ('winter', 'summer'):
            df = _make_synthetic_df(seed=seed, n_steps=3, groups=[(4, 1), (4, 1)])
            df['building_id'] = df.agent_idx.map({0: 'A', 1: 'B'})
            df['terminated'] = (df.timestep == 1).astype(int)
            df['reward'] = df.agent_idx + 1
            _write_parquet(df, tmp_path / f'seed_{seed}_{shard}.parquet')
    train, val, *_ = load_entity_dataset(
        tmp_path, obs_dim=4, action_dim=1, building_id='B', train_data_seeds=[22], val_seeds=[23],
    )
    for split in (train, val):
        assert len(split) == 6
        np.testing.assert_array_equal(split._rewards, [2] * 6)
        np.testing.assert_array_equal(split._dones, [0, 1, 0, 0, 1, 0])


def test_archived_softcps_time_window_keeps_next_value_and_early_terminals(tmp_path):
    for seed in (22, 23):
        df = _make_synthetic_df(seed=seed, n_steps=3, groups=[(4, 1)])
        df['terminated'] = (df.timestep >= 1).astype(int)
        df['truncated'] = 0
        _write_parquet(df, tmp_path / f'seed_{seed}.parquet')
    train, val, *_ = load_entity_dataset(
        tmp_path, obs_dim=4, action_dim=1, train_data_seeds=[22], val_seeds=[23],
        time_limits={22: 3, 23: 3},
    )
    for split in (train, val):
        np.testing.assert_array_equal(split._dones, [0, 1, 0])


@pytest.mark.parametrize('method', ['IQLEntityAgent', 'BCEntityAgent'])
def test_private_policies_follow_building_identity_on_reload(tmp_path, method):
    from algorithms.registry import agent_spec, import_symbol

    cls = import_symbol(agent_spec(method).implementation)
    for seed in (22, 31):
        df = _make_synthetic_df(seed=seed, n_steps=5, groups=[(4, 1), (4, 1)])
        df['building_id'] = df.agent_idx.map({0: 'Home/A', 1: 'Home/B'})
        _write_parquet(df, tmp_path / f'seed_{seed}.parquet')
    parameters = {'hidden_layers': [4], 'batch_size': 2, 'device': 'cpu'}
    parameters.update({'epochs': 1} if method == 'BCEntityAgent' else {'gradient_steps': 1})
    job = cls({'algorithm': {'hyperparameters': {'offline_training': {
        'dataset_path': str(tmp_path), 'policy_scope': 'member', 'train_data_seeds': [22],
        'val_seeds': [31], 'optimizer_seeds': [11, 12], 'parameters': parameters,
    }}}})
    models = tmp_path / 'models'
    job.prepare_training(models)
    agent = cls.from_model_dir(models)
    names = [f'obs_feat_{i}' for i in range(4)]
    def bind(members):
        agent.attach_environment(observation_names=[names] * 2, action_names=[['act_0']] * 2,
                                 action_space=[], observation_space=[], metadata={'building_names': members})
        return agent.predict([np.ones(4)] * 2, deterministic=True)
    before = bind(['Home/A', 'Home/B'])
    assert bind(['Home/B', 'Home/A']) == before[::-1]
    with pytest.raises(ValueError, match='no policy'):
        bind(['New', 'Home/B'])
    assert agent.predict([np.ones(4)] * 2, deterministic=True) == before[::-1]
    bundle = tmp_path / 'bundle'
    agent.export_artifacts(str(bundle))
    exported = cls.from_model_dir(bundle)
    assert set(exported._policy_map) == {(4, 1, 'Home/A'), (4, 1, 'Home/B')}


def test_annual_recipe_rejects_short_collection_before_reading_parquets(tmp_path):
    import json
    from algorithms.agents.environment_validation import validate_offline_cohort

    (tmp_path / "manifest.json").write_text(json.dumps({"episode_time_steps": 5760}))
    stage = {"hyperparameters": {"offline_training": {
        "dataset_path": str(tmp_path), "collection_contract": {"episode_time_steps": 35040},
    }}}
    with pytest.raises(ValueError, match="5760.*35040"):
        validate_offline_cohort(stage, None)


def test_cohort_batches_preserve_shard_order_and_hold_out_last_matching_seed(tmp_path):
    train_frame = _make_synthetic_df(seed=22, n_steps=4100, groups=[(4, 1)])
    obs_columns = sorted(col for col in train_frame if col.startswith(OBS_PREFIX))
    train_frame.loc[4096, obs_columns[0]] = np.nan
    _write_parquet(train_frame, tmp_path / "seed_22_a.parquet")
    tail = train_frame.iloc[5:9]
    _write_parquet(tail, tmp_path / "seed_22_b.parquet")
    val_frame = _make_synthetic_df(seed=23, n_steps=3, groups=[(4, 1)])
    _write_parquet(val_frame, tmp_path / "seed_23.parquet")
    _write_parquet(_make_synthetic_df(seed=24, groups=[(6, 2)]), tmp_path / "seed_24.parquet")

    train, val, _, scaler = load_entity_dataset(tmp_path, obs_dim=4, action_dim=1)
    reference = pd.concat([train_frame, tail])[obs_columns].fillna(0).to_numpy(dtype=np.float32)
    expected_mean = reference.mean(axis=0, dtype=np.float64).astype(np.float32)
    expected_std = reference.std(axis=0, dtype=np.float64).astype(np.float32)
    np.testing.assert_array_equal(scaler.mean, expected_mean)
    np.testing.assert_array_equal(scaler.std, expected_std)
    np.testing.assert_array_equal(train._obs.numpy(), (reference - expected_mean) / expected_std)
    np.testing.assert_array_equal(val._rewards.numpy(), val_frame.reward.to_numpy(dtype=np.float32))


def test_validation_moves_only_the_current_batch_and_preserves_eval_mode(monkeypatch):
    from algorithms.offline_rl.iql_entity_trainer import _eval_policy_mse_entity

    class Actor(torch.nn.Module):
        def predict_deterministic(self, obs):
            return obs[:, :1]

    obs = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    actions = torch.ones(6, 1)
    zeros = torch.zeros(6)
    dataset = EntityOfflineDataset(obs, actions, zeros, obs, zeros)
    original_to = torch.Tensor.to

    def bounded_transfer(tensor, *args, **kwargs):
        assert tensor.shape[0] <= 2
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", bounded_transfer)
    model = Actor().eval()
    result = _eval_policy_mse_entity(model, dataset, device=torch.device("cpu"), batch_size=2)
    assert result == pytest.approx((obs[:, 0] - 1).square().mean().item())
    assert not model.training


def test_swapped_action_in_later_row_group_is_rejected(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    for seed in [1, 2]:
        frame = _make_synthetic_df(n_steps=2, seed=seed, groups=[(4, 1)])
        old = next(c for c in frame if c.startswith(ACTION_PREFIX))
        new = ACTION_PREFIX + "different_equipment"
        frame[new] = [np.nan, 0.75]
        frame.loc[1, old] = np.nan
        pq.write_table(pa.Table.from_pandas(frame), tmp_path / f"seed_{seed}.parquet", row_group_size=1)
    with pytest.raises(ValueError, match="Conflicting named layouts"):
        load_entity_dataset(tmp_path, obs_dim=4, action_dim=1)
