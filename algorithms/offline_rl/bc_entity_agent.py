"""Supervised imitation baseline for the same named cohorts and data folds as IQL."""

import json

from torch.utils.data import TensorDataset

from algorithms.offline_rl.bc_policy import BCPolicy
from algorithms.offline_rl.bc_trainer import train_on_split
from algorithms.offline_rl.entity_dataset import load_entity_dataset
from algorithms.offline_rl.iql_entity_agent import IQLEntityAgent


class BCEntityAgent(IQLEntityAgent):
    artifact_type = "bc_entity_agent"

    @staticmethod
    def _build_policy(arch):
        return BCPolicy(arch["obs_dim"], arch["action_dim"], arch["hidden_layers"], arch["dropout"])


def train_behavior_group(
    source,
    group_dir,
    *,
    obs_dim,
    action_dim,
    config,
    seeds,
    train_data_seeds,
    val_seeds,
    building_id=None,
    time_limits=None,
):
    train, val, spec, standardiser = load_entity_dataset(
        source,
        obs_dim=obs_dim,
        action_dim=action_dim,
        building_id=building_id,
        time_limits=time_limits,
        train_data_seeds=train_data_seeds,
        val_seeds=val_seeds,
    )
    train_pairs = TensorDataset(train._obs, train._actions)
    val_pairs = TensorDataset(val._obs, val._actions)
    del train, val  # BC only uses observations and actions.
    scores = []
    for seed in seeds:
        result = train_on_split(
            train_pairs,
            val_pairs,
            standardiser,
            group_dir / f"seed_{seed}",
            obs_names=spec.obs_names,
            action_names=spec.action_names,
            seed=seed,
            config=config,
            building_id=building_id,
        )
        scores.append({"seed": seed, "best_val_policy_mse": result["best_val_mse"]})
    (group_dir / "multi_seed_summary.json").write_text(json.dumps({"per_seed": scores}, indent=2))
