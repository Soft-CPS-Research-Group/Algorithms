"""IQL trainer for the entity-interface multi-agent dataset.

Reuses the IQL update primitives from ``iql_trainer.py`` (expectile loss,
Bellman target, soft-update, hard-copy) but loads data via
``entity_dataset.load_entity_dataset`` instead of the old flat-schema loader.

One policy is trained *per agent group* (identified by ``obs_dim`` ×
``action_dim``).  Call ``train_entity_group`` for a single group, or
``train_all_groups`` to train all four groups sequentially.

Per-seed artefacts (under ``output_dir/<group_key>/seed_<N>/``):
  * ``policy.pt``           — best-checkpoint policy state_dict
  * ``q1.pt``, ``q2.pt``   — final Q state_dicts
  * ``value.pt``            — final V state_dict
  * ``obs_standardiser.npz``
  * ``metrics.jsonl``       — one line per eval step
  * ``architecture.json``
  * ``seed_summary.json``

Aggregated:
  * ``multi_seed_summary.json``
  * ``seeds_index.json``
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from algorithms.offline_rl.checkpoint_utils import atomic_save, require_training_objective, write_status
from algorithms.offline_rl.entity_schema import policy_directory
from algorithms.offline_rl.entity_dataset import CohortSplit, EntityOfflineDataset, cohort_dataset_loader
from algorithms.offline_rl.entity_schema import AGENT_GROUPS, AgentGroupSpec
from algorithms.offline_rl.iql_networks import GaussianPolicy, QNetwork, ValueNetwork
from algorithms.offline_rl.iql_trainer import (
    IQLTrainingConfig,
    _hard_copy,
    _resolve_device,
    _soft_update,
    bellman_target,
    expectile_loss,
)


# ---------------------------------------------------------------------------
# Eval helper (adapted for EntityOfflineDataset)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_policy_mse_entity(
    policy: GaussianPolicy,
    val_ds: EntityOfflineDataset,
    *,
    device: torch.device,
    batch_size: int = 4096,
) -> float:
    n = len(val_ds)
    if n == 0:
        return float("nan")
    was_training = policy.training
    policy.eval()
    sse = 0.0
    try:
        for start in range(0, n, batch_size):
            obs = val_ds._obs[start:start + batch_size].to(device)
            actions = val_ds._actions[start:start + batch_size].to(device)
            pred = policy.predict_deterministic(obs)
            sse += float(((pred - actions) ** 2).sum().item())
    finally:
        policy.train(was_training)
    return sse / n / max(val_ds.action_dim, 1)


# ---------------------------------------------------------------------------
# Single-seed training for one agent group
# ---------------------------------------------------------------------------


WEIGHT_NEAR_ONE = 0.1


def _weight_summary(counts, config) -> Dict[str, Any]:
    values = counts.detach().cpu().tolist()
    share = lambda part, total: float(part / total) if total else float("nan")  # noqa: E731
    return {
        "beta": float(config.beta_advantage),
        "w_max": float(config.advantage_clip),
        "near_one_band": WEIGHT_NEAR_ONE,
        "saturated_fraction": share(values[0], values[2]),
        "near_one_fraction": share(values[1], values[2]),
        "last_tenth_saturated_fraction": share(values[3], values[5]),
        "last_tenth_near_one_fraction": share(values[4], values[5]),
        "weights_counted": int(values[2]),
    }


def train_entity_single_seed(
    data_dir: Path,
    output_dir: Path,
    *,
    obs_dim: int,
    action_dim: int,
    seed: int,
    val_seeds: Optional[Sequence[int]] = None,
    train_data_seeds: Optional[Sequence[int]] = None,
    building_id: Optional[str] = None,
    time_limits: dict[int, int] | None = None,
    config: IQLTrainingConfig,
    force: bool = False,
    _load_split: Optional[Callable[[], CohortSplit]] = None,
) -> Dict[str, Any]:
    """Train one IQL seed for a given agent group.

    Resume / idempotency
    --------------------
    * If ``<output_dir>/seed.done`` exists and ``force`` is ``False``, the
      function early-returns with the persisted ``seed_summary.json``.
    * If ``<output_dir>/checkpoint_latest.pt`` exists and ``force`` is
      ``False``, networks / optimisers / RNG states are restored and the
      gradient loop continues from the persisted step.
    * Otherwise: trains from scratch.

    Parameters
    ----------
    data_dir:
        Directory with ``seed_*.parquet`` files from collect_rbcsmart_dataset.
    output_dir:
        Where to save artefacts.
    obs_dim, action_dim:
        Target agent group.
    seed:
        Random seed for weight init and minibatch sampling.
    val_seeds:
        Dataset seeds to hold out for validation.  Default: last seed.
    config:
        IQL hyperparameters (includes ``checkpoint_every_n_steps``).
    force:
        If ``True``, ignore both ``seed.done`` and ``checkpoint_latest.pt``
        and retrain from scratch.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    objective = {
        "method": "iql_time_limit_bootstrap", "building_id": building_id, "optimizer_seed": int(seed),
        "train_data_seeds": sorted(train_data_seeds or ()), "val_seeds": sorted(val_seeds or ()),
        "time_limit_transitions": {str(k): v for k, v in (time_limits or {}).items()},
    }
    if getattr(config, "reward_normalisation", "none") != "none":
        objective["reward_normalisation"] = config.reward_normalisation
    if getattr(config, "ramp_weight", 0.0) > 0:
        objective["ramp"] = [float(config.ramp_weight), config.ramp_terms]
    if getattr(config, "masked_observation_features", None):
        objective["masked_observation_features"] = sorted(config.masked_observation_features)

    # Early-return if this seed already finished successfully.
    seed_done_path = output_dir / "seed.done"
    summary_path = output_dir / "seed_summary.json"
    if seed_done_path.exists() and summary_path.exists() and not force:
        print(
            f"[iql_entity] seed.done present at {output_dir} — skipping (force=False)",
            flush=True,
        )
        saved = json.loads(summary_path.read_text())
        require_training_objective(saved, objective)
        return saved

    # If force=True, clear stale completion markers so a fresh run starts cleanly.
    if force and seed_done_path.exists():
        seed_done_path.unlink()

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    load_split = _load_split or cohort_dataset_loader(
        data_dir, obs_dim, action_dim, train_data_seeds, val_seeds, building_id, time_limits,
        getattr(config, "reward_normalisation", "none"), getattr(config, "ramp_weight", 0.0), getattr(config, "ramp_terms", "community_and_member"),
        tuple(getattr(config, "masked_observation_features", ()) or ()),
    )
    train_ds, val_ds, spec, standardiser = load_split()
    device = _resolve_device(config.device)

    # Move dataset to device
    train_ds._obs = train_ds._obs.to(device)
    train_ds._actions = train_ds._actions.to(device)
    train_ds._rewards = train_ds._rewards.to(device)
    train_ds._next_obs = train_ds._next_obs.to(device)
    train_ds._dones = train_ds._dones.to(device)

    # Networks
    policy = GaussianPolicy(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden=config.hidden_layers,
        dropout=config.dropout,
        log_std_init=config.log_std_init,
    ).to(device)
    q1 = QNetwork(obs_dim, action_dim, config.hidden_layers, config.dropout).to(device)
    q2 = QNetwork(obs_dim, action_dim, config.hidden_layers, config.dropout).to(device)
    q1_target = QNetwork(obs_dim, action_dim, config.hidden_layers, config.dropout).to(device)
    q2_target = QNetwork(obs_dim, action_dim, config.hidden_layers, config.dropout).to(device)
    value_net = ValueNetwork(obs_dim, config.hidden_layers, config.dropout).to(device)
    _hard_copy(q1_target, q1)
    _hard_copy(q2_target, q2)
    for p in q1_target.parameters():
        p.requires_grad_(False)
    for p in q2_target.parameters():
        p.requires_grad_(False)

    # Optimisers
    pi_opt = torch.optim.Adam(
        policy.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    q_params = list(q1.parameters()) + list(q2.parameters())
    q_opt = torch.optim.Adam(q_params, lr=config.learning_rate, weight_decay=config.weight_decay)
    v_opt = torch.optim.Adam(
        value_net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    metrics_path = output_dir / "metrics.jsonl"
    checkpoint_path = output_dir / "checkpoint_latest.pt"

    best_val_mse: float = float("inf")
    best_step: int = -1
    best_state: Optional[Dict[str, torch.Tensor]] = None
    last_metrics: Dict[str, Any] = {}
    rng_gen = torch.Generator(device=device).manual_seed(int(seed))
    n_train = len(train_ds)
    # Advantage weights since this process started: all updates and the last tenth.
    weight_counts = torch.zeros(6, dtype=torch.float64, device=device)
    tail_start = int(config.gradient_steps) - max(int(config.gradient_steps) // 10, 1)

    # Resume bookkeeping
    start_step = 0
    wall_clock_resumed = 0.0
    resumed = False
    if checkpoint_path.exists() and not force:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        require_training_objective(ckpt, objective)
        policy.load_state_dict(ckpt["policy_state"])
        q1.load_state_dict(ckpt["qf1_state"])
        q2.load_state_dict(ckpt["qf2_state"])
        q1_target.load_state_dict(ckpt["qf1_target_state"])
        q2_target.load_state_dict(ckpt["qf2_target_state"])
        value_net.load_state_dict(ckpt["vf_state"])
        pi_opt.load_state_dict(ckpt["policy_opt_state"])
        q_opt.load_state_dict(ckpt["qf_opt_state"])
        v_opt.load_state_dict(ckpt["vf_opt_state"])
        torch.set_rng_state(ckpt["rng_state_torch"].cpu())
        if device.type == "cuda" and ckpt.get("rng_state_cuda") is not None:
            torch.cuda.set_rng_state(ckpt["rng_state_cuda"].cpu(), device=device)
        np.random.set_state(ckpt["rng_state_numpy"])
        rng_gen.set_state(ckpt["rng_state_gen"].cpu())
        best_val_mse = float(ckpt["best_val_mse"])
        best_step = int(ckpt["best_step"])
        if ckpt.get("best_policy_state") is not None:
            best_state = {k: v.cpu().clone() for k, v in ckpt["best_policy_state"].items()}
        start_step = int(ckpt["step"])
        wall_clock_resumed = float(ckpt.get("wall_clock_seconds", 0.0))
        resumed = True
        print(
            f"[iql_entity] resuming at step={start_step}, "
            f"best_val_mse={best_val_mse:.6f} (best_step={best_step})",
            flush=True,
        )
    else:
        # Fresh run: clear metrics log so resume tests get a clean stream.
        metrics_path.write_text("")

    t0 = time.time()
    checkpoint_every = max(1, int(config.checkpoint_every_n_steps))

    def _snapshot_checkpoint(step: int, val_mse: Optional[float]) -> None:
        """Atomically persist full trainer state and update status.json."""
        wall_clock = wall_clock_resumed + (time.time() - t0)
        payload = {
            "step": int(step),
            "training_objective": objective,
            "policy_state": policy.state_dict(),
            "qf1_state": q1.state_dict(),
            "qf2_state": q2.state_dict(),
            "qf1_target_state": q1_target.state_dict(),
            "qf2_target_state": q2_target.state_dict(),
            "vf_state": value_net.state_dict(),
            "policy_opt_state": pi_opt.state_dict(),
            "qf_opt_state": q_opt.state_dict(),
            "vf_opt_state": v_opt.state_dict(),
            "rng_state_torch": torch.get_rng_state(),
            "rng_state_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "rng_state_numpy": np.random.get_state(),
            "rng_state_gen": rng_gen.get_state(),
            "best_val_mse": float(best_val_mse),
            "best_step": int(best_step),
            "best_policy_state": (
                {k: v.detach().cpu().clone() for k, v in best_state.items()}
                if best_state is not None
                else None
            ),
            "wall_clock_seconds": float(wall_clock),
        }
        atomic_save(payload, checkpoint_path)
        status_path = output_dir / "status.json"
        write_status(
            status_path,
            {
                "group_key": spec.group_key,
                "seed": int(seed),
                "step": int(step),
                "val_mse": (float(val_mse) if val_mse is not None else None),
                "best_val_mse": float(best_val_mse),
                "best_step": int(best_step),
                "wall_clock_seconds": float(wall_clock),
            },
        )

    for step in range(start_step, int(config.gradient_steps)):
        # Sample minibatch
        idx = torch.randint(0, n_train, (config.batch_size,), generator=rng_gen, device=device)
        s = train_ds._obs[idx]
        a = train_ds._actions[idx]
        r = train_ds._rewards[idx]
        s_next = train_ds._next_obs[idx]
        done = train_ds._dones[idx]

        # --- V update ---
        with torch.no_grad():
            q_target_min = torch.minimum(q1_target(s, a), q2_target(s, a))
        v_pred = value_net(s)
        v_loss = expectile_loss(q_target_min - v_pred, config.tau_expectile).mean()
        v_opt.zero_grad()
        v_loss.backward()
        if config.gradient_clip_norm > 0:
            nn.utils.clip_grad_norm_(value_net.parameters(), config.gradient_clip_norm)
        v_opt.step()

        # --- Q update ---
        with torch.no_grad():
            v_next = value_net(s_next)
            tgt = bellman_target(r, config.gamma, v_next, done)
        q1_pred = q1(s, a)
        q2_pred = q2(s, a)
        q_loss = ((q1_pred - tgt) ** 2).mean() + ((q2_pred - tgt) ** 2).mean()
        q_opt.zero_grad()
        q_loss.backward()
        if config.gradient_clip_norm > 0:
            nn.utils.clip_grad_norm_(q_params, config.gradient_clip_norm)
        q_opt.step()

        # --- Policy update ---
        with torch.no_grad():
            adv_q_min = torch.minimum(q1_target(s, a), q2_target(s, a))
            adv_v = value_net(s)
            adv = adv_q_min - adv_v
            raw_w = torch.exp(config.beta_advantage * adv)
            weight = raw_w.clamp(max=config.advantage_clip)
            clip_frac = float((raw_w >= config.advantage_clip).float().mean().item())
            saturated = (raw_w >= config.advantage_clip).sum()
            near_one = ((weight - 1.0).abs() <= WEIGHT_NEAR_ONE).sum()
            weight_counts[0] += saturated
            weight_counts[1] += near_one
            weight_counts[2] += weight.numel()
            if step >= tail_start:
                weight_counts[3] += saturated
                weight_counts[4] += near_one
                weight_counts[5] += weight.numel()
        log_prob = policy.log_prob(s, a)
        policy_loss = -(weight * log_prob).mean()
        pi_opt.zero_grad()
        policy_loss.backward()
        if config.gradient_clip_norm > 0:
            nn.utils.clip_grad_norm_(policy.parameters(), config.gradient_clip_norm)
        pi_opt.step()

        # --- Soft target update ---
        _soft_update(q1_target, q1, config.tau_target)
        _soft_update(q2_target, q2, config.tau_target)

        # --- Eval / log ---
        completed_step = step + 1
        eval_due = completed_step % max(int(config.eval_every_n_steps), 1) == 0
        is_last = step == int(config.gradient_steps) - 1
        val_mse: Optional[float] = None
        if eval_due or is_last:
            val_mse = _eval_policy_mse_entity(policy, val_ds, device=device)
            record = {
                "step": int(completed_step),
                "v_loss": float(v_loss.item()),
                "q_loss": float(q_loss.item()),
                "policy_loss": float(policy_loss.item()),
                "val_policy_mse": float(val_mse),
                "adv_mean": float(adv.mean().item()),
                "adv_std": float(adv.std().item()),
                "adv_clip_frac": float(clip_frac),
            }
            with metrics_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            last_metrics = record
            if val_mse < best_val_mse:
                best_val_mse = float(val_mse)
                best_step = int(completed_step)
                best_state = {
                    k: v.detach().cpu().clone() for k, v in policy.state_dict().items()
                }
                # Persist best policy snapshot eagerly for resume / serving.
                atomic_save(best_state, output_dir / "best_policy.pt")

        # --- Checkpoint ---
        if completed_step % checkpoint_every == 0 or is_last:
            _snapshot_checkpoint(completed_step, val_mse)

    duration = wall_clock_resumed + (time.time() - t0)

    # Persist artefacts
    if getattr(config, "checkpoint", "best_validation") == "final":
        atomic_save(policy.state_dict(), output_dir / "policy.pt")
    elif best_state is not None:
        atomic_save(best_state, output_dir / "policy.pt")
    else:
        atomic_save(policy.state_dict(), output_dir / "policy.pt")
    atomic_save(q1.state_dict(), output_dir / "q1.pt")
    atomic_save(q2.state_dict(), output_dir / "q2.pt")
    atomic_save(value_net.state_dict(), output_dir / "value.pt")
    standardiser.save(output_dir / "obs_standardiser.npz")

    arch = policy.architecture_summary()
    arch["obs_names"] = spec.obs_names
    arch["action_names"] = spec.action_names
    arch["obs_dim"] = obs_dim
    arch["action_dim"] = action_dim
    if building_id is not None:
        arch["building_id"] = building_id
    arch["group_key"] = policy_directory(obs_dim, action_dim, building_id)
    (output_dir / "architecture.json").write_text(json.dumps(arch, indent=2))

    summary: Dict[str, Any] = {
        "training_objective": objective,
        "seed": int(seed),
        "output_dir": str(output_dir),
        "group_key": spec.group_key,
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "gradient_steps": int(config.gradient_steps),
        "checkpoint": getattr(config, "checkpoint", "best_validation"),
        "duration_seconds": float(duration),
        "resumed": bool(resumed),
        "best_step": int(best_step),
        "best_val_policy_mse": float(best_val_mse),
        "final_metrics": last_metrics,
        "advantage_weights": _weight_summary(weight_counts, config),
        "reward_normalisation": spec.reward_normalisation,
        "config": dataclasses.asdict(config),
        "action_names": spec.action_names,
        "obs_names": spec.obs_names,
    }
    (output_dir / "seed_summary.json").write_text(json.dumps(summary, indent=2))

    # Mark seed completion last (after every artefact landed atomically).
    seed_done_path.write_text(
        json.dumps(
            {
                "seed": int(seed),
                "group_key": spec.group_key,
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
    )
    return summary


# ---------------------------------------------------------------------------
# Multi-seed driver for one group
# ---------------------------------------------------------------------------


def train_entity_multi_seed(
    data_dir: Path,
    output_root: Path,
    *,
    obs_dim: int,
    action_dim: int,
    seeds: Sequence[int],
    val_seeds: Optional[Sequence[int]] = None,
    train_data_seeds: Optional[Sequence[int]] = None,
    building_id: Optional[str] = None,
    time_limits: dict[int, int] | None = None,
    config: IQLTrainingConfig,
    force: bool = False,
) -> Dict[str, Any]:
    """Train multiple IQL seeds for one agent group."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    group_key = policy_directory(obs_dim, action_dim, building_id)
    seed_summaries: List[Dict[str, Any]] = []
    seeds_index: Dict[str, str] = {}
    t0 = time.time()

    load_split = cohort_dataset_loader(
        data_dir, obs_dim, action_dim, train_data_seeds, val_seeds, building_id, time_limits,
        getattr(config, "reward_normalisation", "none"), getattr(config, "ramp_weight", 0.0), getattr(config, "ramp_terms", "community_and_member"),
        tuple(getattr(config, "masked_observation_features", ()) or ()),
    )
    for seed in seeds:
        seed_dir = output_root / f"seed_{seed}"
        print(f"[iql_entity] group={group_key} seed={seed} → {seed_dir}", flush=True)
        summary = train_entity_single_seed(
            data_dir=data_dir,
            output_dir=seed_dir,
            obs_dim=obs_dim,
            action_dim=action_dim,
            seed=int(seed),
            val_seeds=val_seeds,
            train_data_seeds=train_data_seeds,
            building_id=building_id,
            time_limits=time_limits,
            config=config,
            force=force,
            _load_split=load_split,
        )
        seed_summaries.append(summary)
        seeds_index[str(int(seed))] = str(seed_dir)
        fm = summary.get("final_metrics", {})
        print(
            f"  seed={seed} best_val_policy_mse={summary['best_val_policy_mse']:.6f} "
            f"best_step={summary['best_step']} "
            f"policy_loss={fm.get('policy_loss', float('nan')):.4f} "
            f"duration={summary['duration_seconds']:.1f}s",
            flush=True,
        )

    duration = time.time() - t0
    best = [s["best_val_policy_mse"] for s in seed_summaries]
    aggregate = {
        "group_key": group_key,
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "n_seeds": len(seed_summaries),
        "seeds": [int(s["seed"]) for s in seed_summaries],
        "best_val_policy_mse_mean": float(np.mean(best)) if best else float("nan"),
        "best_val_policy_mse_std": float(np.std(best, ddof=0)) if best else float("nan"),
        "duration_seconds": float(duration),
        "data_dir": str(data_dir),
        "config": dataclasses.asdict(config),
        "per_seed": seed_summaries,
    }
    (output_root / "multi_seed_summary.json").write_text(json.dumps(aggregate, indent=2))
    (output_root / "seeds_index.json").write_text(json.dumps(seeds_index, indent=2))
    return aggregate


# ---------------------------------------------------------------------------
# Train all four groups
# ---------------------------------------------------------------------------


def train_all_groups(
    data_dir: Path,
    output_root: Path,
    *,
    seeds: Sequence[int],
    val_seeds: Optional[Sequence[int]] = None,
    train_data_seeds: Optional[Sequence[int]] = None,
    config: IQLTrainingConfig,
    groups: Optional[Sequence[Tuple[int, int]]] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Train IQL for all (or specified) agent groups.

    Parameters
    ----------
    groups:
        List of ``(obs_dim, action_dim)`` pairs.  Defaults to all four groups.
    force:
        If ``True``, ignore ``seed.done`` / ``checkpoint_latest.pt`` sentinels
        and retrain every (group, seed) from scratch.
    """
    if groups is None:
        groups = list(AGENT_GROUPS)

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}

    for obs_dim, action_dim in groups:
        group_key = f"obs{obs_dim}_act{action_dim}"
        group_out = output_root / group_key
        print(f"\n[iql_entity] === group {group_key} ===", flush=True)
        agg = train_entity_multi_seed(
            data_dir=data_dir,
            output_root=group_out,
            obs_dim=obs_dim,
            action_dim=action_dim,
            seeds=seeds,
            val_seeds=val_seeds,
            train_data_seeds=train_data_seeds,
            config=config,
            force=force,
        )
        results[group_key] = agg

    (output_root / "all_groups_summary.json").write_text(json.dumps(results, indent=2))
    return results
