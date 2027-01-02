"""One fixed synthetic V5 prefix, from entity observations to the last PPO call.

No simulator steps or training jobs. The two battery frames are exogenous, as
are the successor observations. Each arm constructs and checks its own commands.
All top-level times are sums in ms over the two input frames, not per-site means.
"""

import math
import os
from collections import Counter
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest
import torch

from algorithms.runtime import action_audit
from algorithms.runtime.randomness import capture_rng, seeded
from algorithms.runtime.step_evidence import EpisodeEvidence
from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.learning.operating_reward import OPTIONAL_TERMS, TERM_WEIGHTS
from algorithms.ti_marl.learning.prefix_ppo import return_targets
from tests.test_ti_marl_audit_preparation import _observer, _prepare, _ratings
from tests.test_ti_marl_community_episodes import _recipe
from tests.test_ti_marl_policy_runtime import agent_config


def _bits(value):
    """Own the evidence on CPU before the next arm, preserving order and signed zero."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().contiguous().numpy()
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if is_dataclass(value):
        return type(value), tuple(_bits(getattr(value, f.name)) for f in fields(value))
    if isinstance(value, dict):
        return tuple((key, _bits(v)) for key, v in value.items())
    if isinstance(value, (list, tuple)):
        return type(value), tuple(map(_bits, value))
    if isinstance(value, float):
        return value.hex()
    return value


def _model(path, interfaces, ctrl, width, layers, *, optimized_execution=None, seed=72203):
    cfg = agent_config(path)
    cfg.update(job={"profile": "train"}, metadata=ctrl.config["metadata"])
    cfg["training"].update(seed=seed, steps_between_training_updates=1)
    if optimized_execution is not None:
        cfg["algorithm"]["hyperparameters"]["optimized_execution"] = optimized_execution
    cfg["algorithm"]["hyperparameters"].update(
        typed_interfaces_dir=str(interfaces),
        method_variant="V5-Choice-Critic",
        actor=dict(d_model=width, attention_heads=4, relation_layers=layers),
        hierarchy=dict(
            signal="learned_per_site",
            training_phase="local",
            curve_knots=96,
            max_adjustment_eur_kwh=0.019877512358404847,
        ),
        rollout_steps=256,
        minibatch_steps=32,
        ppo_epochs=4,
        target_kl=0.03,
        reservation_error_kw=0.1,
        metered_export_reserve=True,
        operating_reward="thesis_common_reward_v1",
    )
    model = TIMARL(cfg)
    env = ctrl.env
    model.attach_environment(
        metadata=dict(
            interface="entity",
            topology_mode="dynamic",
            entity_specs=env.entity_specs,
            building_names=env.building_names,
            seconds_per_time_step=900,
        ),
        action_names=env.action_names,
        action_space=env.flat_action_space,
        observation_names=[[] for _ in env.buildings],
        observation_space=[None for _ in env.buildings],
    )
    model.on_episode_start(episode=0, training=True)
    return model


def _feedback(env, actions, record, step):
    """Synthetic metering with a fixed base load and uncurtailed battery requests."""
    entries, settlement = [], {}
    for building, (fraction,) in zip(env.buildings, actions, strict=True):
        site = building.name
        power = float(fraction) * 5.0
        energy = (2.0 + power) * 0.25
        building.net_electricity_consumption[step] = energy
        settlement[site] = dict(
            grid_import_kwh=max(energy, 0.0),
            grid_export_kwh=max(-energy, 0.0),
            settled_cost_eur=energy * 0.2,
        )
        entries.append(
            dict(
                agent_id=site,
                owner_module_id=f"{site}/electrical_storage",
                action_name="electrical_storage",
                requested_value=fraction,
                applied_value=fraction,
                applied_power_kw=power,
            )
        )
    terms = dict.fromkeys((*TERM_WEIGHTS, *OPTIONAL_TERMS), 0.0)
    del terms["energy_cost_eur"]  # Read from the native settlement.
    terms["stationary_throughput_kwh"] = math.fsum(abs(e["applied_power_kw"]) for e in entries) / 4
    terms["proposal_exceedance_kwh"] = math.fsum(
        row["requested_exceedance_kwh"] for row in record["sites"].values()
    )
    return dict(
        entity_action_execution=dict(
            version="entity_action_execution_v1", time_step=step, entries=entries
        ),
        duration_seconds=900.0,
        thesis_market_settlement=settlement,
        thesis_reward_terms=terms,
    )


def _run(path, arm, names, device, width, layers, terminate):
    interfaces = path / "interfaces"
    ctrl, audit = _observer(path / arm / "audit", arm, names, interfaces)
    model = ctrl.model = _model(path / arm, interfaces, ctrl, width, layers)
    assert model.device.type == device
    assert model._boundary_bootstrap == (arm != "integratedref")
    assert model.compiler is not audit.view.compiler
    ppo = model.learner
    timer = ppo.phase_timer
    evidence = EpisodeEvidence()
    ms = Counter()

    def now():
        if device == "cuda":
            torch.cuda.synchronize(model.device)
        return perf_counter()

    @contextmanager
    def measure(key):
        start = now()
        yield
        ms[key] += 1000 * (now() - start)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    _prepare(ctrl, 0)
    decisions = []
    for step in (0, 1):
        observation = ctrl._entity_current_payload
        with measure("observe"):
            model.set_entity_observation_context(observation_payload=observation, info={})
        with measure("predict"):
            actions = model.predict([], deterministic=False)
        ctrl._last_proposed_actions = actions
        with measure("audit_before"):
            record = audit.before(ctrl, actions, step)
        assert all(r.get("checked_continuation") == "admissible" for r in record["sites"].values())
        info = _feedback(ctrl.env, actions, record, step)
        with measure("audit_after"):
            audit.after(record, info)
        pending = model._pending
        assert all(row["verified"] for row in pending["reservations"].values())
        decisions.append(
            (
                pending["raw_bundles"],
                pending["final_bundles"],
                pending["typed_commands"],
                pending["prefix_traces"],
                audit.view.snapshot.snapshot_hash,
            )
        )
        _prepare(ctrl, step + 1)
        rewards = [-row["settled_cost_eur"] for row in info["thesis_market_settlement"].values()]
        with measure("transition"):
            model.set_entity_transition_context(
                observation_payload=observation,
                next_observation_payload=ctrl._entity_current_payload,
                info=info,
            )
        # The second step closes the short prefix. Neither step reaches the
        # 256-step threshold. This exercises the real boundary bootstrap logic.
        with measure("collect"):
            model.update(
                [],
                actions,
                rewards,
                [],
                step == 1 and terminate,
                step == 1 and not terminate,
                update_target_step=False,
                global_learning_step=step + 1,
                update_step=True,
                initial_exploration_done=True,
            )
        with measure("evidence"):
            evidence.observe(actions, rewards, record, info)
    assert model.forecasts is not audit.view.forecasts
    steps = tuple(ppo.rollout.steps)
    assert len(steps) == 2 and not timer.rollouts
    assert steps[-1].terminated == terminate and steps[-1].truncated != terminate
    assert [s.next_values is not None for s in steps] == (
        [False, not terminate] if arm != "integratedref" else [True, True]
    )
    gradients = []

    def capture(optimizer, args, kwargs):
        gradients.append(
            [
                p.grad.detach().clone() if p.grad is not None else None
                for group in optimizer.param_groups
                for p in group["params"]
            ]
        )

    with (
        ppo.actor_optimizer.register_step_pre_hook(capture),
        ppo.critic_optimizer.register_step_pre_hook(capture),
        measure("model_end"),
    ):
        model.on_episode_end(episode=0, training=True)
    assert not ppo.rollout.steps and ppo.actor_optimizer.state and ppo.critic_optimizer.state
    assert model.actor._read_graphs is None
    (rollout,) = timer.rollouts
    assert rollout["steps"] == len(steps)
    audit_timer = audit.view.audit_timer
    assert audit_timer.calls["check_request"] == 2 * len(names)
    report = dict(
        total_ms=sum(ms.values()),
        phases_ms=dict(ms),
        audit_detail_ms={k: 1000 * v for k, v in audit_timer.elapsed.items()},
        ppo_detail_ms={
            k.removesuffix("_seconds"): 1000 * v
            for k, v in rollout.items()
            if k.endswith("_seconds")
        },
        ppo_ms=1000 * rollout["seconds"],
        graphs=rollout.get("graphs", 0),
        actor_graphs=rollout.get("actor_graphs", 0),
        density_graphs=rollout.get("density_graphs", 0),
        replay={k: v for k, v in rollout.items() if k.startswith("replay_")},
        attempts=audit_timer.proofs["proof_attempts"],
        proofs=audit_timer.proofs["proofs_verified"],
        sampled_choices=sum(c.sampled for s in steps for t in s.traces.values() for c in t.choices),
        optimizer_calls=len(gradients),
        peak_mib=torch.cuda.max_memory_allocated(model.device) / 2**20
        if device == "cuda"
        else None,
    )
    metrics = model.consume_latest_training_metrics()
    # Ignore the unused bootstrap values of the original path. Compare every
    # reward, every used target and the actual inputs to each Adam step instead.
    proof = dict(
        snapshots=[s.snapshot.snapshot_hash for s in steps]
        + [model._current_snapshot.snapshot_hash],
        decisions=decisions,
        evidence=evidence.metrics(),
        audit=dict(audit.periods),
        rewards=[(s.community_reward, s.local_adjustments) for s in steps],
        targets=return_targets(steps, ppo.gamma_reference, ppo.timebase, include_community=True),
        training={k: v for k, v in metrics.items() if k.startswith("TI_MARL/")},
        gradients=gradients,
        actor=model.actor.state_dict(),
        critic=model.critic.state_dict(),
        actor_adam=ppo.actor_optimizer.state_dict(),
        critic_adam=ppo.critic_optimizer.state_dict(),
        rng=capture_rng(),
        manager_rng=model.manager.rng.bit_generator.state,
    )
    return report, {k: _bits(v) for k, v in proof.items()}


def profile_pair(
    *,
    device="cuda",
    sites=40,
    reverse=False,
    before_arm=None,
    width=128,
    layers=2,
    terminate=False,
    arms=("integratedref", "integrated"),
):
    """Compare matched arms on one device. Setup and verification are untimed."""
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with (
            TemporaryDirectory() as folder,
            patch.object(action_audit, "_service_limits_at", _ratings),
            patch(
                "algorithms.ti_marl.agent._select_torch_device", return_value=torch.device(device)
            ),
            torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=False,
                deterministic=True,
                allow_tf32=torch.backends.cudnn.allow_tf32,
            ),
        ):
            path = Path(folder)
            _recipe(path)
            names = [f"House_{i:02}" for i in range(sites)]
            template = (path / "interfaces/Site_B.yaml").read_text()
            for site in names:
                (path / f"interfaces/{site}.yaml").write_text(template.replace("Site_B", site))
            reports, first = {}, None
            for arm in reversed(arms) if reverse else arms:
                if before_arm:
                    before_arm()
                with seeded(72203):
                    reports[arm], actual = _run(path, arm, names, device, width, layers, terminate)
                if first is None:
                    first = actual
                else:
                    for key in first:
                        if first[key] != actual[key]:
                            raise AssertionError(f"Integrated V5 parity failed for {key}")
            return reports
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("terminate", [False, True])
def test_integrated_prefix(device, terminate):
    if device == "cuda" and (
        not torch.cuda.is_available()
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}
    ):
        pytest.skip("Strict CUDA workspace required")
    result = profile_pair(
        device=device,
        sites=2,
        width=32,
        layers=1,
        terminate=terminate,
        arms=(
            "integratedref",
            "integrated",
            "actorcuda",
            "auditproof",
            "rolloutcuda",
            "registrycuda",
            "actioncuda",
            "criticcuda",
            "prefixcuda",
            "actorfitcuda",
        ),
    )
    for arm, row in result.items():
        assert bool(row["graphs"]) == (device == "cuda" and arm != "integratedref")
        assert bool(row["actor_graphs"]) == (
            device == "cuda"
            and arm
            in (
                "actorcuda",
                "auditproof",
                "rolloutcuda",
                "registrycuda",
                "actioncuda",
                "criticcuda",
                "prefixcuda",
                "actorfitcuda",
            )
        )
        if arm in ("actioncuda", "criticcuda", "prefixcuda", "actorfitcuda") and device == "cuda":
            assert row["replay"]["replay_actor_head_hits"] > 0
        else:
            assert bool(row["density_graphs"]) == bool(row["actor_graphs"])
        assert (
            row["attempts"]
            == row["proofs"]
            == (
                4
                if arm
                in (
                    "auditproof",
                    "rolloutcuda",
                    "registrycuda",
                    "actioncuda",
                    "criticcuda",
                    "prefixcuda",
                    "actorfitcuda",
                )
                else 0
            )
        )
        assert row["sampled_choices"] > 0
        assert 0 < row["ppo_ms"] <= row["phases_ms"]["model_end"] <= row["total_ms"]
        assert sum(row["ppo_detail_ms"].values()) == pytest.approx(row["ppo_ms"])
        assert sum(row["audit_detail_ms"].values()) <= row["phases_ms"]["audit_before"]
