"""Time a synthetic V5 PPO update after independently audited decisions.

The battery frames are repeated with distinct clocks and recorded choices.
This measures update cost at scale, without environment steps or a training run.
"""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch

from algorithms.runtime import action_audit
from algorithms.runtime.randomness import capture_rng, restore_rng, seeded
from algorithms.runtime.step_evidence import EpisodeEvidence
from algorithms.ti_marl.learning.prefix_ppo import return_targets
from tests.test_ti_marl_audit_preparation import _observer, _prepare, _ratings
from tests.test_ti_marl_community_episodes import _recipe
from tests.test_ti_marl_integrated_profile import _bits, _feedback, _model


def _collect(path, arm, names, device, width, layers, frames, batch=None):
    """Use the same exogenous frames, policy, physics, audit and reward as profile_pair."""
    interfaces = path / "interfaces"
    ctrl, audit = _observer(path / arm / "audit", arm, names, interfaces)
    model = ctrl.model = _model(path / arm, interfaces, ctrl, width, layers)
    assert model.device.type == device
    assert model.compiler is not audit.view.compiler
    assert model.forecasts is not audit.view.forecasts
    ppo = model.learner
    now = ppo.phase_timer.now
    evidence = EpisodeEvidence()
    decisions, times = [], []
    prefix = model.critic.prefix_values

    @contextmanager
    def measure(name):
        start = now()
        yield
        times[-1][name] = 1000 * (now() - start)

    def bootstrap(*args, **kwargs):
        with measure("bootstrap"):
            return prefix(*args, **kwargs)

    _prepare(ctrl, 0)
    wrapper = None
    if batch is not None:
        from tests.test_ti_marl_combined_wrapper import combined_wrapper

        wrapper = combined_wrapper(ctrl, batch)
    for i in range(frames):
        times.append({"bootstrap": 0.0})
        observation = ctrl._entity_current_payload
        inputs = wrapper.decision(times[-1]) if wrapper else []
        with measure("observe"):
            model.set_entity_observation_context(observation_payload=observation, info={})
        with measure("predict"):
            actions = model.predict(inputs, deterministic=False)
        if wrapper:
            actions = wrapper.submit(actions, times[-1])
        else:
            ctrl._last_proposed_actions = actions
        with measure("audit_before"):
            record = audit.before(ctrl, actions, i)
        assert all(r["checked_continuation"] == "admissible" for r in record["sites"].values())
        info = _feedback(ctrl.env, actions, record, i)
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
        _prepare(ctrl, i + 1)
        current, successor = wrapper.transition(times[-1]) if wrapper else ([], [])
        rewards = [-row["settled_cost_eur"] for row in info["thesis_market_settlement"].values()]
        with measure("transition"):
            model.set_entity_transition_context(
                observation_payload=observation,
                next_observation_payload=ctrl._entity_current_payload,
                info=info,
            )
        # Truncation obtains one genuine nonterminal bootstrap. Never invoke
        # on_episode_end here, as that would optimize the source frames.
        with patch.object(model.critic, "prefix_values", bootstrap), measure("collect"):
            model.update(
                current,
                actions,
                rewards,
                successor,
                False,
                i == frames - 1,
                update_target_step=False,
                global_learning_step=i + 1,
                update_step=True,
                initial_exploration_done=True,
            )
        # Keep the critic forward separate. Conversion of scalar values and
        # storage of the transition remain in collect.
        times[-1]["collect"] -= times[-1]["bootstrap"]
        with measure("evidence"):
            evidence.observe(actions, rewards, record, info)

    source = tuple(ppo.rollout.steps)
    assert len(source) == frames and not ppo.phase_timer.rollouts
    assert not any(s.truncated or s.terminated for s in source[:-1])
    assert source[-1].truncated and not source[-1].terminated
    assert source[-1].next_values is not None and times[-1]["bootstrap"] > 0
    assert audit.view.audit_timer.calls["check_request"] == frames * len(names)
    if model._boundary_bootstrap:
        assert all(s.next_values is None and not t["bootstrap"] for s, t in zip(source[:-1], times))
    ppo.rollout.clear()
    graphs = model.actor._decision_graphs
    mean = {k: sum(t[k] for t in times) / frames for k in times[0] if k != "bootstrap"}
    report = {
        "frames": frames,
        "decision_hits": graphs.hits if graphs else 0,
        "decision_plans": len(graphs.plans) if graphs else 0,
        "ordinary_mean_ms": sum(mean.values()),
        "ordinary_detail_ms": mean,
        "normal_ms": sum(times[0].values()),
        "normal_detail_ms": times[0],
        "boundary_ms": sum(times[-1].values()),
        "boundary_detail_ms": times[-1],
        "bootstrap_ms": times[-1]["bootstrap"],
        "audit_detail_ms": {k: v * 1000 for k, v in audit.view.audit_timer.elapsed.items()},
    }
    proof = {
        "decisions": decisions,
        "evidence": evidence.metrics(),
        "audit": dict(audit.periods),
        "successor": model._current_snapshot.snapshot_hash,
        "source": tuple(
            replace(s, next_values=None, next_community_value=None) for s in source[:-1]
        )
        + (source[-1],),
        "initial_rng": capture_rng(),
        "initial_manager": model.manager.rng.bit_generator.state,
    }
    if wrapper:
        proof["wrapper"] = wrapper.proof
    return model, source, report, {k: _bits(v) for k, v in proof.items()}


def _populate(ppo, source, size):
    """Represent all inputs by the source records and the changed fields."""

    def advance(curve, shift):
        # Keep each delivery's age as observed when its action was drawn.
        fields = (
            "issued_at_seconds",
            "received_at_seconds",
            "residual_block_start_seconds",
            "prediction_as_of_seconds",
        )
        return replace(
            curve,
            delivery_timings=tuple(
                (a + shift, b + shift, period) for a, b, period in curve.delivery_timings
            ),
            **{
                name: getattr(curve, name) + shift
                for name in fields
                if getattr(curve, name) is not None
            },
        )

    descriptors = []
    unchanged = tuple(
        field.name
        for field in fields(source[0].snapshot)
        if field.name not in ("time_step", "clock_seconds", "timestamp_seconds", "outlooks")
    )
    trace_bits = [_bits(s.traces) for s in source]
    choices = 0
    for i in range(size):
        # End on the frame with the bootstrap even for a partial rollout.
        tick = i + (-size) % len(source)
        index = tick % len(source)
        template = source[index]
        shift = (tick - index) * template.seconds
        frame = replace(
            template.snapshot,
            time_step=tick,
            timestamp_seconds=template.snapshot.timestamp_seconds + shift,
            clock_seconds=template.snapshot.clock_seconds + shift,
            outlooks=tuple(advance(curve, shift) for curve in template.snapshot.outlooks),
        )
        assert all(getattr(frame, k) is getattr(template.snapshot, k) for k in unchanged)
        traces = {
            site: replace(trace, choices=tuple(replace(c) for c in trace.choices))
            for site, trace in template.traces.items()
        }
        assert _bits(traces) == trace_bits[index]
        choices += sum(c.sampled for trace in traces.values() for c in trace.choices)
        boundary = i == size - 1
        step = replace(
            template,
            snapshot=frame,
            traces=traces,
            local_adjustments=dict(template.local_adjustments),
            terminated=False,
            truncated=boundary and size < ppo.rollout_steps,
            next_values=dict(template.next_values) if boundary else None,
            next_community_value=template.next_community_value if boundary else None,
        )
        ppo.rollout.add(step)
        descriptors.append(
            (
                index,
                frame.time_step,
                frame.timestamp_seconds,
                frame.clock_seconds,
                shift,
                step.community_reward,
                step.local_adjustments,
                step.next_values,
                step.next_community_value,
                step.terminated,
                step.truncated,
            )
        )
    assert len({id(s.snapshot) for s in ppo.rollout.steps}) == size
    assert ppo.ready() == (size >= ppo.rollout_steps)
    targets = return_targets(
        ppo.rollout.steps, ppo.gamma_reference, ppo.timebase, include_community=True
    )
    return choices, {"inputs": _bits(descriptors), "targets": _bits(targets)}


def _update(model, size, pause, reference):
    ppo = model.learner
    # predict() switches both networks to eval mode. Match the regular
    # rollout boundary, including the training-mode cuDNN GRU reserve.
    model.actor.train()
    model.critic.train()
    timer = ppo.phase_timer
    clock = timer.now
    paused = checking = 0.0
    orders, gradients, calls = [], [], []
    minibatches = ppo._minibatches
    actor_minibatch = ppo._actor_minibatch
    actor_batches = []
    replayed_sites = 0

    def observe_actor(*args):
        nonlocal checking, replayed_sites
        outcome = actor_minibatch(*args)
        start = clock()
        steps, _, batch = args
        replayed_sites += sum(
            any(c.sampled for c in trace.choices)
            for idx in batch.tolist()
            for trace in steps[idx].traces.values()
        )
        # Also compare the raw gradients for a minibatch that KL rejects.
        # It never reaches the optimizer's pre-step hook.
        _, count, kl, _ = outcome
        accepted = bool(count) and not (ppo.target_kl is not None and kl > ppo.target_kl)
        raw = _bits([p.grad for p in model.actor.parameters()])
        actor_batches.append((_bits(outcome), accepted, raw))
        checking += clock() - start
        return outcome

    def record_order(count):
        batches = minibatches(count)
        orders.append(_bits(batches))
        return batches

    def capture(optimizer, args, kwargs):
        nonlocal checking
        start = clock()
        name = "actor" if optimizer is ppo.actor_optimizer else "critic"
        # Own the gradient bytes on CPU before Adam mutates any state. Compare
        # subsequent arms one call at a time to avoid storing two full copies.
        row = name, _bits([p.grad for group in optimizer.param_groups for p in group["params"]])
        if reference is None:
            gradients.append(row)
        elif len(calls) >= len(reference) or reference[len(calls)] != row:
            raise AssertionError(f"V5 {name} gradient mismatch before Adam call {len(calls)}")
        calls.append(name)
        checking += clock() - start

    def cooled(fn):
        def replay(*args, **kwargs):
            nonlocal paused
            # Called before each transition in every epoch and the fixed credit pass.
            if pause is not None and pause(False):
                start = clock()
                pause(True)
                paused += clock() - start
            return fn(*args, **kwargs)

        return replay

    cuda = model.device.type == "cuda"
    previous_calls = len(timer.rollouts)
    if cuda:
        torch.cuda.synchronize(model.device)
        retries = torch.cuda.memory_stats(model.device).get("num_alloc_retries", 0)
    initial = torch.cuda.memory_allocated(model.device) if cuda else 0
    if cuda:
        torch.cuda.reset_peak_memory_stats(model.device)
    with (
        patch.object(timer, "now", lambda: clock() - paused - checking),
        patch.object(ppo, "_minibatches", record_order),
        patch.object(ppo, "_actor_minibatch", observe_actor),
        patch.object(ppo.critic, "prefix_values", cooled(ppo.critic.prefix_values)),
        patch.object(ppo.actor, "replay", cooled(ppo.actor.replay)),
        ppo.actor_optimizer.register_step_pre_hook(capture),
        ppo.critic_optimizer.register_step_pre_hook(capture),
    ):
        stats = ppo.update()
    (record,) = timer.rollouts[previous_calls:]
    assert not ppo.rollout.steps and stats["rollout_steps"] == record["steps"] == size
    assert len(calls) == len(gradients if reference is None else reference)
    batches = (size + ppo.minibatch_steps - 1) // ppo.minibatch_steps
    assert calls.count("critic") == ppo.ppo_epochs * batches
    assert calls.count("actor") == sum(accepted for _, accepted, _ in actor_batches)
    assert model.actor._actor_sites is None
    assert ppo.ppo_epochs < len(orders) <= 2 * ppo.ppo_epochs
    assert ppo._actor_inputs is ppo.critic._site_inputs is None
    assert model.actor._head_graphs is model.actor._read_graphs is None
    assert model.actor._decision_graphs is model.actor._routes is model.critic._site_graphs is None
    for network in (model.actor, model.critic):
        assert network.memory._order_graphs is None
        assert network.forecasts._replay_inputs is None
        assert not network.encoder._replay_preparation_cache
        assert getattr(network.encoder, "_rollout_graphs", None) is None
    peak = torch.cuda.max_memory_allocated(model.device) if cuda else 0
    memory = torch.cuda.memory_stats(model.device) if cuda else {}
    report = {
        **{
            k.removesuffix("_seconds") if k != "seconds" else "total": 1000 * v
            for k, v in record.items()
            if k.endswith("seconds")
        },
        **{k: v for k, v in record.items() if k.startswith("replay_")},
        "adam": len(calls),
        "critic_adam": calls.count("critic"),
        "actor_adam": calls.count("actor"),
        "actor_minibatches": len(actor_batches),
        "actor_sites": replayed_sites,
        "steps": size,
        "kl_stopped": stats["kl_stopped"],
        "paused_ms": paused * 1000,
        "gradient_check_ms": checking * 1000,
        # A previous arm or the rollout can already own cuBLAS workspaces.
        # The increment measures extra memory above that live baseline.
        "initial_mib": initial / 2**20,
        "peak_mib": peak / 2**20,
        "increment_mib": (peak - initial) / 2**20,
        "reserved_peak_mib": torch.cuda.max_memory_reserved(model.device) / 2**20 if cuda else 0,
        "end_mib": memory.get("allocated_bytes.all.current", 0) / 2**20,
        "reserved_end_mib": memory.get("reserved_bytes.all.current", 0) / 2**20,
        "inactive_split_mib": memory.get("inactive_split_bytes.all.current", 0) / 2**20,
        "allocation_retries": memory.get("num_alloc_retries", 0) - retries if cuda else 0,
    }
    proof = {
        "orders": orders,
        "actor_minibatches": actor_batches,
        "stats": _bits(stats),
        "actor": _bits(model.actor.state_dict()),
        "critic": _bits(model.critic.state_dict()),
        "learner": _bits(ppo.state_dict()),
        "rng": _bits(capture_rng()),
        "manager": _bits(model.manager.rng.bit_generator.state),
    }
    return report, proof, gradients


def _repeat_update(model, size, pause, reference, repeats):
    """Replay the same update on the same modules, never advance their training."""
    if repeats == 1:
        return _update(model, size, pause, reference)
    ppo = model.learner
    networks = model.actor, model.critic
    optimizers = ppo.actor_optimizer, ppo.critic_optimizer
    assert all(not opt.state for opt in optimizers)
    assert all(p.grad is None for net in networks for p in net.parameters())
    weights = [
        {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
        for net in networks
    ]
    initial = [deepcopy(opt.state_dict()) for opt in optimizers]
    steps = tuple(ppo.rollout.steps)
    rng = capture_rng()
    report, proof, gradients = _update(model, size, pause, reference)
    expected = gradients if reference is None else reference
    report["repetitions"] = []
    for _ in range(1, repeats):
        for network, state in zip(networks, weights, strict=True):
            network.zero_grad(set_to_none=True)
            network.load_state_dict(state)
        for opt, state in zip(optimizers, initial, strict=True):
            opt.load_state_dict(deepcopy(state))
        ppo.rollout.steps.extend(steps)
        restore_rng(rng)
        trial, result, _ = _update(model, size, pause, expected)
        for key in proof:
            if result[key] != proof[key]:
                raise AssertionError(f"V5 repeated PPO parity failed for {key}")
        report["repetitions"].append(trial)
    return report, proof, gradients


def profile_many(
    *,
    sites=40,
    size=256,
    frames=8,
    width=128,
    layers=2,
    device="cuda",
    arms=("registrycuda", "actioncuda"),
    wrapper_arms=None,
    evidence_out=None,
    reverse=False,
    before_arm=None,
    pause=None,
    varied=False,
    repeats=1,
):
    """Report PPO and collection times. Optionally compare across source trees.

    An independent process running just one arm can return all evidence to a
    caller-owned dictionary. No checkpoint, gradient or run data is persisted.
    """
    if size < 1 or sites < 1 or not 2 <= frames <= 30:
        raise ValueError("Expected 2–30 source frames, at least one transition and one site")
    if repeats < 1:
        raise ValueError("At least one PPO invocation required")
    previous = torch.get_deterministic_debug_mode()
    prepare = _prepare

    def prepare_frame(controller, i):
        result = prepare(controller, i)
        if varied:
            tables = controller._entity_current_payload["tables"]
            for j in range(len(tables["storage"])):
                tables["storage"][j, 0] = 0.15 + 0.70 * ((7 * j + 3 * i) % 19) / 18
            for j in range(len(tables["building"])):
                tables["building"][j, 0] = 0.25 + 1.50 * ((11 * j + 2 * i) % 17) / 16
        return result

    try:
        torch.use_deterministic_algorithms(True)
        with (
            TemporaryDirectory() as folder,
            patch(__name__ + "._prepare", prepare_frame),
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
            for name in names:
                (path / f"interfaces/{name}.yaml").write_text(template.replace("Site_B", name))
            reports, first, reference = {}, None, None
            for arm in reversed(arms) if reverse else arms:
                if before_arm is not None:
                    before_arm()
                with seeded(72203):
                    model, source, collection, proof = _collect(
                        path,
                        arm,
                        names,
                        device,
                        width,
                        layers,
                        frames,
                        batch=None if wrapper_arms is None else arm in wrapper_arms,
                    )
                    choices, inputs = _populate(model.learner, source, size)
                    proof.update(inputs)
                    if first is not None:
                        for k in proof:
                            if first[k] != proof[k]:
                                raise AssertionError(f"V5 collection parity failed for {k}")
                    report, result, gradients = _repeat_update(
                        model, size, pause, reference, repeats
                    )
                    del model, source
                reports[arm] = {**report, **collection, "sites": sites, "choices": choices}
                if evidence_out is not None:
                    evidence_out[arm] = {
                        **proof,
                        **result,
                        "gradients": gradients if reference is None else reference,
                    }
                if first is None:
                    first, reference = {**proof, **result}, gradients
                else:
                    for k in result:
                        if first[k] != result[k]:
                            raise AssertionError(f"V5 PPO parity failed for {k}")
            return reports
    finally:
        torch.set_deterministic_debug_mode(previous)


def test_repeated_ppo_restores_the_original_inputs_and_adam_state():
    (row,) = profile_many(
        sites=2, size=3, frames=2, width=32, layers=1, device="cpu", arms=("typedcuda",), repeats=2
    ).values()
    (again,) = row["repetitions"]
    assert row["adam"] == again["adam"] > 0
    assert row["critic_adam"] == again["critic_adam"] == 4


def test_two_audited_frames_feed_one_synthetic_ppo():
    checks = []

    def pause(wait):
        checks.append(wait)
        return len(checks) == 1

    reports = profile_many(sites=2, size=3, frames=2, width=32, layers=1, device="cpu", pause=pause)
    assert checks[:2] == [False, True]
    for row in reports.values():
        assert row["steps"] == 3 and row["critic_adam"] == 4 and row["choices"] > 0
        phases = ("returns", "critic", "credit", "actor")
        assert row["total"] == pytest.approx(sum(row[k] for k in phases))
        assert row["normal_ms"] > 0 and row["boundary_ms"] >= row["bootstrap_ms"] > 0
        assert row["normal_detail_ms"]["bootstrap"] == 0
        assert row["ordinary_mean_ms"] == pytest.approx(
            (row["normal_ms"] + row["boundary_ms"] - row["bootstrap_ms"]) / 2
        )


def test_critic_cuda_with_wrapper_and_full_gradient_comparison():
    import os

    if not torch.cuda.is_available() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {
        ":16:8",
        ":4096:8",
    }:
        pytest.skip("Strict CUDA workspace required")
    from utils.entity_adapter import EntityContractAdapter

    reports = profile_many(
        sites=12,
        size=4,
        width=32,
        layers=1,
        frames=2,
        arms=("actioncuda", "criticcuda", "prefixcuda", "actorfitcuda"),
        wrapper_arms={"criticcuda", "prefixcuda", "actorfitcuda"}
        if hasattr(EntityContractAdapter, "batch_entity_transfer")
        else None,
    )
    trial = reports["criticcuda"]
    for row in reports.values():
        assert row["peak_mib"] == row["initial_mib"] + row["increment_mib"]
        assert row["reserved_peak_mib"] >= row["peak_mib"] > row["initial_mib"] > 0
    assert trial["replay_critic_packed_hits"] > 0
    assert trial["replay_critic_loss_hits"] > 0
    assert reports["prefixcuda"]["replay_critic_fit_hits"] > 0
    assert reports["actorfitcuda"]["replay_actor_site_hits"] > 0
    assert "replay_actor_site_hits" not in reports["prefixcuda"]
    assert "replay_critic_fit_hits" not in trial
    if hasattr(EntityContractAdapter, "batch_entity_transfer"):
        assert all(row["ordinary_detail_ms"]["wrapper_actions"] > 0 for row in reports.values())


def test_actor_replays_after_adam_with_original_kl_stop():
    import os

    if not torch.cuda.is_available() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {
        ":16:8",
        ":4096:8",
    }:
        pytest.skip("Strict CUDA workspace required")
    reports = profile_many(
        sites=9,
        size=9,
        frames=6,
        width=32,
        layers=1,
        varied=True,
        arms=("prefixcuda", "actorfitcuda"),
    )
    row = reports["actorfitcuda"]
    assert row["actor_adam"] >= 2
    assert row["replay_actor_packed_hits"] > row["sites"] * row["steps"]
    assert row["actor_minibatches"] == row["actor_adam"] + row["kl_stopped"]
