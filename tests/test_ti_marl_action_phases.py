"""Exogenous action timing with disjoint wall times and separate worker CPU costs."""

import gc
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

import torch

from algorithms.runtime import action_audit
from algorithms.runtime.randomness import seeded
from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.experiments import snapshot_json
from algorithms.ti_marl.experiments.actor_reservation import (
    ActorLinearModel,
    CalendarLinearModel,
    CalendarReservation,
    DecisionReservation,
)
from algorithms.ti_marl.experiments.decision_graphs import DecisionGraphs
from algorithms.ti_marl.experiments.reservation_checks import CheckedLinearModel
from algorithms.ti_marl.policy import joint
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_solver import LinearModel, VerificationProblem
from tests.test_ti_marl_audit_preparation import _ratings
from tests.test_ti_marl_community_episodes import _recipe
from tests.test_ti_marl_forty_ppo import _collect


def action_phases(arm, sites=40, frames=8, device="cuda", pause=None, *, batch=None):
    """Instrument the model only. Never count concurrent worker times as wall time."""
    rows = []
    current = None
    collection = {}
    predict = TIMARL.predict

    def observe_gc(phase, info):
        if current is None:
            return
        generation = info["generation"]
        if phase == "start":
            collection[generation] = perf_counter_ns()
        elif generation in collection:
            elapsed = (perf_counter_ns() - collection.pop(generation)) / 1e6
            current["gc"] += elapsed
            current[f"gc_{generation}"] += elapsed

    def timed(fn, name, clock):
        def measure(*args, **kwargs):
            if current is None or (name == "proof" and not kwargs.get("strict")):
                return fn(*args, **kwargs)
            begin = clock()
            result = fn(*args, **kwargs)
            key = args[1].stage if name == "choice" else name
            current[key] += (clock() - begin) / 1e6
            if clock is thread_time_ns:
                current[key + "_calls"] += 1
            return result

        return measure

    def decision(model, *args, **kwargs):
        nonlocal current
        current = defaultdict(float)
        try:
            start = perf_counter_ns()
            result = predict(model, *args, **kwargs)
            if device == "cuda":
                torch.cuda.synchronize(model.device)
            current["total"] = (perf_counter_ns() - start) / 1e6
            current["other"] = current["total"] - sum(
                current[k] for k in ("contexts", "plans", "dispatch", "digest")
            )
            rows.append(dict(current))
            return result
        finally:
            current = None

    def prepare(fn):
        def step(ctrl, i):
            if pause is not None:
                pause()
            return fn(ctrl, i)

        return step

    from tests import test_ti_marl_forty_ppo as probe

    previous = torch.get_deterministic_debug_mode()
    with ExitStack() as stack:
        stack.callback(torch.set_deterministic_debug_mode, previous)
        torch.use_deterministic_algorithms(True)
        stack.enter_context(
            torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=False,
                deterministic=True,
                allow_tf32=torch.backends.cudnn.allow_tf32,
            )
        )
        stack.enter_context(patch.object(action_audit, "_service_limits_at", _ratings))
        stack.enter_context(
            patch(
                "algorithms.ti_marl.agent._select_torch_device", return_value=torch.device(device)
            )
        )
        stack.enter_context(patch.object(TIMARL, "predict", decision))
        stack.enter_context(patch.object(probe, "_prepare", prepare(probe._prepare)))
        solver = {
            "assemblycuda": LinearModel,
            "solvercuda": ActorLinearModel,
            "typedcuda": CalendarLinearModel,
        }.get(arm, CheckedLinearModel)
        domain = {"solvercuda": DecisionReservation, "typedcuda": CalendarReservation}.get(
            arm, SiteReservation
        )
        for owner, method, name, clock in (
            (joint.JointActor, "_contexts", "contexts", perf_counter_ns),
            (DecisionGraphs, "prepare", "plans", perf_counter_ns),
            (joint, "dispatch_sites", "dispatch", perf_counter_ns),
            (snapshot_json, "prepare_snapshot", "digest", perf_counter_ns),
            (joint.JointActor, "_site_reservation", "reserve", thread_time_ns),
            (joint.JointActor, "_choose", "choice", thread_time_ns),
            (joint.PrefixMemory, "start", "order", thread_time_ns),
            (joint.PrefixMemory, "extend", "extend", thread_time_ns),
            (domain, "admissible_modes", "allowed", thread_time_ns),
            (VerificationProblem, "verify", "proof", thread_time_ns),
            (SiteReservation, "select_mode", "select", thread_time_ns),
            (SiteReservation, "fraction_bounds", "bounds", thread_time_ns),
            (SiteReservation, "select_fraction", "fraction", thread_time_ns),
            *(
                (solver, name, name, thread_time_ns)
                for name in ("_current_problem", "verification_problem", "verify", "bound", "solve")
                if hasattr(solver, name)
            ),
        ):
            stack.enter_context(
                patch.object(owner, method, timed(getattr(owner, method), name, clock))
            )
        gc.callbacks.append(observe_gc)
        stack.callback(gc.callbacks.remove, observe_gc)
        path = Path(stack.enter_context(TemporaryDirectory()))
        _recipe(path)
        names = [f"House_{i:02}" for i in range(sites)]
        template = (path / "interfaces/Site_B.yaml").read_text()
        for name in names:
            (path / f"interfaces/{name}.yaml").write_text(template.replace("Site_B", name))
        with seeded(72203):
            model, _, report, proof = _collect(path, arm, names, device, 128, 2, frames, batch=batch)
            model.actor.release_decision_graphs()
            assert not model.learner.phase_timer.rollouts
        assert len(rows) == report["frames"] == frames
        return rows, proof


def test_exogenous_actions_keep_proof_and_release_probes():
    callbacks = list(gc.callbacks)
    original = TIMARL.predict
    _, reference = action_phases("criticcuda", 2, 2, "cpu")
    rows, trial = action_phases("prefixcuda", 2, 2, "cpu")
    assert reference == trial
    assert gc.callbacks == callbacks and TIMARL.predict is original
    for row in rows:
        assert row["dispatch"] > 0 and row["contexts"] > 0
        assert row["total"] >= row["dispatch"] + row["contexts"]
        assert row["reserve_calls"] == 2 and row["mode_calls"] == 2
