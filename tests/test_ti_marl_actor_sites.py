"""V5 CUDA replay across site orders, physical densities and repeated Adam inputs."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from algorithms.ti_marl.experiments.actor_heads import ActorHeadGraphs
from algorithms.ti_marl.experiments.actor_inputs import ActorInputCache
from algorithms.ti_marl.experiments.actor_sites import ActorSites
from algorithms.ti_marl.policy.joint import SiteTrace
from tests import test_ti_marl_actor_inputs
from tests.test_ti_marl_actor_inputs import _assert_same_bits, _recorded
from tests.test_ti_marl_neural_replay import _model

device = test_ti_marl_actor_inputs.device


def _step(size, *, mixed=False):
    traces = {}
    for j in range(size):
        order = ("a", "b") if j % 2 else ("b", "a")
        fixed, mode, power, skip = _recorded(order, 3).choices
        mode = replace(mode, allowed=(1, 2, 0) if j % 3 else (0, 1, 2), mode=j % 3)
        power = replace(power, unit_sample=(j + 1) / (size + 1), scale_kw=1.1 + j, upper=0.91)
        # Repeated heads and selected rows must each keep their own edge.
        choices = (fixed, skip, mode, power, replace(power, group_id=order[1], mode=0))
        if mixed and j == 2:
            choices = (fixed, skip)
        if mixed and j == 4:
            choices = (replace(mode, behavior_parameters=()), power)
        if mixed and j == 6:
            choices = (
                fixed,
                replace(mode, allowed=(2, 0), mode=0, behavior_parameters=(-1.0, -2.0)),
            )
        traces[str(j)] = SiteTrace(order, choices)
    return SimpleNamespace(snapshot=SimpleNamespace(agent_ids=tuple(traces)), traces=traces)


def test_replay_preserves_scores_gradients_and_mask_order(tmp_path, device):
    if device != "cuda":
        pytest.skip("CUDA site graphs")
    actor = _model(tmp_path, "tm312-lab-gpu-actorfitcuda-72203").actor
    heads = ActorHeadGraphs(actor)
    plans = ActorSites(actor)
    size = 12
    source = torch.linspace(-1.0, 1.0, size * 3 * actor.d_model, device=device).view(size, 3, -1)

    def evaluate(step, fast):
        actor.zero_grad(set_to_none=True)
        data = source.clone().requires_grad_()
        contexts = {
            s: (t[0], dict(zip(("a", "b", "machine"), t[1:])))
            for s, t in zip(step.snapshot.agent_ids, data, strict=True)
        }
        with (
            patch.object(actor, "_contexts", return_value=contexts),
            patch.object(actor, "_head_graphs", heads if fast else None),
            patch.object(actor, "_actor_sites", plans if fast else None),
        ):
            cache = ActorInputCache.for_actor(actor)
            rows = actor.replay(
                step.snapshot, step.traces, include_kl=True, prepared=cache.get(step)
            )
            assert all(not kl.requires_grad for row in rows.values() for _, _, _, kl in row)
            loss = torch.stack(
                [
                    score * (j + 0.125) - 0.01 * entropy
                    for row in rows.values()
                    for j, score, entropy, _ in row
                ]
            ).sum()
            loss.backward()
        return rows, data.grad, {k: p.grad for k, p in actor.named_parameters()}

    try:
        for mixed in (False, False, True):
            step = _step(size, mixed=mixed)
            _assert_same_bits(evaluate(step, False), evaluate(step, True))
            with torch.no_grad():
                actor.condition.weight.add_(0.03125)
                actor.memory.key.weight.mul_(0.75)
                actor.selected_mode.weight[1].sub_(0.125)
                actor.memory.order_encoder.weight_hh_l0.mul_(0.8)
                source.neg_()
        assert plans.hits > size and plans.packed_hits == size
        # A site can contain several physical head types. Preserve both
        # layers of conditioning even when the masks have different widths.
        different = _step(size)
        for site, trace in different.traces.items():
            fixed, _, mode, power, _ = trace.choices
            start = replace(
                mode,
                group_type="deferrable",
                group_id="machine",
                mode=0,
                allowed=(1, 0),
                behavior_parameters=(-1.0, -0.25),
            )
            ev = replace(mode, group_type="ev_session", mode=1)
            choices = (
                fixed,
                ev,
                start,
                power,
                replace(power, group_type="ev_session", group_id=ev.group_id),
            )
            different.traces[site] = SiteTrace((*trace.order, "machine"), choices)
        source = torch.linspace(-1.0, 1.0, size * 4 * actor.d_model, device=device).view(
            size, 4, -1
        )
        for _ in range(2):
            _assert_same_bits(evaluate(different, False), evaluate(different, True))
        assert plans.packed_hits == 2 * size
        bad = _step(size)
        choice = bad.traces["3"].choices
        bad.traces["3"] = replace(
            bad.traces["3"], choices=(*choice[:-1], replace(choice[-1], unit_sample=1.1))
        )
        for fast in (False, True):
            with pytest.raises(ValueError):
                evaluate(bad, fast)
    finally:
        heads.close()
        plans.close()
    assert not plans.plans and not plans.counts and plans.stream is None


def test_site_hooks_and_frozen_parameters_fall_back(tmp_path, device):
    actor = _model(tmp_path, "tm312-lab-gpu-actorfitcuda-72203").actor
    with actor.memory.key.register_forward_hook(lambda *_: None):
        assert ActorSites(actor).stream is None
    actor.memory.order_encoder.weight_ih_l0.requires_grad_(False)
    assert ActorSites(actor).stream is None
