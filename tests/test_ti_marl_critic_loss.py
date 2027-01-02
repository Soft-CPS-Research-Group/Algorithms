"""Verify unequal prefix lengths and the sum used by critic-first PPO."""

import torch

from algorithms.ti_marl.experiments.critic_loss import CriticLossGraphs
from algorithms.ti_marl.policy.joint import SiteTrace
from tests import test_ti_marl_actor_inputs
from tests.test_ti_marl_actor_inputs import _assert_same_bits

device = test_ti_marl_actor_inputs.device


def test_repeated_layout_different_masks_scalars_and_partial_batches(device):
    torch.manual_seed(72203)
    template = torch.randn(11, 12, device=device)
    graphs = CriticLossGraphs(template.device)
    lengths = (4, 1, 6, 9, 7, 3, 7, 1, 2, 4, 8)
    try:
        for i in range(9):
            traces = {
                j: SiteTrace((), (), supervised=j == 2, unresolved=j == 8)
                for j in reversed(range(len(lengths)))
            }
            target = {j: (j - i) / 7.0 if j != 4 else -0.0 for j in traces}

            def evaluate(captured):
                x = (template + 0.125 * i).requires_grad_()
                values = {j: x[j, : lengths[j]] for j in traces}
                base_loss = x[5, 11].square() if i % 2 else None
                loss = graphs.loss(values, traces, target, base_loss) if captured else None
                if captured:
                    assert (loss is not None) == (device == "cuda" and i >= 3)
                if loss is None:
                    terms = [
                        (v - target[s]).square().mean()
                        for s, v in values.items()
                        if traces[s].has_policy_decision
                    ]
                    if base_loss is not None:
                        terms.append(base_loss)
                    loss = torch.stack(terms).sum()
                (loss / (1, 32, 7)[i % 3]).backward()
                return loss, x.grad

            _assert_same_bits(evaluate(False), evaluate(True))
        assert graphs.hits == (6 if device == "cuda" else 0)
        assert graphs.loss({}, {}, {}, None) is None
        x = template.detach().requires_grad_()
        values = {j: x[j, : lengths[j]] for j in traces}
        if device == "cuda":
            # A warmed plan must not wait on earlier prefix kernels when
            # targets change with supervised and unresolved sites excluded.
            previous = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                pending = graphs.loss(values, traces, target, None)
            finally:
                torch.cuda.set_sync_debug_mode(previous)
            changed = {s: v + 0.125 for s, v in target.items()}
            assert graphs.loss(values, traces, changed, None) is not None
            pending.backward()
            actual = x.grad
            y = template.detach().requires_grad_()
            expected = torch.stack(
                [
                    (y[s, : lengths[s]] - target[s]).square().mean()
                    for s in traces
                    if traces[s].has_policy_decision
                ]
            ).sum()
            expected.backward()
            _assert_same_bits((pending, actual), (expected, y.grad))
        assert graphs.loss(values, traces, {**target, 1: float("inf")}, None) is None
        assert graphs.loss(values, traces, {**target, 1: torch.tensor(1.0)}, None) is None
        with torch.no_grad():
            assert graphs.loss(values, traces, target, None) is None
    finally:
        graphs.close()
    assert not graphs.plans and not graphs.counts and graphs.stream is None
