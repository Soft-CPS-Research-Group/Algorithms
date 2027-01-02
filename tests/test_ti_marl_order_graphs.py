"""Verify the native GRU replay across sites, fixed credit and live weight changes."""

from unittest.mock import patch

import torch

from algorithms.ti_marl.experiments.order_graphs import OrderGraphs
from algorithms.ti_marl.policy.joint import PrefixMemory
from tests import test_ti_marl_actor_inputs
from tests.test_ti_marl_actor_inputs import _assert_same_bits

device = test_ti_marl_actor_inputs.device


def test_order_graph_preserves_multisite_accumulation_and_live_weights(device):
    torch.manual_seed(72203)
    width = 128 if device == "cuda" else 32
    memory = PrefixMemory(width, 4).to(device)
    gru = memory.order_encoder
    addresses = tuple(p.data_ptr() for p in gru._flat_weights)
    # Mix eager and captured sites in the first backward. The same group
    # contributes twice to some orders and also through a separate branch.
    orders = [()] + [(0,), (2, 1, 0), (1,), (0, 1, 0)] * 3
    groups = torch.randn(len(orders), 3, width, device=device, requires_grad=True)
    contexts = torch.randn(len(orders), width, device=device, requires_grad=True)

    def evaluate(graphs):
        memory.zero_grad(set_to_none=True)
        groups.grad = contexts.grad = None
        with patch.object(memory, "_order_graphs", graphs, create=True):
            outputs = []
            for site, query, order in zip(groups, contexts, orders, strict=True):
                rows = list(site.unbind())
                (hidden,) = memory.start([rows[i] for i in order], query)
                outputs.append(hidden + rows[0] * 0.125 + query * 0.25)
            result = torch.stack(outputs)
            if torch.is_grad_enabled():
                result.square().sum().backward()
        return result, groups.grad, contexts.grad, [p.grad for p in gru.parameters()]

    graphs = OrderGraphs(memory)
    try:
        cpu_rng = torch.random.get_rng_state()
        if device == "cuda":
            cuda_rng = torch.cuda.get_rng_state()
        _assert_same_bits(evaluate(None), evaluate(graphs))
        with torch.no_grad():
            groups.mul_(-1)
            contexts.add_(0.25)
            for p in gru.parameters():
                p.add_(0.001)
            _assert_same_bits(evaluate(None), evaluate(graphs))
        _assert_same_bits(evaluate(None), evaluate(graphs))
        assert tuple(p.data_ptr() for p in gru._flat_weights) == addresses
        assert torch.equal(torch.random.get_rng_state(), cpu_rng)
        if device == "cuda":
            assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
            assert set(graphs.plans) == {1, 3}
            assert graphs.hits == 30
        else:
            assert not graphs.plans and not graphs.hits
    finally:
        graphs.close()
    assert not graphs.plans and not graphs.counts
    assert graphs.start([groups[0, 0]], contexts[0]) is None


def test_order_graph_refuses_alternate_memory_and_unsafe_replay(device):
    class OtherMemory(PrefixMemory):
        pass

    assert OrderGraphs(OtherMemory(32, 4).to(device)).stream is None
    memory = PrefixMemory(32, 4).to(device)
    gru = memory.order_encoder
    graphs = OrderGraphs(memory)
    group, query = torch.randn(2, 32, device=device)
    try:
        assert graphs.start([], query) is None
        assert graphs.start([group[:-1]], query) is None
        assert graphs.start([group], query.double()) is None
        with torch.inference_mode():
            assert graphs.start([group], query) is None
        with patch.object(gru, "dropout", 0.5):
            assert graphs.start([group], query) is None
        with patch.object(gru, "training", False):
            assert graphs.start([group], query) is None
        with gru.register_forward_hook(lambda *_: None):
            assert graphs.start([group], query) is None
        with gru.weight_ih_l0.register_hook(lambda grad: grad):
            assert graphs.start([group], query) is None
        gru.weight_ih_l0 = torch.nn.Parameter(gru.weight_ih_l0.detach().clone())
        assert graphs.start([group], query) is None
        assert not graphs.counts and not graphs.hits and not graphs.plans
    finally:
        graphs.close()
