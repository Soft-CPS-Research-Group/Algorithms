"""Replay a native V5 site from its ordered group matrix to the prefix values."""

from collections import Counter
from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks

from algorithms.ti_marl.experiments.constraint_graphs import _standard as standard_constraints
from algorithms.ti_marl.experiments.order_graphs import _standard as standard_gru
from algorithms.ti_marl.experiments.prefix_sequences import _capture_stream, _read
from algorithms.ti_marl.experiments.rollout_encoder import GraphCall
from algorithms.ti_marl.policy.joint import PrefixCritic, PrefixMemory


class _Step(NamedTuple):
    layouts: list
    edges: dict
    initial: tuple
    queries: tuple


class _Layout(NamedTuple):
    key: tuple
    features: torch.Tensor
    picks: torch.Tensor
    permutation: tuple


class _RecordedOrder(torch.autograd.Function):
    """Reindex only after electrical propagation, never reduce across groups."""

    @staticmethod
    def forward(ctx, rows, indices):
        order, inverse = indices.unbind()
        ctx.save_for_backward(inverse)
        return rows.index_select(0, order)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad.index_select(0, inverse), None


class _Site(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, packed, route, features, groups, initial, *edges):
        ctx.plan = plan
        ctx.packed = packed
        if ctx.packed:
            # The graph reads the original weights. Track their versions even
            # though the autograd edges are concatenations of those weights.
            ctx.save_for_backward(
                features, groups, initial, *route, *edges[: plan.n], *plan.weights
            )
        else:
            ctx.save_for_backward(features, groups, initial, *route, *edges)
        return plan.forward(route, features, groups, initial)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        plan = ctx.plan
        del ctx.plan
        saved = ctx.saved_tensors
        plan.load(saved[3 : 3 + len(plan.route)], *saved[:3])
        plan.upstream.copy_(grad)
        plan.backward_graph.replay()
        owned = plan.flat_grad.clone()
        if ctx.packed:
            groups, initial, *rest = owned.split(plan.segments)
            return (None, None, None, None, groups.view_as(saved[1]), initial, *rest)
        return (
            None,
            None,
            None,
            None,
            *(g.view(shape) for g, shape in zip(owned.split(plan.sizes), plan.shapes, strict=True)),
        )


class _Plan:
    def __init__(self, critic, route, features, groups, query, order, extensions, stream, fit):
        mem = critic.memory
        n = len(extensions) + 1
        self.n = n
        read = tuple(p for m in (mem.key, mem.query, mem.value, mem.norm) for p in m.parameters())
        self.weights = (
            *critic.connections.parameters(),
            *mem.order_encoder.parameters(),
            *(tuple(mem.token.parameters()) * (n - 1)),
            *critic.value_head.parameters(),
            *(read * n),
        )
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream(query.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream), torch.enable_grad():
            self.route = tuple(torch.zeros_like(x) for x in route)
            # Keep each row aligned like CriticSequenceGraphs.prepare. The
            # odd feature count has padding before the next projection.
            self.features = torch.empty_strided(
                features.size(), features.stride(), dtype=features.dtype, device=features.device
            ).zero_()
            self.groups = torch.zeros_like(groups)
            self.query = torch.zeros_like(query)
            self.upstream = query.new_zeros(len(route[4]) if len(route) > 4 else n)

            def leaves(tensors):
                return tuple(p.detach().requires_grad_() for p in tensors)

            # Keep each use of a shared projection as an independent edge.
            # Summing within a site would change addition order across sites.
            messages = GraphCall(critic.connections, "_propagate")
            x, initial = leaves((self.groups, self.query))
            qs = leaves((self.query,) * n)
            gru = leaves(mem.order_encoder.parameters())
            tokens = [leaves(mem.token.parameters()) for _ in extensions]
            head = leaves(critic.value_head.parameters())
            reads = [leaves(read) for _ in range(n)]
            inputs = (
                x,
                initial,
                *reversed(qs),
                *messages.leaves.values(),
                *gru,
                *(p for t in reversed(tokens) for p in t),
                *head,
                *(p for t in reversed(reads) for p in t),
            )
            self.shapes = tuple(t.shape for t in inputs)
            self.sizes = tuple(t.numel() for t in inputs)
            # Distinct repeated uses retain distinct edges to the same packed
            # tensor. There is no reduction over prefixes, groups or sites.
            self.segments = (
                *self.sizes[: n + 2],
                sum(t.numel() for t in (*messages.leaves.values(), *gru)),
                *((sum(t.numel() for t in mem.token.parameters()),) * (n - 1)),
                sum(t.numel() for t in head),
                *((sum(t.numel() for t in read),) * n),
            )

            def forward():
                rows = messages.run(x, self.route[:4])
                if order is None:
                    rows = _RecordedOrder.apply(rows, self.route[5])
                    contexts = rows.unbind()
                    ordered = torch.stack(contexts)
                else:
                    contexts = rows.unbind()
                    ordered = torch.stack([contexts[i] for i in order])
                _, hidden = torch._VF.gru(
                    ordered.unsqueeze(0),
                    initial[None, None],
                    list(gru),
                    True,
                    1,
                    0.0,
                    True,
                    False,
                    True,
                )
                states = [hidden[0, 0]]
                for j, i in enumerate(extensions):
                    states.append(contexts[i] + F.linear(self.features[j], *tokens[j]))
                latents = [
                    _read(torch.stack(states[: j + 1]), qs[j], reads[j], mem.norm) for j in range(n)
                ]
                w1, b1, w2, b2 = head
                result = F.linear(F.gelu(F.linear(torch.stack(latents), w1, b1)), w2, b2).squeeze(
                    -1
                )
                return result[self.route[4]] if len(self.route) > 4 else result

            def backward():
                grads = torch.autograd.grad(forward(), inputs, self.upstream)
                return torch.cat([g.reshape(-1) for g in grads])

            if fit:
                self.target = query.new_zeros(())
                self.scale = query.new_ones(())

                def fit_step():
                    # The PPO objective averages the prefix errors at each
                    # site before summing sites. Differentiate this very term
                    # using the upstream derivative of the minibatch division.
                    values = forward()
                    term = (values - self.target).square().mean()
                    grads = torch.autograd.grad(term, inputs, self.scale)
                    # Autograd receives the initial state and the repeated
                    # query on distinct edges. Only the latter is site-local.
                    q = grads[2]
                    for other in grads[3 : 2 + n]:
                        q = q + other
                    # Preserve the scalar error alongside its local derivatives.
                    # A replay can then save all four with one device copy.
                    local = torch.cat((grads[0].reshape(-1), grads[1], q, term.detach().view(1)))
                    weights = torch.cat([g.reshape(-1) for g in grads[2 + n :]])
                    return values.detach(), local, weights

            for _ in range(3):
                backward()
                if fit:
                    fit_step()
            stream.synchronize()
            self.forward_graph.capture_begin()
            try:
                self.output = forward().detach()
            finally:
                self.forward_graph.capture_end()
            self.backward_graph.capture_begin(pool=self.forward_graph.pool())
            try:
                self.flat_grad = backward()
            finally:
                self.backward_graph.capture_end()
            if fit:
                self.fit_graph = torch.cuda.CUDAGraph()
                self.fit_graph.capture_begin(pool=self.forward_graph.pool())
                try:
                    self.fit_values, self.fit_row, flat = fit_step()
                finally:
                    self.fit_graph.capture_end()
                self.local, self.term = self.fit_row[:-1], self.fit_row[-1]
                self.fit_grads = flat.split(self.segments[2 + n :])
        caller.wait_stream(stream)

    def load(self, route, features, groups, query, *, previous=None):
        # Scoped to one synchronous fit. Other forward/backward paths always
        # reload the entire route, including the first use of each plan.
        if (
            previous is not None
            and route[1] is previous[1]
            and route[2] is previous[2]
            and route[3] is previous[3]
        ):
            self.route[0].copy_(route[0])
            start = 4
        else:
            start = 0
        for dst, src in zip(self.route[start:], route[start:], strict=True):
            dst.copy_(src)
        self.features.copy_(features)
        self.groups.copy_(groups)
        self.query.copy_(query)

    def forward(self, *inputs):
        self.load(*inputs)
        self.forward_graph.replay()
        return self.output.clone()


class CriticSiteGraphs:
    """Keep a bounded set of common local layouts for one critic phase."""

    def __init__(self, critic, *, pack=False, fit=False, typed=False):
        self.plans = {}
        self.pack = pack
        self.fit = fit and pack
        self.typed = typed and self.fit
        self.orders = {}
        self.packed_hits = 0
        self.counts = Counter()
        self.hits = 0
        self.stream = None
        self.memory_limited = False
        mem = critic.memory
        device = critic.group_type.weight.device
        if (
            type(critic) is not PrefixCritic
            or type(mem) is not PrefixMemory
            or device.type != "cuda"
            or not standard_gru(mem.order_encoder)
            or not standard_constraints(critic.connections)
            or any(name in vars(mem) for name in ("start", "read", "extend", "token_features"))
            or any(
                type(m) is not torch.nn.Linear or m.bias is None
                for m in (mem.token, mem.key, mem.query, mem.value)
            )
            or type(mem.norm) is not torch.nn.LayerNorm
            or mem.norm.weight is None
            or mem.norm.bias is None
            or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
            or module_hooks._global_backward_hooks
            or module_hooks._global_backward_pre_hooks
            or any(
                p.dtype != torch.float32
                or p.device != device
                or not p.requires_grad
                or p._backward_hooks
                or p._post_accumulate_grad_hooks
                for p in critic.parameters()
            )
            or any(
                m._forward_hooks
                or m._forward_pre_hooks
                or m._backward_hooks
                or m._backward_pre_hooks
                or "forward" in vars(m)
                for m in critic.modules()
            )
        ):
            return
        self.stream = _capture_stream(device)

    def _sequences(self, critic):
        # The memory, head and precision are common to one prefix_values call.
        # Recheck them on the next call, even on a hit in the layout plans.
        sequences = critic._sequence_graphs
        if (
            self.stream is None
            or sequences is None
            or not sequences.supports(critic)
            or torch.is_inference_mode_enabled()
            or not critic.memory.order_encoder.training
        ):
            return None
        return sequences

    def _layout(self, sequences, context, route, trace):
        if sequences is None or route is None or not context or not trace.order:
            return None
        packed = sequences.inputs.get(id(trace))
        if packed is None:
            return None
        features, picks = packed
        # prepare stores one feature row per applicable choice, including
        # forced choices. Skipped positions are represented only in picks.
        length = len(features)
        if not 1 <= length <= 6 or length >= sequences.max_length or len(context) > 6:
            return None
        indices = {k: j for j, k in enumerate(context)}
        order = tuple(indices[k] for k in trace.order)
        permutation = ()
        if (
            self.typed
            and 1 < len(order) == len(context) == len(indices)
            and len(set(order)) == len(order)
        ):
            # Only a complete bijection has a gather-only inverse. Partial
            # orders and repeated IDs retain the original graph signature.
            permutation = order
            order = None
            indices = {k: j for j, k in enumerate(trace.order)}
        extensions = tuple(indices[c.group_id] for c in trace.choices if c.stage != "inapplicable")
        key = (
            tuple((r.shape, r.stride()) for r in route),
            features.stride(),
            order,
            extensions,
            len(picks) if self.pack else None,
        )
        return _Layout(key, features, picks, permutation)

    def inputs(self, route, layout):
        if not self.pack:
            return route
        route = (*route, layout.picks)
        order = layout.permutation
        if not order:
            return route
        if order not in self.orders:
            # At most six groups. Transfers happen only once per distinct
            # permutation, outside capture and on the replay stream.
            inverse = tuple(order.index(i) for i in range(len(order)))
            indices = torch.tensor((order, inverse), dtype=torch.long, device="cpu", pin_memory=True)
            self.orders[order] = indices.to(self.stream.device, non_blocking=True)
        return (*route, self.orders[order])

    def _layouts(self, critic, sites, groups, routes, traces):
        sequences = self._sequences(critic)
        if sequences is None:
            return None
        layouts = []
        for site, row, route in zip(sites, groups, routes, strict=True):
            ids = tuple(g.group_id for g in row)
            layout = self._layout(sequences, ids, route, traces[site])
            if layout is None or layout.key not in self.plans or len(set(ids)) != len(ids):
                return None
            layouts.append(layout)
        return layouts

    def fixed_values(
        self, critic, sites, groups, routes, traces, queries, group_graphs, rows, counts
    ):
        """Replay the same group means after the last critic update, without autograd."""
        if not self.typed or not self.plans or torch.is_grad_enabled():
            return None
        layouts = self._layouts(critic, sites, groups, routes, traces)
        if layouts is None:
            return None
        tokens = group_graphs.prepare(critic, rows, counts, groups, fixed=True)
        if tokens is None:
            return None
        values = {}
        for i, site in enumerate(sites):
            layout = layouts[i]
            plan = self.plans[layout.key]
            route = self.inputs(routes[i], layout)
            values[site] = plan.forward(route, layout.features, tokens[i], queries[i])
        self.hits += len(sites)
        return values

    def packed_step(self, critic, sites, groups, routes, traces, queries):
        """Fuse parallel parameter edges only if every site uses a captured plan.

        A mix of ungrouped and grouped edges can reorder contributions to the
        same parameter. Keep the whole step on the original path in that case.
        The PPO loop backpropagates one transition before producing another.
        """
        if not self.pack or not self.plans or not torch.is_grad_enabled():
            return None
        layouts = self._layouts(critic, sites, groups, routes, traces)
        if layouts is None:
            return None

        def pack(*layers):
            return torch.cat([p.reshape(-1) for layer in layers for p in layer.parameters()])

        memory = critic.memory
        joint = pack(critic.connections, memory.order_encoder)
        token = pack(memory.token)
        head = pack(critic.value_head)
        read = pack(memory.key, memory.query, memory.value, memory.norm)
        edges = {
            n: (joint, *((token,) * (n - 1)), head, *((read,) * n))
            for n in {self.plans[row.key].n for row in layouts}
        }
        # Two banks preserve the distinction between the initial state and
        # the repeated query. Each bank has just one backward to the matrix.
        return _Step(layouts, edges, queries.unbind(), queries.unbind())

    def values(self, critic, context, route, trace, queries, i, step=None):
        layout = (
            step.layouts[i]
            if step is not None
            else self._layout(self._sequences(critic), context, route, trace)
        )
        if layout is None:
            return None
        key, features, picks, _ = layout
        plan = self.plans.get(key)
        if plan is None:
            if self.memory_limited or len(self.plans) >= 5:
                return None
            self.counts[key] += 1
            if self.counts[key] < 6 or not torch.is_grad_enabled():
                return None
        route = self.inputs(route, layout)
        groups = torch.stack(tuple(context.values()))
        initial = queries[i] if step is None else step.initial[i]
        if plan is None:
            if torch.cuda.mem_get_info(self.stream.device)[0] < 768 * 2**20:
                # Do not poll free VRAM per site for the rest of the phase.
                self.memory_limited = True
                return None
            plan = self.plans[key] = _Plan(
                critic, route, features, groups, initial, key[2], key[3], self.stream, self.fit
            )
        self.hits += 1
        if torch.is_grad_enabled():
            weights = plan.weights
            if step is not None:
                weights = step.edges[plan.n]
                self.packed_hits += 1
            query = queries[i] if step is None else step.queries[i]
            result = _Site.apply(
                plan,
                step is not None,
                route,
                features,
                groups,
                initial,
                *((query,) * plan.n),
                *weights,
            )
        else:
            result = plan.forward(route, features, groups, initial)
        return result if self.pack else result[picks]

    def close(self):
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        self.plans.clear()
        self.orders.clear()
        self.counts.clear()
        self.stream = None
