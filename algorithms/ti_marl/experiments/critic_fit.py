"""Fit V5 site prefixes once per transition. The fixed-credit pass stays separate."""

import torch


def fixed_prefix_credit(values, scale):
    """Pack only adjacent differences within each V5 site's recorded prefixes."""
    if len(values) < 8 or torch.is_grad_enabled() or torch.is_autocast_enabled():
        return None
    rows = tuple(values.values())
    device = rows[0].device
    if device.type != "cuda" or any(
        v.ndim != 1 or not v.numel() or v.device != device or v.dtype != torch.float32 for v in rows
    ):
        return None
    lengths = tuple(v.numel() - 1 for v in rows)
    if not any(lengths):
        return None
    after = torch.cat([v[1:] for v in rows])
    before = torch.cat([v[:-1] for v in rows])
    advantages = (after - before) / scale
    return dict(zip(values, advantages.split(lengths), strict=True))


class CriticFit:
    """Own only constant targets for the critic phase of one PPO update."""

    def __init__(self, graphs):
        self.graphs = graphs
        self.entries = {}
        self.scales = {}
        self.adders = {}
        self.totals = ()
        self.hits = 0
        self.matrix_hits = 0
        self.row_hits = 0

    def begin(self, step, target, batch, *, return_values=True):
        if (
            not self.graphs.plans
            or not torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or torch.is_inference_mode_enabled()
        ):
            return None
        # A rollout may reuse a snapshot or a step with different returns.
        # Both the steps and their target dictionaries live until update ends.
        key = id(step), id(target)
        if key not in self.entries:
            sites = step.snapshot.agent_ids
            if (
                not sites
                or not all(step.traces[s].has_policy_decision for s in sites)
                or any(
                    type(target[s]) is not float
                    or not abs(target[s]) <= torch.finfo(torch.float32).max
                    for s in sites
                )
            ):
                self.entries[key] = None
            elif self.graphs.typed:
                host = torch.tensor(
                    [target[s] for s in sites],
                    device="cpu",
                    pin_memory=True,
                    dtype=torch.float32,
                )
                self.entries[key] = host.to(self.graphs.stream.device, non_blocking=True).unbind()
            else:
                self.entries[key] = torch.tensor(
                    [target[s] for s in sites],
                    device=self.graphs.stream.device,
                    dtype=torch.float32,
                ).unbind()
        targets = self.entries[key]
        if targets is None:
            return None
        if batch not in self.scales:
            self.scales[batch] = targets[0].new_ones(()) / batch
        return _Transition(self, targets, self.scales[batch], return_values)

    def accumulate(self, plan, first):
        # Joint constraints/GRU, token, head, read. There is at least one
        # extension in every layout accepted by CriticSiteGraphs.
        n = plan.n
        if not self.totals:
            self.totals = tuple(torch.empty_like(plan.fit_grads[j]) for j in (0, 1, n, n + 1))
        joint, token, head, read = self.totals
        if first:
            # Start by copying each first contribution (including signed zero).
            joint.copy_(plan.fit_grads[0])
            token.copy_(plan.fit_grads[1])
            for other in plan.fit_grads[2:n]:
                token.add_(other)
            head.copy_(plan.fit_grads[n])
            read.copy_(plan.fit_grads[n + 1])
            for other in plan.fit_grads[n + 2 :]:
                read.add_(other)
            return
        adder = self.adders.get(plan)
        if adder is None:
            stream = self.graphs.stream
            caller = torch.cuda.current_stream(stream.device)
            stream.wait_stream(caller)
            with torch.cuda.stream(stream):
                adder = self.adders[plan] = torch.cuda.CUDAGraph()
                adder.capture_begin()
                try:
                    destinations = (joint, *((token,) * (n - 1)), head, *((read,) * n))
                    for dest, grad in zip(destinations, plan.fit_grads, strict=True):
                        dest.add_(grad)
                finally:
                    adder.capture_end()
            caller.wait_stream(stream)
        adder.replay()

    def close(self):
        self.entries.clear()
        self.scales.clear()
        self.adders.clear()
        self.totals = ()
        self.graphs = None


class _Transition:
    """Apply one VJP to the same external graph as the ordinary packed sites."""

    def __init__(self, owner, targets, scale, return_values):
        self.owner = owner
        self.targets = targets
        self.scale = scale
        self.return_values = return_values
        self.ready = False

    @torch.no_grad()
    def evaluate(self, sites, groups, routes, step, matrices=None):
        graphs = self.owner.graphs
        uniform = matrices is not None and all(g.shape == groups[0].shape for g in groups)
        if uniform:
            first = graphs.plans[step.layouts[0].key]
            packed = self.scale.new_empty((len(sites), first.fit_row.numel()))
            local_rows = packed.unbind()
        else:
            terms = self.scale.new_empty(len(sites))
            if matrices is not None:
                local_rows = [None] * len(sites)
        outputs = {}
        loaded = {} if graphs.typed else None
        self.inputs = []
        self.grads = []
        # Match the reverse creation order of the packed site autograd nodes.
        # Keep each use of token and attention weights in the original order.
        last = len(sites) - 1
        for i in reversed(range(len(sites))):
            layout = step.layouts[i]
            plan = graphs.plans[layout.key]
            # Only prepare_routes can share these three immutable matrices.
            # Never assume two sites have the same limits, picks or query.
            previous = loaded.get(plan) if loaded is not None else None
            route = graphs.inputs(routes[i], layout)
            plan.load(route, layout.features, groups[i], step.initial[i], previous=previous)
            if previous is None:
                plan.scale.copy_(self.scale)
            if loaded is not None:
                loaded[plan] = route
            plan.target.copy_(self.targets[i])
            plan.fit_graph.replay()
            if self.return_values:
                outputs[sites[i]] = plan.fit_values.clone()
            n = plan.n
            if uniform:
                local_rows[i].copy_(plan.fit_row)
            else:
                terms[i].copy_(plan.term)
                local = plan.local.clone().split(plan.segments[:3])
                if matrices is None:
                    self.inputs.extend((groups[i], step.initial[i], step.queries[i]))
                    self.grads.extend((local[0].view_as(groups[i]), local[1], local[2]))
                else:
                    local_rows[i] = local
            self.owner.accumulate(plan, first=i == last)
        if matrices is not None:
            # The prior split and unbind backward nodes only concatenate their
            # gradients in site order. Preserve both query edges separately.
            tokens, queries = matrices
            if uniform:
                # The site order is fixed even when prefix lengths differ.
                # Recreate the original contiguous inputs before reduction.
                x, initial, repeated, losses = packed.split((*first.segments[:3], 1), dim=1)
                terms = losses.flatten().contiguous()
                gradients = (
                    x.contiguous().view_as(tokens),
                    initial.contiguous(),
                    repeated.contiguous(),
                )
                self.owner.row_hits += 1
            else:
                token_grad, initial_grad, query_grad = zip(*local_rows, strict=True)
                gradients = (
                    torch.cat(token_grad).view_as(tokens),
                    torch.stack(initial_grad),
                    torch.stack(query_grad),
                )
            self.inputs.extend((tokens, queries, queries))
            self.grads.extend(gradients)
            self.owner.matrix_hits += 1
        edges = step.edges[n]
        self.inputs.extend((edges[0], edges[1], edges[n], edges[n + 1]))
        # A subsequent transition must never overwrite a leaf's .grad.
        self.grads.extend(g.clone() for g in self.owner.totals)
        self.terms = terms
        self.ready = True
        graphs.hits += len(sites)
        graphs.packed_hits += len(sites)
        self.owner.hits += 1
        return {s: outputs[s] for s in sites} if self.return_values else {}

    def backward(self, base_loss):
        terms = self.terms
        if base_loss is not None:
            self.inputs.append(base_loss)
            self.grads.append(self.scale)
            terms = torch.cat((terms, base_loss.detach().reshape(1)))
        loss = terms.sum()
        torch.autograd.backward(self.inputs, self.grads)
        self.inputs.clear()
        self.grads.clear()
        return loss
