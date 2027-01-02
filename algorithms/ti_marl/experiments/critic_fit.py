"""Fit V5 site prefixes once per transition. The fixed-credit pass stays separate."""

import torch


class CriticFit:
    """Own only constant targets for the critic phase of one PPO update."""

    def __init__(self, graphs):
        self.graphs = graphs
        self.entries = {}
        self.scales = {}
        self.adders = {}
        self.totals = ()
        self.hits = 0

    def begin(self, step, target, batch):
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
        return _Transition(self, targets, self.scales[batch])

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

    def __init__(self, owner, targets, scale):
        self.owner = owner
        self.targets = targets
        self.scale = scale
        self.ready = False

    @torch.no_grad()
    def evaluate(self, sites, groups, routes, step):
        graphs = self.owner.graphs
        terms = self.scale.new_empty(len(sites))
        outputs = {}
        self.inputs = []
        self.grads = []
        # Match the reverse creation order of the packed site autograd nodes.
        # Keep each use of token and attention weights in the original order.
        last = len(sites) - 1
        for i in reversed(range(len(sites))):
            layout = step.layouts[i]
            plan = graphs.plans[layout.key]
            plan.load(graphs.inputs(routes[i], layout), layout.features, groups[i], step.initial[i])
            plan.target.copy_(self.targets[i])
            plan.scale.copy_(self.scale)
            plan.fit_graph.replay()
            outputs[sites[i]] = plan.fit_values.clone()
            terms[i].copy_(plan.term)
            n = plan.n
            local = plan.local.clone().split(plan.segments[:3])
            self.inputs.extend((groups[i], step.initial[i], step.queries[i]))
            self.grads.extend((local[0].view_as(groups[i]), local[1], local[2]))
            self.owner.accumulate(plan, first=i == last)
        edges = step.edges[n]
        self.inputs.extend((edges[0], edges[1], edges[n], edges[n + 1]))
        # A subsequent transition must never overwrite a leaf's .grad.
        self.grads.extend(g.clone() for g in self.owner.totals)
        self.terms = terms
        self.ready = True
        graphs.hits += len(sites)
        graphs.packed_hits += len(sites)
        self.owner.hits += 1
        return {s: outputs[s] for s in sites}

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
