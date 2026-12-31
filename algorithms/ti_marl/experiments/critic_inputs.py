"""Prepare immutable V5 site inputs once, preserving each local computation."""

from dataclasses import dataclass
from itertools import chain

import torch

from algorithms.ti_marl.policy.joint import ConstraintMessages, PrefixCritic, SiteInventory
from algorithms.ti_marl.policy.networks import TypedSnapshotEncoder


@dataclass(frozen=True)
class _Prepared:
    inventory: torch.Tensor
    counts: torch.Tensor
    indices: tuple
    connections: tuple


class CriticSiteInputs:
    """Keep local routing and indices only until the fixed-credit pass ends."""

    def __init__(self, critic):
        self.owner = id(critic)
        self.entries = {}

    def close(self):
        self.entries.clear()
        self.owner = None

    def get(self, critic, snapshot, groups_by_site, parts, local):
        if (
            self.owner != id(critic)
            or type(critic) is not PrefixCritic
            or not critic.centralised
            or critic.fixed_allocation
            or critic.charger_only
            or type(critic.encoder) is not TypedSnapshotEncoder
            or type(critic.connections) is not ConstraintMessages
            or type(critic.site_inventory) is not SiteInventory
            or local.device.type not in ("cpu", "cuda")
            or local.dtype != torch.float32
            or torch.is_autocast_enabled(local.device.type)
        ):
            return None
        # A rollout retains its immutable snapshots. Keep a strong reference
        # here too, so a temporary snapshot cannot alias another cache entry.
        key = id(snapshot)
        if key not in self.entries:
            data = self._pack(critic, snapshot, groups_by_site, parts, local)
            self.entries[key] = (snapshot, data)
        return self.entries[key][1]

    @staticmethod
    def _pack(critic, snapshot, groups_by_site, parts, local):
        limits = {}
        for limit in snapshot.constraints:
            limits.setdefault(limit.owner_agent_id, []).append(limit)

        # Two uploads per transition. Keep the start of each matrix aligned
        # like an independently allocated CUDA float32 tensor. In particular
        # no two sites share a reduction or a learned linear projection.
        numbers, positions = [], []

        def append(rows):
            first = len(numbers)
            numbers.extend(chain.from_iterable(rows))
            stop = len(numbers)
            numbers.extend([0.0] * (-stop % 64))
            return slice(first, stop), len(rows)

        inventory = append(critic.site_inventory._rows(groups_by_site))
        counts = append([critic._counts(snapshot)])
        routes, selections = [], []
        offset = 0
        for site, groups, observations in zip(
            snapshot.agent_ids, groups_by_site, parts, strict=True
        ):
            indices = []
            for group in groups:
                start = len(positions)
                positions.extend(critic._part_indices(group, observations, offset))
                indices.append(slice(start, len(positions)))
            selections.append(indices)
            offset += len(observations)
            keys = tuple(dict.fromkeys(group.group_id for group in groups))
            edges, fields = critic.connections._fields(keys, limits.get(site, ()))
            routes.append((append(edges), append(fields)) if edges else None)

        packed = local.new_tensor(numbers)
        picks = torch.tensor(positions, dtype=torch.long, device=local.device)

        def matrix(span):
            section, rows = span
            return packed[section].view(rows, -1)

        def prepare_route(route):
            if route is None:
                return None
            edges, fields = route
            return matrix(fields), *critic.connections._routing(matrix(edges))

        return _Prepared(
            inventory=matrix(inventory),
            counts=matrix(counts)[0],
            indices=tuple(tuple(picks[s] for s in site) for site in selections),
            connections=tuple(map(prepare_route, routes)),
        )
