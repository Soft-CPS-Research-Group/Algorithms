"""Prepare V5 actor inventories and local electrical connections in snapshot order."""

from dataclasses import dataclass
from itertools import chain
from weakref import ref

import torch

from algorithms.ti_marl.policy.joint import (
    ConstraintMessages,
    JointActor,
    PrefixMemory,
    SiteInventory,
)
from algorithms.ti_marl.policy.networks import TypedSnapshotEncoder


@dataclass(frozen=True)
class _Prepared:
    inventory: torch.Tensor
    connections: tuple


class ActorRoutes:
    """Own only constant inputs for one decision or one actor update."""

    def __init__(self, actor):
        self.owner = ref(actor)
        self.entries = {}
        self.group_inputs = {}

    def close(self):
        self.entries.clear()
        self.group_inputs.clear()
        self.owner = None

    def get(self, actor, snapshot, groups_by_site, local):
        if (
            self.owner is None
            or self.owner() is not actor
            or type(actor) is not JointActor
            or actor.variant != "V5-Choice-Critic"
            or actor.fixed_allocation_modes is not None
            or actor.charger_only
            or type(actor.connections) is not ConstraintMessages
            or type(actor.site_inventory) is not SiteInventory
            or local.device.type not in ("cpu", "cuda")
            or local.dtype != torch.float32
            or local.device != actor.site_inventory.weight.device
            or torch.is_autocast_enabled(local.device.type)
            or torch.is_inference_mode_enabled()
            or not snapshot.agent_ids
            or len(groups_by_site) != len(snapshot.agent_ids)
        ):
            return None
        # groups_for returns the original, ordered tuples of this snapshot.
        # A filtered or reordered view cannot safely reuse its routes.
        if any(
            groups is not snapshot.groups_for(site)
            for site, groups in zip(snapshot.agent_ids, groups_by_site, strict=True)
        ):
            return None
        key = id(snapshot)
        if key not in self.entries:
            data = self._pack(actor, snapshot, groups_by_site, local)
            # Keep the immutable snapshot alive to prevent identity reuse.
            self.entries[key] = (snapshot, data)
        data = self.entries[key][1]
        return data if data.inventory.device == local.device else None

    @staticmethod
    def _pack(actor, snapshot, groups_by_site, local):
        limits = {}
        for limit in snapshot.constraints:
            limits.setdefault(limit.owner_agent_id, []).append(limit)

        # Preserve the alignment of independently allocated CUDA matrices.
        # One upload, with no change to the shape or order of any reduction.
        numbers = []

        def append(rows):
            numbers.extend([0.0] * (-len(numbers) % 64))
            first = len(numbers)
            numbers.extend(chain.from_iterable(rows))
            return slice(first, len(numbers)), len(rows)

        inventory = append(actor.site_inventory._rows(groups_by_site))
        routes = []
        for site, groups in zip(snapshot.agent_ids, groups_by_site, strict=True):
            keys = tuple(dict.fromkeys(group.group_id for group in groups))
            edges, fields = actor.connections._fields(keys, limits.get(site, ()))
            routes.append((append(edges), append(fields)) if edges else None)

        packed = local.new_tensor(numbers)

        def matrix(span):
            section, rows = span
            return packed[section].view(rows, -1)

        def prepare(route):
            if route is None:
                return None
            edges, fields = route
            return matrix(fields), *actor.connections._routing(matrix(edges))

        return _Prepared(matrix(inventory), tuple(map(prepare, routes)))


@dataclass(frozen=True)
class _GroupInputs:
    requests: torch.Tensor
    types: torch.Tensor
    positions: torch.Tensor
    active: torch.Tensor
    active_requests: torch.Tensor
    part_padding: torch.Tensor
    group_padding: torch.Tensor
    rows: tuple

    def _padded(self, actor, encoded, width):
        # Preserve one embedding per nonempty group and the original creation
        # order. Drop temporary rows immediately after stacking, avoiding a
        # chain of full padded tensor copies in CopySlices.backward.
        zero = encoded.new_zeros((width, actor.d_model))
        rows = []
        for section, indices in self.rows:
            count = indices.numel()
            if not count:
                rows.append(zero)
                continue
            row = encoded[section] + actor.group_observation_relation_embedding(indices)
            rows.append(row if count == width else torch.cat((row, zero[count:])))
        return torch.stack(rows)

    def contexts(self, actor, local, encoded):
        base = local[self.requests] + actor.group_embedding(self.types)
        width = self.part_padding.shape[1]
        if width:
            attended = torch.zeros_like(base)
            if self.active.numel():
                padded = self._padded(actor, encoded, width)
                cross, _ = actor.group_observation_attention(
                    base[self.active].unsqueeze(1),
                    padded[self.active],
                    padded[self.active],
                    key_padding_mask=self.part_padding[self.active],
                    need_weights=False,
                )
                attended[self.active] = cross.squeeze(1)
            base = actor.group_observation_norm(base + attended)

        padded = base.new_zeros((*self.group_padding.shape, actor.d_model))
        padded[self.requests, self.positions] = base
        active = self.active_requests
        output = torch.zeros_like(padded)
        # Keep distinct indexing operations for Q, K, V and the residual.
        attention, _ = actor.group_attention(
            padded[active],
            padded[active],
            padded[active],
            key_padding_mask=self.group_padding[active],
            need_weights=False,
        )
        output[active] = actor.group_norm(padded[active] + attention)
        return output[self.requests, self.positions]


def _pack_groups(actor, groups_by_request, parts_by_request, device):
    indices, types, positions, active, sites, sections, relations = [], [], [], [], [], [], []
    offset = 0
    for i, (groups, parts) in enumerate(zip(groups_by_request, parts_by_request, strict=True)):
        if groups:
            sites.append(i)
        for j, group in enumerate(groups):
            if parts:
                active.append(len(indices))
            indices.append(i)
            types.append(actor.group_index[group.group_type])
            positions.append(j)
            sections.append(slice(offset, offset + len(parts)))
            relations.extend(actor._group_part_relation(group, part) for part in parts)
        offset += len(parts)
    if not indices:
        return None
    sizes = [len(g) for g in groups_by_request]
    widths = [len(parts_by_request[i]) for i in indices]
    max_groups = max(sizes)
    max_parts = max(map(len, parts_by_request))
    # Include columns and lengths so the device constructs both boolean masks
    # without transferring a dense int64 matrix or querying a CUDA scalar.
    fields = (
        indices,
        types,
        positions,
        active,
        sites,
        widths,
        sizes,
        range(max(max_parts, max_groups)),
        relations,
    )
    packed = torch.tensor(list(chain.from_iterable(fields)), dtype=torch.long, device=device)
    requests, kinds, places, rows, owners, part_sizes, group_sizes, cols, rel = packed.split(
        [len(f) for f in fields]
    )
    return _GroupInputs(
        requests,
        kinds,
        places,
        rows,
        owners,
        cols[:max_parts] >= part_sizes[:, None],
        cols[:max_groups] >= group_sizes[:, None],
        tuple(zip(sections, rel.split(widths), strict=True)),
    )


def actor_group_inputs(actor, requests, groups, local, preencoded_parts):
    """Prepare only the exact policy view passed to the standard V5 actor."""
    if (
        type(actor) is not JointActor
        or not actor.action_cuda
        or type(actor.memory) is not PrefixMemory
        or type(actor.encoder) is not TypedSnapshotEncoder
        or actor.variant != "V5-Choice-Critic"
        or actor.independent
        or actor.fixed_allocation_modes is not None
        or actor.charger_only
        or actor.group_context_kind != "action_conditioned"
        or local.device.type not in ("cpu", "cuda")
        or local.dtype != torch.float32
        or torch.is_autocast_enabled(local.device.type)
        or torch.is_inference_mode_enabled()
        or not requests
        or preencoded_parts is None
    ):
        return None
    snapshot = requests[0][0]
    parts, encoded = preencoded_parts
    if (
        encoded.device != local.device
        or encoded.dtype != torch.float32
        or len(parts) != len(requests)
        or len(groups) != len(requests)
        or len(requests) != len(snapshot.agent_ids)
        or any(
            frame is not snapshot or site != expected or row is not snapshot.groups_for(site)
            for (frame, site), expected, row in zip(
                requests, snapshot.agent_ids, groups, strict=True
            )
        )
    ):
        return None
    routes = actor._routes
    if routes is not None:
        if type(routes) is not ActorRoutes or routes.owner is None or routes.owner() is not actor:
            return None
        entry = routes.group_inputs.get(id(snapshot))
        if entry is not None and entry[1] is parts and entry[2].requests.device == local.device:
            return entry[2]
    for site, row in zip(snapshot.agent_ids, parts, strict=True):
        visible = tuple(p for p in snapshot.parts_for(site) if p.policy_input)
        if len(visible) != len(row) or any(p is not q for p, q in zip(visible, row)):
            return None
    data = _pack_groups(actor, groups, parts, local.device)
    if routes is not None and data is not None:
        routes.group_inputs[id(snapshot)] = snapshot, parts, data
    return data
