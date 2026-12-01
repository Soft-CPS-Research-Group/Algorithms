"""Bound the working set of charging archive preparation to a step and a minibatch."""

from __future__ import annotations

import struct
import tempfile
import zlib
from array import array

import numpy as np


def episode_items(path):
    """Emit one raw step at a time, then the episode metadata irrespective of key order."""
    import ijson
    from ijson.common import ObjectBuilder

    with open(path, "rb") as stream:
        metadata = step = None
        has_steps = False
        for prefix, event, value in ijson.parse(stream, multiple_values=True, use_float=True):
            if prefix == "" and event == "start_map":
                metadata, has_steps = ObjectBuilder(), False
            if metadata is None:
                raise ValueError("GNN-DT archives require a sequence of episode objects")
            if prefix == "" and event == "map_key" and value == "steps":
                if has_steps:
                    raise ValueError("Duplicate GNN-DT steps array")
                continue
            if prefix == "steps":
                if event == "start_array":
                    has_steps = True
                elif event != "end_array":
                    raise ValueError("GNN-DT steps must be an array")
                continue
            if prefix == "steps.item" or prefix.startswith("steps.item."):
                if prefix == "steps.item" and event == "start_map":
                    step = ObjectBuilder()
                if step is None:
                    raise ValueError("Expected a GNN-DT step object")
                step.event(event, value)
                if prefix == "steps.item" and event == "end_map":
                    yield "step", step.value
                    step = None
                continue
            metadata.event(event, value)
            if prefix == "" and event == "end_map":
                if not has_steps:
                    raise ValueError("Missing GNN-DT steps")
                yield "episode", metadata.value
                metadata = None


_HEADER = struct.Struct("<III")


class GraphStore:
    """One private temporary file of validated sparse graphs, shared by every site block."""

    def __init__(self, width):
        self.file = tempfile.TemporaryFile()
        self.width = width

    def append(self, graph):
        features = np.asarray(graph["features"], dtype="<f4")
        actions = np.asarray(graph["actions"], dtype="<f4")
        targets = np.asarray(graph["targets"], dtype="<f4")
        active = np.asarray(graph["active"])
        edges = np.asarray(graph["edges"])
        nodes = len(features)
        if (
            not nodes
            or features.shape != (nodes, self.width)
            or not np.isfinite(features).all()
            or active.shape != (nodes,)
            or not np.isin(active, (0, 1)).all()
            or any(
                a.shape != (nodes,) or not ((a >= 0) & (a <= 1)).all() for a in (actions, targets)
            )
        ):
            raise ValueError("Invalid GNN-DT graph or reward")
        if edges.size and (
            edges.ndim != 2
            or edges.shape[1] != 2
            or edges.dtype.kind not in "iu"
            or edges.min() < 0
            or edges.max() >= nodes
        ):
            raise ValueError("GNN-DT edge is outside its node inventory or has invalid shape")
        types = features[:, :4]
        if not np.isin(types, (0, 1)).all() or not (types.sum(1) == 1).all():
            raise ValueError("Invalid GNN-DT node type")
        kinds = types.argmax(1)
        inactive = ~active.astype(bool)
        if (
            kinds[0] != 0
            or np.count_nonzero(kinds == 0) != 1
            or np.any((kinds != 2) & ~inactive)
            or np.any(actions[inactive])
            or np.any(targets[inactive])
        ):
            raise ValueError("GNN-DT active decisions must belong to connected EV nodes")
        neighbours = [set() for _ in range(nodes)]
        for left, right in edges:
            if right in neighbours[left] or tuple(sorted((kinds[left], kinds[right]))) not in {
                (0, 1),
                (1, 2),
                (1, 3),
            }:
                raise ValueError("Invalid or repeated GNN-DT equipment connection")
            neighbours[left].add(right)
            neighbours[right].add(left)
        for node, kind in enumerate(kinds):
            if (
                (
                    kind == 1
                    and (
                        0 not in neighbours[node]
                        or sum(kinds[n] == 2 for n in neighbours[node]) > 1
                    )
                )
                or (kind == 2 and len(neighbours[node]) != 1)
                or (kind == 3 and not neighbours[node])
            ):
                raise ValueError("Incomplete GNN-DT equipment connection")
        raw = b"".join(
            (
                features.tobytes(),
                actions.tobytes(),
                targets.tobytes(),
                active.astype(np.bool_).tobytes(),
                edges.astype("<i4").tobytes(),
            )
        )
        data = zlib.compress(raw, 1)
        offset = self.file.tell()
        self.file.write(_HEADER.pack(len(data), nodes, edges.size // 2))
        self.file.write(data)
        return offset

    def read(self, offset, rtg, block_step):
        from algorithms.comparators.gnn_dt import frame

        self.file.seek(offset)
        length, nodes, n_edges = _HEADER.unpack(self.file.read(_HEADER.size))
        data = zlib.decompress(self.file.read(length))
        values = np.frombuffer(data, dtype="<f4", count=nodes * (self.width + 2)).copy()
        features = values[: nodes * self.width].reshape(nodes, self.width)
        actions, targets = values[nodes * self.width :].reshape(2, nodes)
        active = np.frombuffer(data, dtype=np.bool_, count=nodes, offset=values.nbytes).copy()
        edges = np.frombuffer(
            data, dtype="<i4", count=n_edges * 2, offset=values.nbytes + nodes
        ).reshape(-1, 2)
        return frame(features, edges, actions, active, rtg, targets, block_step=block_step)


class GraphBlock:
    def __init__(self, store, offsets, returns):
        self.store = store
        self.offsets = offsets
        self.returns = returns

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.store.read(self.offsets[index], self.returns[index], index)


def empty_offsets():
    return array("Q")
