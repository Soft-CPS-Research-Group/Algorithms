"""Charging-only GNN Decision Transformer with ragged offline trajectories."""

import json
import math
from bisect import bisect_right
from collections import Counter, deque
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from algorithms.agents.baseline_policies import NormalTargetPolicy, RBCSmartLocalPolicy
from algorithms.agents.milp_policy import MILPPolicy
from algorithms.comparators.archive_source import (
    check_source,
    civil_interval,
    collect_source,
    read_sources,
    verify_operating_assets,
)
from algorithms.comparators.constructor import MODES
from algorithms.comparators.graph_archive import (
    GraphBlock,
    GraphStore,
    empty_offsets,
    episode_items,
)
from algorithms.comparators.interface import (
    ComparatorInterface,
    preparation_artifact,
)
from algorithms.comparators.reduced_views import site_fields
from algorithms.comparators.rule_inputs import ChargerRule, RuleInputs
from algorithms.configuration.comparators import GNNDTSettings
from algorithms.offline_rl.checkpoint_utils import atomic_save
from algorithms.ti_marl.learning.operating_reward import operating_reward
from algorithms.ti_marl.runtime.charging_view import (
    CHARGER_FIELDS,
    EV_FIELDS,
    PANEL_FORECAST_SIZE,
    PANEL_METER_SIZE,
    SITE_FIELDS,
    charger_capability_values,
    forecast_vector,
    meter_records,
    meter_vector,
    site_meter_records,
)
from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

TEACHERS = {"bau", "local_rbc", "ideal_optimisation"}
GRAPH_SCHEMA = "charging-graph-v5"
NODE_TYPES = 4  # Site, charger, connected EV and shared charging group.


def feature_width(fields):
    return (
        NODE_TYPES
        + PANEL_METER_SIZE * max(map(len, (fields, CHARGER_FIELDS, EV_FIELDS)))
        + PANEL_FORECAST_SIZE
    )


@dataclass
class GraphFrame:
    features: torch.Tensor
    adjacency: torch.Tensor
    actions: torch.Tensor
    active: torch.Tensor
    rtg: float
    targets: torch.Tensor
    block_step: int
    # Owned by this frame, evicted with the history deque and never exported.
    _encoded: tuple | None = field(default=None, init=False, repr=False, compare=False)


def frame(features, edges, actions, active, rtg, targets=None, *, block_step=0):
    x = torch.as_tensor(features, dtype=torch.float32)
    a = torch.eye(len(x))
    for i, j in edges:
        if not (0 <= i < len(x) and 0 <= j < len(x)):
            raise ValueError(f"GNN-DT edge {(i, j)} lies outside its {len(x)} nodes")
        a[i, j] = a[j, i] = 1
    normaliser = a.sum(-1).rsqrt()
    return GraphFrame(
        x,
        normaliser[:, None] * a * normaliser[None, :],
        torch.as_tensor(actions, dtype=torch.float32),
        torch.as_tensor(active, dtype=torch.bool),
        rtg,
        torch.as_tensor(actions if targets is None else targets, dtype=torch.float32),
        block_step,
    )


class GraphDT(nn.Module):
    """State and action GCNs, causal temporal attention and node-wise dot-product outputs."""

    def __init__(self, settings, fields):
        super().__init__()
        width = settings.width
        self.node_embeddings = nn.ModuleList(
            nn.Linear(feature_width(fields), width) for _ in range(NODE_TYPES)
        )
        self.states = nn.ModuleList(nn.Linear(width, width) for _ in range(3))
        self.actions = nn.ModuleList(
            [nn.Linear(1, width), nn.Linear(width, width), nn.Linear(width, width)]
        )
        self.returns = nn.Linear(1, width)
        self.positions = nn.Embedding(settings.return_horizon_steps, width)
        self.input_norm = nn.LayerNorm(width)
        self.modality = nn.Parameter(torch.zeros(3, width))
        layer = nn.TransformerEncoderLayer(
            width, settings.heads, width * 4, dropout=0, batch_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, 3)
        self.output = nn.Linear(width, width)

    @staticmethod
    def _gcn(layers, nodes, adjacency):
        for i, layer in enumerate(layers):
            nodes = layer(adjacency @ nodes)
            if i + 1 < len(layers):
                nodes = F.relu(nodes)
        return nodes

    def _encode_frame(self, sample):
        kinds = sample.features[:, :NODE_TYPES].argmax(dim=1)
        embedded = sample.features.new_zeros((len(kinds), self.positions.embedding_dim))
        for kind, layer in enumerate(self.node_embeddings):
            mask = kinds == kind
            embedded[mask] = F.relu(layer(sample.features[mask]))
        nodes = self._gcn(self.states, embedded, sample.adjacency)
        ai = sample.active.nonzero().flatten()
        if len(ai):
            # The published action GCN connects every pair of active EVs. Its
            # symmetrically normalised adjacency has entries 1 / n, independent
            # of the physical state graph or the ordering of the chargers.
            actions = sample.actions[ai, None]
            action_adjacency = actions.new_full((len(ai), len(ai)), 1.0 / len(ai))
            act = self._gcn(self.actions, actions, action_adjacency).mean(0)
        else:
            act = nodes.new_zeros(nodes.shape[-1])
        rtg = self.returns(nodes.new_tensor([math.asinh(sample.rtg)]))
        return nodes, (rtg, nodes.mean(0), act)

    def _encoder_signature(self):
        modules = (self.node_embeddings, self.states, self.actions, self.returns)
        return torch.get_num_threads(), tuple(
            (id(p), p._version) for module in modules for p in module.parameters()
        )

    def forward(self, sequence, *, latest=False):
        states, tokens = [], []
        # Only settled history has the metered actions. Never cache the current
        # graph with the zero action placeholders used before dispatch.
        reuse = (
            latest and not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled(sequence[0].features.device.type)
        )
        signature = self._encoder_signature() if reuse else None
        for i, sample in enumerate(sequence):
            inputs = (sample.features, sample.adjacency, sample.actions, sample.active)
            if reuse and i < len(sequence) - 1 and not any(map(torch.is_inference, inputs)):
                key = (signature, sample.rtg, tuple((id(x), x._version) for x in inputs))
                if sample._encoded is None or sample._encoded[0] != key:
                    sample._encoded = key, self._encode_frame(sample)[1]
                tokens.extend(sample._encoded[1])
            else:
                nodes, block = self._encode_frame(sample)
                states.append(nodes)
                tokens.extend(block)
        tokens = torch.stack(tokens)
        steps = torch.tensor([sample.block_step for sample in sequence], device=tokens.device)
        pos = self.positions(steps).repeat_interleave(3, dim=0)
        tokens = self.input_norm(tokens + pos + self.modality.repeat(len(sequence), 1))
        mask = torch.ones(len(tokens), len(tokens), dtype=torch.bool, device=tokens.device).triu(1)
        encoded = self.temporal(tokens.unsqueeze(0), mask=mask)[0, 1::3]
        if latest:
            states, encoded = states[-1:], encoded[-1:]
        return [
            torch.sigmoid(nodes @ self.output(context) / math.sqrt(nodes.shape[-1]))
            for nodes, context in zip(states, encoded, strict=True)
        ]


def load_trajectories(
    path,
    gamma,
    *,
    horizon,
    manifest,
    split,
    fields,
    reward_contract,
    total=None,
    balanced=False,
    resources=None,
):
    """One JSONL episode per line, with an explicit raw graph and reward at each interval."""
    windows, counts, intervals = [], Counter(), Counter()
    information_intervals = set()
    episode_counts = Counter()
    full_block_returns = []
    source_records = []
    unique_episodes = set()
    store = GraphStore(feature_width(fields))
    if resources is not None:
        resources.callback(store.file.close)
    source_indices, rewards, offsets = [], [], {}
    try:
        for kind, row in episode_items(path):
            if kind == "step":
                sites = row["site_graphs"]
                if not offsets:
                    offsets = {site: empty_offsets() for site in sites}
                if not sites or offsets.keys() != sites.keys():
                    raise ValueError("Teacher trajectories must cover the declared Stage 1 sites")
                for site, graph in sites.items():
                    offsets[site].append(store.append(graph))
                source_indices.append(row["absolute_time_step"])
                rewards.append(float(row["reward"]))
                continue
            if row.get("graph_schema") != GRAPH_SCHEMA:
                raise ValueError(
                    "Regenerate the GNN-DT archive with the matched charging-panel observation and source contract"
                )
            teacher = row["source"]
            if teacher not in TEACHERS or not rewards:
                raise ValueError("Invalid GNN-DT source or empty trajectory")
            origin = row["provenance"]
            check_source(origin, manifest, teacher=teacher)
            if row.get("reward_contract") != reward_contract:
                raise ValueError("GNN-DT collected and fitted reward definitions differ")
            if row["split"] != split or tuple(row["site_fields"]) != tuple(fields):
                raise ValueError("GNN-DT archive split or observation contract differs")
            source_records.append(origin)
            identity = (origin["producer"], origin["input_identity"], source_indices[0])
            if identity in unique_episodes:
                raise ValueError("GNN-DT archive repeats a teacher episode")
            unique_episodes.add(identity)
            if source_indices != list(range(source_indices[0], source_indices[0] + len(rewards))):
                raise ValueError("GNN-DT intervals must be chronological and consecutive")
            if not (
                row["eligible_start"]
                <= source_indices[0]
                <= source_indices[-1]
                < row["continuation_end_exclusive"]
                <= row["eligible_end_exclusive"]
            ):
                raise ValueError(
                    "Trajectory or teacher continuation leaves the eligible data block"
                )
            if (
                teacher == "ideal_optimisation"
                and row["continuation_end_exclusive"] < source_indices[-1] + 97
            ):
                raise ValueError("Ideal-information archive requires the teacher commitment tail")
            episode_counts[teacher] += 1
            civil_times = [
                civil_interval(origin, t, split, continuation=t > source_indices[-1])
                for t in range(source_indices[0], row["continuation_end_exclusive"])
            ]
            information_intervals.update(civil_times)
            counts[teacher] += len(rewards)
            intervals.update((teacher, t) for t in civil_times[: len(rewards)])
            if set(offsets) != set(origin["members"]):
                raise ValueError("Teacher trajectories must cover the declared Stage 1 sites")
            for start in range(0, len(rewards), horizon):
                end = min(start + horizon, len(rewards))
                returns = rewards[start:end]
                rtg = 0.0
                for index in reversed(range(len(returns))):
                    rtg = returns[index] + gamma * rtg
                    if not math.isfinite(rtg):
                        raise ValueError("Invalid GNN-DT reward in the trajectory")
                    returns[index] = rtg
                if len(returns) == horizon:
                    full_block_returns.append(returns)
                for site_offsets in offsets.values():
                    windows.append(GraphBlock(store, site_offsets[start:end], returns))
            source_indices, rewards, offsets = [], [], {}
    except BaseException:
        store.file.close()
        raise
    if not windows:
        raise ValueError("GNN-DT archive is empty")
    if total is not None and sum(counts.values()) != total:
        raise ValueError("GNN-DT archive transition count differs from the common training budget")
    if balanced and (set(counts) != TEACHERS or len(set(counts.values())) != 1):
        raise ValueError("GNN-DT needs equal transition counts from all three teachers")
    return (
        windows,
        counts,
        intervals,
        information_intervals,
        episode_counts,
        full_block_returns,
        source_records,
    )


class GNNDT(ComparatorInterface):
    supports_dynamic_topology = True
    handles_cross_topology_transitions = True
    requires_deterministic_transition_observation = True

    def __init__(self, config):
        settings = GNNDTSettings.model_validate(config["algorithm"]["hyperparameters"])
        super().__init__(config, settings)
        self.site_fields = tuple(
            dict.fromkeys((*SITE_FIELDS, *site_fields(self.compiler.interface_registry)))
        )
        self.network = GraphDT(settings, self.site_fields)
        self.source_manifest = (
            read_sources(settings.archive_sources_path) if settings.phase != "evaluate" else None
        )
        self.ready = False
        self.target = settings.return_target
        self.penalties = settings.reward_penalties
        self.reward_contract = {
            "reference_sites": settings.reference_sites,
            "penalties": self.penalties.model_dump(),
        }
        self.interval_reward_feedback = SoftCPSRewardFeedback(
            measure_ev_excess=self.penalties.ev_excess_kwh > 0,
            measure_terminal_stock=self.penalties.stationary_terminal_deficit_kwh > 0,
        ).transition_info
        self.rb = ChargerRule(
            {
                **config,
                "algorithm": {
                    "name": "RBCSmartLocalPolicy",
                    "hyperparameters": settings.local_rule.model_dump(exclude_none=True),
                },
            }
        )
        self.rule_inputs = RuleInputs(self.rb)
        self.history = {}
        self.current = {}
        self.gamma = settings.gamma_per_hour**0.25
        self.source = settings.archive_teacher if settings.phase == "collect" else None
        self.teacher = None
        if settings.phase == "collect":
            if self.source == "bau":
                self.teacher = NormalTargetPolicy(
                    {
                        **config,
                        "algorithm": {
                            "name": "NormalTargetPolicy",
                            "hyperparameters": {
                                "storage_min_soc": 0.1,
                                "storage_max_soc": 1.0,
                            },
                        },
                    }
                )
            elif self.source == "local_rbc":
                self.teacher = RBCSmartLocalPolicy(
                    {
                        **config,
                        "algorithm": {
                            "name": "RBCSmartLocalPolicy",
                            "hyperparameters": settings.local_rule.model_dump(exclude_none=True),
                        },
                    }
                )
            elif self.source == "ideal_optimisation" and settings.teacher_solver:
                self.teacher = MILPPolicy(
                    {
                        **config,
                        "algorithm": {
                            "name": "MILP",
                            "hyperparameters": settings.teacher_solver.model_dump(),
                        },
                    }
                )
            else:
                raise ValueError(
                    "GNN-DT collect requires one declared teacher and its configuration"
                )
            if settings.eligible_start is None or settings.eligible_end_exclusive is None:
                raise ValueError("GNN-DT collect requires explicit eligible data boundaries")
            simulator = config["simulator"]
            self.collection_start = simulator["simulation_start_time_step"]
            self.collection_end = simulator["simulation_end_time_step"]
            if (
                not settings.eligible_start
                <= self.collection_start
                < self.collection_end
                <= settings.eligible_end_exclusive
            ):
                raise ValueError("The teacher job must fit within the eligible training block")
            # An ideal-information replay includes one extra day. Only the
            # preceding intervals are archived as training decisions.
            self.archive_end = self.collection_end - (
                96 if self.source == "ideal_optimisation" else 0
            )
            if settings.collect_transitions is not None:
                self.archive_end = self.collection_start + settings.collect_transitions
            if self.archive_end <= self.collection_start:
                raise ValueError(
                    "No eligible archive intervals after reserving the teacher continuation"
                )
            self.record_count = 0

    def attach_environment(self, **kwargs):
        super().attach_environment(**kwargs)
        self.rule_inputs.attach(**kwargs)
        if self.teacher is not None:
            if self.source == "local_rbc":
                self.teacher_inputs = RuleInputs(self.teacher)
                self.teacher_inputs.attach(**kwargs)
            else:
                self.teacher.attach_environment(**kwargs)
        if self.forecasts.step_seconds != 900:
            raise ValueError("The Chapter 7 GNN-DT archive uses 15-minute transitions")

    def on_episode_start(self, *, episode, training):
        super().on_episode_start(episode=episode, training=training)
        self.rb.on_episode_start(episode=episode, training=training)
        self.history.clear()
        self.current.clear()
        self.block_steps = 0
        self.remaining_target = self.target if self.target is not None else 0.0
        if self.teacher is not None:
            self.teacher.on_episode_start(episode=episode, training=training)
            self.record_count = 0
            header = {
                "graph_schema": GRAPH_SCHEMA,
                "source": self.source,
                "provenance": self.provenance,
                "site_fields": self.site_fields,
                "reward_contract": self.reward_contract,
                "split": self.settings.archive_split,
                "eligible_start": self.settings.eligible_start,
                "eligible_end_exclusive": self.settings.eligible_end_exclusive,
                "continuation_end_exclusive": self.collection_end,
            }
            self.partial_archive = self.archive_output.with_suffix(".jsonl.partial")
            self.partial_archive.write_text(
                json.dumps(header)[:-1] + ', "steps":[', encoding="utf-8"
            )

    def _graph(self, site, curve):
        values = meter_records(self.snapshot, site)
        features, edges, keys, active = [], [], {}, []
        limits = [
            limit
            for limit in self.snapshot.constraints
            if limit.owner_agent_id == site and limit.active
        ]

        site_columns = getattr(self, "site_fields", SITE_FIELDS)

        def add(kind, readings, fields):
            item = np.zeros(feature_width(fields=site_columns), dtype=np.float32)
            item[kind] = 1
            for i, name in enumerate(fields):
                offset = NODE_TYPES + PANEL_METER_SIZE * i
                item[offset : offset + PANEL_METER_SIZE] = meter_vector(readings.get(name))
            if kind == 0:
                item[-PANEL_FORECAST_SIZE:] = forecast_vector(self.snapshot, site, curve)
            features.append(item)
            active.append(False)
            return len(features) - 1

        site_readings = site_meter_records(values)
        for limit in limits:
            if limit.constraint_type == "charging_headroom_kw":
                site_readings["site_import_rating_kw"] = limit.nameplate_kw
            elif limit.constraint_type == "export_headroom_kw":
                site_readings["site_export_rating_kw"] = limit.nameplate_kw
        add(0, site_readings, site_columns)
        charger_nodes = {}
        for group in self.snapshot.groups_for(site):
            if group.group_type != "ev_session" or group.retired_pending_service:
                continue
            reading = dict(values.get(group.module_id, {}))
            reading.update(charger_capability_values(group))
            charger = add(1, reading, CHARGER_FIELDS)
            charger_nodes[group.group_id] = charger
            edges.append((0, charger))
            connection = reading.get("connected_state")
            if connection is not None and connection.valid and connection.values[0] > 0.5:
                ev = add(2, reading, EV_FIELDS)
                edges.append((charger, ev))
                port = next((p for p in group.ports if p.mode == "CHARGE_EV"), None)
                if group.enabled and port is not None and port.valid:
                    active[ev] = True
                    label = self.codec._flat_action_name(
                        "ev_session", group.adapter_target_entity_id or group.module_id
                    )
                    keys[ev] = label, group.max_charge_power_kw
        for limit in limits:
            if limit.constraint_type == "group_import_limit_kw":
                members = [
                    charger_nodes[key] for key in limit.member_group_ids if key in charger_nodes
                ]
                if not limit.member_group_ids:
                    members = list(charger_nodes.values())
                if members:
                    cap = add(3, {"limit_kw": limit.upper_bound}, ("limit_kw",))
                    edges.extend((cap, charger) for charger in members)
        return frame(
            np.stack(features),
            edges,
            [0.0] * len(features),
            active,
            self.remaining_target,
            block_step=getattr(self, "block_steps", 0),
        ), keys

    @torch.no_grad()
    def predict(self, observations, deterministic=None, *, context=None):
        self.decision_codec = copy(self.codec)
        self.decision_names = self.codec.building_names
        self.decision_labels = self.codec.action_names
        self.decision_highs = tuple(high for _, high in self.codec.action_bounds)
        if self.teacher is not None:
            curves = {curve.site: curve for curve in self.snapshot.outlooks}
            self.current = {
                site: self._graph(site, curves.get(site)) for site in self.snapshot.agent_ids
            }
            self.requested = (
                self.teacher_inputs.predict(self.snapshot, observations)
                if self.source == "local_rbc"
                else self.teacher.predict(observations, deterministic=True)
            )
            return self.requested
        if not self.ready:
            raise RuntimeError("GNN-DT evaluation requires a fitted or restored checkpoint")
        curves = {curve.site: curve for curve in self.snapshot.outlooks}
        self.history = {
            site: past for site, past in self.history.items() if site in self.snapshot.agent_ids
        }
        self.current = {}
        self.rb.charging = {}
        for site in self.snapshot.agent_ids:
            graph, keys = self._graph(site, curves.get(site))
            history = self.history.setdefault(site, deque(maxlen=self.settings.context_steps - 1))
            self.current[site] = graph, keys
            if keys:
                output = self.network([*history, graph], latest=True)[-1].tolist()
                self.rb.charging.update(
                    {(site, name): output[i] for i, (name, _) in keys.items()}
                )
        dispatch = self.rule_inputs.typed_dispatch(self.snapshot, observations, self.codec, MODES)
        self.requested = self.codec.encode(self.snapshot, dispatch)
        return self.requested

    def serving_history(self):
        """State after metered feedback and before the next prediction."""
        return {
            "remaining_target": self.remaining_target,
            "block_steps": self.block_steps,
            "history": {
                site: [
                    {
                        "features": graph.features.tolist(),
                        "adjacency": graph.adjacency.tolist(),
                        "actions": graph.actions.tolist(),
                        "active": graph.active.tolist(),
                        "rtg": graph.rtg,
                        "targets": graph.targets.tolist(),
                        "block_step": graph.block_step,
                    }
                    for graph in frames
                ]
                for site, frames in self.history.items()
                if site in self.snapshot.agent_ids
            },
        }

    def restore_serving_history(self, state, sites):
        steps, target = state["block_steps"], state["remaining_target"]
        limit = self.settings.context_steps - 1
        if (
            type(steps) is not int
            or not 0 <= steps < self.settings.return_horizon_steps
            or not math.isfinite(target)
            or set(state["history"]).difference(sites)
        ):
            raise ValueError("Invalid GNN-DT return-conditioning state")
        restored = {}
        for site, frames in state["history"].items():
            if len(frames) > min(steps, limit):
                raise ValueError("Invalid GNN-DT context length")
            history = deque(maxlen=limit)
            for record in frames:
                tensors = {
                    key: torch.tensor(record[key], dtype=dtype)
                    for key, dtype in (
                        ("features", torch.float32),
                        ("adjacency", torch.float32),
                        ("actions", torch.float32),
                        ("active", torch.bool),
                        ("targets", torch.float32),
                    )
                }
                n = len(tensors["actions"])
                if (
                    tensors["features"].shape != (n, feature_width(self.site_fields))
                    or type(record["block_step"]) is not int
                    or record["block_step"] != steps - len(frames) + len(history)
                    or tensors["adjacency"].shape != (n, n)
                    or any(tensors[k].shape != (n,) for k in ("actions", "active", "targets"))
                    or not math.isfinite(record["rtg"])
                    or not all(torch.isfinite(t).all() for t in tensors.values())
                ):
                    raise ValueError("Invalid GNN-DT history graph")
                history.append(
                    GraphFrame(**tensors, rtg=record["rtg"], block_step=record["block_step"])
                )
            restored[site] = history
        self.history, self.remaining_target, self.block_steps = restored, target, steps

    def set_entity_transition_context(self, *, observation_payload, next_observation_payload, info):
        self.info = info or {}

    @torch.no_grad()
    def observe_transition(self, *, actions, **kwargs):
        # Dynamics and return conditioning follow physical dispatch, while
        # training uses the teacher-requested action as the prediction target.
        if self.teacher is not None:
            info = dict(self.info)
            terms = dict(info.get("thesis_reward_terms", {}))
            if terms.get("proposal_exceedance_kwh") is None:
                bundles = self.decision_codec.decode_teacher_actions(
                    self.snapshot, self.requested, group_modes=MODES
                )
                powers = [
                    prelimit_exceedance_kwh(
                        self.snapshot,
                        b,
                        step_seconds=900,
                        declared=self.compiler.interface_registry.for_agent(b.agent_id).constraints,
                    )
                    for b in bundles
                ]
                if all(value is not None for value in powers):
                    terms["proposal_exceedance_kwh"] = math.fsum(powers)
            info["thesis_reward_terms"] = terms
            reward = operating_reward(
                info, reference_sites=self.settings.reference_sites, penalties=self.penalties
            ).value
        feedback = self.info.get("entity_action_execution") or {}
        if isinstance(self.teacher, MILPPolicy):
            self.teacher.confirm_programme_starts(feedback)
        applied_kw = {
            (row["agent_id"], row["owner_module_id"]): row.get("applied_power_kw")
            for row in feedback.get("entries", ())
            if row.get("action_name") == "electric_vehicle_storage"
        }
        for i, site in enumerate(self.decision_names):
            if site not in self.current or (self.teacher is None and site not in self.history):
                continue
            graph, keys = self.current[site]
            for j, (label, rating) in keys.items():
                pos = self.decision_labels[i].index(label)
                high = self.decision_highs[i][pos]
                target = f"{site}/{label.removeprefix('electric_vehicle_storage_')}"
                power = applied_kw.get((site, target))
                if power is None or not math.isfinite(power) or rating <= 0:
                    raise ValueError(f"GNN-DT needs metered charger execution for {target}")
                requested = float(self.requested[i][pos])
                graph.targets[j] = np.clip(requested / high, 0, 1) if high > 0 else 0
                graph.actions[j] = np.clip(power / rating, 0, 1)
            if self.teacher is None:
                self.history[site].append(graph)
        if self.teacher is not None:
            clock = int(self.snapshot.clock_seconds // 900)
            expected = self.collection_start + self.snapshot.time_step
            if clock != expected or set(self.current) != set(self.provenance["members"]):
                raise ValueError("Teacher episode clock or active members differ from its source")
            civil_interval(
                self.provenance,
                clock,
                self.settings.archive_split,
                continuation=clock >= self.archive_end,
            )
            if clock < self.archive_end:
                graphs = {
                    site: {
                        "features": graph.features.tolist(),
                        "edges": graph.adjacency.triu(1).nonzero().tolist(),
                        "actions": graph.actions.tolist(),
                        "active": graph.active.tolist(),
                        "targets": graph.targets.tolist(),
                        "block_step": graph.block_step,
                    }
                    for site, (graph, _) in self.current.items()
                }
                row = {"absolute_time_step": clock, "reward": reward, "site_graphs": graphs}
                with self.partial_archive.open("a", encoding="utf-8") as dest:
                    if self.record_count:
                        dest.write(",")
                    json.dump(row, dest, separators=(",", ":"), allow_nan=False)
                self.record_count += 1
        else:
            self.block_steps += 1
            if self.block_steps == self.settings.return_horizon_steps:
                # The physical environment continues across conditioning blocks.
                self.block_steps = 0
                self.remaining_target = self.target
                self.history.clear()
            else:
                self.remaining_target = self.target_profile[self.block_steps]

    def update(self, *args, **kwargs):
        raise ValueError("GNN-DT learns through prepare_training, from an offline archive")

    def on_episode_end(self, *, episode, training):
        if self.teacher is not None:
            if self.record_count != self.archive_end - self.collection_start:
                raise ValueError("Teacher replay did not cover the configured archive window")
            with self.partial_archive.open("a", encoding="utf-8") as dest:
                dest.write("]}\n")
            self.partial_archive.replace(self.archive_output)

    def prepare_training(self, output_dir, context=None):
        if self.teacher is not None:
            folder = Path(output_dir)
            folder.mkdir(parents=True, exist_ok=True)
            self.archive_output = folder / "gnn-dt-trajectories.jsonl"
            self.provenance = collect_source(
                context["config"], self.source_manifest, teacher=self.source
            )
            if self.source == "local_rbc":
                self.provenance["teacher_parameters"] = self.settings.local_rule.model_dump(
                    mode="json", exclude_none=True
                )
            elif self.source == "ideal_optimisation":
                self.provenance["teacher_parameters"] = self.settings.teacher_solver.model_dump(
                    mode="json"
                )
            check_source(self.provenance, self.source_manifest, teacher=self.source)
            self.teacher.prepare_training(output_dir, context=context)
        if self.settings.phase != "fit":
            return
        with ExitStack() as resources:
            self._fit_archive(output_dir, context, resources)

    def _fit_archive(self, output_dir, context, resources):
        s = self.settings
        if not s.archive_path or not s.validation_archive_path or not s.archive_transitions:
            raise ValueError(
                "GNN-DT fit requires training and validation archives and the transition budget"
            )
        train, counts, timestamps, train_intervals, episode_counts, block_returns, origins = (
            load_trajectories(
                s.archive_path,
                self.gamma,
                horizon=s.return_horizon_steps,
                total=s.archive_transitions,
                balanced=True,
                manifest=self.source_manifest,
                split="train",
                fields=self.site_fields,
                reward_contract=self.reward_contract,
                resources=resources,
            )
        )
        validation, _, _, validation_intervals, _, _, val_origins = load_trajectories(
            s.validation_archive_path,
            self.gamma,
            horizon=s.return_horizon_steps,
            manifest=self.source_manifest,
            split="validation",
            fields=self.site_fields,
            reward_contract=self.reward_contract,
            resources=resources,
        )
        local_settings = self.settings.local_rule.model_dump(mode="json", exclude_none=True)
        fit_source = collect_source(context["config"], self.source_manifest, teacher="bau")
        verify_operating_assets(fit_source, fit_source, self.source_manifest)
        for origin in [*origins, *val_origins]:
            verify_operating_assets(origin, fit_source, self.source_manifest)
            if origin["teacher"] == "local_rbc" and origin["teacher_parameters"] != local_settings:
                raise ValueError("Local RBC trajectories must use the selected Chapter 7 rule")
        if train_intervals & validation_intervals:
            raise ValueError("Training and validation trajectories overlap in dataset time")
        if not block_returns:
            raise ValueError("GNN-DT needs a full return horizon in its training archive")
        # Learn reference residual-return trajectories using training data alone. At
        # operation time the common reward is private and is never fed back to any site.
        self.return_profiles = {
            q: np.percentile(block_returns, q, axis=0).tolist() for q in (50, 75, 90)
        }
        self.selected_percentile = s.return_percentile
        self.target_profile = self.return_profiles[self.selected_percentile]
        self.target = self.target_profile[0]
        self.return_range = (
            min(0.0, min(min(trajectory.returns) for trajectory in train)),
            max(0.0, max(max(trajectory.returns) for trajectory in train)),
        )
        optimiser = torch.optim.AdamW(self.network.parameters(), lr=s.learning_rate)
        rng = np.random.default_rng(
            (context or {}).get("config", {}).get("training", {}).get("seed", 0)
        )
        ends = np.cumsum([len(trajectory) for trajectory in train])
        order = np.arange(ends[-1])
        report = []
        gradient_steps = 0
        trained_sequences = 0
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        def loss_for(source, i, j):
            sequence = source[i][max(0, j + 1 - s.context_steps) : j + 1]
            last = sequence[-1]
            if not last.active.any():
                return None
            predicted = self.network(sequence)[-1]
            return F.mse_loss(predicted[last.active], last.targets[last.active])

        for epoch in range(s.passes):
            rng.shuffle(order)
            for offset in range(0, len(order), s.batch_size):
                losses = []
                for position in order[offset : offset + s.batch_size]:
                    trajectory = bisect_right(ends, position)
                    first = ends[trajectory - 1] if trajectory else 0
                    loss = loss_for(train, trajectory, int(position - first))
                    if loss is not None:
                        losses.append(loss)
                if losses:
                    optimiser.zero_grad()
                    torch.stack(losses).mean().backward()
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                    optimiser.step()
                    gradient_steps += 1
                    trained_sequences += len(losses)
            if (epoch + 1) % 5 == 0 or epoch + 1 == s.passes:
                with torch.no_grad():
                    score_sum = 0.0
                    score_count = 0
                    for i, trajectory in enumerate(validation):
                        for j in range(len(trajectory)):
                            loss = loss_for(validation, i, j)
                            if loss is not None:
                                score_sum += float(loss)
                                score_count += 1
                if not score_count:
                    raise ValueError("GNN-DT validation archive has no active charger decisions")
                report.append({"passes": epoch + 1, "imitation_mse": score_sum / score_count})
                self.save_checkpoint(output, epoch + 1)
        if not gradient_steps:
            raise ValueError("GNN-DT training archive has no active charger decisions")
        self.ready = True
        (output / "gnn-dt-preparation.json").write_text(
            json.dumps(
                {
                    "training_sources": origins,
                    "validation_sources": val_origins,
                    "return_horizon_steps": s.return_horizon_steps,
                    "return_range": self.return_range,
                    "return_percentiles": {
                        str(q): profile[0] for q, profile in self.return_profiles.items()
                    },
                    "intervals_by_teacher": counts,
                    "episodes_by_teacher": episode_counts,
                    "unique_intervals_by_teacher": {
                        src: sum(key[0] == src for key in timestamps) for src in counts
                    },
                    "repeated_intervals_by_teacher": {
                        src: sum(n - 1 for (teacher, _), n in timestamps.items() if teacher == src)
                        for src in counts
                    },
                    "active_sequence_presentations": trained_sequences,
                    "gradient_steps": gradient_steps,
                    "checks": report,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _architecture(self):
        return {
            "encoder": "gcn-causal-transformer-v1",
            "heads": self.settings.heads,
            "width": self.settings.width,
            "context_steps": self.settings.context_steps,
            "return_horizon_steps": self.settings.return_horizon_steps,
        }

    def evaluation_policy_state(self):
        if self.teacher is not None:
            return (self.source, self.provenance["teacher_parameters"]), {}
        if not self.ready:
            return None
        identity = {
            "graph_schema": GRAPH_SCHEMA,
            "site_fields": self.site_fields,
            "architecture": self._architecture(),
            "return_profile": self.target_profile,
            "return_percentile": self.selected_percentile,
            "local_rule": self.settings.local_rule.model_dump(mode="json"),
        }
        return identity, self.network.state_dict()

    def save_checkpoint(self, output_dir, step):
        path = Path(output_dir) / f"gnn-dt-{step}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {
                "graph_schema": GRAPH_SCHEMA,
                "site_fields": self.site_fields,
                "architecture": self._architecture(),
                "return_profiles": self.return_profiles,
                "training_seed": self.checkpoint_training_seed,
                "local_rule": self.settings.local_rule.model_dump(mode="json"),
                "return_horizon_steps": self.settings.return_horizon_steps,
                "gamma_per_hour": self.settings.gamma_per_hour,
                "return_range": self.return_range,
                "network": self.network.state_dict(),
                "return_target": self.target,
            },
            path,
        )
        return str(path)

    def load_checkpoint(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if state.get("architecture") != self._architecture():
            raise ValueError(
                "GNN-DT checkpoint needs its fitted encoder, width, attention heads and temporal architecture"
            )
        if state.get("graph_schema") != GRAPH_SCHEMA:
            raise ValueError(
                "Refit the GNN-DT checkpoint with matched charging-panel fields and reference return profiles"
            )
        if (
            state["return_horizon_steps"] != self.settings.return_horizon_steps
            or state["gamma_per_hour"] != self.settings.gamma_per_hour
        ):
            raise ValueError("GNN-DT evaluation must use the fitted return horizon and discount")
        if state.get("local_rule") != self.settings.local_rule.model_dump(mode="json"):
            raise ValueError("GNN-DT requires the same non-charging Local RBC used during fitting")
        self.checkpoint_training_seed = state["training_seed"]
        trained_fields = tuple(state["site_fields"])
        if self.site_fields != trained_fields:
            # Infer in the training vocabulary. New sites may expose extra optional
            # readings; a field unavailable in deployment keeps its missing mask.
            self.site_fields = trained_fields
            self.network = GraphDT(self.settings, trained_fields)
        self.network.load_state_dict(state["network"])
        self.return_range = tuple(state["return_range"])
        self.return_profiles = state["return_profiles"]
        self.selected_percentile = self.settings.return_percentile
        self.target_profile = self.return_profiles[self.selected_percentile]
        self.target = self.target_profile[0]
        if self.settings.return_target is not None:
            selected = [
                q
                for q, curve in self.return_profiles.items()
                if math.isclose(curve[0], self.settings.return_target)
            ]
            if not selected:
                raise ValueError("Use one of the three fitted return percentiles")
            self.selected_percentile = selected[0]
            self.target_profile = self.return_profiles[self.selected_percentile]
            self.target = self.target_profile[0]
        self.ready = True

    def export_artifacts(self, output_dir, context=None):
        if self.teacher is not None:
            return preparation_artifact(self.archive_output, output_dir)
        path = Path(self.save_checkpoint(output_dir, 0))
        return {
            "format": "research_torch",
            "deployable": False,
            "runtime_only_reason": "uses a graph history and the Local RBC",
            "artifacts": [{"agent_index": 0, "path": path.name, "format": "research_torch"}],
        }
