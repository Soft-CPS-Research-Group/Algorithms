"""Charging-only GNN Decision Transformer with ragged offline trajectories."""

import json
import math
import random
from collections import Counter, deque
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from algorithms.agents.baseline_policies import NormalTargetPolicy, RBCSmartLocalPolicy
from algorithms.agents.milp_policy import MILPPolicy
from algorithms.comparators.constructor import MODES
from algorithms.comparators.hybrid_layout import outlook_vector
from algorithms.comparators.interface import (
    ComparatorInterface,
    policy_meter_values,
    preparation_artifact,
)
from algorithms.comparators.rule_inputs import RuleInputs
from algorithms.configuration.comparators import GNNDTSettings
from algorithms.offline_rl.checkpoint_utils import atomic_save
from algorithms.ti_marl.learning.operating_reward import operating_reward
from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

TEACHERS = {"bau", "local_rbc", "ideal_optimisation"}
GRAPH_SCHEMA = "charging-graph-v2"
SITE_FIELDS = (
    "electricity_pricing",
    "non_shiftable_load",
    "pv_power_kw",
    "net_power_kw",
    "community_import_power_kw",
    "community_export_power_kw",
    "community_pv_power_kw",
    "community_net_power_kw",
    "charging_building_headroom_kw",
    "charging_building_export_headroom_kw",
    "charging_phase_L1_headroom_kw",
    "charging_phase_L2_headroom_kw",
    "charging_phase_L3_headroom_kw",
    "charging_phase_L1_export_headroom_kw",
    "charging_phase_L2_export_headroom_kw",
    "charging_phase_L3_export_headroom_kw",
    "site_import_rating_kw",
    "site_export_rating_kw",
)
CHARGER_FIELDS = (
    "last_applied_power_kw",
    "connected_state",
    "hours_until_departure",
    "rated_charge_kw",
    "phase_L1_share",
    "phase_L2_share",
    "phase_L3_share",
)
EV_FIELDS = (
    "connected_ev_soc",
    "connected_ev_required_soc_departure",
    "connected_ev_battery_capacity_kwh",
    "hours_until_departure",
)
NODE_TYPES = 4  # Site, charger, connected EV and shared charging group.
FEATURES = NODE_TYPES + 2 * max(map(len, (SITE_FIELDS, CHARGER_FIELDS, EV_FIELDS))) + 3 * 96 * 2


@dataclass
class GraphFrame:
    features: torch.Tensor
    adjacency: torch.Tensor
    actions: torch.Tensor
    active: torch.Tensor
    rtg: float
    targets: torch.Tensor


def frame(features, edges, actions, active, rtg, targets=None):
    x = torch.as_tensor(features, dtype=torch.float32)
    a = torch.eye(len(x))
    for i, j in edges:
        a[i, j] = a[j, i] = 1
    normaliser = a.sum(-1).rsqrt()
    return GraphFrame(
        x,
        normaliser[:, None] * a * normaliser[None, :],
        torch.as_tensor(actions, dtype=torch.float32),
        torch.as_tensor(active, dtype=torch.bool),
        rtg,
        torch.as_tensor(actions if targets is None else targets, dtype=torch.float32),
    )


class GraphDT(nn.Module):
    """State and action GCNs, causal temporal attention and node-wise dot-product outputs."""

    def __init__(self, settings):
        super().__init__()
        width = settings.width
        self.states = nn.ModuleList([nn.Linear(FEATURES, width), nn.Linear(width, width)])
        self.actions = nn.ModuleList([nn.Linear(2, width), nn.Linear(width, width)])
        self.returns = nn.Linear(1, width)
        self.positions = nn.Embedding(settings.context_steps, width)
        self.modality = nn.Parameter(torch.zeros(3, width))
        layer = nn.TransformerEncoderLayer(
            width, settings.heads, width * 4, dropout=0, batch_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, 3)
        self.output = nn.Linear(width, width)

    @staticmethod
    def _gcn(layers, nodes, adjacency):
        for layer in layers:
            nodes = F.relu(layer(adjacency @ nodes))
        return nodes

    def forward(self, sequence):
        states, tokens = [], []
        for t, sample in enumerate(sequence):
            nodes = self._gcn(self.states, sample.features, sample.adjacency)
            states.append(nodes)
            actions = torch.stack((sample.actions, sample.active.float()), dim=-1)
            ai = sample.active.nonzero().flatten()
            if len(ai):
                act = self._gcn(self.actions, actions, sample.adjacency)[ai].mean(0)
            else:
                act = nodes.new_zeros(nodes.shape[-1])
            tokens.extend(
                (
                    self.returns(nodes.new_tensor([math.asinh(sample.rtg)])),
                    nodes.mean(0),
                    act,
                )
            )
        tokens = torch.stack(tokens)
        pos = self.positions(torch.arange(len(sequence), device=tokens.device)).repeat_interleave(
            3, dim=0
        )
        tokens = tokens + pos + self.modality.repeat(len(sequence), 1)
        mask = torch.ones(len(tokens), len(tokens), dtype=torch.bool, device=tokens.device).triu(1)
        encoded = self.temporal(tokens.unsqueeze(0), mask=mask)[0, 1::3]
        return [
            torch.sigmoid(nodes @ self.output(context) / math.sqrt(nodes.shape[-1]))
            for nodes, context in zip(states, encoded, strict=True)
        ]


def load_trajectories(path, gamma, *, horizon, total=None, balanced=False):
    """One JSONL episode per line, with an explicit raw graph and reward at each interval."""
    windows, counts, intervals = [], Counter(), Counter()
    information_intervals = set()
    episode_counts = Counter()
    full_block_returns = []
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("graph_schema") != GRAPH_SCHEMA:
                raise ValueError(
                    "Regenerate the GNN-DT archive with v2 readings and validity flags"
                )
            teacher = row["source"]
            if teacher not in TEACHERS or not row["steps"]:
                raise ValueError("Invalid GNN-DT source or empty trajectory")
            steps = row["steps"]
            source_indices = [int(step["absolute_time_step"]) for step in steps]
            if source_indices != list(range(source_indices[0], source_indices[0] + len(steps))):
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
            information_intervals.update(
                range(source_indices[0], row["continuation_end_exclusive"])
            )
            counts[teacher] += len(steps)
            intervals.update((teacher, t) for t in source_indices)
            rtg, trajectories = 0.0, {}
            for index in range(len(steps) - 1, -1, -1):
                step = steps[index]
                block_end = (index + 1) % horizon == 0
                if block_end:
                    rtg = 0.0
                rtg = float(step["reward"]) + gamma * rtg
                if not math.isfinite(rtg):
                    raise ValueError("Invalid GNN-DT reward in the trajectory")
                if index % horizon == 0 and index + horizon <= len(steps):
                    full_block_returns.append(rtg)
                for site, graph in step["site_graphs"].items():
                    timeline = trajectories.setdefault(site, [])
                    if timeline and (
                        block_end or timeline[-1][0] != step["absolute_time_step"] + 1
                    ):
                        windows.append([value for _, value in reversed(timeline)])
                        timeline.clear()
                    value = frame(
                        graph["features"],
                        graph["edges"],
                        graph["actions"],
                        graph["active"],
                        rtg,
                        graph["targets"],
                    )
                    if (
                        value.features.ndim != 2
                        or value.features.shape[-1] != FEATURES
                        or len(value.features) != len(value.actions)
                        or len(value.actions) != len(value.active)
                        or len(value.targets) != len(value.active)
                        or not torch.isfinite(value.features).all()
                        or not torch.isfinite(value.actions).all()
                        or not torch.isfinite(value.targets).all()
                        or (value.targets < 0).any()
                        or (value.targets > 1).any()
                        or (value.actions < 0).any()
                        or (value.actions > 1).any()
                    ):
                        raise ValueError("Invalid GNN-DT graph or reward")
                    timeline.append((step["absolute_time_step"], value))
            windows.extend(
                [value for _, value in reversed(trajectory)] for trajectory in trajectories.values()
            )
    if not windows:
        raise ValueError("GNN-DT archive is empty")
    if total is not None and sum(counts.values()) != total:
        raise ValueError("GNN-DT archive transition count differs from the common training budget")
    if balanced and (set(counts) != TEACHERS or len(set(counts.values())) != 1):
        raise ValueError("GNN-DT needs equal transition counts from all three teachers")
    return windows, counts, intervals, information_intervals, episode_counts, full_block_returns


class ChargerRule(RBCSmartLocalPolicy):
    defer_ev_on_reduction = False

    def _compute_ev_action(self, agent_idx, obs, obs_map, charger_info, bounds, action_name=""):
        return self.charging.get((self._agent_buildings[agent_idx], action_name), 0.0)


class GNNDT(ComparatorInterface):
    supports_dynamic_topology = True
    handles_cross_topology_transitions = True
    requires_deterministic_transition_observation = True

    def __init__(self, config):
        settings = GNNDTSettings.model_validate(config["algorithm"]["hyperparameters"])
        super().__init__(config, settings)
        self.network = GraphDT(settings)
        self.ready = False
        self.target = settings.return_target
        self.penalties = settings.reward_penalties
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
                "eligible_start": self.settings.eligible_start,
                "eligible_end_exclusive": self.settings.eligible_end_exclusive,
                "continuation_end_exclusive": self.collection_end,
            }
            self.partial_archive = self.archive_output.with_suffix(".jsonl.partial")
            self.partial_archive.write_text(
                json.dumps(header)[:-1] + ', "steps":[', encoding="utf-8"
            )

    def _graph(self, site, curve):
        values = policy_meter_values(self.snapshot, site)
        features, edges, keys, active = [], [], {}, []
        shared = {
            part.observation_id: part.values[0]
            for part in self.snapshot.parts_for(site)
            if part.scope == "community"
            and part.policy_input
            and part.valid
            and len(part.values) == 1
        }
        limits = [
            limit
            for limit in self.snapshot.constraints
            if limit.owner_agent_id == site and limit.active
        ]

        def add(kind, readings, fields, forecast=None):
            item = np.zeros(FEATURES, dtype=np.float32)
            item[kind] = 1
            for i, field in enumerate(fields):
                value = readings.get(field)
                if value is not None and math.isfinite(value):
                    offset = NODE_TYPES + 2 * i
                    item[offset : offset + 2] = np.arcsinh(value), 1.0
            if forecast is not None:
                item[-576:] = outlook_vector(forecast)
            features.append(item)
            active.append(False)
            return len(features) - 1

        site_readings = {**values.get("self", {}), **shared}
        for limit in limits:
            if limit.constraint_type == "charging_headroom_kw":
                site_readings["site_import_rating_kw"] = limit.nameplate_kw
            elif limit.constraint_type == "export_headroom_kw":
                site_readings["site_export_rating_kw"] = limit.nameplate_kw
        add(0, site_readings, SITE_FIELDS, curve)
        charger_nodes = {}
        for group in self.snapshot.groups_for(site):
            if group.group_type != "ev_session":
                continue
            reading = dict(values.get(group.module_id, {}))
            reading["rated_charge_kw"] = group.max_charge_power_kw
            for phase, share in group.phase_weights:
                reading[f"phase_{phase}_share"] = share
            charger = add(1, reading, CHARGER_FIELDS)
            charger_nodes[group.group_id] = charger
            edges.append((0, charger))
            if reading.get("connected_state", 0) > 0.5:
                ev = add(2, reading, EV_FIELDS)
                edges.append((charger, ev))
                port = next((p for p in group.ports if p.mode == "CHARGE_EV"), None)
                if port is not None and port.valid:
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
            np.stack(features), edges, [0.0] * len(features), active, self.remaining_target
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
            output = self.network([*history, graph])[-1]
            self.current[site] = graph, keys
            self.rb.charging.update(
                {(site, name): float(output[i]) for i, (name, _) in keys.items()}
            )
        self.requested = self.rule_inputs.predict(self.snapshot, observations)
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
                    tensors["features"].shape != (n, FEATURES)
                    or tensors["adjacency"].shape != (n, n)
                    or any(tensors[k].shape != (n,) for k in ("actions", "active", "targets"))
                    or not math.isfinite(record["rtg"])
                    or not all(torch.isfinite(t).all() for t in tensors.values())
                ):
                    raise ValueError("Invalid GNN-DT history graph")
                history.append(GraphFrame(**tensors, rtg=record["rtg"]))
            restored[site] = history
        self.history, self.remaining_target, self.block_steps = restored, target, steps

    def set_entity_transition_context(self, *, observation_payload, next_observation_payload, info):
        self.info = info or {}

    @torch.no_grad()
    def observe_transition(self, *, actions, **kwargs):
        # Dynamics and return conditioning follow physical dispatch, while
        # training uses the teacher-requested action as the prediction target.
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
            clock = self.collection_start + self.snapshot.time_step
            if clock < self.archive_end:
                graphs = {
                    site: {
                        "features": graph.features.tolist(),
                        "edges": graph.adjacency.triu(1).nonzero().tolist(),
                        "actions": graph.actions.tolist(),
                        "active": graph.active.tolist(),
                        "targets": graph.targets.tolist(),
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
                residual = (self.remaining_target - reward) / self.gamma
                # A realised reward can put the residual outside all offline examples.
                lower, upper = self.return_range
                self.remaining_target = min(max(residual, lower), upper)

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
            self.teacher.prepare_training(output_dir, context=context)
        if self.settings.phase != "fit":
            return
        s = self.settings
        if not s.archive_path or not s.validation_archive_path or not s.archive_transitions:
            raise ValueError(
                "GNN-DT fit requires training and validation archives and the transition budget"
            )
        train, counts, timestamps, train_intervals, episode_counts, block_returns = (
            load_trajectories(
                s.archive_path,
                self.gamma,
                horizon=s.return_horizon_steps,
                total=s.archive_transitions,
                balanced=True,
            )
        )
        validation, _, _, validation_intervals, _, _ = load_trajectories(
            s.validation_archive_path, self.gamma, horizon=s.return_horizon_steps
        )
        if train_intervals & validation_intervals:
            raise ValueError("Training and validation trajectories overlap in dataset time")
        if not block_returns:
            raise ValueError("GNN-DT needs a full return horizon in its training archive")
        self.target = float(np.percentile(block_returns, s.return_percentile))
        self.return_range = (
            min(0.0, min(step.rtg for trajectory in train for step in trajectory)),
            max(0.0, max(step.rtg for trajectory in train for step in trajectory)),
        )
        optimiser = torch.optim.AdamW(self.network.parameters(), lr=s.learning_rate)
        rng = random.Random((context or {}).get("config", {}).get("training", {}).get("seed", 0))
        train_windows = [
            (i, j) for i, trajectory in enumerate(train) for j in range(len(trajectory))
        ]
        groups = [(i, j) for i, trajectory in enumerate(validation) for j in range(len(trajectory))]
        report = []
        gradient_steps = 0
        trained_sequences = 0
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        def loss_for(source, i, j):
            sequence = source[i][max(0, j + 1 - s.context_steps) : j + 1]
            last = sequence[-1]
            predicted = self.network(sequence)[-1]
            if last.active.any():
                return F.mse_loss(predicted[last.active], last.targets[last.active])
            return None

        for epoch in range(s.passes):
            rng.shuffle(train_windows)
            for offset in range(0, len(train_windows), s.batch_size):
                losses = [
                    loss
                    for i, j in train_windows[offset : offset + s.batch_size]
                    if (loss := loss_for(train, i, j)) is not None
                ]
                if losses:
                    optimiser.zero_grad()
                    torch.stack(losses).mean().backward()
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                    optimiser.step()
                    gradient_steps += 1
                    trained_sequences += len(losses)
            if (epoch + 1) % 5 == 0 or epoch + 1 == s.passes:
                with torch.no_grad():
                    scores = [
                        float(loss)
                        for i, j in groups
                        if (loss := loss_for(validation, i, j)) is not None
                    ]
                if not scores:
                    raise ValueError("GNN-DT validation archive has no active charger decisions")
                report.append({"passes": epoch + 1, "imitation_mse": float(np.mean(scores))})
                self.save_checkpoint(output, epoch + 1)
        if not gradient_steps:
            raise ValueError("GNN-DT training archive has no active charger decisions")
        self.ready = True
        (output / "gnn-dt-preparation.json").write_text(
            json.dumps(
                {
                    "return_horizon_steps": s.return_horizon_steps,
                    "return_range": self.return_range,
                    "return_percentiles": {
                        str(q): float(np.percentile(block_returns, q)) for q in (50, 75, 90)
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

    def save_checkpoint(self, output_dir, step):
        path = Path(output_dir) / f"gnn-dt-{step}.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {
                "graph_schema": GRAPH_SCHEMA,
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
        if state.get("graph_schema") != GRAPH_SCHEMA:
            raise ValueError("Refit the GNN-DT checkpoint with v2 graph readings and block returns")
        if (
            state["return_horizon_steps"] != self.settings.return_horizon_steps
            or state["gamma_per_hour"] != self.settings.gamma_per_hour
        ):
            raise ValueError("GNN-DT evaluation must use the fitted return horizon and discount")
        self.network.load_state_dict(state["network"])
        self.return_range = tuple(state["return_range"])
        self.target = (
            self.settings.return_target
            if self.settings.return_target is not None
            else state["return_target"]
        )
        if not self.return_range[0] <= self.target <= self.return_range[1]:
            raise ValueError("GNN-DT return target is outside the fitted return range")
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
