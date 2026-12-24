"""Chapter 7 learned baselines using one SoftCPS adapter and reward definition."""

import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from algorithms.agents.baseline_policies import NormalTargetPolicy
from algorithms.comparators.constructor import MODES
from algorithms.comparators.hybrid_layout import (
    InventoryLayout,
    PaddedInventory,
    bundles_for,
    inventory_masks,
)
from algorithms.comparators.hybrid_networks import OnPolicyNetwork
from algorithms.comparators.interface import ComparatorInterface, IndividualDomain
from algorithms.comparators.off_policy import OffPolicyLearner
from algorithms.comparators.on_policy import OnPolicyLearner
from algorithms.configuration.episodes import episode_plan
from algorithms.offline_rl.checkpoint_utils import atomic_save
from algorithms.registry import agent_spec, import_symbol
from algorithms.ti_marl.contracts.models import LocalActionBundle
from algorithms.ti_marl.learning.operating_reward import operating_reward
from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

FALLBACK_ACTION_NAMES = {
    "deferrable": "start",
    "ev_session": "electric_vehicle_storage",
    "stationary_storage": "electrical_storage",
}


def fallback_action_bindings(groups, outside_sites, uncovered_groups):
    """Keep the native owner and action names for commands supplied by the BAU fallback."""
    outside = set(outside_sites)
    uncovered = set(uncovered_groups)
    return sorted(
        (
            group.owner_agent_id,
            group.adapter_target_entity_id or group.module_id,
            FALLBACK_ACTION_NAMES[group.group_type],
        )
        for group in groups
        if group.group_type in FALLBACK_ACTION_NAMES
        and not getattr(group, "retired_pending_service", False)
        and (group.owner_agent_id in outside or group.group_id in uncovered)
    )


class HybridComparator(ComparatorInterface):
    """Apply the same individual masks and minimum-change repair across families."""

    supports_dynamic_topology = False
    requires_deterministic_transition_observation = True
    requires_raw_observation_context = True
    actors_only = False
    _save_actors_only = False

    def __init__(self, config):
        stage = config["algorithm"]
        schema = import_symbol(agent_spec(stage["name"]).configuration)
        settings = schema(
            algorithm=stage["name"], hyperparameters=stage["hyperparameters"]
        ).hyperparameters
        super().__init__(config, settings)
        self.family = stage["name"]
        self.padded = self.family == "PaddedMAPPO"
        self.off_policy = self.family in {"ThesisMADDPG", "ThesisMATD3"}
        self.warmup = self.off_policy and settings.warmup_steps > 0
        fixed = self.off_policy or self.family == "ThesisMAPPO"
        self._save_actors_only = (
            fixed and (config.get("checkpointing") or {}).get("checkpoint_mode") == "inference"
        )
        self.changed_inventory = fixed and config["simulator"]["topology_mode"] == "dynamic"
        self.seed = config["training"]["seed"]
        self.layout = (
            PaddedInventory(settings, self.compiler.interface_registry) if self.padded else None
        )
        self.network = None
        self.learner = None
        self.training_episode = False
        self.training_episodes = episode_plan(config)["training"]
        self.pending_restore = None
        self.frame = None
        self.next_snapshot = None
        self._prepared_successor = None
        self.action_log = None
        self.fallback = (
            NormalTargetPolicy(
                {
                    **config,
                    "algorithm": {
                        "name": "NormalTargetPolicy",
                        "hyperparameters": {"storage_min_soc": 0.10, "storage_max_soc": 1.0},
                    },
                }
            )
            if self.padded or self.changed_inventory
            else None
        )
        self.penalties = settings.reward_penalties
        self.interval_reward_feedback = SoftCPSRewardFeedback(
            measure_ev_excess=self.penalties.ev_excess_kwh > 0,
            measure_terminal_stock=self.penalties.stationary_terminal_deficit_kwh > 0,
        ).transition_info

    def prepare_training(self, output_dir, context=None):
        tracking = (context or {}).get("config", {}).get("tracking", {})
        if tracking.get("action_audit_step_export", "full") in {"summary", "corrections"}:
            # The shared audit owns compact evidence. Do not duplicate every
            # controller proposal, execution and fallback in the offline folder.
            self.action_log = None
            return
        self.action_log = Path(output_dir) / "chapter7-actions.jsonl"
        self.action_log.parent.mkdir(parents=True, exist_ok=True)

    def attach_environment(self, **kwargs):
        if not self.supports_dynamic_topology and kwargs["metadata"]["topology_mode"] != "static":
            raise ValueError(f"{self.family} requires a fixed training inventory")
        super().attach_environment(**kwargs)
        if self.fallback is not None:
            raw_names = (
                kwargs["metadata"].get("raw_observation_names") or kwargs["observation_names"]
            )
            self.fallback.attach_environment(**{**kwargs, "observation_names": raw_names})

    def on_episode_start(self, *, episode, training):
        if training and self.actors_only:
            raise ValueError("An actor-only checkpoint cannot resume training")
        super().on_episode_start(episode=episode, training=training)
        if self.fallback is not None:
            self.fallback.on_episode_start(episode=episode, training=training)
        self.episode = episode
        self.training_episode = training
        if training:
            self.checkpoint_training_seed = self.job_training_seed
        self.next_snapshot = None
        self._prepared_successor = None
        self.frame = None

    def set_entity_transition_context(self, *, observation_payload, next_observation_payload, info):
        self.info = info or {}
        self.next_snapshot = self._compile_outlook(next_observation_payload, self.info)

    def _rank(self, site, kind, key):
        if not self.training_episode:
            return key
        return sha256(f"{self.seed}\0{self.episode}\0{site}\0{kind}\0{key}".encode()).hexdigest()

    def _view(self, snapshot):
        if self.padded:
            return self.layout.project(snapshot, snapshot.agent_ids, self._rank)
        if self.changed_inventory:
            outside = tuple(s for s in snapshot.agent_ids if s not in self.layout.sites)
            return (
                self.layout.sites,
                self.layout.view(snapshot),
                self.layout.surviving_slots(snapshot),
                outside,
            )
        slots = self.layout.active_slots(snapshot)
        return self.layout.sites, self.layout.view(snapshot), slots, ()

    def _initialise(self):
        if self.layout is None:
            if self.changed_inventory:
                if self.pending_restore is None:
                    raise ValueError(
                        "Changed-inventory evaluation needs the original fixed-layout checkpoint"
                    )
                self.layout = InventoryLayout.from_signature(self.pending_restore["layout"])
            else:
                self.layout = InventoryLayout(self.snapshot)
        if not self.layout.action_slots:
            raise ValueError("At least one action position is required")
        inputs, slots = self.layout.input_size, self.layout.action_slots
        sites = self.snapshot.agent_ids if self.padded else self.layout.sites
        if self.off_policy:
            self.network = self.learner = OffPolicyLearner(
                self.family, inputs, slots, sites, self.settings, actors_only=self.actors_only
            )
        else:
            self.network = OnPolicyNetwork(
                self.family,
                inputs,
                slots,
                len(sites),
                self.settings,
                layout=self.layout if self.padded else None,
                actors_only=self.actors_only,
            )
            self.learner = (
                None if self.actors_only else OnPolicyLearner(self.network, self.settings)
            )
        if self.pending_restore is not None:
            state, self.pending_restore = self.pending_restore, None
            if getattr(self, "_serving_weights_only", False):
                self._restore_model(state)
            else:
                self._restore(state)

    def load_serving_weights(self, state):
        if state.get("acting_settings") != self.acting_settings():
            raise ValueError("Serving actor settings differ from training")
        if self.padded:
            trained = PaddedInventory.from_signature(state["layout"])
            if trained.counts != self.layout.counts:
                raise ValueError("Padded MAPPO equipment ceilings differ from the serving layout")
            self.layout = trained
        self._serving_weights_only = True
        self.actors_only = state.get("checkpoint_mode") == "inference"
        self.pending_restore = state

    def _inputs(self, snapshot, selected, slots):
        domains = {
            site: IndividualDomain(
                snapshot,
                site,
                self.forecasts.step_seconds,
                self.settings.ev_service_tolerance_ratio,
                seed=0,
            )
            for site in selected
        }
        return inventory_masks(domains, selected, slots, self.layout.action_slots)

    def is_initial_exploration_done(self, global_learning_step):
        self.warmup = self.off_policy and global_learning_step < self.settings.warmup_steps
        return not self.warmup

    def _decision_inputs(self, snapshot):
        sites, rows, slots, outside = self._view(snapshot)
        mask, bounds = self._inputs(snapshot, sites, slots)
        inputs = tuple(torch.from_numpy(value) for value in (rows, mask, bounds))
        return sites, slots, outside, inputs

    @torch.no_grad()
    def predict(self, observations, deterministic=None, *, context=None):
        if self.network is None:
            self._initialise()
        cached = self._prepared_successor
        self._prepared_successor = None
        if cached is not None and cached[0] is self.snapshot:
            sites, slots, outside, inputs = cached[1]
        else:
            sites, slots, outside, inputs = self._decision_inputs(self.snapshot)
        if self.off_policy:
            modes, frac, action = self.learner.propose(*inputs, bool(deterministic), self.warmup)
            samples = {"action": action}
        elif sites:
            modes, unit, frac, log_prob, _ = self.network.policy(*inputs, bool(deterministic))
            samples = (
                {"unit": unit, "value": self.network.values(inputs[0]), "log_prob": log_prob}
                if self.training_episode and not self.frozen
                else {}
            )
        else:
            modes = frac = torch.empty((0, self.layout.action_slots))
            samples = {"value": torch.empty(0)}

        proposals = bundles_for(sites, slots, modes, frac, groups=self.snapshot.action_groups)
        proposals = tuple(b for b in proposals if b.agent_id in self.snapshot.agent_ids)
        covered = {d.group_id for b in proposals for d in b.decisions}
        uncovered = tuple(
            g.group_id
            for g in self.snapshot.action_groups
            if not g.retired_pending_service and g.group_id not in covered
        )
        fallback_actions = {}
        exogenous = {}
        if outside or uncovered:
            if self.fallback is None:
                raise ValueError("The active equipment differs from the fixed training inventory")
            bau_rows = self.fallback.predict(observations, deterministic=True)
            fallback_actions = {
                s: bau_rows[i] for i, s in enumerate(self.codec.building_names) if s in outside
            }
            if self.changed_inventory:
                bau = self.codec.decode_teacher_actions(self.snapshot, bau_rows, group_modes=MODES)
                extra = {
                    b.agent_id: tuple(d for d in b.decisions if d.group_id not in covered)
                    for b in bau
                }
                exogenous = {
                    site: {d.group_id for d in decisions} for site, decisions in extra.items()
                }
                proposals = tuple(
                    LocalActionBundle(b.agent_id, b.decisions + extra[b.agent_id])
                    for b in proposals
                )
        raw = self.codec.encode(self.snapshot, proposals)
        outside_ports = set()
        bau_slots = []
        if exogenous:
            for group in self.snapshot.action_groups:
                site = group.owner_agent_id
                if group.group_id not in exogenous.get(site, ()):
                    continue
                i = self.codec.building_names.index(site)
                name = self.codec._flat_action_name(
                    group.group_type, group.adapter_target_entity_id or group.module_id
                )
                j = self.codec.action_names[i].index(name)
                value = bau_rows[i][j]
                if not np.isclose(raw[i][j], value, atol=1e-8, rtol=0):
                    outside_ports.add(site)
                bau_slots.append((i, j, value))
        requested = []
        for bundle in proposals:
            site = bundle.agent_id
            if site in outside_ports:
                command = self.isolate_site(
                    site, "Exogenous BAU command outside the admitted port", exogenous[site], bundle
                )
            elif exogenous.get(site):
                command = self.reconcile_site(bundle, fixed_group_ids=exogenous[site])
            else:
                command = self.reconcile_site(bundle)
            requested.append(command)
        requested = tuple(requested)
        submitted = self.codec.encode(self.snapshot, requested)
        for i, j, value in bau_slots:
            raw[i][j] = submitted[i][j] = value
        for i, site in enumerate(self.codec.building_names):
            if site in fallback_actions:
                raw[i] = submitted[i] = fallback_actions[site]

        self.frame = {
            "sites": sites,
            "decision_sites": self.codec.building_names,
            "inputs": inputs,
            "modes": modes,
            "proposals": raw,
            "requested": submitted,
            "bundles": requested,
            "outside": outside,
            "uncovered": uncovered,
            **samples,
        }
        self.diagnostics = {
            "Chapter7/outside_inventory_sites": len(outside),
            "Chapter7/outside_inventory_equipment": len(uncovered),
            "Chapter7/reconciled_sites": sum(r != p for r, p in zip(submitted, raw, strict=True)),
        }
        return submitted

    def audit_action_proposal(self):
        return self.frame["proposals"] if self.frame is not None else None

    def _exceedance(self):
        errors = [
            prelimit_exceedance_kwh(
                self.snapshot,
                bundle,
                step_seconds=self.forecasts.step_seconds,
                declared=self.compiler.interface_registry.for_agent(bundle.agent_id).constraints,
            )
            for bundle in self.frame["bundles"]
        ]
        # In fallback sites the simulator's post-action ledger is the authority.
        if self.frame["outside"] or any(v is None for v in errors):
            return None
        return math.fsum(errors)

    def _reward(self):
        info = dict(self.info)
        terms = dict(info.get("thesis_reward_terms", {}))
        measured = self._exceedance()
        if measured is not None and terms.get("proposal_exceedance_kwh") is None:
            terms["proposal_exceedance_kwh"] = measured
        info["thesis_reward_terms"] = terms
        return operating_reward(
            info, reference_sites=self.initial_population, penalties=self.penalties
        ).value

    def observe_transition(self, **kwargs):
        if self.action_log is None or self.frame is None:
            return
        row = {
            "episode": self.episode,
            "interval": self.snapshot.time_step,
            "sites": self.frame["decision_sites"],
            "proposal": self.frame["proposals"],
            "requested": self.frame["requested"],
            "site_interventions": {
                b.agent_id: b.interventions for b in self.frame["bundles"] if b.interventions
            },
            "execution": self.info.get("entity_action_execution"),
            "outside_inventory_sites": self.frame["outside"],
            "outside_inventory_equipment": self.frame["uncovered"],
            "bau_fallback_bindings": fallback_action_bindings(
                self.snapshot.action_groups, self.frame["outside"], self.frame["uncovered"]
            ),
            "requested_exceedance_kwh": self._exceedance(),
        }
        with self.action_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, default=lambda value: np.asarray(value).tolist()) + "\n")

    def get_diagnostic_metrics(self):
        return getattr(self, "diagnostics", {})

    def update(
        self,
        observations,
        actions,
        rewards,
        next_observations,
        terminated,
        truncated,
        *,
        update_target_step,
        global_learning_step,
        update_step,
        initial_exploration_done,
    ):
        if self.frame is None or self.next_snapshot is None:
            raise RuntimeError("Chapter 7 training requires the matched observation and transition")
        self.observe_transition()
        reward = self._reward()
        gamma = self.settings.gamma_per_hour ** (self.forecasts.step_seconds / 3600)
        boundary = terminated or truncated
        sites = self.frame["sites"]
        if self.off_policy:
            x, mask, bounds = self.frame["inputs"]
            if terminated:
                _, next_rows, _, _ = self._view(self.next_snapshot)
                next_x, next_mask, next_bounds = torch.from_numpy(next_rows), mask, bounds
            else:
                prepared = self._decision_inputs(self.next_snapshot)
                next_x, next_mask, next_bounds = prepared[3]
                if not truncated:
                    # The next decision receives this exact compiled snapshot. Reuse its
                    # immutable tensors across the adjacent transitions in joint replay.
                    self._prepared_successor = self.next_snapshot, prepared
            self.learner.remember(
                (
                    x,
                    self.frame["action"],
                    torch.tensor(reward),
                    mask,
                    bounds,
                    next_x,
                    next_mask,
                    next_bounds,
                    torch.tensor(terminated),
                )
            )
            if (
                update_step
                and initial_exploration_done
                and global_learning_step > self.settings.warmup_steps
            ):
                self.learner.train_step(gamma)
        else:
            next_sites, next_rows, _, _ = self._view(self.next_snapshot)
            next_x = torch.from_numpy(next_rows)
            with torch.no_grad():
                future = (
                    dict(zip(next_sites, self.network.values(next_x)))
                    if next_sites and not terminated
                    else {}
                )
            if sites or self.padded:
                self.learner.rollout.append((self.frame, reward, future, terminated, boundary))
            # Boundaries stop the return recursion. Collection can continue
            # with this policy version until the complete physical rollout.
            final_training_boundary = boundary and self.episode + 1 == self.training_episodes
            if final_training_boundary or (
                update_step and len(self.learner.rollout) >= self.settings.rollout_steps
            ):
                self.learner.train_step(gamma)

    def evaluation_policy_state(self):
        if self.pending_restore is not None:
            layout = self.pending_restore["layout"]
            state = self.pending_restore["model"]
        elif self.network is not None:
            layout = self.layout.signature
            state = self.network.state_dict()
        else:
            return None
        if self.off_policy:
            acting_state = {key: value for key, value in state.items() if key.startswith("actors.")}
        else:
            acting_state = {
                key: value
                for key, value in state.items()
                if not key.startswith(("state.", "central.", "value."))
            }
        return (
            self.family,
            layout,
            self.acting_settings(),
        ), acting_state

    @property
    def validation_training_inventory(self):
        if self.padded:
            return None
        # A static layout is compared with the checkpoint on materialisation.
        # Reconfiguration panels can admit BAU fallbacks for additional devices.
        return self.network is not None and not self.changed_inventory

    def save_checkpoint(self, output_dir, step):
        if self.network is None:
            return None
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"chapter7-{step}.pth"
        self._save(path, actors_only=self._save_actors_only)
        return str(path)

    def _save(self, path, *, actors_only=False):
        state = {
            "chapter7_schema": "inventory-observed-topology-ppo-v4",
            "training_seed": self.checkpoint_training_seed,
            "acting_settings": self.acting_settings(),
            "family": self.family,
            "layout": self.layout.signature,
            "model": self.network.state_dict(),
        }
        if actors_only or self.actors_only:
            # Use precisely the parameters that define the evaluation policy digest.
            state["model"] = self.evaluation_policy_state()[1]
            state["checkpoint_mode"] = "inference"
            atomic_save(state, path)
            return
        if self.family == "MAT":
            state["actor_architecture"] = "site_encoder_causal_decoder"
        if self.padded:
            state["critic_pooling"] = self.settings.critic_pooling
        if self.off_policy:
            state.update(
                actor_optimizers=[
                    optimizer.state_dict() for optimizer in self.learner.actor_optimizers
                ],
                critic_optimizers=[
                    optimizer.state_dict() for optimizer in self.learner.critic_optimizers
                ],
                updates=self.learner.updates,
            )
        else:
            state["actor_optimizer"] = self.learner.actor_optimizer.state_dict()
            state["critic_optimizer"] = self.learner.critic_optimizer.state_dict()
        atomic_save(state, path)

    def _restore_model(self, state):
        if state["family"] != self.family or state["layout"] != self.layout.signature:
            raise ValueError("Checkpoint family or inventory differs from the job")
        if (
            self.family == "MAT"
            and state.get("actor_architecture") != "site_encoder_causal_decoder"
        ):
            raise ValueError("MAT requires a checkpoint trained with the encoder–decoder actor")
        self.network.load_state_dict(state["model"])
        if self.actors_only:
            self.network.requires_grad_(False).eval()

    def _restore(self, state):
        self._restore_model(state)
        if self.actors_only:
            return
        if self.off_policy:
            for kind in ("actor_optimizers", "critic_optimizers"):
                for opt, value in zip(getattr(self.learner, kind), state[kind], strict=True):
                    opt.load_state_dict(value)
            self.learner.updates = state["updates"]
        else:
            self.learner.actor_optimizer.load_state_dict(state["actor_optimizer"])
            self.learner.critic_optimizer.load_state_dict(state["critic_optimizer"])

    def load_checkpoint(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if state.get("acting_settings") != self.acting_settings():
            raise ValueError("Chapter 7 checkpoint actor architecture or operating settings differ")
        if state.get("chapter7_schema") != "inventory-observed-topology-ppo-v4":
            raise ValueError(
                f"{self.family} requires a Chapter 7 checkpoint trained with quality-aware observations"
            )
        if state.get("family") != self.family:
            raise ValueError("Chapter 7 checkpoint family differs from the job")
        mode = state.get("checkpoint_mode", "full")
        if mode not in {"full", "inference"}:
            raise ValueError("Unknown Chapter 7 checkpoint mode")
        if mode == "inference":
            if not self.off_policy and self.family != "ThesisMAPPO":
                raise ValueError("Actor-only checkpoints require a fixed inventory policy")
            if self.training_episodes or self.training_episode:
                raise ValueError("An actor-only checkpoint cannot resume training")
        if self.actors_only != (mode == "inference"):
            # Construct only the required modules, even when replacing a loaded policy.
            self.network = self.learner = None
            self.actors_only = mode == "inference"
        if (
            self.padded
            and state.get("critic_pooling", "legacy_site") != self.settings.critic_pooling
        ):
            pooling = state.get("critic_pooling", "legacy_site")
            raise ValueError(f"Padded MAPPO checkpoint requires critic_pooling={pooling!r}")
        if self.padded and self.layout.signature != state["layout"]:
            trained = PaddedInventory.from_signature(state["layout"])
            if trained.counts != self.layout.counts:
                raise ValueError("Padded MAPPO equipment ceilings differ from the checkpoint")
            # Each site's observed readings are projected into the original
            # training columns; a deployment can have no sensor of a given type.
            self.layout = trained
            self.network = self.learner = None
        if self.network is None:
            self.pending_restore = state
        else:
            self._restore(state)
        self.checkpoint_training_seed = state["training_seed"]

    def export_artifacts(self, output_dir, context=None):
        path = Path(output_dir) / "chapter7-policy.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        self._save(path)
        return {
            "format": "research_torch",
            "deployable": False,
            "runtime_only_reason": "requires the CityLearn adapter and physical reconciliation solver",
            "artifacts": [{"agent_index": 0, "path": path.name, "format": "research_torch"}],
        }


class PaddedMAPPO(HybridComparator):
    supports_dynamic_topology = True
    handles_cross_topology_transitions = True


class FixedInventoryComparator(HybridComparator):
    """Keep the trained actors in place during frozen reconfiguration panels."""

    supports_dynamic_topology = True
    handles_cross_topology_transitions = True


# Keep the loader path used by earlier MADDPG and MATD3 configurations.
FixedOffPolicyComparator = FixedInventoryComparator
