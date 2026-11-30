"""Chapter 7 learned baselines using one SoftCPS adapter and reward definition."""

import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from algorithms.agents.baseline_policies import NormalTargetPolicy
from algorithms.comparators.hybrid_layout import (
    InventoryLayout,
    PaddedInventory,
    bundles_for,
    inventory_masks,
)
from algorithms.comparators.hybrid_networks import OnPolicyNetwork
from algorithms.comparators.interface import ComparatorInterface
from algorithms.comparators.off_policy import OffPolicyLearner
from algorithms.comparators.on_policy import OnPolicyLearner
from algorithms.configuration.agents import TIMARLRewardPenalties
from algorithms.configuration.comparators import HybridSettings
from algorithms.offline_rl.checkpoint_utils import atomic_save
from algorithms.ti_marl.learning.operating_reward import operating_reward
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback


class HybridComparator(ComparatorInterface):
    """Apply the same individual masks and minimum-change repair across families."""

    requires_deterministic_transition_observation = True
    requires_raw_observation_context = True

    def __init__(self, config):
        stage = config["algorithm"]
        settings = HybridSettings.model_validate(stage["hyperparameters"])
        super().__init__(config, settings)
        self.family = stage["name"]
        self.padded = self.family == "PaddedMAPPO"
        self.off_policy = self.family in {"ThesisMADDPG", "ThesisMATD3"}
        self.supports_dynamic_topology = self.handles_cross_topology_transitions = self.padded
        self.seed = config["training"]["seed"]
        self.layout = (
            PaddedInventory(settings, self.compiler.interface_registry) if self.padded else None
        )
        self.network = None
        self.learner = None
        self.training_episode = False
        self.pending_restore = None
        self.frame = None
        self.next_snapshot = None
        self.action_log = None
        self.fallback = NormalTargetPolicy(config) if self.padded else None
        self.penalties = TIMARLRewardPenalties(ev_excess_kwh=0.05)
        self.interval_reward_feedback = SoftCPSRewardFeedback(
            measure_ev_excess=True
        ).transition_info

    def prepare_training(self, output_dir, context=None):
        self.action_log = Path(output_dir) / "chapter7-actions.jsonl"
        self.action_log.parent.mkdir(parents=True, exist_ok=True)

    def attach_environment(self, **kwargs):
        if not self.padded and kwargs["metadata"]["topology_mode"] != "static":
            raise ValueError(f"{self.family} requires a fixed training inventory")
        super().attach_environment(**kwargs)
        if self.fallback is not None:
            raw_names = (
                kwargs["metadata"].get("raw_observation_names") or kwargs["observation_names"]
            )
            self.fallback.attach_environment(**{**kwargs, "observation_names": raw_names})

    def on_episode_start(self, *, episode, training):
        super().on_episode_start(episode=episode, training=training)
        self.episode = episode
        self.training_episode = training
        self.next_snapshot = None
        self.frame = None

    def set_entity_transition_context(self, *, observation_payload, next_observation_payload, info):
        self.info = info or {}
        self.next_snapshot = self._prepare_outlook(
            self.compiler.compile(next_observation_payload), next_observation_payload, self.info
        )

    def _rank(self, site, kind, key):
        if not self.training_episode:
            return key
        return sha256(f"{self.seed}\0{self.episode}\0{site}\0{kind}\0{key}".encode()).hexdigest()

    def _view(self, snapshot):
        if self.padded:
            return self.layout.project(snapshot, snapshot.agent_ids, self._rank)
        slots = self.layout.active_slots(snapshot)
        return self.layout.sites, self.layout.view(snapshot), slots, ()

    def _initialise(self):
        if self.layout is None:
            self.layout = InventoryLayout(self.snapshot)
        if not self.layout.action_slots:
            raise ValueError("At least one action position is required")
        inputs, slots = self.layout.input_size, self.layout.action_slots
        sites = self.snapshot.agent_ids
        if self.off_policy:
            self.network = self.learner = OffPolicyLearner(
                self.family, inputs, slots, sites, self.settings
            )
        else:
            self.network = OnPolicyNetwork(self.family, inputs, slots, len(sites), self.settings)
            self.learner = OnPolicyLearner(self.network, self.settings)
        if self.pending_restore is not None:
            state, self.pending_restore = self.pending_restore, None
            self._restore(state)

    def _inputs(self, snapshot, selected, slots):
        domains = {
            site: SiteReservation.from_snapshot(
                snapshot,
                site,
                step_seconds=self.forecasts.step_seconds,
                tolerance_soc=self.settings.ev_service_tolerance_ratio,
                reserve_programmes_in_certified_window=self.settings.reserve_programmes_in_certified_window,
                budget_seconds=self.settings.reservation_budget_seconds,
            )
            for site in selected
        }
        return domains, inventory_masks(domains, selected, slots, self.layout.action_slots)

    def is_initial_exploration_done(self, global_learning_step):
        self.warmup = self.off_policy and global_learning_step < self.settings.warmup_steps
        return not self.warmup

    @torch.no_grad()
    def predict(self, observations, deterministic=None, *, context=None):
        if self.network is None:
            self._initialise()
        sites, row, slots, outside = self._view(self.snapshot)
        domains, masks = self._inputs(self.snapshot, sites, slots)
        x, mask, bounds = (torch.from_numpy(a) for a in (row, *masks))
        inputs = x, mask, bounds
        if self.off_policy:
            modes, frac, action = self.learner.propose(
                *inputs, bool(deterministic), getattr(self, "warmup", True)
            )
            samples = {"action": action}
        elif sites:
            modes, unit, frac, log_prob, _ = self.network.policy(*inputs, bool(deterministic))
            samples = {"unit": unit, "value": self.network.values(x), "log_prob": log_prob}
        else:
            modes = frac = torch.empty((0, self.layout.action_slots))
            samples = {"value": torch.empty(0)}

        proposals = bundles_for(sites, slots, modes, frac)
        requested = tuple(domains[b.agent_id].reconcile(b) for b in proposals)
        if outside:
            bau_rows = self.fallback.predict(observations, deterministic=True)
            fallback_actions = {
                s: bau_rows[i] for i, s in enumerate(self.codec.building_names) if s in outside
            }
        else:
            fallback_actions = {}
        submitted = self.codec.encode(self.snapshot, requested)
        raw = self.codec.encode(self.snapshot, proposals)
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
            **samples,
        }
        self.diagnostics = {
            "Chapter7/outside_inventory_sites": len(outside),
            "Chapter7/outside_inventory_equipment": sum(
                len(self.snapshot.groups_for(site)) for site in outside
            ),
            "Chapter7/reconciled_sites": sum(r != p for r, p in zip(submitted, raw, strict=True)),
        }
        return submitted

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
            info, reference_sites=self.settings.reference_sites, penalties=self.penalties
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
            "execution": self.info.get("entity_action_execution"),
            "outside_inventory_sites": self.frame["outside"],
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
        next_sites, next_rows, next_slots, _ = self._view(self.next_snapshot)
        next_x = torch.from_numpy(next_rows)
        if self.off_policy:
            _, masks = (
                self._inputs(self.next_snapshot, next_sites, next_slots)
                if not terminated
                else (None, tuple(t.numpy() for t in self.frame["inputs"][1:]))
            )
            next_mask, next_bounds = (torch.from_numpy(item) for item in masks)
            x, mask, bounds = self.frame["inputs"]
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
            if update_step and initial_exploration_done:
                self.learner.train_step(gamma)
        else:
            with torch.no_grad():
                future = (
                    dict(zip(next_sites, self.network.values(next_x)))
                    if next_sites and not terminated
                    else {}
                )
            if sites:
                self.learner.rollout.append((self.frame, reward, future, terminated, boundary))
            if boundary or (
                update_step and len(self.learner.rollout) >= self.settings.rollout_steps
            ):
                self.learner.train_step(gamma)

    def save_checkpoint(self, output_dir, step):
        if self.network is None:
            return None
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"chapter7-{step}.pth"
        self._save(path)
        return str(path)

    def _save(self, path):
        state = {
            "family": self.family,
            "layout": self.layout.signature,
            "model": self.network.state_dict(),
        }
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
            state["optimizer"] = self.learner.optimizer.state_dict()
        atomic_save(state, path)

    def _restore(self, state):
        if state["family"] != self.family or state["layout"] != self.layout.signature:
            raise ValueError("Checkpoint family or inventory differs from the job")
        self.network.load_state_dict(state["model"])
        if self.off_policy:
            for kind in ("actor_optimizers", "critic_optimizers"):
                for opt, value in zip(getattr(self.learner, kind), state[kind], strict=True):
                    opt.load_state_dict(value)
            self.learner.updates = state["updates"]
        else:
            self.learner.optimizer.load_state_dict(state["optimizer"])

    def load_checkpoint(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if self.network is None:
            self.pending_restore = state
        else:
            self._restore(state)

    def export_artifacts(self, output_dir, context=None):
        path = Path(output_dir) / "chapter7-policy.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        self._save(path)
        return {
            "format": "chapter7_torch",
            "deployable": False,
            "runtime_only_reason": "requires the CityLearn adapter and physical reconciliation solver",
            "artifacts": [{"agent_index": 0, "path": path.name, "format": "chapter7_torch"}],
        }
