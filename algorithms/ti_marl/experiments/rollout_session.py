"""Own constant buffers and encoder graph plans for just one V5 update."""

import torch

from algorithms.ti_marl.experiments.constraint_graphs import ConstraintGraphs
from algorithms.ti_marl.experiments.critic_inputs import CriticSiteInputs
from algorithms.ti_marl.experiments.rollout_encoder import RolloutEncoderGraphs
from algorithms.ti_marl.policy.joint import JointActor, PrefixCritic, PrefixMemory


def release_idle_segments(device, previous_reserved):
    """Return idle CUDA segments only between complete V5 updates.

    Graph captures use private pools that can accumulate across rollouts.
    Wait until the update frame and its temporary tensors are gone. Keep
    small caches and avoid a process-wide allocator call inside a minibatch.
    """
    if (
        device.type != "cuda"
        or torch.cuda.device_count() != 1
        or torch.cuda.get_allocator_backend() != "native"
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    stats = torch.cuda.memory_stats(device)
    reserved = stats["reserved_bytes.all.current"]
    occupied = stats["active_bytes.all.current"] + stats["inactive_split_bytes.all.current"]
    if reserved > previous_reserved and reserved - occupied >= 256 * 2**20:
        torch.cuda.empty_cache()


class RolloutSession:
    def __init__(self, learner, marks):
        self.actor = learner.actor
        self.critic = learner.critic
        self.marks = marks
        self.enabled = False
        self.graphs = None
        self.constraints = None
        self.action_cuda = learner.action_cuda
        self.critic_cuda = learner.critic_cuda
        self.critic_group_cuda = (
            learner.critic_group_cuda and len(learner.rollout.steps) * learner.ppo_epochs >= 16
        )
        self.prefix_cuda = learner.prefix_cuda
        self.typed_prefixes = learner.typed_prefixes
        # A tiny rollout cannot amortize a pair of graphs for each layout.
        self.actor_fit_cuda = (
            learner.actor_fit_cuda and sum(len(step.traces) for step in learner.rollout.steps) >= 16
        )
        self.fitting = None
        self.losses = None
        self.extra = []

    def begin(self):
        a, c = self.actor, self.critic
        if (
            type(a) is not JointActor
            or type(c) is not PrefixCritic
            or type(a.memory) is not PrefixMemory
            or type(c.memory) is not PrefixMemory
            or a.variant != "V5-Choice-Critic"
            or not c.centralised
            or a.charger_only
            or a.fixed_allocation_modes is not None
            or c.charger_only
            or c.fixed_allocation
        ):
            return
        self.enabled = True
        c._site_inputs = CriticSiteInputs(c, compact=self.action_cuda)
        # Both modules select the same policy-facing curves for each site.
        # The centralised critic state must never enter this dictionary.
        a.forecasts._replay_inputs = c.forecasts._replay_inputs = {}
        self._attach(c.encoder, "critic")
        if c.encoder.pool_query.is_cuda:
            self.constraints = c.connections._rollout_graphs = ConstraintGraphs(c.connections)
            if self.action_cuda:
                from algorithms.ti_marl.experiments.critic_site_graphs import CriticSiteGraphs
                from algorithms.ti_marl.experiments.order_graphs import OrderGraphs

                self._install(c.memory, "_order_graphs", "critic_order", OrderGraphs(c.memory))
                self._install(
                    c,
                    "_site_graphs",
                    "critic_site",
                    CriticSiteGraphs(
                        c, pack=self.critic_cuda, fit=self.prefix_cuda, typed=self.typed_prefixes
                    ),
                )
                if self.critic_cuda and c._site_graphs.stream is not None:
                    from algorithms.ti_marl.experiments.critic_loss import CriticLossGraphs

                    if self.prefix_cuda:
                        from algorithms.ti_marl.experiments.critic_fit import CriticFit

                        self._install(self, "fitting", "critic_fit", CriticFit(c._site_graphs))
                        if self.critic_group_cuda:
                            from algorithms.ti_marl.experiments.critic_groups import (
                                CriticGroupGraphs,
                            )

                            self._install(
                                c._site_inputs,
                                "group_graphs",
                                "critic_groups",
                                CriticGroupGraphs(c, c._site_graphs.stream),
                            )

                    self._install(
                        self, "losses", "critic_loss", CriticLossGraphs(c.encoder.pool_query.device)
                    )

    def _install(self, owner, name, key, plans):
        setattr(owner, name, plans)
        self.extra.append((owner, name, key, plans))

    def _attach(self, encoder, phase):
        if encoder.pool_query.is_cuda:
            self.encoder = encoder
            self.phase = phase
            self.graphs = encoder._rollout_graphs = RolloutEncoderGraphs(encoder)

    def _release(self):
        while self.extra:
            owner, name, key, plans = self.extra.pop()
            setattr(owner, name, None)
            if self.marks is not None:
                if hasattr(plans, "plans"):
                    self.marks[f"replay_{key}_plans"] = len(plans.plans)
                    self.marks[f"replay_{key}_hits"] = plans.hits
                    if key == "critic_site" and self.critic_cuda:
                        self.marks["replay_critic_packed_hits"] = plans.packed_hits
                    if key == "critic_groups" and self.typed_prefixes:
                        self.marks["replay_critic_fixed_hits"] = plans.fixed_hits
                    if key == "actor_site":
                        self.marks["replay_actor_packed_hits"] = plans.packed_hits
                else:
                    self.marks[f"replay_{key}_steps"] = len(plans.entries)
                    if key == "critic_fit":
                        self.marks["replay_critic_fit_hits"] = plans.hits
                        if self.typed_prefixes:
                            self.marks["replay_critic_matrix_hits"] = plans.matrix_hits
                            self.marks["replay_critic_row_hits"] = plans.row_hits
            plans.close()
        if self.critic._site_inputs is not None:
            if self.marks is not None:
                self.marks["replay_sites_steps"] = len(self.critic._site_inputs.entries)
            self.critic._site_inputs.close()
            self.critic._site_inputs = None
        if self.constraints is not None:
            constraints, self.constraints = self.constraints, None
            self.critic.connections._rollout_graphs = None
            if self.marks is not None:
                self.marks["replay_constraint_plans"] = len(constraints.plans)
                self.marks["replay_constraint_hits"] = constraints.hits
            constraints.close()
        if self.graphs is not None:
            graphs, self.graphs = self.graphs, None
            self.encoder._rollout_graphs = None
            if self.marks is not None:
                self.marks[f"replay_{self.phase}_plans"] = len(graphs.plans)
                self.marks[f"replay_{self.phase}_hits"] = graphs.hits
            graphs.close()

    def actor_phase(self):
        if self.enabled:
            self._release()
            self._attach(self.actor.encoder, "actor")
            if self.action_cuda:
                from algorithms.ti_marl.experiments.actor_routes import ActorRoutes

                a = self.actor
                self._install(a, "_routes", "actor_routes", ActorRoutes(a))
                if a.encoder.pool_query.is_cuda:
                    from algorithms.ti_marl.experiments.actor_heads import ActorHeadGraphs
                    from algorithms.ti_marl.experiments.order_graphs import OrderGraphs

                    self._install(a.memory, "_order_graphs", "actor_order", OrderGraphs(a.memory))
                    heads = ActorHeadGraphs(a)
                    if heads.stream is not None:
                        self._install(a, "_head_graphs", "actor_head", heads)
                        if self.actor_fit_cuda:
                            from algorithms.ti_marl.experiments.actor_sites import ActorSites

                            sites = ActorSites(a)
                            if sites.stream is not None:
                                self._install(a, "_actor_sites", "actor_site", sites)
                    self._install(
                        a.connections,
                        "_rollout_graphs",
                        "actor_constraint",
                        ConstraintGraphs(a.connections),
                    )

    def close(self):
        if self.enabled:
            if self.marks is not None:
                self.marks["replay_forecasts"] = len(self.actor.forecasts._replay_inputs)
            self.actor.forecasts._replay_inputs = self.critic.forecasts._replay_inputs = None
            self._release()
            self.enabled = False
