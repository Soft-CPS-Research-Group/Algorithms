"""Own constant buffers and encoder graph plans for just one V5 update."""

from algorithms.ti_marl.experiments.constraint_graphs import ConstraintGraphs
from algorithms.ti_marl.experiments.critic_inputs import CriticSiteInputs
from algorithms.ti_marl.experiments.rollout_encoder import RolloutEncoderGraphs
from algorithms.ti_marl.policy.joint import JointActor, PrefixCritic, PrefixMemory


class RolloutSession:
    def __init__(self, learner, marks):
        self.actor = learner.actor
        self.critic = learner.critic
        self.marks = marks
        self.enabled = False
        self.graphs = None
        self.constraints = None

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
        c._site_inputs = CriticSiteInputs(c)
        # Both modules select the same policy-facing curves for each site.
        # The centralised critic state must never enter this dictionary.
        a.forecasts._replay_inputs = c.forecasts._replay_inputs = {}
        self._attach(c.encoder, "critic")
        if c.encoder.pool_query.is_cuda:
            self.constraints = c.connections._rollout_graphs = ConstraintGraphs(c.connections)

    def _attach(self, encoder, phase):
        if encoder.pool_query.is_cuda:
            self.encoder = encoder
            self.phase = phase
            self.graphs = encoder._rollout_graphs = RolloutEncoderGraphs(encoder)

    def _release(self):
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

    def close(self):
        if self.enabled:
            if self.marks is not None:
                self.marks["replay_forecasts"] = len(self.actor.forecasts._replay_inputs)
            self.actor.forecasts._replay_inputs = self.critic.forecasts._replay_inputs = None
            self._release()
            self.enabled = False
