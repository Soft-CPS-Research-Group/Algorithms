"""Keep the physical constructor and choose each bounded action by the Local RBC rule."""

import json
from dataclasses import replace
from pathlib import Path

from algorithms.agents.baseline_policies import RBCSmartLocalPolicy
from algorithms.comparators.interface import ComparatorInterface
from algorithms.comparators.rule_inputs import RuleInputs
from algorithms.configuration.comparators import ConstructorPriceSettings
from algorithms.ti_marl.contracts.models import LocalActionBundle
from algorithms.ti_marl.contracts.profile_registry import ACTION_PROFILES
from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable

MODES = {
    profile["group_type"]: profile["modes"]
    for profile in ACTION_PROFILES.values()
    if profile["group_type"] != "ev_session" or "DISCHARGE_EV" in profile["modes"]
}


def construct_from_preferences(domain, preferences, group_types):
    """Keep the preferred mode if feasible, otherwise choose the closest available alternative."""
    desired = {decision.group_id: decision for decision in preferences.decisions}
    modes = {}
    for key in domain.group_order:
        choice = desired[key]
        admissible = domain.admissible_modes(key)
        mode = next(
            (
                value
                for value in (choice.mode, "IDLE", *MODES[group_types[key]])
                if value in admissible
            ),
            None,
        )
        if mode is None:
            raise ReservationUnavailable(f"No constructive mode for {key}")
        domain.select_mode(key, mode)
        modes[key] = mode

    selected = []
    for key in domain.group_order:
        choice, mode = desired[key], modes[key]
        lower, upper = domain.fraction_bounds(key)
        fraction = min(upper, max(lower, choice.fraction if choice.mode == mode else lower))
        domain.select_fraction(key, fraction)
        selected.append(
            replace(
                choice, mode=mode, mode_index=MODES[group_types[key]].index(mode), fraction=fraction
            )
        )
    return LocalActionBundle(preferences.agent_id, tuple(selected))


class ConstructorPriceRule(ComparatorInterface):
    supports_dynamic_topology = True

    def __init__(self, config):
        settings = ConstructorPriceSettings.model_validate(config["algorithm"]["hyperparameters"])
        super().__init__(config, settings)
        self.rule = RBCSmartLocalPolicy(
            {
                **config,
                "algorithm": {
                    "name": "RBCSmartLocalPolicy",
                    "hyperparameters": settings.local_rule.model_dump(exclude_none=True),
                },
            }
        )

        self.rule_inputs = RuleInputs(self.rule)
        self.proposals = None

    def attach_environment(self, **kwargs):
        super().attach_environment(**kwargs)
        self.rule_inputs.attach(**kwargs)

    def on_episode_start(self, *, episode, training):
        if training:
            raise ValueError("ConstructorPriceRule is an evaluation comparator")
        super().on_episode_start(episode=episode, training=training)
        self.proposals = None
        self.rule.on_episode_start(episode=episode, training=training)

    def predict(self, observations, deterministic=None, *, context=None):
        self.proposals = self.rule_inputs.predict(self.snapshot, observations)
        requested = self.codec.decode_teacher_actions(
            self.snapshot, self.proposals, group_modes=MODES
        )
        dispatched = []
        for bundle in requested:
            domain = self.reservation(bundle.agent_id)
            types = {
                group.group_id: group.group_type
                for group in self.snapshot.groups_for(bundle.agent_id)
            }
            try:
                dispatched.append(construct_from_preferences(domain, bundle, types))
            except ReservationUnavailable:
                dispatched.append(domain.verified_fallback(bundle.agent_id))
        return self.codec.encode(self.snapshot, dispatched)

    def audit_action_proposal(self):
        return self.proposals

    def update(self, *args, **kwargs):
        return None

    def export_artifacts(self, output_dir, context=None):
        path = Path(output_dir) / "constructor_price_rule.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.settings.model_dump(), indent=2) + "\n", encoding="utf-8")
        return {
            "format": "rule_based",
            "deployable": False,
            "runtime_only_reason": "requires the CityLearn observations and the reservation solver",
            "artifacts": [{"agent_index": 0, "path": path.name, "format": "rule_based"}],
        }
