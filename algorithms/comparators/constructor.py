"""Keep the physical constructor and choose each bounded action by the Local RBC rule."""

import json
from pathlib import Path

from algorithms.agents.baseline_policies import RBCSmartLocalPolicy
from algorithms.comparators.interface import ComparatorInterface
from algorithms.comparators.rule_inputs import RuleInputs
from algorithms.configuration.comparators import ConstructorPriceSettings
from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle
from algorithms.ti_marl.contracts.profile_registry import ACTION_PROFILES
from algorithms.ti_marl.runtime.forecasts import load_native_calibration
from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable

MODES = {
    profile["group_type"]: profile["modes"]
    for profile in ACTION_PROFILES.values()
    if profile["group_type"] != "ev_session" or "DISCHARGE_EV" in profile["modes"]
}


class SitePriceRule:
    """Evaluate the same price and service rules against the actually selected site prefix."""

    def __init__(self, rule, codec, site, groups, row):
        self.rule = rule
        self.site = site
        self.i = codec.building_names.index(site)
        self.obs = rule._meter_row(row, self.i)
        self.index = rule._obs_index[self.i]
        self.groups = {group.group_id: group for group in groups}
        self.slots = {
            group.group_id: codec._flat_action_name(
                group.group_type, group.adapter_target_entity_id or group.module_id
            )
            for group in groups
        }
        self.positions = {name: j for j, name in enumerate(codec.action_names[self.i])}
        rule._set_site_thresholds(self.i)
        rule._refresh_storage_info(self.i, self.obs, self.index)
        rule._init_dispatch_budget(self.i, self.obs, self.index)
        self.reduction = rule._reduction_active(self.obs, self.index)

    def preferred(self, key):
        group = self.groups[key]
        rule, i, obs, index = self.rule, self.i, self.obs, self.index
        name = self.slots[key]
        local = i, obs, index
        reduction = self.reduction
        mode, fraction = "IDLE", 0.0
        if group.enabled and name in self.positions:
            if group.group_type == "deferrable":
                value = rule._compute_deferrable_action(*local, name, (0, 1))
                prefix = rule._resolve_deferrable_observation_prefix(name, index)
                if value > 0 and (
                    not reduction or rule._deferrable_must_start_now(obs, index, prefix)
                ):
                    mode, fraction = "START", 1.0
            elif group.group_type == "ev_session":
                charger = rule._get_charger_info(i, self.positions[name])
                value = rule._compute_ev_action(*local, charger, (-1, 1), name)
                if value > 0 and (
                    not reduction
                    or rule._ev_service_is_urgent(rule._connected_ev_context(*local, charger, name))
                ):
                    mode, fraction = "CHARGE_EV", value
            else:
                value = rule._compute_storage_action(*local, name, (-1, 1))
                if value:
                    mode = "CHARGE_STATIONARY" if value > 0 else "DISCHARGE_STATIONARY"
                    fraction = abs(value)
        if mode not in {"IDLE", "START"}:
            port = next((p for p in group.ports if p.mode == mode and p.valid), None)
            if port and port.upper_bound > 0:
                fraction = min(1.0, fraction / port.upper_bound)
            else:
                mode, fraction = "IDLE", 0.0
        return ActionDecision(key, mode, fraction, MODES[group.group_type].index(mode))

    def account(self, power_kw):
        # The local economic rule can use the surplus or import remaining after
        # exact programme starts and already-selected continuous powers.
        budget = self.rule._dispatch_budgets[self.i]
        net = budget["local_import_kw"] - budget["local_surplus_kw"] + power_kw
        budget["local_import_kw"] = max(0.0, net)
        budget["local_surplus_kw"] = max(0.0, -net)

    def construct(self, domain):
        proposals, modes, selected = {}, {}, []
        for key in domain.group_order:
            proposal = self.preferred(key)
            proposals[key] = proposal
            admissible = domain.admissible_modes(key)
            candidates = (proposal.mode, "IDLE", *MODES[self.groups[key].group_type])
            mode = next((mode for mode in candidates if mode in admissible), None)
            if mode is None:
                raise ReservationUnavailable(f"No constructive mode for {key}")
            domain.select_mode(key, mode)
            modes[key] = mode
            if mode == "START":
                self.account(domain.units[key].programme_kw[0])

        for key in domain.group_order:
            mode = modes[key]
            lo, hi = domain.fraction_bounds(key)
            proposal = self.preferred(key) if mode not in {"IDLE", "START"} else proposals[key]
            desired = proposal.fraction if proposal.mode == mode else lo
            fraction = min(hi, max(lo, desired))
            domain.select_fraction(key, fraction)
            if mode not in {"IDLE", "START"}:
                if proposal.mode == proposals[key].mode:
                    proposals[key] = proposal
                profile = domain.modes[key][mode]
                self.account(profile.direction * profile.current_max_kw * fraction)
            selected.append(
                ActionDecision(key, mode, fraction, MODES[self.groups[key].group_type].index(mode))
            )
        return LocalActionBundle(self.site, tuple(proposals.values())), LocalActionBundle(
            self.site, tuple(selected)
        )


class ConstructorPriceRule(ComparatorInterface):
    supports_dynamic_topology = True

    def __init__(self, config):
        settings = ConstructorPriceSettings.model_validate(config["algorithm"]["hyperparameters"])
        super().__init__(config, settings)
        self._algorithm_config = config["algorithm"]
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

    def evaluation_policy_state(self):
        """Identify the rule and its effective calibration across paired episodes."""
        # Each scenario needs its own schema-bound file even when the controller
        # receives exactly the same margins and startup readings. The input
        # manifest retains the file digest and verifies the schema separately.
        if self._attachment is None:
            margins, startup = load_native_calibration(
                self.settings.native_forecast_calibration_path
            )
        else:
            margins, startup = self.native_margins, self.startup_demand
        if margins is None:
            return self._algorithm_config, {}
        parameters = dict(self._algorithm_config["hyperparameters"])
        parameters.pop("native_forecast_calibration_path", None)
        parameters["native_calibration"] = {"margins_kw": margins, "startup_demand": startup}
        return {**self._algorithm_config, "hyperparameters": parameters}, {}

    def on_episode_start(self, *, episode, training):
        if training:
            raise ValueError("ConstructorPriceRule is an evaluation comparator")
        super().on_episode_start(episode=episode, training=training)
        self.proposals = None
        self.frame = {}
        self.rule.on_episode_start(episode=episode, training=training)

    def predict(self, observations, deterministic=None, *, context=None):
        rows = self.rule_inputs.observations(self.snapshot, observations)
        with self.rule_inputs.current_service(self.snapshot):
            rule = self.rule_inputs.rule
            # The mode and fraction passes read the same connector, but each
            # must still evaluate the dispatch budget of its own prefix.
            rule._decision_ev_readings = {}
            try:
                return self._construct_actions(rows)
            finally:
                rule._decision_ev_readings = None

    def _construct_actions(self, rows):
        self.rule._dispatch_budgets = {}
        self.rule._shared_community_budget = None
        self.rule._observed_storage_info = {}
        proposed, dispatched = [], []
        for site in self.snapshot.agent_ids:
            try:
                domain = self.reservation(site)
            except ReservationUnavailable as exc:
                isolated = self.isolate_site(site, exc)
                proposed.append(isolated)
                dispatched.append(isolated)
                continue
            policy = SitePriceRule(
                self.rule,
                self.codec,
                site,
                self.snapshot.groups_for(site),
                rows[self.codec.building_names.index(site)],
            )
            try:
                raw, selected = policy.construct(domain)
            except ReservationUnavailable as exc:
                try:
                    raw = selected = domain.verified_fallback(site, cause=exc)
                except ReservationUnavailable:
                    raw = selected = self.isolate_site(site, exc)
            proposed.append(raw)
            dispatched.append(selected)
        self.proposals = self.codec.encode(self.snapshot, proposed)
        self.frame = {"bundles": tuple(dispatched)}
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
