"""Feed the reference RBCs the same issued curves as the learned policies."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from algorithms.agents.baseline_policies import RBCCommunityPolicy, RBCSmartLocalPolicy
from algorithms.agents.rbc_agent import ElectricalServiceInfo
from algorithms.comparators.forecast_inputs import policy_arrays
from algorithms.comparators.interface import ComparatorInterface, ComparatorView
from algorithms.comparators.rule_compiler import RuleCompiler
from algorithms.configuration.comparators import ConstructorPriceSettings
from algorithms.ti_marl.runtime.forecasts import ESTIMATED, PUBLISHED


class ChargerRule(RBCSmartLocalPolicy):
    """Run the local rule after dispatching externally selected EV requests."""

    defer_ev_on_reduction = False

    def __init__(self, config):
        super().__init__(config)
        self.charging = {}

    def _apply_ev_dynamic_headroom_limit(self, value, *args, **kwargs):
        # Account for the EV request before the RBC controls non-EV equipment.
        # The network owns the charging proposal; SoftCPS owns its physical limiter.
        super()._apply_ev_dynamic_headroom_limit(value, *args, **kwargs)
        return value

    def _compute_ev_action(self, agent_idx, obs, obs_map, charger_info, bounds, action_name=""):
        return self.charging.get((self._agent_buildings[agent_idx], action_name), 0.0)


class RuleInputs:
    def __init__(self, rule):
        self.rule = rule

    def attach(self, **kwargs):
        self.rule.attach_environment(**kwargs)
        self.names = tuple(kwargs["metadata"]["building_names"])
        self.original_dataset = self.rule._dataset_info
        self.raw_widths = [len(row) for row in kwargs["observation_names"]]
        columns = self.column_names()
        for width, index in zip(self.raw_widths, self.rule._obs_index, strict=True):
            # Native heuristic aliases can mix independently generated
            # forecasts. Keep raw positions intact, then add the common view.
            for key in tuple(index):
                if "forecast" in key.casefold() or "predicted" in key.casefold():
                    del index[key]
            index.update({key: width + i for i, key in enumerate(columns)})

    def column_names(self):
        channels = ["price", "pv", "net"]
        return tuple(
            f"forecast_{channel}_next_{quarter * 15}m"
            for channel in channels
            for quarter in range(1, 96)
        )

    @staticmethod
    def curves(curve):
        if curve is None:
            return np.full((3, 95), np.nan)
        series, quality = policy_arrays(curve)
        quality = quality[:, 1:96]
        usable = (quality == ESTIMATED) | (quality == PUBLISHED)
        points = np.where(usable, series[:, 1:96], np.nan)
        if points.shape == (3, 95) and points.dtype == np.float64:
            return points
        values = np.full((3, 95), np.nan)
        values[:, : points.shape[1]] = points
        return values

    def observations(self, snapshot, raw):
        issued = {c.site: c for c in snapshot.outlooks}
        rows = []
        local = isinstance(self.rule, RBCSmartLocalPolicy)
        entity_kinds = {
            "stationary_battery": "storage",
            "bidirectional_ev_charger": "charger",
            "ev_charger": "charger",
            "deferrable_appliance": "deferrable_appliance",
            "pv_monitor": "pv",
        }
        for site, row, index in zip(self.names, raw, self.rule._obs_index, strict=True):
            price, load, pv = self.curves(issued.get(site))
            # The flattened source can also contain true-state diagnostics and
            # direct EV rows. Only repopulate columns present in the released
            # typed observations, preserving the rule's original action binding.
            augmented = np.full(len(row) + 3 * len(price), np.nan)
            forecasts = augmented[len(row) :].reshape(3, -1)
            forecasts[0] = price
            forecasts[1] = pv
            np.subtract(load, pv, out=forecasts[2])
            for part in snapshot.parts_for(site):
                if (
                    not part.policy_input
                    or part.use == "trace_only"
                    or not part.valid
                    or len(part.values) != 1
                ):
                    continue
                field = part.observation_id
                if part.sensor_type == "community_aggregate_service":
                    if local and field.startswith("community_"):
                        continue
                    district = index.get("district__" + field)
                    if district is not None:
                        augmented[district] = part.values[0]
                    column = index.get(field)
                elif part.sensor_type == "building_meter":
                    column = index.get(field)
                elif (kind := entity_kinds.get(part.sensor_type)) is not None:
                    column = index.get(f"{kind}::{part.source_entity_id}::{field}")
                else:
                    continue
                if column is not None:
                    augmented[column] = part.values[0]
            rows.append(augmented)
        return rows

    @contextmanager
    def current_service(self, snapshot):
        dataset = self.original_dataset or {}
        services = dict(dataset.get("electrical_service_info") or {})
        for site, declaration in (getattr(snapshot, "electrical_declarations", None) or {}).items():
            initial = services.get(site, ElectricalServiceInfo())
            new = {}
            for side in ("import", "export"):
                total = declaration.get("grid_" + side, {}).get("max")
                phases = declaration.get("phase_" + side, {}).get("max")
                if total is not None:
                    new["total_" + side + "_kw"] = total
                if phases is not None:
                    new["phase_" + side + "_kw"] = phases
            services[site] = replace(initial, **new)
        self.rule._dataset_info = {**dataset, "electrical_service_info": services}
        try:
            yield
        finally:
            self.rule._dataset_info = self.original_dataset

    def predict(self, snapshot, raw):
        with self.current_service(snapshot):
            return self.rule.predict(self.observations(snapshot, raw), deterministic=True)

    def typed_dispatch(self, snapshot, raw, codec, group_modes):
        return codec.decode_teacher_actions(
            snapshot, self.predict(snapshot, raw), group_modes=group_modes
        )


class RuleAuditView(ComparatorView):
    """Prepare a single causal observation for the audit and a matching standalone RBC."""

    compiler_type = RuleCompiler
    electrical_only = False

    def set_audit_scope(self, scope):
        self.electrical_only = scope == "electrical"

    def _compile_outlook(self, payload, info):
        # A new community can replace the compiler on attachment.
        self.compiler.reservation_constraints = not self.electrical_only
        return super()._compile_outlook(payload, info)

    def can_share(self, controller):
        model = controller.model
        requests = getattr(controller, "_forecast_requests", {})
        request = requests.get((0, 0))
        payload = controller._entity_current_payload or {}
        meta = payload.get("meta", {})
        delivered = meta.get("forecast_observations", {})
        return (
            type(model) is ThesisRBC
            and getattr(model, "_export_references", None) is None
            and controller.config["simulator"].get("topology_mode") == "static"
            and len(requests) == 1
            and request is not None
            and "forecasts" in payload
            and "algorithms_day_ahead_tariff" not in meta
            and delivered.get("method") == request.method == "daily_persistence"
            and delivered.get("hours") == request.hours == 24
            and set(delivered.get("signals", ())) == set(request.signals)
            and set(request.signals) == {"price_per_kwh", "non_shiftable_kw", "solar_kw"}
            and self.settings.model_dump() == model.settings.model_dump(exclude={"local_rule"})
        )


class ThesisRBC(ComparatorInterface):
    supports_dynamic_topology = True
    compiler_type = RuleCompiler
    # Both enclosed policies use only deterministic NumPy operations.
    deterministic_numpy_policy = True

    def __init__(self, config):
        stage = config["algorithm"]
        settings = ConstructorPriceSettings.model_validate(stage["hyperparameters"])
        super().__init__(config, settings)
        shared = stage["name"] == "ThesisCommunityRBC"
        policy = RBCCommunityPolicy if shared else RBCSmartLocalPolicy
        self.rule = policy(
            {
                **config,
                "algorithm": {
                    "name": policy.__name__,
                    "hyperparameters": settings.local_rule.model_dump(exclude_none=True),
                },
            }
        )
        self.rule.protect_running_programmes = True
        self.rule.prioritise_service_deadlines = True
        self.rule_inputs = RuleInputs(self.rule)

    def attach_environment(self, **kwargs):
        super().attach_environment(**kwargs)
        self.rule_inputs.attach(**kwargs)

    def on_episode_start(self, *, episode, training):
        super().on_episode_start(episode=episode, training=training)
        self.rule.on_episode_start(episode=episode, training=training)

    def predict(self, observations, deterministic=None, *, context=None):
        return self.rule_inputs.predict(self.snapshot, observations)

    def update(self, *args, **kwargs):
        return None

    def export_artifacts(self, output_dir, context=None):
        path = Path(output_dir) / "thesis-rbc.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.settings.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return {
            "format": "rule_based",
            "deployable": False,
            "runtime_only_reason": "requires the CityLearn interface and its issued forecast view",
            "artifacts": [{"agent_index": 0, "path": path.name, "format": "rule_based"}],
        }
