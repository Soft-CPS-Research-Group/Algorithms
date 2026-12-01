"""Feed the reference RBCs the same issued curves as the learned policies."""

from pathlib import Path

import numpy as np

from algorithms.agents.baseline_policies import RBCCommunityPolicy, RBCSmartLocalPolicy
from algorithms.comparators.interface import ComparatorInterface
from algorithms.configuration.comparators import ConstructorPriceSettings
from algorithms.ti_marl.runtime.forecasts import ESTIMATED, PUBLISHED


class RuleInputs:
    def __init__(self, rule):
        self.rule = rule

    def attach(self, **kwargs):
        self.rule.attach_environment(**kwargs)
        self.names = tuple(kwargs["metadata"]["building_names"])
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
        values = np.full((3, 95), np.nan)
        if curve is None:
            return values
        array = np.asarray(curve.values)[:, 1:96]
        quality = np.asarray(curve.quality)[:, 1:96]
        values[:, : array.shape[1]] = np.where(
            np.isin(quality, (ESTIMATED, PUBLISHED)), array, np.nan
        )
        return values

    def observations(self, snapshot, raw):
        issued = {c.site: self.curves(c) for c in snapshot.outlooks}
        absent = self.curves(None)
        rows = []
        missing = {}
        for fault in snapshot.fault_evidence:
            if fault.fault_mode != "missing":
                continue
            if fault.target_type == "district":
                for site in self.names:
                    missing.setdefault(site, set()).add(f"district__{fault.target_feature}")
            elif fault.target_type == "building":
                missing.setdefault(fault.target_id, set()).add(fault.target_feature)
            else:
                site = fault.target_id.partition("/")[0]
                key = f"{fault.target_type}::{fault.target_id}::{fault.target_feature}"
                missing.setdefault(site, set()).add(key)
        for site, row, index in zip(self.names, raw, self.rule._obs_index, strict=True):
            price, load, pv = issued.get(site, absent)
            features = [price, pv, load - pv]
            augmented = np.concatenate((row, *features))
            for key in missing.get(site, ()):
                if key in index:
                    augmented[index[key]] = np.nan
            # Rebuild programme urgency from the announced window and site clock.
            now = snapshot.clock_seconds / (3600 * self.rule.step_hours)
            for prefix in self.rule._deferrable_observation_prefixes(index):

                def field(key):
                    return self.rule._get_deferrable_value(
                        augmented, index, prefix, key, default=np.nan
                    )

                first, last = field("earliest_start_time_step"), field("latest_start_time_step")
                slack = max(last - now, 0) if np.isfinite(last) and last >= 0 else np.nan
                ratio = np.clip(slack / max(last - first, 1), 0, 1) if first >= 0 else np.nan
                for field_name, measured in (
                    ("slack_steps", slack),
                    ("slack_ratio", ratio),
                    ("urgency_ratio", 1 - ratio),
                    ("hours_until_latest_start", slack * self.rule.step_hours),
                    (
                        "hours_until_deadline",
                        (field("deadline_time_step") - now) * self.rule.step_hours,
                    ),
                    ("must_start_now", float(slack == 0)),
                ):
                    for key in (f"{prefix}::{field_name}", f"{prefix}_{field_name}"):
                        if key in index:
                            augmented[index[key]] = measured
            rows.append(augmented)
        return rows

    def predict(self, snapshot, raw):
        return self.rule.predict(self.observations(snapshot, raw), deterministic=True)


class ThesisRBC(ComparatorInterface):
    supports_dynamic_topology = True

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
