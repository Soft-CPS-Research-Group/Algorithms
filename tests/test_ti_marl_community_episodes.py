"""Exercise the shared job loop with isolated, deterministic simulator doubles."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from gymnasium.spaces import Box

from algorithms.configuration.project import validate_config
from algorithms.registry import build_execution_unit
from algorithms.runtime.community_episodes import CommunityEpisodeSource
from algorithms.runtime.controller import SimulationController
from algorithms.ti_marl.learning.operating_reward import TERM_WEIGHTS
from tests.ti_marl_fixtures import entity_payload, entity_specs, typed_interface_payload

# Physical readings for the charger and the one-slot programme in the first
# community. The subsequent community uses the same policy with storage alone.
CHARGER_READINGS = {
    "connected_ev_battery_capacity_kwh": ("kWh", 40.0),
    "connected_ev_required_soc_departure": ("fraction", 0.46),
    "hours_until_departure": ("h", 0.25),
    "connected_ev_departure_time_step": ("timestamp", 1.0),
    "charger_efficiency_ratio": ("fraction", 1.0),
    "last_applied_power_kw": ("kW", 0.0),
}
PROGRAMME_READINGS = {
    "cycle_duration_steps": ("count", 1.0),
    "cycle_peak_power_kw": ("kW", 1.0),
    "start_power_kw": ("kW", 1.0),
    "hours_until_deadline": ("h", 0.0),
}


class SyntheticCommunity:
    def __init__(self, schema, **options):
        self.unwrapped = self
        self.schema = schema
        self.interface = options["interface"]
        self.topology_mode = options["topology_mode"]
        self.central_agent = options["central_agent"]
        self.seconds_per_time_step = 900
        self.random_seed = options.get("random_seed", 0)
        self.building_names = list(schema["buildings"])
        start = options["simulation_start_time_step"]
        end = options["simulation_end_time_step"]
        self.time_steps = end - start + 1
        self.episode_tracker = SimpleNamespace(
            episode=0,
            episode_start_time_step=start,
            episode_end_time_step=end,
            episode_time_steps=self.time_steps,
            reset_episode_index=lambda: None,
        )
        self.entity_specs = entity_specs(self.building_names)
        self.entity_specs["tables"]["storage"]["features"].extend(
            ("capacity_kwh", "last_applied_power_kw")
        )
        self.action_names = [["electrical_storage"] for _ in self.building_names]
        self.entity_specs["tables"]["charger"]["features"].extend(CHARGER_READINGS)
        self.entity_specs["tables"]["deferrable_appliance"]["features"].extend(PROGRAMME_READINGS)
        if schema["mixed_equipment"]:
            self.action_names[0].extend(("electric_vehicle_storage_charger_1", "deferrable_appliance_washer"))
        else:
            for key in ("charger", "deferrable_appliance", "ev"):
                self.entity_specs["tables"][key]["ids"] = []
                if key in self.entity_specs["actions"]:
                    self.entity_specs["actions"][key]["ids"] = []
        self.flat_action_space = [Box(-1.0, 1.0, (len(names),)) for names in self.action_names]
        self.observation_space = {}
        self.buildings = [
            SimpleNamespace(name=name, electrical_service_enabled=False)
            for name in self.building_names
        ]
        self.actions = []
        self.closed = False

    def get_metadata(self):
        return {"buildings": [{"name": name} for name in self.building_names]}

    def _frame(self):
        payload = entity_payload(self.building_names, time_step=self.time_step)
        # Publish interval energies on the same contract as SoftCPS (15 min).
        payload["tables"]["building"][:, :2] *= self.seconds_per_time_step / 3600
        if self.schema["mixed_equipment"]:
            for key, fields in (("charger", CHARGER_READINGS), ("deferrable_appliance", PROGRAMME_READINGS)):
                extra = [[value for _, value in fields.values()]]
                payload["tables"][key] = np.concatenate((payload["tables"][key], extra), axis=1)
        else:
            for key in ("charger", "deferrable_appliance", "ev"):
                payload["tables"][key] = np.empty((0, len(self.entity_specs["tables"][key]["features"])))
            for key in list(payload["edges"]):
                if "charger" in key or "deferrable" in key:
                    del payload["edges"][key]
            payload["meta"]["runtime_status"]["asset_connections"] = []
        payload["tables"]["storage"] = np.column_stack(
            (
                payload["tables"]["storage"],
                [20.0] * len(self.buildings),
                [0.0] * len(self.buildings),
            )
        )
        return payload

    def reset(self, **kwargs):
        self.time_step = 0
        return self._frame(), {}

    def step(self, actions):
        self.actions.append(actions)
        self.time_step += 1
        terms = {**dict.fromkeys(TERM_WEIGHTS, 0.0), "ev_excess_kwh": 0.0}
        terms["energy_cost_eur"] = self.schema["cost"]
        return (
            self._frame(),
            [0.0] * len(self.buildings),
            self.time_step == self.time_steps - 1,
            False,
            {
                "thesis_reward_terms": terms,
                "duration_seconds": 450.0 if self.time_step == 1 else 900.0,
            },
        )

    def close(self):
        self.closed = True


def _recipe(tmp_path):
    interfaces = tmp_path / "interfaces"
    interfaces.mkdir()
    for member in ("Site_A", "Site_B", "Site_C", "Site_D"):
        interface = typed_interface_payload(
            member, controllable=member != "Site_C", charger_and_programme=member == "Site_A"
        )
        for field in ("non_shiftable_load", "solar_generation"):
            interface["sensors"]["self"]["channels"]["energy"]["observations"][field]["unit"] = "kWh"
        interface["constraints"]["grid_export"] = {"unit": "kW", "max": 13.8}
        if member == "Site_A":
            for sensor, channel, fields in (
                ("charger_1", "ev_state", CHARGER_READINGS),
                ("deferrable_1", "schedule", PROGRAMME_READINGS),
            ):
                observations = interface["sensors"][sensor]["channels"][channel]["observations"]
                observations.update({name: {"unit": unit, "policy_input": True} for name, (unit, _) in fields.items()})
            interface["actuators"]["charger_1"]["reservation_profile"] = {
                "battery_efficiency": 1.0, "hourly_loss": 0.0,
                "ev_battery_rating_kw": 7.0, "ev_taper_start_soc": 0.9, "ev_taper_at_full": 0.25,
            }
        if member != "Site_C":
            interface["actuators"]["battery_1"]["reservation_profile"] = {
                "battery_efficiency": 0.94,
                "hourly_loss": 0.0,
            }
        interface["sensors"]["battery_1"]["channels"]["storage_state"]["observations"][
            "capacity_kwh"
        ] = {
            "unit": "kWh",
            "policy_input": True,
        }
        interface["sensors"]["battery_1"]["channels"]["storage_state"]["observations"][
            "last_applied_power_kw"
        ] = {
            "unit": "kW",
            "policy_input": True,
        }
        (interfaces / f"{member}.yaml").write_text(yaml.safe_dump(interface))

    def schema(name, buildings, cost):
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "seconds_per_time_step": 900,
                    "buildings": dict.fromkeys(buildings, {}),
                    "topology_events": [],
                    "mixed_equipment": name == "first",
                    "cost": cost,
                }
            )
        )
        return str(path)

    first = schema("first", ("Site_A", "Site_B"), 2.0)
    second = schema("second", ("Site_C", "Site_A", "Site_D"), 9.0)
    validation = schema("validation", ("Site_D",), 20.0)
    return {
        "schema_version": "algorithms.config.v1",
        "metadata": {"experiment_name": "synthetic", "run_name": "calendar"},
        "tracking": {"mlflow_enabled": False, "progress_updates_enabled": False},
        "runtime": {"job_dir": str(tmp_path), "log_dir": str(tmp_path)},
        "outputs": {"model_artifacts": "none"},
        "simulator": {
            "dataset_name": "validation",
            "dataset_path": validation,
            "interface": "entity",
            "reward_function": "RewardFunction",
            "simulation_start_time_step": 15,
            "simulation_end_time_step": 16,
            "episode_time_steps": 2,
            "export": {"export_kpis_on_episode_end": False, "mode": "none"},
        },
        "training": {
            "community_episodes": [
                {
                    "community_id": "first",
                    "dataset_path": first,
                    "simulation_start_time_step": 0,
                    "simulation_end_time_step": 2,
                    "random_seed": 13,
                    "bootstrap_on_end": True,
                },
                {
                    "community_id": "second",
                    "dataset_path": second,
                    "simulation_start_time_step": 7,
                    "simulation_end_time_step": 10,
                    "random_seed": 17,
                    "topology_mode": "dynamic",
                },
            ]
        },
        "pipeline": [
            {
                "algorithm": "TIMARL",
                "hyperparameters": {
                    "method_variant": "V5-Choice-Critic",
                    "typed_interfaces_dir": str(interfaces),
                    "actor": {"d_model": 16, "attention_heads": 4, "relation_layers": 1},
                    "rollout_steps": 16,
                    "ppo_epochs": 1,
                },
            }
        ],
    }


def test_community_calendar_uses_one_learner_and_separates_rollouts(tmp_path, monkeypatch):
    config = validate_config(_recipe(tmp_path)).to_dict()
    environments = []

    def make_environment(**kwargs):
        environment = SyntheticCommunity(**kwargs)
        environments.append(environment)
        return environment

    source = CommunityEpisodeSource(config, tmp_path, env_factory=make_environment)
    opened = source.open(0, training=True)
    wrapper = SimulationController(opened.adapter.env, config=config)
    wrapper.community_episode = opened
    wrapper.community_episode_source = source
    model = build_execution_unit(config)
    wrapper.set_model(model)
    model.interval_reward_feedback = lambda env, step, info: {}
    with torch.no_grad():
        head = model.actor.mode_heads["stationary_storage"]
        head.weight.zero_()
        head.bias.copy_(head.bias.new_tensor([-12.0, 12.0, -12.0]))

    batches = []
    update = model.learner.update

    def capture_update(**kwargs):
        batches.append(tuple(model.learner.rollout.steps))
        return update(**kwargs)

    monkeypatch.setattr(model.learner, "update", capture_update)
    wrapper.learn(episodes=3, deterministic_finish=True)

    assert len(batches) == 2 and list(map(len, batches)) == [2, 3]
    assert [[step.seconds for step in batch] for batch in batches] == [[450.0, 900.0], [450.0, 900.0, 900.0]]
    assert [row.snapshot.agent_ids for row in batches[0]] == [("Site_A", "Site_B")] * 2
    assert [row.snapshot.agent_ids for row in batches[1]] == [("Site_C", "Site_A", "Site_D")] * 3
    equipment_types = [{"stationary_storage", "deferrable", "ev_session"}, {"stationary_storage"}]
    for batch, expected in zip(batches, equipment_types, strict=True):
        for step in batch:
            groups = step.snapshot.groups_for("Site_A")
            assert {group.group_type for group in groups} == expected
            trace = step.traces["Site_A"]
            assert not trace.unresolved
            assert set(trace.order) == {group.group_id for group in groups}
    assert batches[0][-1].truncated and not batches[0][-1].terminated
    assert batches[1][-1].terminated and not batches[1][-1].truncated
    assert batches[0][-1].next_values and set(batches[0][-1].next_values) == {"Site_A", "Site_B"}
    assert [batch[0].community_reward for batch in batches] == [-1.0, -3.0]
    assert wrapper.global_step == 6 and wrapper.learning_step == 5
    assert source.total_transitions() == 6
    history = wrapper.get_episode_execution_history()
    assert [row["thesis_reference_sites"] for row in history] == [2, 3, 1]
    assert [row["community_id"] for row in history] == ["first", "second", "validation"]
    assert [row["topology_mode"] for row in history] == ["static", "dynamic", "static"]
    assert [env.random_seed for env in environments[:2]] == [13, 17]
    assert [row["thesis_decision_count"] for row in history] == [2, 3, 1]
    assert [row["thesis_site_attempts"] for row in history] == [4, 9, 1]
    assert len({row["input_identity"] for row in history}) == 3
    assert [env.closed for env in environments] == [True, True, False]
    assert len(model.learner.rollout) == 0
    assert model.learner.actor_optimizer.state
    assert any(state["step"].item() == 2 for state in model.learner.actor_optimizer.state.values())
    assert (tmp_path / "community-inputs" / "1" / "inputs.json").is_file()
    assert (tmp_path / "community-inputs" / "3" / "inputs.json").is_file()
    provenance = json.loads((tmp_path / "inputs.json").read_text())
    assert provenance["identity_sha256"] == config["runtime"]["input_identity"]
    assert [row["input_identity"] for row in provenance["episodes"]] == [
        row["input_identity"] for row in history
    ]
    assert history[1]["initial_sites"] == ["Site_C", "Site_A", "Site_D"]
    mixed_actions = environments[0].actions[0]["tables"]
    assert mixed_actions["charger"][0][0] > 0
    assert mixed_actions["deferrable_appliance"][0][0] == 1
    case_actions = environments[1].actions[0]["tables"]["building"]
    assert case_actions[0][0] == 0.0
    assert case_actions[1][0] > 0.0 and case_actions[2][0] > 0.0


def test_community_calendar_validates_one_learner_and_explicit_windows(tmp_path):
    recipe = _recipe(tmp_path)
    assert validate_config(recipe).simulator.episodes == 3
    wrong = deepcopy(recipe)
    wrong["training"]["episodes"] = 1
    with pytest.raises(ValueError, match="calendar length"):
        validate_config(wrong)
    wrong = deepcopy(recipe)
    wrong["training"]["simulators"] = 2
    with pytest.raises(ValueError, match="one trainable thesis TIMARL"):
        validate_config(wrong)
    wrong = deepcopy(recipe)
    wrong["training"]["community_episodes"][0]["simulation_end_time_step"] = 0
    with pytest.raises(ValueError, match="simulation_end_time_step"):
        validate_config(wrong)
    wrong = deepcopy(recipe)
    wrong["checkpointing"] = {"restore_replay_buffer": True}
    with pytest.raises(ValueError, match="empty trajectory buffer"):
        validate_config(wrong)
    wrong = deepcopy(recipe)
    wrong["simulator"]["episode_time_steps"] = [[15, 16], [17, 18]]
    with pytest.raises(ValueError, match="evaluates one window"):
        validate_config(wrong)


def test_single_community_weights_resume_cannot_restore_on_policy_trajectory(tmp_path):
    recipe = _recipe(tmp_path)
    del recipe["training"]["community_episodes"]
    recipe["checkpointing"] = {
        "resume_training": True, "checkpoint_local_path": "partial.pth", "restore_replay_buffer": True
    }
    with pytest.raises(ValueError, match="empty trajectory buffer"):
        validate_config(recipe)
    recipe["checkpointing"]["restore_replay_buffer"] = False
    assert validate_config(recipe).checkpointing.resume_mode == "weights"


def test_dry_run_checks_later_communities_without_stepping(tmp_path, monkeypatch):
    from algorithms.runtime import simulator
    from algorithms.runtime.preflight import preflight_job

    recipe = _recipe(tmp_path)
    (tmp_path / "interfaces" / "Site_C.yaml").unlink()
    opened = []
    create = simulator.create_environment

    def factory(**kwargs):
        env = SyntheticCommunity(**kwargs)
        opened.append(env)
        return env

    def create_synthetic(config, directory, **kwargs):
        return create(config, directory, env_factory=factory)

    monkeypatch.setattr(simulator, "create_environment", create_synthetic)
    with pytest.raises(ValueError, match="without typed interfaces.*Site_C"):
        preflight_job(recipe)
    assert len(opened) == 2
    assert all(env.closed and not env.actions for env in opened)


def test_physical_layout_rejects_active_unsupported_profiles():
    from algorithms.agents.environment_validation import validate_timarl_physical_layout

    charger = SimpleNamespace(
        charger_id="ev",
        max_charging_power=7,
        max_discharging_power=0,
        charge_efficiency_curve=((0.0, 1.0), (0.95, 0.95)),
        discharge_efficiency_curve=((0.0, 1.0), (0.82, 0.85)),
    )
    env = SimpleNamespace(
        buildings=[SimpleNamespace(name="A", electric_vehicle_chargers=[charger])]
    )
    validate_timarl_physical_layout(env, [["electrical_storage"]])
    charger.max_discharging_power = 7
    with pytest.raises(ValueError, match="constant discharge_efficiency_curve"):
        validate_timarl_physical_layout(env, [["electrical_storage"]])
    with pytest.raises(ValueError, match="thermal service profile"):
        validate_timarl_physical_layout(env, [["cooling_or_heating_device"]])


def test_public_job_exports_ordered_community_evidence(tmp_path, monkeypatch):
    from algorithms.runtime import job
    from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

    recipe = _recipe(tmp_path)
    recipe["outputs"] = {"model_artifacts": "bundle"}
    environments = []
    output = tmp_path / "jobs" / "synthetic-ti-marl-calendar"

    def factory(**kwargs):
        if not environments:
            initial = json.loads((output / "progress" / "progress.json").read_text())
            assert initial["step_total"] == 2
            assert initial["global_step_total"] == 6
        env = SyntheticCommunity(**kwargs)
        environments.append(env)
        return env

    monkeypatch.setattr(job, "CityLearnEnv", factory)
    monkeypatch.setattr(SoftCPSRewardFeedback, "transition_info", lambda *args: {})
    job.run_experiment(recipe, "synthetic-ti-marl-calendar", tmp_path)

    result = json.loads((output / "results" / "result.json").read_text())
    assert result["status"] == "completed"
    assert len(environments) == 3 and all(env.closed for env in environments)
    attestation = json.loads((output / "inputs.json").read_text())
    assert [row["community_id"] for row in attestation["episodes"]] == [
        "first",
        "second",
        "validation",
    ]
    assert all(
        list(output.rglob(f"evidence/community-inputs/{i}/inputs.json")) for i in range(1, 4)
    )
