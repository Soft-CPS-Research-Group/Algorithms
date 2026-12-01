"""Pure layout, configuration and accounting checks; no CityLearn episode is run."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from algorithms.agents.milp_policy import MILPPolicy
from algorithms.comparators.hybrid_layout import PaddedInventory
from algorithms.comparators.hybrid_networks import OnPolicyNetwork
from algorithms.configuration.project import validate_config
from algorithms.runtime import comparison_week as week
from algorithms.ti_marl.contracts.enums import HEALTH_SEVERITY, HealthState

RECIPES = Path(__file__).resolve().parents[1] / "configs/templates/comparators"


def recipe(name):
    return yaml.safe_load((RECIPES / f"{name}.yaml").read_text())


def test_padded_slots_and_observable_presence():
    hp = validate_config(recipe("padded-mappo")).pipeline[0].hyperparameters
    observation = dict(channel_id="production", observation_id="power", policy_input=True)
    sensor = NS(sensor_id="meter", sensor_type="pv_monitor", observations=[NS(**observation)])
    layout = PaddedInventory(hp, NS(interfaces={"test": NS(actuators=[], sensors=[sensor])}))

    def panel(site, id_):
        return NS(owner_agent_id=site, entity_id=id_, module_type="pv")

    def meter(id_, valid):
        return NS(
            **observation,
            sensor_type="pv_monitor",
            sensor_id="meter",
            source_entity_id=id_,
            values=(0.0,),
            valid=valid,
            estimated=False,
            age_seconds=0.0 if valid else 900.0,
            health=HealthState.HEALTHY if valid else HealthState.MISSING,
            normalisation="identity",
        )

    modules = [
        panel("night", "pv1"),
        panel("fault", "pv2"),
        panel("overflow", "pv3"),
        panel("overflow", "pv4"),
    ]
    parts = {
        "night": [meter("pv1", True)],
        "fault": [meter("pv2", False)],
        "absent": [meter("old-id", True)],
    }
    snapshot = NS(modules=modules, groups_for=lambda _: [], parts_for=parts.get, outlooks=[])
    sites, rows, slots, outside = layout.project(
        snapshot, ["night", "fault", "absent", "overflow"], None
    )
    assert sites == ("night", "fault", "absent") and outside == ("overflow",)
    np.testing.assert_array_equal(rows[:, :3], [[1, 0, 1], [1, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(rows[:, 4], [0, np.log1p(900), 0])
    np.testing.assert_array_equal(
        rows[:, 5],
        [
            HEALTH_SEVERITY[h]
            for h in (HealthState.HEALTHY, HealthState.MISSING, HealthState.UNKNOWN)
        ],
    )
    assert all(len(s) == layout.action_slots == 22 for s in slots.values())
    assert hp.reference_sites is None


def test_padded_central_value_pools_active_sites_and_actor_is_shared():
    hp = validate_config(recipe("padded-mappo")).pipeline[0].hyperparameters
    net = OnPolicyNetwork("PaddedMAPPO", 3, 22, 26, hp)
    assert hp.hidden_size == 256
    assert hp.gae_lambda == validate_config(recipe("mappo")).pipeline[0].hyperparameters.gae_lambda
    assert sum(isinstance(layer, torch.nn.GELU) for layer in net.actor.modules()) == 2
    assert sum(isinstance(layer, torch.nn.LayerNorm) for layer in net.actor.modules()) == 2
    rows = torch.tensor([[0.0, 1, 2], [3.0, 4, 5]])
    with torch.no_grad():
        expected = net.value(net.state(rows).mean(0)).expand(2)
        torch.testing.assert_close(net.values(rows.flip([0])), expected)
        torch.testing.assert_close(net.actor(rows.flip([0])), net.actor(rows).flip([0]))


@pytest.mark.parametrize("case", ["reference", "end", "seed", "market", "dynamic", "origin"])
def test_unpaired_configs_fail_before_execution(case):
    config = recipe("weekly-oracle")
    sim = config["simulator"]
    if case == "reference":
        del config["evaluation"]["comparison_week"]["bau_result_path"]
    else:
        key, value = {
            "end": ("simulation_end_time_step", 768),
            "seed": ("random_seed", None),
            "market": ("community_market", None),
            "dynamic": ("topology_mode", "dynamic"),
            "origin": ("simulation_start_time_step", 1),
        }[case]
        sim[key] = value
    with pytest.raises(ValueError, match="comparison_week"):
        validate_config(config)


def test_tariff_uses_positive_prices_and_excludes_validation_and_guard_days(tmp_path):
    days = pd.date_range("2023-01-01", "2024-12-31")
    values = np.ones((len(days), 96))
    values[:, 0] = -10
    values[:, 1] = 0
    excluded = days.month.isin([2, 5, 8, 11]) & (days.day <= 15)
    values[excluded] = 10000
    assert (~excluded).sum() == 611
    values[-1, -1] = 3
    path = tmp_path / "pricing.parquet"
    pd.DataFrame({"electricity_pricing": values.ravel()}).to_parquet(path)
    assert week.training_tariff(path) == pytest.approx(1 + 2 / (611 * 94))


def test_week_boundaries_bill_stock_and_same_service_cohort(tmp_path, monkeypatch):
    monkeypatch.setattr(week, "training_tariff", lambda _: 0.2)
    sample = week.ComparisonWeek({"start_time_step": 96, "training_tariffs_path": "unused"})
    battery = NS(capacity=20, energy_init=12)
    cycle = dict(member_id="A", appliance_id="D", cycle_id="first", included=True, state="pending")
    records = [cycle]
    env = NS(
        time_step=96,
        buildings=[NS(name="A", electrical_storage=battery)],
        get_deferrable_service_audit=lambda: {"records": records},
    )
    controller = NS(
        env=env,
        config={
            "runtime": {"job_dir": str(tmp_path)},
            "pipeline": [{"algorithm": "NormalTargetPolicy"}],
        },
        model=NS(),
    )
    monkeypatch.setattr(week, "run_bau_prefix", lambda *a: ("same-physical-state", {}, "history"))
    monkeypatch.setattr(week, "handover_state", lambda *a: "paired")
    env.seconds_per_time_step, env.episode_tracker = 900, NS(episode_start_time_step=0)
    assert sample.begin(controller, None, {})[0] == "same-physical-state"
    env._community_market_settlement_history = (
        [[{"settled_cost_eur": 99}]] * 96
        + [[{"settled_cost_eur": 0.5}]] * week.WEEK
        + [[{"settled_cost_eur": 999}]] * 96
    )
    for step in range(96, 96 + week.WEEK + 96):
        env.time_step = step + 1
        if step == 96 + week.WEEK - 1:
            battery.energy_init = 10
        if step == 96 + week.WEEK:
            battery.energy_init = 19
            cycle["state"] = "completed"
            records.append({**cycle, "cycle_id": "next-day"})
        sample.record(env, step)
    sample.finish(controller)
    path = tmp_path / "results/comparison-week.json"
    result = json.loads(path.read_text())
    assert result["billed_eur"] == 336
    assert result["adjusted_eur"] == pytest.approx(336.4)
    assert result["programme_service_at_week_end"]["pending"] == 1
    assert result["same_programmes_after_continuation"]["completed"] == 1
    result["boundary_sha256"] = "different"
    path.write_text(json.dumps(result))
    other = week.ComparisonWeek(
        {"start_time_step": 96, "training_tariffs_path": "unused", "bau_result_path": str(path)}
    )
    with pytest.raises(ValueError, match="different handover"):
        other.begin(controller, None, {})


def test_oracle_carries_resolved_and_running_requests():
    agent = object.__new__(MILPPolicy)
    agent.annual = False
    agent._resolved_at_boundary, agent._started = set(), {}
    agent.forecast = NS(
        schema={
            "buildings": {
                "A": {"deferrable_appliances": {"D": {"attributes": {"phase_connection": "L2"}}}}
            }
        }
    )
    record = dict(member_id="A", appliance_id="D", cycle_id="first", state="completed")
    active = {**record, "cycle_id": "second", "state": "running", "start_time_step": 95}
    agent.accept_bau_boundary({"A": 12.0}, [record, active], {("A", "D", "second"): [1.0, 2.0]})
    assert agent._resolved_at_boundary == {"A::D::first"}
    start, cycle = agent._started["A::D::second"]
    assert (start, cycle.load_profile_kwh, cycle.phase_connection) == (95, (1.0, 2.0), "L2")
    assert agent._boundary_storage == {"A": 12.0}


def test_bau_handover_depends_on_connected_ev_programme_and_action_history(monkeypatch):
    env = NS(
        _input_snapshot={"data": {"sha256": "abc"}},
        buildings=[
            NS(
                name="A",
                electric_vehicle_chargers=[
                    NS(charger_id="C", connected_electric_vehicle=NS(name="EV"))
                ],
            )
        ],
    )
    monkeypatch.setattr(week, "context", lambda _env, files: files)
    monkeypatch.setattr(
        week, "inventory", lambda _env: [{"kind": "active_stationary", "energy_kwh": 12}]
    )
    row = dict(member_id="A", appliance_id="D", cycle_id="c", state="running")
    fingerprint = week.handover_state(env, [row], "same")
    assert fingerprint != week.handover_state(env, [row], "different")
    assert fingerprint != week.handover_state(env, [{**row, "state": "pending"}], "same")
    env.buildings[0].electric_vehicle_chargers[0].connected_electric_vehicle = None
    assert fingerprint != week.handover_state(env, [row], "same")


def test_bau_prefix_dispatch_uses_raw_observations_and_retains_boundary(monkeypatch):
    from citylearn.base import Environment

    from algorithms.agents import baseline_policies

    class SavedBAU:
        def __init__(self, config):
            hp = config["algorithm"]["hyperparameters"]
            assert (hp["ev_normal_target_soc"], hp["storage_min_soc"], hp["storage_max_soc"]) == (
                0,
                0.1,
                1.0,
            )

        def on_episode_start(self, **kwargs):
            assert kwargs["training"] is False

        def predict(self, rows, deterministic):
            assert deterministic
            return rows

    submitted = []

    def consume_recorded_step(action):
        submitted.append(action)
        return NS(
            observations=action + 1, info={"clock": action + 1}, terminated=False, truncated=False
        )

    monkeypatch.setattr(baseline_policies, "NormalTargetPolicy", SavedBAU)
    monkeypatch.setattr(Environment, "next_time_step", lambda _: None)
    controller = NS(
        config={},
        env=object(),
        global_step=0,
        model=NS(),
        _entity_adapter=NS(to_agent_observations=lambda p: ([[p]], None, None)),
        _clip_actions=lambda actions: actions,
        _to_env_actions=lambda a: a[0][0],
        _attach_model_environment_metadata=lambda model: None,
        _write_phase_progress=lambda **kwargs: None,
        simulator=NS(step=consume_recorded_step),
    )
    payload, info, history = week.run_bau_prefix(controller, 2, 0, {})
    assert (payload, info["clock"], controller.global_step) == (2, 2, 2)
    assert submitted == [0, 1] and len(history) == 64


@pytest.mark.parametrize("name", ["padded-mappo", "mappo-lagrangian"])
def test_reference_population_tracks_initial_community_not_mid_episode_changes(name):
    from algorithms.comparators.interface import ComparatorInterface

    hp = validate_config(recipe(name)).pipeline[0].hyperparameters
    assert hp.reference_sites is None
    policy = NS(compiler=NS(reset_runtime_state=lambda: None), forecasts=None, settings=hp)
    payload = {"meta": {"time_step": 0, "topology_version": 1}}

    def observe(count):
        policy.next_snapshot = NS(time_step=0, topology_version=1, agent_ids=tuple(range(count)))
        ComparatorInterface.set_entity_observation_context(policy, observation_payload=payload)

    ComparatorInterface.on_episode_start(policy, episode=0, training=True)
    observe(26)
    observe(30)
    assert policy.initial_population == 26
    ComparatorInterface.on_episode_start(policy, episode=1, training=True)
    observe(12)
    assert policy.initial_population == 12
    policy.settings = hp.model_copy(update={"reference_sites": 30})
    ComparatorInterface.on_episode_start(policy, episode=2, training=False)
    with pytest.raises(ValueError, match="initial active population"):
        observe(26)
