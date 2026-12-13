from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.configuration.agents import TIMARLRewardPenalties
from algorithms.ti_marl.experiments.household import car_features
from algorithms.ti_marl.learning.operating_reward import TERM_WEIGHTS, operating_reward


def test_each_port_uses_its_own_service_and_efficiency():
    g = SimpleNamespace(max_charge_power_kw=4, reservation_profile={"battery_efficiency": 0.81})
    curve = np.array([[0.25, 0.25, 0.1, 0.1], [0.2] * 4, [0, 0, 2, 2]])
    car = dict(
        hours_until_departure=1.0,
        connected_state=1,
        connected_ev_required_soc_departure=0.6,
        connected_ev_soc=0.5,
        connected_ev_battery_capacity_kwh=20,
        charger_efficiency_ratio=0.9,
    )
    a = car_features(g, car, curve, 900)
    b = car_features(g, {**car, "connected_ev_soc": 0.55, "hours_until_departure": 0.5}, curve, 900)
    assert a[0] == pytest.approx(2 / 0.81)
    assert b[0] == pytest.approx(1 / 0.81)
    assert a[9] == 0 and a[8] > 0 and b[8] == 0
    assert car_features(g, {**car, "hours_until_departure": 2.0}, curve, 900) is None
    assert car_features(g, {**car, "connected_state": 0}, curve, 900) is None


def test_excess_requires_measured_delivery_only_when_priced():
    ledger = dict.fromkeys(TERM_WEIGHTS, 0.0)
    info = {"thesis_reward_terms": ledger}
    no_fee = TIMARLRewardPenalties(ev_excess_kwh=0.0)
    assert operating_reward(info, reference_sites=1, penalties=no_fee).value == 0
    with pytest.raises(ValueError, match="ev_excess_kwh"):
        operating_reward(info, reference_sites=1)
    ledger["ev_excess_kwh"] = 0.4
    assert operating_reward(info, reference_sites=1).value == pytest.approx(-0.02)


@pytest.mark.parametrize("countdown", [[3, 2, 1, 0], [-1] * 4])
def test_post_action_excess_excludes_arrival_energy_and_carried_excess(countdown):
    from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

    # The vehicle arrives above target. Only subsequent physical additions are priced.
    schedule = SimpleNamespace(
        electric_vehicle_charger_state=[1, 1, 1, 3],
        electric_vehicle_session_id=["s", "s", "s", ""],
        electric_vehicle_id=["car", "car", "car", ""],
        electric_vehicle_required_soc_departure=[0.6] * 4,
        electric_vehicle_departure_time=countdown,
    )
    car = SimpleNamespace(
        battery=SimpleNamespace(
            capacity=10,
            soc=[0.7, 0.745, 0.745],
            gross_energy_charge=[0.0, 0.5, 0.0],
            round_trip_efficiency=0.9,
        )
    )
    port = SimpleNamespace(
        charger_simulation=schedule,
        past_connected_evs=[car] * 3,
        charger_id="c",
        max_charging_power=4.0,
    )
    audit = SimpleNamespace(
        _normal_ev_id=str, _normalize_soc_target=float, _ev_departure_service_tolerance=lambda: 0.05
    )
    env = SimpleNamespace(
        topology_mode="static",
        seconds_per_time_step=900,
        _kpi_service=audit,
        buildings=[SimpleNamespace(name="house", electric_vehicle_chargers=[port])],
    )
    feedback = SoftCPSRewardFeedback(measure_ev_excess=True)
    assert [feedback._ev_deficits(env, t)["ev_excess_kwh"] for t in range(3)] == pytest.approx(
        [0, 0.45, 0]
    )


def test_terminal_refill_is_once_and_gives_no_credit_for_surplus():
    from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

    battery = SimpleNamespace(nominal_power=4, capacity=10, initial_soc=0.5, soc=[0.3, 0.6])
    env = SimpleNamespace(
        topology_mode="static",
        terminated=False,
        truncated=False,
        buildings=[SimpleNamespace(electrical_storage=battery)],
    )
    assert SoftCPSRewardFeedback._terminal_stock_deficit(env, 0) == 0
    env.terminated = True
    assert SoftCPSRewardFeedback._terminal_stock_deficit(env, 0) == pytest.approx(2)
    assert SoftCPSRewardFeedback._terminal_stock_deficit(env, 1) == 0


def test_appliance_distinguishes_solar_at_start_from_same_energy_later(monkeypatch):
    from algorithms.ti_marl.experiments.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    actor = SimpleNamespace(step_seconds=900, observe_programme_start_solar=True)
    group = SimpleNamespace(
        module_id="washer", group_id="A:washer", group_type="deferrable", max_charge_power_kw=0.0
    )
    reading = SimpleNamespace(
        valid=True, values=(2.0,), sensor_id="washer", observation_id="cycle_duration_steps"
    )

    def state(pv):
        curve = SiteOutlook("A", ((0.2, 0.2), (0.0, 0.0), pv), ((2, 2),) * 3)
        view = SimpleNamespace(
            agent_ids=("A",),
            outlooks=(curve,),
            parts_for=lambda site: [reading],
            groups_for=lambda site: [group],
        )
        HouseholdActor._contexts(actor, view)
        return actor.household_inputs["A:washer"][1]

    early, late = state((4.0, 0.0)), state((0.0, 4.0))
    assert early[4] == late[4] == 0.5
    assert early[5] == 1.0 and late[5] == 0.0


def test_ev_head_receives_power_interval_in_its_original_nominal_units():
    from algorithms.ti_marl.experiments.household import dose_bounds

    interval = SimpleNamespace(lower=0.5, upper=1.0, scale_kw=2.0)
    assert dose_bounds(interval, 4.0) == (0.25, 0.5)
    assert dose_bounds(interval, 2.0) == (0.5, 1.0)


def test_partial_ev_forecast_uses_announced_departure_and_only_issued_prices():
    group = SimpleNamespace(max_charge_power_kw=4, reservation_profile={"battery_efficiency": 1.0})
    car = dict(connected_state=1, hours_until_departure=48, connected_ev_required_soc_departure=0.8,
               connected_ev_soc=0.7, connected_ev_battery_capacity_kwh=20, charger_efficiency_ratio=1)
    curve = np.array([[0.2, 0.1], [1.0, 1.0], [0.0, 0.0]])
    assert car_features(group, car, curve, 900) is None
    features = car_features(group, car, curve, 900, use_partial_outlook=True)
    assert features[:5] == pytest.approx([2.0, 48, 47.5, 2.0, 0.5])
    assert car_features(group, car, curve[:, :0], 900, use_partial_outlook=True) is None
    short = {**car, "hours_until_departure": 0.5}
    assert car_features(group, short, curve, 900, use_partial_outlook=True) == car_features(
        group, short, curve, 900
    )


@pytest.mark.parametrize("missing_channel", range(3))
def test_ev_actor_uses_contiguous_admitted_forecasts_at_end_of_window(monkeypatch, missing_channel):
    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    actor = SimpleNamespace(step_seconds=900, use_partial_ev_outlook=True, observe_programme_start_solar=True,
                            rolling_service_reserve=True)
    ev = SimpleNamespace(module_id="port", group_id="A:port", group_type="ev_session",
                         max_charge_power_kw=4, reservation_profile={"battery_efficiency": 1.0})
    battery = SimpleNamespace(module_id="battery", group_id="A:battery", group_type="stationary_storage",
                              max_charge_power_kw=4)
    car = dict(connected_state=1, hours_until_departure=2, connected_ev_required_soc_departure=0.8,
               connected_ev_soc=0.7, connected_ev_battery_capacity_kwh=20, charger_efficiency_ratio=1)
    readings = [SimpleNamespace(valid=True, values=(value,), sensor_id="port", observation_id=name)
                for name, value in car.items()]
    state = SimpleNamespace(agent_ids=("A",), parts_for=lambda site: readings,
                            groups_for=lambda site: (ev, battery))
    values = np.array([[0.2, 0.1, 900, -900], [1, 1, 900, -900], [0, 0, 900, -900]])

    def evaluate(mask):
        state.outlooks = (SiteOutlook("A", values, np.ones_like(values), policy_values=values,
                                      policy_quality=mask),)
        HouseholdActor._contexts(actor, state)
        return actor.household_inputs

    state.outlooks = (SiteOutlook("A", values[:, :2], np.ones((3, 2))),)
    HouseholdActor._contexts(actor, state)
    short = actor.household_inputs[ev.group_id]
    mask = np.ones_like(values)
    mask[missing_channel, 2] = 0
    result = evaluate(mask)
    assert result[ev.group_id] == short
    assert short[0][1] == 2  # announced departure, even with only two quarter hours published
    assert result[battery.group_id][1] is None
    actor.use_partial_ev_outlook = False
    assert evaluate(mask)[ev.group_id][:2] == (None, None)
    actor.use_partial_ev_outlook = True
    mask[missing_channel, 0] = 0
    assert evaluate(mask)[ev.group_id][:2] == (None, None)


@pytest.mark.parametrize("channel", range(3))
def test_rolling_battery_needs_only_its_complete_six_hour_window(monkeypatch, channel):
    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    actor = SimpleNamespace(step_seconds=900, rolling_service_reserve=True, use_partial_ev_outlook=False,
                            observe_programme_start_solar=True)
    battery = SimpleNamespace(group_type="stationary_storage", group_id="A:bat",
                              module_id="bat", max_charge_power_kw=4)
    washer = SimpleNamespace(group_type="deferrable", group_id="A:dw",
                             module_id="dw", max_charge_power_kw=0)
    view = SimpleNamespace(agent_ids=("A",), parts_for=lambda site: (),
                           groups_for=lambda site: (battery, washer))
    values = np.zeros((3, 96))
    values[0, :24] = np.linspace(0.10, 0.20, 24)
    values[1, :24], values[2, :24] = 1.0, 3.0
    quality = np.ones_like(values)

    def read():
        view.outlooks = (SiteOutlook("A", np.zeros_like(values), np.ones_like(quality),
                                     policy_values=values, policy_quality=quality),)
        HouseholdActor._contexts(actor, view)
        return actor.household_inputs[battery.group_id][1]

    expected = read()
    assert expected[1] == pytest.approx(-0.5)
    assert expected[4] == 0.5
    quality[channel, 24] = 0
    values[:, 24:] = np.nan
    assert read() == expected
    assert actor.household_inputs[washer.group_id][1] is None
    for gap in (0, 12, 23):
        quality[channel, gap] = 0
        assert read() is None
        quality[channel, gap] = 1
    actor.rolling_service_reserve = False
    assert read() is None
    actor.rolling_service_reserve = True
    actor.step_seconds = 60
    assert read() is None
    actor.step_seconds = 900
    values[channel, 23] = np.nan
    assert read() is None


@pytest.mark.parametrize("length", [2, 4, 11, 23])
def test_storage_compares_only_contiguous_published_prices_before_expiry(monkeypatch, length):
    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import ESTIMATED, MISSING, PUBLISHED, SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    actor = SimpleNamespace(step_seconds=900, rolling_service_reserve=True,
                            use_partial_ev_outlook=False, observe_programme_start_solar=True)
    bat = SimpleNamespace(group_type="stationary_storage", group_id="A:bat",
                          module_id="bat", max_charge_power_kw=4)
    washer = SimpleNamespace(group_type="deferrable", group_id="A:dw",
                             module_id="dw", max_charge_power_kw=0)
    view = SimpleNamespace(agent_ids=("A",), parts_for=lambda site: (),
                           groups_for=lambda site: (bat, washer))
    values = np.full((3, 96), np.nan)
    values[0, :length] = np.linspace(0.12, 0.06, length)
    values[1:, :length] = np.array([[1.0], [3.0]])
    quality = np.full_like(values, ESTIMATED)
    quality[0, :length] = PUBLISHED
    quality[0, length:] = MISSING

    def read():
        view.outlooks = (SiteOutlook("A", np.full_like(values, 100), np.ones_like(quality),
                                     policy_values=values, policy_quality=quality),)
        HouseholdActor._contexts(actor, view)
        assert actor.household_inputs[washer.group_id][1] is None
        return actor.household_inputs[bat.group_id][1]

    expected = read()
    assert expected[1:5] == pytest.approx((0.3, 0.6, 0, 0.5))
    values[:, length:] = 9999
    assert read() == expected
    # Neither a later price beyond a gap nor a synthetic replacement qualifies.
    quality[0, length + 1] = PUBLISHED
    assert read() is None
    quality[0, length + 1] = MISSING
    quality[0, length - 1] = ESTIMATED
    assert read() is None
    quality[0, length - 1] = PUBLISHED
    for channel in (1, 2):
        quality[channel, length - 1] = MISSING
        assert read() is None
        quality[channel, length - 1] = ESTIMATED
    values[2, length - 1] = np.nan
    assert read() is None
    values[2, length - 1] = 3
    actor.rolling_service_reserve = False
    assert read() is None
    actor.rolling_service_reserve = True
    actor.step_seconds = 60
    assert read() is None
    actor.step_seconds = 900
    quality[0, 1:] = MISSING
    assert read() is None
    quality[0, 0] = MISSING
    assert read() is None


def test_core30_warm_start_changes_only_ev_heads_and_survives_reload(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path

    import torch
    import yaml

    from algorithms.configuration.project import validate_config
    from algorithms.registry import build_execution_unit
    from scripts import prepare_timarl_ev_initialisation as initialisation
    from tests.ti_marl_fixtures import write_typed_interfaces

    source = yaml.safe_load(Path("configs/templates/rl/ti_marl_chapter7_reference.yaml").read_text())
    hyper = source["pipeline"][0]["hyperparameters"]
    hyper.update(typed_interfaces_dir=str(write_typed_interfaces(tmp_path / "interfaces")),
                 simulator_bindings_path=None, issued_forecasts_path=None)
    hyper["actor"]["readout"] = "household_start"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(source))
    fresh = tmp_path / "fresh.pth"
    initialisation.prepare(config_path, fresh)
    base = torch.load(fresh, map_location="cpu", weights_only=False)
    heads = {k: v + 1 for k, v in base["actor"].items() if k.startswith(("ev_gate.", "ev_watts."))}
    historical = tmp_path / "history.pth"
    torch.save({"actor": {**heads, "some_unrelated_weight": torch.ones(3)}}, historical)
    warm = tmp_path / "warm.pth"
    with pytest.raises(ValueError, match="verified Core-30"):
        initialisation.prepare(config_path, warm, historical)
    assert not warm.exists()
    digest = hashlib.sha256(historical.read_bytes()).hexdigest()
    monkeypatch.setattr(initialisation, "CORE30_SHA256", digest)
    initialisation.prepare(config_path, warm, historical)
    trained = build_execution_unit(validate_config(source).to_dict())
    trained.load_checkpoint(str(warm))
    for k, tensor in trained.actor.state_dict().items():
        torch.testing.assert_close(tensor.cpu(), heads.get(k, base["actor"][k]), rtol=0, atol=0)
    for k, tensor in trained.critic.state_dict().items():
        torch.testing.assert_close(tensor.cpu(), base["critic"][k], rtol=0, atol=0)
    saved = torch.load(trained.save_checkpoint(str(tmp_path / "save"), 8), weights_only=False)
    assert saved["ev_initialisation_sha256"] == digest
    assert saved["learner"]["actor_optimizer"]["state"] == {}
