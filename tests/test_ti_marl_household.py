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
    actor = SimpleNamespace(step_seconds=900, observe_programme_start_solar=True,
                            ev_tariff_delay_gain=0.0, ev_minimum_charge_gain=0.0)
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
    actor = SimpleNamespace(step_seconds=900, use_partial_ev_outlook=True,
                            observe_programme_start_solar=True, ev_tariff_delay_gain=0.0,
                            ev_minimum_charge_gain=0.0)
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


def test_ev_tariff_gain_is_an_optional_household_setting():
    from algorithms.configuration.agents import TIMARLActorConfig

    assert TIMARLActorConfig().ev_tariff_delay_gain == 0
    with pytest.raises(ValueError, match="household actor"):
        TIMARLActorConfig(ev_tariff_delay_gain=1.0)
    for bad in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            TIMARLActorConfig(readout="household_start", ev_tariff_delay_gain=bad)
    assert TIMARLActorConfig(readout="household_start", ev_tariff_delay_gain=1).ev_tariff_delay_gain == 1


@pytest.mark.parametrize("channel,quality", [(0, 0), (0, 1), (0, 3), (1, 0), (2, 0)])
def test_ev_price_stops_at_the_first_unpublished_or_missing_slot(channel, quality):
    from algorithms.ti_marl.policy.household import published_prices
    from algorithms.ti_marl.runtime.forecasts import PUBLISHED

    samples = np.array([[0.15, 0.1, 0.08, 0.06], [1] * 4, [0] * 4])
    mask = np.full((3, 4), PUBLISHED)
    mask[channel, 2] = quality
    assert published_prices(samples, mask).tolist() == [0.15, 0.1]
    samples[0, 1] = np.nan
    assert published_prices(samples, mask).tolist() == [0.15]
    mask[channel, 0] = quality
    assert published_prices(samples, mask).size == 0


def test_tariff_buffer_requires_whole_nonnegative_quarters_and_a_tariff_gain():
    from algorithms.configuration.agents import TIMARLActorConfig

    assert TIMARLActorConfig().ev_tariff_buffer_quarters == 0
    with pytest.raises(ValueError, match="requires an enabled EV tariff delay"):
        TIMARLActorConfig(readout="household_start", ev_tariff_buffer_quarters=2)
    options = dict(readout="household_start", ev_tariff_delay_gain=1)
    for bad in (-1, 0.5, True, "2", np.inf):
        with pytest.raises(ValueError):
            TIMARLActorConfig(**options, ev_tariff_buffer_quarters=bad)
    assert TIMARLActorConfig(**options, ev_tariff_buffer_quarters=2).ev_tariff_buffer_quarters == 2


def test_ev_tariff_signal_uses_one_spare_quarter_and_the_binding_rating():
    from algorithms.ti_marl.policy.household import ev_tariff_signal

    def signal(need=3, hours=1.25, solar=0, battery=8, margins=(10, 4)):
        ev = (need, hours, 0.0, 0.0, 0.0, solar)
        return ev_tariff_signal(ev, [0.25, 0.1, 0.16, 0.11, 0.14, 0.01], 4, battery, margins)

    # Three full quarters need a fourth cheaper one. Prices beyond departure are ignored.
    assert signal() == pytest.approx(0.9)
    assert signal(hours=1.5) == pytest.approx(1.1)
    assert signal(need=3.01) == 0
    assert signal(hours=1) == 0
    assert signal(solar=1) == 0
    assert signal(solar=0.25) == pytest.approx(0.675)
    assert signal(need=2.1) == 0
    assert signal(battery=2) == 0
    assert signal(battery=None) == 0
    for margins in ((2, 4), (10, 2), (None, 4), (10, -1), (np.nan, 4)):
        assert signal(margins=margins) == 0


def test_only_admitted_tariffs_influence_an_optional_single_ev_decision(monkeypatch):
    import torch
    from torch.distributions import Categorical

    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import PUBLISHED, SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    monkeypatch.setattr(JointActor, "_distribution",
                        lambda self, ctx, state, c: Categorical(logits=torch.zeros(len(c.allowed))))
    actor = SimpleNamespace(
        step_seconds=900, use_partial_ev_outlook=True, observe_programme_start_solar=True,
        ev_tariff_delay_gain=0.0, ev_tariff_buffer_quarters=0, ev_minimum_charge_gain=0.0,
        coordination=torch.zeros(5, 8), ev_gate=lambda features: torch.zeros(1),
        group_modes={"ev_session": ["IDLE", "CHARGE_EV", "DISCHARGE_EV"]},
    )
    ev = SimpleNamespace(
        module_id="port", group_id="A:port", group_type="ev_session", enabled=True,
        max_charge_power_kw=4, reservation_profile={"battery_efficiency": 1.0, "ev_battery_rating_kw": 8},
    )
    car = dict(connected_state=1, hours_until_departure=1.25, connected_ev_required_soc_departure=0.75,
               connected_ev_soc=0.5, connected_ev_battery_capacity_kwh=12, charger_efficiency_ratio=1)
    parts = [SimpleNamespace(valid=True, values=(value,), sensor_id="port", observation_id=name)
             for name, value in car.items()]
    values = np.array([[0.25, 0.1, 0.16, 0.11, 0.14, 0.01], [1] * 6, [0] * 6])
    mask = np.full((3, 6), PUBLISHED)
    raw = np.ones_like(values)
    groups = [ev]
    state = SimpleNamespace(agent_ids=("A",), parts_for=lambda site: parts, groups_for=lambda site: groups)
    choice = SimpleNamespace(group_id="A:port", group_type="ev_session", stage="mode",
                             allowed=(0, 1), margins_kw=(10.0, 4.0))

    def odds():
        state.outlooks = (SiteOutlook("A", raw, np.ones_like(raw), policy_values=values, policy_quality=mask),)
        HouseholdActor._contexts(actor, state)
        logits = HouseholdActor._distribution(actor, torch.zeros(1), None, choice).logits
        return float(logits[1] - logits[0])

    assert odds() == 0
    actor.ev_tariff_delay_gain = 1.0
    assert odds() == pytest.approx(-0.9)
    original_features = actor.household_inputs[ev.group_id][0]
    actor.ev_tariff_buffer_quarters = 2
    assert odds() == 0
    assert actor.household_inputs[ev.group_id][0] == original_features
    actor.ev_tariff_buffer_quarters = 10
    assert odds() == 0
    assert len(actor.ev_tariff_inputs[ev.group_id][0]) == 0
    actor.ev_tariff_buffer_quarters = 0
    raw[0] = 100
    values[0, -1] = -10
    assert odds() == pytest.approx(-0.9)
    choice.allowed = (0, 1, 2)
    assert odds() == 0
    choice.allowed = (0, 1)
    mask[0, 4] = 0
    assert odds() == 0
    mask[0, 4] = PUBLISHED
    assert odds() == pytest.approx(-0.9)
    groups.append(SimpleNamespace(**{**vars(ev), "group_id": "A:second", "module_id": "second"}))
    assert odds() == 0
    groups[1].enabled = False
    assert odds() == pytest.approx(-0.9)

    # A shorter published prefix is usable in full when the departure is distant.
    actor.ev_tariff_buffer_quarters = 2
    hours = next(part for part in parts if part.observation_id == "hours_until_departure")
    hours.values = (2.5,)
    mask[0, 5] = 0
    assert odds() == pytest.approx(-0.9)
    hours.values = (1.74,)
    assert odds() == 0
    assert len(actor.ev_tariff_inputs[ev.group_id][0]) == 4


def test_tariff_delay_near_uncertain_departure_keeps_the_existing_charge_preference(monkeypatch):
    from algorithms.ti_marl.policy.household import HouseholdActor, ev_tariff_signal
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import PUBLISHED, SiteOutlook

    # PT-S0001, quarter 216. The announced connection lasts 12 quarters.
    # Six cheap quarters remain before a 30-minute buffer, with no spare.
    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    actor = SimpleNamespace(
        step_seconds=900, use_partial_ev_outlook=True, observe_programme_start_solar=True,
        ev_tariff_delay_gain=1, ev_minimum_charge_gain=0, ev_tariff_buffer_quarters=0,
    )
    ev = SimpleNamespace(
        module_id="port", group_id="A:port", group_type="ev_session", enabled=True,
        max_charge_power_kw=3.68, reservation_profile={"battery_efficiency": 0.96, "ev_battery_rating_kw": 10.488},
    )
    car = dict(connected_state=1, hours_until_departure=3, connected_ev_required_soc_departure=0.56317693,
               connected_ev_soc=0.56317693 - 4.95634 / 82, connected_ev_battery_capacity_kwh=82,
               charger_efficiency_ratio=0.95)
    parts = [SimpleNamespace(valid=True, values=(value,), sensor_id="port", observation_id=name)
             for name, value in car.items()]
    values = np.array([[0.08058] * 4 + [0.06250] * 4 + [0.05200] * 4, [1] * 12, [0] * 12])
    state = SimpleNamespace(agent_ids=("A",), parts_for=lambda site: parts, groups_for=lambda site: [ev],
                            outlooks=(SiteOutlook("A", values, np.full_like(values, PUBLISHED)),))

    def charge_advantage(buffer):
        actor.ev_tariff_buffer_quarters = buffer
        HouseholdActor._contexts(actor, state)
        prices, battery = actor.ev_tariff_inputs[ev.group_id]
        features, _, rated = actor.household_inputs[ev.group_id]
        assert features[1] == 3
        return 0.0532 - ev_tariff_signal(features, prices, rated, battery, (20.498, 6.833))

    assert charge_advantage(0) == pytest.approx(-0.1276)
    assert charge_advantage(2) == pytest.approx(0.0532)


def test_minimum_charge_gain_is_optional_and_household_only():
    from algorithms.configuration.agents import TIMARLActorConfig

    assert TIMARLActorConfig().ev_minimum_charge_gain == 0
    with pytest.raises(ValueError, match="household"):
        TIMARLActorConfig(ev_minimum_charge_gain=1)
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            TIMARLActorConfig(readout="household_start", ev_minimum_charge_gain=bad)
    assert TIMARLActorConfig(readout="household", ev_minimum_charge_gain=2).ev_minimum_charge_gain == 2


def test_minimum_charge_compares_energy_in_full_power_quarters():
    from algorithms.ti_marl.policy.household import minimum_charge_signal

    # 1.38 kW at the port stores 0.321 kWh in one quarter.
    def signal(remaining_kwh):
        ev = (remaining_kwh / (0.25 * 3.68 * 0.95 * np.sqrt(0.96)),)
        return minimum_charge_signal(ev, 3.68, 1.38)

    assert signal(0.00284) == pytest.approx(0.98231, abs=1e-4)
    assert signal(0.45708) == 0
    assert signal(0) == signal(-0.05) == 1
    assert minimum_charge_signal((0.125,), 4, 1) == 0
    assert minimum_charge_signal((0.0625,), 4, 1) == pytest.approx(0.5)
    for invalid in (None, float("nan"), float("inf"), -1, 0, 5):
        assert minimum_charge_signal((0.01,), 4, invalid) == 0


def test_minimum_charge_adjusts_only_free_modes_with_a_measured_port_limit(monkeypatch):
    import torch
    from torch.distributions import Categorical

    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import PUBLISHED, SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    monkeypatch.setattr(JointActor, "_distribution",
                        lambda self, ctx, state, c: Categorical(logits=torch.zeros(len(c.allowed))))
    actor = SimpleNamespace(
        step_seconds=900, use_partial_ev_outlook=True, observe_programme_start_solar=True,
        ev_tariff_delay_gain=1, ev_tariff_buffer_quarters=0, ev_minimum_charge_gain=0,
        coordination=torch.zeros(5, 8),
        ev_gate=lambda features: torch.zeros(1),
        group_modes={"ev_session": ["IDLE", "CHARGE_EV", "DISCHARGE_EV"]},
    )
    ev = SimpleNamespace(module_id="port", group_id="A:port", group_type="ev_session", enabled=True,
                         output_unconfirmed=False,
                         max_charge_power_kw=4, reservation_profile={"battery_efficiency": 1.0})
    car = dict(connected_state=1, hours_until_departure=1.25, connected_ev_required_soc_departure=0.75,
               connected_ev_soc=0.75 - 0.0625 / 12, connected_ev_battery_capacity_kwh=12,
               charger_efficiency_ratio=1, min_charging_power_kw=1)
    parts = [SimpleNamespace(valid=True, values=(value,), sensor_id="port", observation_id=name,
                             unit="kW", owner_agent_id="A", policy_input=True)
             for name, value in car.items()]
    values = np.ones((3, 5))
    view = SimpleNamespace(
        agent_ids=("A",), parts_for=lambda site: parts, groups_for=lambda site: (ev,),
        outlooks=(SiteOutlook("A", values, np.full_like(values, PUBLISHED)),),
    )
    choice = SimpleNamespace(group_id="A:port", group_type="ev_session", stage="mode",
                             allowed=(0, 1), margins_kw=(10.0, 4.0))

    def logits():
        HouseholdActor._contexts(actor, view)
        return HouseholdActor._distribution(actor, torch.zeros(1), None, choice).logits

    neutral = logits()
    actor.ev_minimum_charge_gain = 2.0
    x = logits()
    assert float(x[1] - x[0]) == pytest.approx(-1)
    assert torch.equal(x, logits())
    choice.allowed = (1,)
    assert logits().tolist() == [0]
    choice.allowed = (0, 1, 2)
    assert torch.allclose(logits(), torch.full((3,), -np.log(3)))
    choice.allowed = (0, 1)
    ev.output_unconfirmed = True
    assert torch.equal(neutral, logits())
    ev.output_unconfirmed = False
    parts.append(SimpleNamespace(**{**vars(parts[-1]), "values": (3.0,)}))
    assert torch.equal(neutral, logits())
    parts.pop()
    for field, value in (("unit", "kWh"), ("policy_input", False), ("owner_agent_id", "B"),
                         ("age_seconds", 900), ("estimated", True), ("sensor_id", "other")):
        with monkeypatch.context() as context:
            context.setattr(parts[-1], field, value, raising=False)
            assert torch.equal(neutral, logits())
    parts.pop()
    assert torch.equal(neutral, logits())
