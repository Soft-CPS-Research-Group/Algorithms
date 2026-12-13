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
                            stationary_solar_peak=False, ev_phase_headroom_ratio=0.0)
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


def test_solar_bonus_uses_admitted_site_meters_and_positive_forecast(monkeypatch):
    import torch
    from torch.distributions import Categorical

    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    monkeypatch.setattr(JointActor, "_distribution", lambda *args: Categorical(logits=torch.zeros(3)))
    actor = SimpleNamespace(
        step_seconds=900, stationary_export_solar_gain=0.1, observe_programme_start_solar=False,
        stationary_solar_peak=False, ev_phase_headroom_ratio=0.0,
        coordination=torch.zeros(5, 8),
        group_modes={"stationary_storage": ["IDLE", "CHARGE_STATIONARY", "DISCHARGE_STATIONARY"]},
    )
    group = SimpleNamespace(module_id="battery", group_id="A:battery", group_type="stationary_storage",
                            max_charge_power_kw=2.5)
    choice = SimpleNamespace(group_id=group.group_id, group_type=group.group_type,
                             stage="mode", allowed=(0, 1, 2))
    def part(name, value):
        return SimpleNamespace(observation_id=name, values=(value,), sensor_id="self",
                               owner_agent_id="A", policy_input=True, valid=True, unit="kW")

    pv, load = part("pv_power_kw", 4.1), part("non_shiftable_load_power_kw", 0.1)
    quality = ((1,),) * 3
    state = SimpleNamespace(
        agent_ids=("A",), parts_for=lambda site: [pv, load], groups_for=lambda site: [group],
        electrical_declarations={"A": {"grid_export": {"max": 4.15, "unit": "kW"}}},
    )
    def log_odds(pv_forecast=4.0):
        state.outlooks = (SiteOutlook("A", ((0.1,), (0.0,), (pv_forecast,)), quality),)
        HouseholdActor._contexts(actor, state)
        logits = HouseholdActor._distribution(actor, torch.zeros(1), None, choice).logits
        return (logits - logits[0]).tolist()

    assert log_odds() == pytest.approx([0, 0.1, -0.1])
    assert log_odds(0) == [0, 0, 0]
    pv.values = (2.0,)
    assert log_odds() == [0, 0, 0]
    pv.values = (4.1,)
    for field, rejected in (("policy_input", False), ("owner_agent_id", "B"),
                            ("unit", "kWh"), ("valid", False)):
        with monkeypatch.context() as change:
            change.setattr(pv, field, rejected)
            assert log_odds() == [0, 0, 0]
    with monkeypatch.context() as change:
        change.setattr(pv, "age_seconds", 900, raising=False)
        assert log_odds() == [0, 0, 0]
    actor.stationary_export_solar_gain = 0.0
    assert log_odds() == [0, 0, 0]


def test_solar_peak_requires_both_site_meter_and_admitted_forecast(monkeypatch):
    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import ESTIMATED, PERSISTENCE, SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    actor = SimpleNamespace(step_seconds=900, use_partial_ev_outlook=True,
                            stationary_export_solar_gain=0.1, stationary_solar_peak=True,
                            ev_phase_headroom_ratio=0.0, observe_programme_start_solar=False)
    group = SimpleNamespace(module_id="storage", group_id="A:storage", group_type="stationary_storage",
                            max_charge_power_kw=5)
    readings = [
        SimpleNamespace(observation_id=name, values=(value,), sensor_id="self",
                        owner_agent_id="A", policy_input=True, valid=True, unit="kW")
        for name, value in (("pv_power_kw", 3.0), ("non_shiftable_load_power_kw", 1.0))
    ]
    state = SimpleNamespace(
        agent_ids=("A",), parts_for=lambda site: readings, groups_for=lambda site: [group],
        electrical_declarations={"A": {"grid_export": {"max": 5.0, "unit": "kW"}}},
    )
    values = np.ones((3, 25))
    values[2, :] = 3.0
    values[2, 24] = 9.0  # outside the six-hour window
    quality = np.full_like(values, ESTIMATED)

    def bonus():
        state.outlooks = (SiteOutlook("A", np.zeros_like(values), np.zeros_like(quality),
                                     policy_values=values, policy_quality=quality),)
        HouseholdActor._contexts(actor, state)
        return actor.household_inputs[group.group_id][3]

    assert bonus() == pytest.approx(0.05)
    actor.stationary_solar_peak = False
    assert bonus() == 0
    actor.stationary_solar_peak = True
    readings[0].values = (2.5,)
    assert bonus() == 0
    readings[0].values = (4.0,)
    values[2, 23] = 4.0
    assert bonus() == 0
    values[2, 23] = 3.0
    quality[1, 23] = PERSISTENCE
    assert bonus() == 0
    readings[0].values = (5.6,)  # export pressure still applies independently
    assert bonus() == pytest.approx(0.05)
    quality[1, 23] = 0
    assert bonus() == 0


def test_solar_peak_requires_a_positive_gain():
    from algorithms.configuration.agents import TIMARLActorConfig

    with pytest.raises(ValueError, match="positive export solar gain"):
        TIMARLActorConfig(readout="household_start", stationary_solar_peak=True)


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
    actor = SimpleNamespace(step_seconds=900, use_partial_ev_outlook=True, stationary_solar_peak=False,
                            ev_phase_headroom_ratio=0.0, observe_programme_start_solar=True, stationary_export_solar_gain=0.1)
    ev = SimpleNamespace(module_id="port", group_id="A:port", group_type="ev_session",
                         max_charge_power_kw=4, reservation_profile={"battery_efficiency": 1.0})
    battery = SimpleNamespace(module_id="battery", group_id="A:battery", group_type="stationary_storage",
                              max_charge_power_kw=4)
    car = dict(connected_state=1, hours_until_departure=2, connected_ev_required_soc_departure=0.8,
               connected_ev_soc=0.7, connected_ev_battery_capacity_kwh=20, charger_efficiency_ratio=1)
    readings = [SimpleNamespace(valid=True, values=(value,), sensor_id="port", observation_id=name)
                for name, value in car.items()]
    for name, value in (("pv_power_kw", 5.0), ("non_shiftable_load_power_kw", 1.0)):
        readings.append(SimpleNamespace(valid=True, values=(value,), sensor_id="self",
                                        observation_id=name, owner_agent_id="A", unit="kW",
                                        policy_input=True))
    state = SimpleNamespace(agent_ids=("A",), parts_for=lambda site: readings,
                            groups_for=lambda site: (ev, battery),
                            electrical_declarations={"A": {"grid_export": {"max": 4.15, "unit": "kW"}}})
    values = np.array([[0.2, 0.1, 900, -900], [1, 1, 900, -900], [5, 5, 900, -900]])

    def evaluate(mask):
        state.outlooks = (SiteOutlook("A", values, np.ones_like(values), policy_values=values,
                                      policy_quality=mask),)
        HouseholdActor._contexts(actor, state)
        return actor.household_inputs

    state.outlooks = (SiteOutlook("A", values[:, :2], np.ones((3, 2))),)
    HouseholdActor._contexts(actor, state)
    short = actor.household_inputs[ev.group_id]
    assert short[3] == 0
    assert actor.household_inputs[battery.group_id][3] == pytest.approx(0.1)
    mask = np.ones_like(values)
    mask[missing_channel, 2] = 0
    result = evaluate(mask)
    assert result[ev.group_id] == short
    assert short[0][1] == 2  # announced departure, even with only two quarter hours published
    assert result[battery.group_id][1] is None
    assert result[battery.group_id][3] == 0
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


def test_phase_margin_is_opt_in_for_household_readouts():
    from algorithms.configuration.agents import TIMARLActorConfig

    assert TIMARLActorConfig().ev_phase_headroom_ratio == 0
    with pytest.raises(ValueError, match="household actor"):
        TIMARLActorConfig(ev_phase_headroom_ratio=0.1)
    for invalid in (-0.1, 1.01, np.nan, np.inf):
        with pytest.raises(ValueError):
            TIMARLActorConfig(readout="household_start", ev_phase_headroom_ratio=invalid)
    assert TIMARLActorConfig(readout="household", ev_phase_headroom_ratio=0.1).ev_phase_headroom_ratio == 0.1


def _shared_phase():
    port = SimpleNamespace(group_id="A:ev", group_type="ev_session", enabled=True,
                           phase_weights=(("L1", 0), ("L2", 1)))
    washer = SimpleNamespace(module_id="wm", group_type="deferrable", enabled=True,
                             phase_weights=(("L1", 0.5), ("L2", 0.5)))
    parts = [
        SimpleNamespace(observation_id=key, owner_agent_id="A", sensor_id="wm",
                        valid=True, policy_input=True, values=(0.0,))
        for key in ("pending", "running")
    ]
    return port, washer, parts, SimpleNamespace(parts_for=lambda site: parts)


@pytest.mark.parametrize("field,bad", [
    ("owner_agent_id", "B"), ("sensor_id", "other"), ("policy_input", False),
    ("valid", False), ("age_seconds", 900), ("estimated", True), ("health", "MISSING"),
    ("values", (np.nan,)), ("values", (1.0,)), ("values", (-1.0,)),
])
def test_phase_margin_requires_idle_admitted_appliance_meters(field, bad):
    from algorithms.ti_marl.policy.household import shared_appliance_port

    port, washer, parts, view = _shared_phase()
    assert shared_appliance_port(view, "A", [port, washer]) == "A:ev"
    for part in parts:
        before = vars(part).copy()
        setattr(part, field, bad)
        assert shared_appliance_port(view, "A", [port, washer]) is None
        vars(part).clear()
        vars(part).update(before)


def test_phase_margin_requires_a_unique_port_and_shared_phase():
    from algorithms.ti_marl.policy.household import shared_appliance_port

    port, washer, parts, view = _shared_phase()
    assert shared_appliance_port(view, "A", [port, washer, port]) is None
    assert shared_appliance_port(view, "A", [port]) is None
    assert shared_appliance_port(view, "A", [washer]) is None
    washer.phase_weights = (("L1", 1),)
    assert shared_appliance_port(view, "A", [port, washer]) is None
    port.phase_weights = (("L1", 0.5), ("L2", 0.5))
    assert shared_appliance_port(view, "A", [port, washer]) is None
    port.phase_weights = (("L1", 1),)
    assert shared_appliance_port(view, "A", [port, washer]) == "A:ev"
    parts.append(parts[0])
    assert shared_appliance_port(view, "A", [port, washer]) is None
    del parts[1:]
    assert shared_appliance_port(view, "A", [port, washer]) is None


def test_phase_margin_before_a_single_quarter_start_preserves_ev_service_and_gradients():
    import torch
    from torch.distributions import Beta

    from algorithms.ti_marl.policy.household import phase_aware_dose

    # Active L2 constraint, EV and idle appliance, before any new request is visible.
    choice = SimpleNamespace(lower=1.38 / 7.36, upper=4.31866638 / 7.36, scale_kw=7.36,
                             margins_kw=(12.956, 4.31866638))
    a = torch.tensor(43.36586604, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(1.04451454, dtype=torch.float64, requires_grad=True)
    dose = Beta(a, b)
    need = 44.15405276 / (0.25 * 7.36 * 0.95 * 0.96 ** 0.5)
    result = phase_aware_dose(dose, choice, (need, 15.5), 7.36, 0.1)
    kw = 1.38 + (4.31866638 - 1.38) * result.mean.item()
    assert kw == pytest.approx(3.8414, abs=1e-4)
    assert kw > need * 7.36 / (4 * 15.5)
    assert 13.22 / 3 - 0.24533 / 3 - kw > 0.988 / 3
    assert (result.concentration1 + result.concentration0).item() == pytest.approx((a + b).item())
    result.log_prob(torch.tensor(0.7)).backward()
    assert torch.isfinite(a.grad) and torch.isfinite(b.grad)


def test_phase_margin_leaves_terminal_doses_tight_departures_and_other_limits_alone():
    from torch.distributions import Beta

    from algorithms.ti_marl.policy.household import phase_aware_dose

    choice = SimpleNamespace(lower=0.25, upper=0.5, scale_kw=8.0, margins_kw=(10.0, 4.0))
    dose = Beta(8.0, 2.0)
    assert phase_aware_dose(dose, choice, (6, 4), 8, 0) is dose
    assert phase_aware_dose(dose, choice, (2.1, 4), 8, 0.1) is dose
    assert phase_aware_dose(dose, choice, (9, 4), 8, 0.1) is dose
    assert phase_aware_dose(dose, choice, (8, 4), 8, 0.1) is dose
    assert phase_aware_dose(dose, choice, (6, 0), 8, 0.1) is dose
    low = Beta(1.0, 9.0)
    assert phase_aware_dose(low, choice, (6, 4), 8, 0.1).mean.item() == low.mean.item()
    for margins in ((None, 4), (10, None), (4, 4), (10, 4.1), (10, 8)):
        choice.margins_kw = margins
        assert phase_aware_dose(dose, choice, (6, 4), 8, 0.1) is dose


def test_household_applies_phase_preference_only_while_washer_is_idle(monkeypatch):
    import torch
    from torch.distributions import Beta

    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook

    port, washer, parts, state = _shared_phase()
    port.module_id, port.max_charge_power_kw = "car", 8.0
    port.reservation_profile = {"battery_efficiency": 1.0}
    washer.group_id, washer.max_charge_power_kw = "A:wm", 0.0
    for name, value in {
        "hours_until_departure": 4.0, "connected_state": 1, "charger_efficiency_ratio": 1.0,
        "connected_ev_required_soc_departure": 0.8, "connected_ev_soc": 0.5,
        "connected_ev_battery_capacity_kwh": 40.0,
    }.items():
        parts.append(SimpleNamespace(sensor_id="car", observation_id=name, valid=True,
                                     values=(value,), owner_agent_id="A", policy_input=True))
    state.agent_ids = ("A",)
    state.groups_for = lambda site: [port, washer]
    state.outlooks = (SiteOutlook("A", np.ones((3, 16)), np.ones((3, 16))),)
    actor = SimpleNamespace(
        step_seconds=900, use_partial_ev_outlook=True, observe_programme_start_solar=False,
        stationary_solar_peak=False, stationary_export_solar_gain=0.0, ev_phase_headroom_ratio=0.0,
        ev_watts=lambda inputs: torch.zeros(1), group_modes={"ev_session": ["IDLE", "CHARGE_EV"]},
    )
    choice = SimpleNamespace(group_id="A:ev", group_type="ev_session", stage="power", mode=1,
                             lower=0.25, upper=0.5, scale_kw=8.0, margins_kw=(10.0, 4.0))
    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    monkeypatch.setattr(JointActor, "_distribution", lambda *args: Beta(8.0, 2.0))

    def mean_kw():
        HouseholdActor._contexts(actor, state)
        dose = HouseholdActor._distribution(actor, torch.zeros(1), None, choice)
        return 2.0 + 2.0 * dose.mean.item()

    assert mean_kw() == pytest.approx(3.6)
    actor.ev_phase_headroom_ratio = 0.1
    assert mean_kw() == pytest.approx(3.36)
    parts[0].values = (1.0,)
    assert mean_kw() == pytest.approx(3.6)
