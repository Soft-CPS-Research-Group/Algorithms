from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.configuration.agents import TIMARLRewardPenalties
from algorithms.ti_marl.experiments.household import car_features
from algorithms.ti_marl.learning.operating_reward import TERM_WEIGHTS, operating_reward


def _actor_stub(**overrides):
    from algorithms.configuration.agents import TIMARLActorConfig

    defaults = TIMARLActorConfig(readout="household_start").model_dump()
    defaults.update(
        rolling_service_reserve=False,
        use_partial_ev_outlook=False,
        observe_programme_start_solar=False,
    )
    return SimpleNamespace(**(defaults | overrides))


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
    actor = _actor_stub(
        step_seconds=900,
        observe_programme_start_solar=True,
        stationary_solar_peak=False,
        ev_phase_headroom_ratio=0.0,
    )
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
    monkeypatch.setattr(
        JointActor, "_distribution", lambda *args: Categorical(logits=torch.zeros(3))
    )
    actor = _actor_stub(
        step_seconds=900,
        stationary_export_solar_gain=0.1,
        observe_programme_start_solar=False,
        stationary_solar_peak=False,
        ev_phase_headroom_ratio=0.0,
        coordination=torch.zeros(5, 8),
        group_modes={"stationary_storage": ["IDLE", "CHARGE_STATIONARY", "DISCHARGE_STATIONARY"]},
    )
    group = SimpleNamespace(
        module_id="battery",
        group_id="A:battery",
        group_type="stationary_storage",
        max_charge_power_kw=2.5,
    )
    choice = SimpleNamespace(
        group_id=group.group_id, group_type=group.group_type, stage="mode", allowed=(0, 1, 2)
    )

    def part(name, value):
        return SimpleNamespace(
            observation_id=name,
            values=(value,),
            sensor_id="self",
            owner_agent_id="A",
            policy_input=True,
            valid=True,
            unit="kW",
        )

    pv, load = part("pv_power_kw", 4.1), part("non_shiftable_load_power_kw", 0.1)
    quality = ((1,),) * 3
    state = SimpleNamespace(
        agent_ids=("A",),
        parts_for=lambda site: [pv, load],
        groups_for=lambda site: [group],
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
    for field, rejected in (
        ("policy_input", False),
        ("owner_agent_id", "B"),
        ("unit", "kWh"),
        ("valid", False),
    ):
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
    actor = _actor_stub(
        step_seconds=900,
        use_partial_ev_outlook=True,
        stationary_export_solar_gain=0.1,
        stationary_solar_peak=True,
        ev_phase_headroom_ratio=0.0,
        observe_programme_start_solar=False,
    )
    group = SimpleNamespace(
        module_id="storage",
        group_id="A:storage",
        group_type="stationary_storage",
        max_charge_power_kw=5,
    )
    readings = [
        SimpleNamespace(
            observation_id=name,
            values=(value,),
            sensor_id="self",
            owner_agent_id="A",
            policy_input=True,
            valid=True,
            unit="kW",
        )
        for name, value in (("pv_power_kw", 3.0), ("non_shiftable_load_power_kw", 1.0))
    ]
    state = SimpleNamespace(
        agent_ids=("A",),
        parts_for=lambda site: readings,
        groups_for=lambda site: [group],
        electrical_declarations={"A": {"grid_export": {"max": 5.0, "unit": "kW"}}},
    )
    values = np.ones((3, 25))
    values[2, :] = 3.0
    values[2, 24] = 9.0  # outside the six-hour window
    quality = np.full_like(values, ESTIMATED)

    def bonus():
        state.outlooks = (
            SiteOutlook(
                "A",
                np.zeros_like(values),
                np.zeros_like(quality),
                policy_values=values,
                policy_quality=quality,
            ),
        )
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


def test_solar_peak_cannot_use_an_unavailable_delivery_quarter():
    from algorithms.ti_marl.policy.household import solar_peak_threshold
    from algorithms.ti_marl.runtime.forecasts import MISSING, PUBLISHED

    values = np.ones((3, 24))
    values[2] = 3.0
    quality = np.full((3, 24), PUBLISHED)
    assert solar_peak_threshold(values, quality) == pytest.approx(1.8)
    quality[2, -1] = MISSING
    assert solar_peak_threshold(values, quality) is None


def test_solar_peak_requires_a_positive_gain():
    from algorithms.configuration.agents import TIMARLActorConfig

    with pytest.raises(ValueError, match="positive export solar gain"):
        TIMARLActorConfig(readout="household_start", stationary_solar_peak=True)


def test_partial_ev_forecast_uses_announced_departure_and_only_issued_prices():
    group = SimpleNamespace(max_charge_power_kw=4, reservation_profile={"battery_efficiency": 1.0})
    car = dict(
        connected_state=1,
        hours_until_departure=48,
        connected_ev_required_soc_departure=0.8,
        connected_ev_soc=0.7,
        connected_ev_battery_capacity_kwh=20,
        charger_efficiency_ratio=1,
    )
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
    actor = _actor_stub(
        step_seconds=900,
        use_partial_ev_outlook=True,
        stationary_solar_peak=False,
        ev_phase_headroom_ratio=0.0,
        observe_programme_start_solar=True,
        stationary_export_solar_gain=0.1,
    )
    ev = SimpleNamespace(
        module_id="port",
        group_id="A:port",
        group_type="ev_session",
        max_charge_power_kw=4,
        reservation_profile={"battery_efficiency": 1.0},
    )
    battery = SimpleNamespace(
        module_id="battery",
        group_id="A:battery",
        group_type="stationary_storage",
        max_charge_power_kw=4,
    )
    car = dict(
        connected_state=1,
        hours_until_departure=2,
        connected_ev_required_soc_departure=0.8,
        connected_ev_soc=0.7,
        connected_ev_battery_capacity_kwh=20,
        charger_efficiency_ratio=1,
    )
    readings = [
        SimpleNamespace(valid=True, values=(value,), sensor_id="port", observation_id=name)
        for name, value in car.items()
    ]
    for name, value in (("pv_power_kw", 5.0), ("non_shiftable_load_power_kw", 1.0)):
        readings.append(
            SimpleNamespace(
                valid=True,
                values=(value,),
                sensor_id="self",
                observation_id=name,
                owner_agent_id="A",
                unit="kW",
                policy_input=True,
            )
        )
    state = SimpleNamespace(
        agent_ids=("A",),
        parts_for=lambda site: readings,
        groups_for=lambda site: (ev, battery),
        electrical_declarations={"A": {"grid_export": {"max": 4.15, "unit": "kW"}}},
    )
    values = np.array([[0.2, 0.1, 900, -900], [1, 1, 900, -900], [5, 5, 900, -900]])

    def evaluate(mask):
        state.outlooks = (
            SiteOutlook(
                "A", values, np.ones_like(values), policy_values=values, policy_quality=mask
            ),
        )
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

    source = yaml.safe_load(
        Path("configs/templates/rl/ti_marl_chapter7_reference.yaml").read_text()
    )
    hyper = source["pipeline"][0]["hyperparameters"]
    hyper.update(
        typed_interfaces_dir=str(write_typed_interfaces(tmp_path / "interfaces")),
        simulator_bindings_path=None,
        issued_forecasts_path=None,
    )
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
    assert trained.actor.stationary_no_pv_idle_bias == 0.0
    assert trained.actor.stationary_outlook == "complete"
    assert trained.actor.shared_ev_charge_margin is False
    options = dict(
        stationary_no_pv_idle_bias=0.02,
        stationary_outlook="six_hours",
        shared_ev_charge_margin=True,
        ev_tariff_delay_gain=0.1,
        ev_tariff_buffer_quarters=1,
        stationary_export_feedback="no_pv",
        stationary_community_surplus=True,
        stationary_export_solar_gain=0.1,
        stationary_solar_peak=True,
        ev_minimum_charge_gain=1.0,
        ev_phase_headroom_ratio=0.1,
    )
    hyper["actor"].update(options)
    trial = build_execution_unit(validate_config(source).to_dict())
    trial.load_checkpoint(str(warm))
    for key, value in options.items():
        assert trial.actor_constructor[key] == getattr(trial.actor, key) == value
    for k, tensor in trial.actor.state_dict().items():
        torch.testing.assert_close(tensor, trained.actor.state_dict()[k], rtol=0, atol=0)
    hyper["rolling_service_reserve"] = False
    with pytest.raises(ValueError, match="rolling service reserve"):
        validate_config(source)


def test_phase_margin_is_opt_in_for_household_readouts():
    from algorithms.configuration.agents import TIMARLActorConfig

    assert TIMARLActorConfig().ev_phase_headroom_ratio == 0
    with pytest.raises(ValueError, match="household actor"):
        TIMARLActorConfig(ev_phase_headroom_ratio=0.1)
    for invalid in (-0.1, 1.01, np.nan, np.inf):
        with pytest.raises(ValueError):
            TIMARLActorConfig(readout="household_start", ev_phase_headroom_ratio=invalid)
    assert (
        TIMARLActorConfig(readout="household", ev_phase_headroom_ratio=0.1).ev_phase_headroom_ratio
        == 0.1
    )


def _shared_phase():
    port = SimpleNamespace(
        group_id="A:ev", group_type="ev_session", enabled=True, phase_weights=(("L1", 0), ("L2", 1))
    )
    washer = SimpleNamespace(
        module_id="wm",
        group_type="deferrable",
        enabled=True,
        phase_weights=(("L1", 0.5), ("L2", 0.5)),
    )
    parts = [
        SimpleNamespace(
            observation_id=key,
            owner_agent_id="A",
            sensor_id="wm",
            valid=True,
            policy_input=True,
            values=(0.0,),
        )
        for key in ("pending", "running")
    ]
    return port, washer, parts, SimpleNamespace(parts_for=lambda site: parts)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("owner_agent_id", "B"),
        ("sensor_id", "other"),
        ("policy_input", False),
        ("valid", False),
        ("age_seconds", 900),
        ("estimated", True),
        ("health", "MISSING"),
        ("values", (np.nan,)),
        ("values", (1.0,)),
        ("values", (-1.0,)),
    ],
)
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
    choice = SimpleNamespace(
        lower=1.38 / 7.36, upper=4.31866638 / 7.36, scale_kw=7.36, margins_kw=(12.956, 4.31866638)
    )
    a = torch.tensor(43.36586604, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(1.04451454, dtype=torch.float64, requires_grad=True)
    dose = Beta(a, b)
    need = 44.15405276 / (0.25 * 7.36 * 0.95 * 0.96**0.5)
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
        "hours_until_departure": 4.0,
        "connected_state": 1,
        "charger_efficiency_ratio": 1.0,
        "connected_ev_required_soc_departure": 0.8,
        "connected_ev_soc": 0.5,
        "connected_ev_battery_capacity_kwh": 40.0,
    }.items():
        parts.append(
            SimpleNamespace(
                sensor_id="car",
                observation_id=name,
                valid=True,
                values=(value,),
                owner_agent_id="A",
                policy_input=True,
            )
        )
    state.agent_ids = ("A",)
    state.groups_for = lambda site: [port, washer]
    state.outlooks = (SiteOutlook("A", np.ones((3, 16)), np.ones((3, 16))),)
    actor = _actor_stub(
        step_seconds=900,
        use_partial_ev_outlook=True,
        observe_programme_start_solar=False,
        stationary_solar_peak=False,
        stationary_export_solar_gain=0.0,
        ev_phase_headroom_ratio=0.0,
        ev_watts=lambda inputs: torch.zeros(1),
        group_modes={"ev_session": ["IDLE", "CHARGE_EV"]},
    )
    choice = SimpleNamespace(
        group_id="A:ev",
        group_type="ev_session",
        stage="power",
        mode=1,
        lower=0.25,
        upper=0.5,
        scale_kw=8.0,
        margins_kw=(10.0, 4.0),
    )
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


def test_ev_tariff_gain_is_an_optional_household_setting():
    from algorithms.configuration.agents import TIMARLActorConfig

    assert TIMARLActorConfig().ev_tariff_delay_gain == 0
    with pytest.raises(ValueError, match="household actor"):
        TIMARLActorConfig(ev_tariff_delay_gain=1.0)
    for bad in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            TIMARLActorConfig(readout="household_start", ev_tariff_delay_gain=bad)
    assert (
        TIMARLActorConfig(readout="household_start", ev_tariff_delay_gain=1).ev_tariff_delay_gain
        == 1
    )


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
    monkeypatch.setattr(
        JointActor,
        "_distribution",
        lambda self, ctx, state, c: Categorical(logits=torch.zeros(len(c.allowed))),
    )
    actor = _actor_stub(
        step_seconds=900,
        use_partial_ev_outlook=True,
        observe_programme_start_solar=True,
        ev_tariff_delay_gain=0.0,
        ev_tariff_buffer_quarters=0,
        ev_minimum_charge_gain=0.0,
        coordination=torch.zeros(5, 8),
        ev_gate=lambda features: torch.zeros(1),
        group_modes={"ev_session": ["IDLE", "CHARGE_EV", "DISCHARGE_EV"]},
    )
    ev = SimpleNamespace(
        module_id="port",
        group_id="A:port",
        group_type="ev_session",
        enabled=True,
        max_charge_power_kw=4,
        reservation_profile={"battery_efficiency": 1.0, "ev_battery_rating_kw": 8},
    )
    car = dict(
        connected_state=1,
        hours_until_departure=1.25,
        connected_ev_required_soc_departure=0.75,
        connected_ev_soc=0.5,
        connected_ev_battery_capacity_kwh=12,
        charger_efficiency_ratio=1,
    )
    parts = [
        SimpleNamespace(valid=True, values=(value,), sensor_id="port", observation_id=name)
        for name, value in car.items()
    ]
    values = np.array([[0.25, 0.1, 0.16, 0.11, 0.14, 0.01], [1] * 6, [0] * 6])
    mask = np.full((3, 6), PUBLISHED)
    raw = np.ones_like(values)
    groups = [ev]
    state = SimpleNamespace(
        agent_ids=("A",), parts_for=lambda site: parts, groups_for=lambda site: groups
    )
    choice = SimpleNamespace(
        group_id="A:port",
        group_type="ev_session",
        stage="mode",
        allowed=(0, 1),
        margins_kw=(10.0, 4.0),
    )

    def odds():
        state.outlooks = (
            SiteOutlook("A", raw, np.ones_like(raw), policy_values=values, policy_quality=mask),
        )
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
    actor = _actor_stub(
        step_seconds=900,
        use_partial_ev_outlook=True,
        observe_programme_start_solar=True,
        ev_tariff_delay_gain=1,
        ev_minimum_charge_gain=0,
        ev_tariff_buffer_quarters=0,
    )
    ev = SimpleNamespace(
        module_id="port",
        group_id="A:port",
        group_type="ev_session",
        enabled=True,
        max_charge_power_kw=3.68,
        reservation_profile={"battery_efficiency": 0.96, "ev_battery_rating_kw": 10.488},
    )
    car = dict(
        connected_state=1,
        hours_until_departure=3,
        connected_ev_required_soc_departure=0.56317693,
        connected_ev_soc=0.56317693 - 4.95634 / 82,
        connected_ev_battery_capacity_kwh=82,
        charger_efficiency_ratio=0.95,
    )
    parts = [
        SimpleNamespace(valid=True, values=(value,), sensor_id="port", observation_id=name)
        for name, value in car.items()
    ]
    values = np.array([[0.08058] * 4 + [0.06250] * 4 + [0.05200] * 4, [1] * 12, [0] * 12])
    state = SimpleNamespace(
        agent_ids=("A",),
        parts_for=lambda site: parts,
        groups_for=lambda site: [ev],
        outlooks=(SiteOutlook("A", values, np.full_like(values, PUBLISHED)),),
    )

    def charge_advantage(buffer):
        actor.ev_tariff_buffer_quarters = buffer
        HouseholdActor._contexts(actor, state)
        prices, battery = actor.ev_tariff_inputs[ev.group_id]
        features, _, rated = actor.household_inputs[ev.group_id][:3]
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
    assert (
        TIMARLActorConfig(readout="household", ev_minimum_charge_gain=2).ev_minimum_charge_gain == 2
    )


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
    monkeypatch.setattr(
        JointActor,
        "_distribution",
        lambda self, ctx, state, c: Categorical(logits=torch.zeros(len(c.allowed))),
    )
    actor = _actor_stub(
        step_seconds=900,
        use_partial_ev_outlook=True,
        observe_programme_start_solar=True,
        ev_tariff_delay_gain=1,
        ev_tariff_buffer_quarters=0,
        ev_minimum_charge_gain=0,
        coordination=torch.zeros(5, 8),
        ev_gate=lambda features: torch.zeros(1),
        group_modes={"ev_session": ["IDLE", "CHARGE_EV", "DISCHARGE_EV"]},
    )
    ev = SimpleNamespace(
        module_id="port",
        group_id="A:port",
        group_type="ev_session",
        enabled=True,
        output_unconfirmed=False,
        max_charge_power_kw=4,
        reservation_profile={"battery_efficiency": 1.0},
    )
    car = dict(
        connected_state=1,
        hours_until_departure=1.25,
        connected_ev_required_soc_departure=0.75,
        connected_ev_soc=0.75 - 0.0625 / 12,
        connected_ev_battery_capacity_kwh=12,
        charger_efficiency_ratio=1,
        min_charging_power_kw=1,
    )
    parts = [
        SimpleNamespace(
            valid=True,
            values=(value,),
            sensor_id="port",
            observation_id=name,
            unit="kW",
            owner_agent_id="A",
            policy_input=True,
        )
        for name, value in car.items()
    ]
    values = np.ones((3, 5))
    view = SimpleNamespace(
        agent_ids=("A",),
        parts_for=lambda site: parts,
        groups_for=lambda site: (ev,),
        outlooks=(SiteOutlook("A", values, np.full_like(values, PUBLISHED)),),
    )
    choice = SimpleNamespace(
        group_id="A:port",
        group_type="ev_session",
        stage="mode",
        allowed=(0, 1),
        margins_kw=(10.0, 4.0),
    )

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
    for field, value in (
        ("unit", "kWh"),
        ("policy_input", False),
        ("owner_agent_id", "B"),
        ("age_seconds", 900),
        ("estimated", True),
        ("sensor_id", "other"),
    ):
        with monkeypatch.context() as context:
            context.setattr(parts[-1], field, value, raising=False)
            assert torch.equal(neutral, logits())
    parts.pop()
    assert torch.equal(neutral, logits())


def test_export_feedback_only_changes_the_stationary_discharge_density(monkeypatch):
    import torch
    from torch.distributions import Beta, Categorical

    from algorithms.configuration.agents import TIMARLActorConfig
    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import Choice, JointActor
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook

    assert TIMARLActorConfig().stationary_export_feedback is False
    with pytest.raises(ValueError, match="household actor"):
        TIMARLActorConfig(stationary_export_feedback=True)
    config = TIMARLActorConfig(readout="household_start", stationary_export_feedback=True)
    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    monkeypatch.setattr(
        JointActor,
        "_distribution",
        lambda self, ctx, state, c: Categorical(logits=torch.zeros(3))
        if c.stage == "mode"
        else Beta(2.0, 2.0),
    )
    actor = _actor_stub(
        step_seconds=900,
        stationary_export_solar_gain=0.0,
        observe_programme_start_solar=False,
        stationary_solar_peak=False,
        stationary_export_feedback=config.stationary_export_feedback,
        coordination=torch.zeros(5, 8, requires_grad=True),
        group_modes={"stationary_storage": ["IDLE", "CHARGE_STATIONARY", "DISCHARGE_STATIONARY"]},
    )
    group = SimpleNamespace(
        module_id="battery_1",
        group_id="A:battery_1",
        group_type="stationary_storage",
        max_charge_power_kw=5.0,
        max_discharge_power_kw=5.0,
    )

    def part(sensor, name, value):
        return SimpleNamespace(
            observation_id=name,
            values=(value,),
            sensor_id=sensor,
            owner_agent_id="A",
            policy_input=True,
            valid=True,
            unit="kW",
            scope="community" if sensor == "community" else "local",
        )

    # Last settled measurements near the November export spike.
    site = part("self", "net_power_kw", -2.549745)
    community = part("community", "community_net_power_kw", -12.563)
    battery = part("battery_1", "last_applied_power_kw", -2.486163)
    readings = [site, community, battery]
    snapshot = SimpleNamespace(
        agent_ids=("A",),
        parts_for=lambda s: readings,
        groups_for=lambda s: [group],
        outlooks=(SiteOutlook("A", ((0.08,), (0.18,), (0.25,)), ((1,),) * 3),),
    )

    def dist(mode=2, stage="power"):
        HouseholdActor._contexts(actor, snapshot)
        c = Choice(group.group_id, group.group_type, stage, mode, (0, 1, 2))
        return HouseholdActor._distribution(actor, torch.zeros(1), None, c)

    expected = 1 / (1 + np.exp(2.486163 / 5))
    assert dist().mean.item() == pytest.approx(expected)
    assert dist(mode=1).mean.item() == 0.5
    assert dist(stage="mode").probs.tolist() == pytest.approx([1 / 3] * 3)
    dist().log_prob(torch.tensor(0.7)).backward()
    assert torch.isfinite(actor.coordination.grad).all() and actor.coordination.grad[4, 0] != 0
    for channel in readings:
        for key, value in (
            ("unit", "kWh"),
            ("policy_input", False),
            ("owner_agent_id", "B"),
            ("valid", False),
            ("age_seconds", 900),
            ("values", (float("nan"),)),
            ("estimated", True),
            ("values", (0.1,)),
            ("scope", "foreign"),
        ):
            with monkeypatch.context() as change:
                change.setattr(channel, key, value, raising=False)
                assert dist().mean.item() == 0.5
    with monkeypatch.context() as change:
        change.setattr(community, "values", (-0.5,))
        assert dist().mean.item() == pytest.approx(1 / (1 + np.exp(0.1)))
    readings.append(part("battery_2", "last_applied_power_kw", 4.0))
    assert dist().mean.item() == pytest.approx(expected)
    readings.append(battery)
    assert dist().mean.item() == 0.5
    readings.remove(battery)
    pv = part("community", "community_pv_power_kw", 1.0)
    readings.append(pv)
    assert dist().mean.item() == pytest.approx(expected)  # Existing all-day option.
    with pytest.raises(ValueError):
        TIMARLActorConfig(readout="household_start", stationary_export_feedback="night")
    with pytest.raises(ValueError, match="household actor"):
        TIMARLActorConfig(stationary_export_feedback="no_pv")
    config = TIMARLActorConfig(readout="household_start", stationary_export_feedback="no_pv")
    actor.stationary_export_feedback = config.model_dump()["stationary_export_feedback"]
    assert dist().mean.item() == 0.5
    pv.values = (0.0,)
    assert dist().mean.item() == pytest.approx(expected)
    assert dist(mode=1).mean.item() == 0.5
    assert dist(stage="mode").probs.tolist() == pytest.approx([1 / 3] * 3)
    for key, value in (
        ("unit", "kWh"),
        ("policy_input", False),
        ("owner_agent_id", "B"),
        ("valid", False),
        ("age_seconds", 900),
        ("values", (float("nan"),)),
        ("estimated", True),
        ("values", (-0.1,)),
        ("scope", "local"),
    ):
        with monkeypatch.context() as change:
            change.setattr(pv, key, value, raising=False)
            assert dist().mean.item() == 0.5
    readings.append(pv)
    assert dist().mean.item() == 0.5
    readings.remove(pv)
    readings.remove(pv)
    assert dist().mean.item() == 0.5
    actor.stationary_export_feedback = False
    assert dist().mean.item() == 0.5


def test_idle_preference_requires_confirmed_zero_pv_and_no_expected_surplus(monkeypatch):
    import torch
    from torch.distributions import Categorical

    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    monkeypatch.setattr(
        JointActor, "_distribution", lambda *args: Categorical(logits=torch.zeros(3))
    )
    actor = _actor_stub(
        step_seconds=900,
        stationary_export_solar_gain=0.1,
        stationary_solar_peak=True,
        stationary_no_pv_idle_bias=0.02,
        observe_programme_start_solar=False,
        use_partial_ev_outlook=True,
        coordination=torch.zeros(5, 8),
        group_modes={"stationary_storage": ["IDLE", "CHARGE_STATIONARY", "DISCHARGE_STATIONARY"]},
    )
    group = SimpleNamespace(
        module_id="battery",
        group_id="A:battery",
        group_type="stationary_storage",
        max_charge_power_kw=2.5,
    )
    choice = SimpleNamespace(
        group_id=group.group_id, group_type=group.group_type, stage="mode", allowed=(0, 1, 2)
    )
    readings = [
        SimpleNamespace(
            observation_id=name,
            values=(0.0,),
            sensor_id=sensor,
            scope=scope,
            owner_agent_id="A",
            policy_input=True,
            valid=True,
            unit="kW",
        )
        for sensor, name, scope in (
            ("self", "pv_power_kw", "local"),
            ("community", "community_pv_power_kw", "community"),
        )
    ]
    state = SimpleNamespace(
        agent_ids=("A",), parts_for=lambda site: readings, groups_for=lambda site: [group]
    )

    def odds(pv=0.0, available=True):
        state.outlooks = (
            (SiteOutlook("A", ((0.1,), (1.0,), (pv,)), ((1,),) * 3),) if available else ()
        )
        HouseholdActor._contexts(actor, state)
        logits = HouseholdActor._distribution(actor, torch.zeros(1), None, choice).logits
        return (logits - logits[0]).tolist()

    assert odds() == pytest.approx([0, -0.02, -0.02], abs=1e-6)
    assert odds(pv=2.0) == odds(available=False) == [0, 0, 0]
    for meter in readings:
        for field, rejected in (
            ("policy_input", False),
            ("owner_agent_id", "B"),
            ("scope", "other"),
            ("unit", "kWh"),
            ("valid", False),
            ("age_seconds", 900),
            ("estimated", True),
            ("values", (0.01,)),
            ("values", (-0.01,)),
            ("values", (float("nan"),)),
        ):
            with monkeypatch.context() as change:
                change.setattr(meter, field, rejected, raising=False)
                assert odds() == [0, 0, 0]
    readings.append(readings[0])
    assert odds() == [0, 0, 0]
    readings.pop()
    meter = readings.pop()
    assert odds() == [0, 0, 0]
    readings.append(meter)
    actor.stationary_no_pv_idle_bias = 0.0
    assert odds() == [0, 0, 0]


def test_idle_bias_requires_a_household_actor_and_nonnegative_value():
    from algorithms.configuration.agents import TIMARLActorConfig

    assert TIMARLActorConfig().stationary_no_pv_idle_bias == 0.0
    with pytest.raises(ValueError, match="idle bias"):
        TIMARLActorConfig(readout="standard", stationary_no_pv_idle_bias=0.02)
    for gain in (-0.01, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            TIMARLActorConfig(readout="household_start", stationary_no_pv_idle_bias=gain)


def _surplus_readings():
    parts = {}
    for key, value in (
        ("pv_power_kw", 4.0),
        ("non_shiftable_load_power_kw", 1.0),
        ("net_power_kw", -2.0),
        ("community_net_power_kw", -5.0),
        ("community_pv_power_kw", 20.0),
    ):
        community = key.startswith("community_")
        parts[key] = SimpleNamespace(
            observation_id=key,
            values=(value,),
            unit="kW",
            owner_agent_id="A",
            policy_input=True,
            valid=True,
            scope="community" if community else "local",
            sensor_id="community" if community else "self",
        )
    return parts


@pytest.mark.parametrize(
    "field,bad",
    [
        ("owner_agent_id", "B"),
        ("scope", "local"),
        ("sensor_id", "self"),
        ("age_seconds", 900),
        ("policy_input", False),
        ("valid", False),
        ("estimated", True),
        ("unit", "kWh"),
        ("values", (np.nan,)),
        ("health", "FAILED"),
        ("values", (-5, -5)),
    ],
)
def test_community_surplus_needs_authorized_fresh_power(field, bad):
    from algorithms.ti_marl.policy.household import community_solar_surplus_kw

    readings = _surplus_readings()
    view = SimpleNamespace(parts_for=lambda site: tuple(readings.values()))
    assert community_solar_surplus_kw(view, "A") == pytest.approx(0.5)
    setattr(readings["community_net_power_kw"], field, bad)
    assert community_solar_surplus_kw(view, "A") == 0


@pytest.mark.parametrize(
    "key,value,expected",
    [
        ("community_net_power_kw", 1, 0),
        ("net_power_kw", 1, 0),
        ("community_pv_power_kw", 0, 0),
        ("community_pv_power_kw", 3, 0),
        ("non_shiftable_load_power_kw", 4, 0),
        ("non_shiftable_load_power_kw", -1, 0),
        ("net_power_kw", -10, 0.75),
        ("community_net_power_kw", -25, 2),
    ],
)
def test_community_surplus_is_bounded_by_both_exports_and_local_pv(key, value, expected):
    from algorithms.ti_marl.policy.household import community_solar_surplus_kw

    readings = _surplus_readings()
    readings[key].values = (value,)
    view = SimpleNamespace(parts_for=lambda site: tuple(readings.values()))
    assert community_solar_surplus_kw(view, "A") == pytest.approx(expected)
    readings["duplicate"] = readings[key]
    assert community_solar_surplus_kw(view, "A") == 0


def test_community_surplus_requires_a_positive_gain():
    from algorithms.configuration.agents import TIMARLActorConfig

    assert not TIMARLActorConfig().stationary_community_surplus
    with pytest.raises(ValueError, match="positive export solar gain"):
        TIMARLActorConfig(readout="household_start", stationary_community_surplus=True)


def test_community_bonus_is_optional_forecast_limited_and_not_stacked(monkeypatch):
    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    actor = _actor_stub(
        step_seconds=900,
        stationary_export_solar_gain=0.1,
        stationary_community_surplus=False,
        stationary_solar_peak=False,
        observe_programme_start_solar=False,
    )
    group = SimpleNamespace(
        module_id="bat", group_id="A:bat", group_type="stationary_storage", max_charge_power_kw=5
    )
    parts = _surplus_readings()
    state = SimpleNamespace(
        agent_ids=("A",),
        parts_for=lambda site: tuple(parts.values()),
        groups_for=lambda site: [group],
        electrical_declarations={"A": {"grid_export": {"max": 8, "unit": "kW"}}},
    )

    def bonus(surplus):
        state.outlooks = (SiteOutlook("A", ((0.1,), (1.0,), (1 + surplus,)), ((1,),) * 3),)
        HouseholdActor._contexts(actor, state)
        return actor.household_inputs[group.group_id][3]

    assert bonus(4) == 0
    actor.stationary_community_surplus = True
    assert bonus(4) == pytest.approx(0.1 * 0.5 / 4)
    assert bonus(0.2) == pytest.approx(0.1 * 0.2 / 4)
    assert bonus(-0.2) == 0
    state.electrical_declarations["A"]["grid_export"]["max"] = 3
    assert bonus(4) == pytest.approx(0.1)
    del parts["community_net_power_kw"]
    assert bonus(4) == pytest.approx(0.1)
    state.electrical_declarations["A"]["grid_export"]["max"] = 8
    assert bonus(4) == 0


@pytest.mark.parametrize("channel", range(3))
def test_rolling_battery_needs_only_its_complete_six_hour_window(monkeypatch, channel):
    from algorithms.ti_marl.policy.household import HouseholdActor
    from algorithms.ti_marl.policy.joint import JointActor
    from algorithms.ti_marl.runtime.forecasts import SiteOutlook

    monkeypatch.setattr(JointActor, "_contexts", lambda self, snapshot: {})
    actor = _actor_stub(
        step_seconds=900,
        stationary_outlook="six_hours",
        rolling_service_reserve=True,
        use_partial_ev_outlook=False,
        observe_programme_start_solar=True,
    )
    battery = SimpleNamespace(
        group_type="stationary_storage", group_id="A:bat", module_id="bat", max_charge_power_kw=4
    )
    washer = SimpleNamespace(
        group_type="deferrable", group_id="A:dw", module_id="dw", max_charge_power_kw=0
    )
    view = SimpleNamespace(
        agent_ids=("A",), parts_for=lambda site: (), groups_for=lambda site: (battery, washer)
    )
    values = np.zeros((3, 96))
    values[0, :24] = np.linspace(0.10, 0.20, 24)
    values[1, :24], values[2, :24] = 1.0, 3.0
    quality = np.ones_like(values)

    def read():
        view.outlooks = (
            SiteOutlook(
                "A",
                np.zeros_like(values),
                np.ones_like(quality),
                policy_values=values,
                policy_quality=quality,
            ),
        )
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
    actor = _actor_stub(
        step_seconds=900,
        stationary_outlook="available",
        rolling_service_reserve=True,
        use_partial_ev_outlook=False,
        observe_programme_start_solar=True,
    )
    bat = SimpleNamespace(
        group_type="stationary_storage", group_id="A:bat", module_id="bat", max_charge_power_kw=4
    )
    washer = SimpleNamespace(
        group_type="deferrable", group_id="A:dw", module_id="dw", max_charge_power_kw=0
    )
    view = SimpleNamespace(
        agent_ids=("A",), parts_for=lambda site: (), groups_for=lambda site: (bat, washer)
    )
    values = np.full((3, 96), np.nan)
    values[0, :length] = np.linspace(0.12, 0.06, length)
    values[1:, :length] = np.array([[1.0], [3.0]])
    quality = np.full_like(values, ESTIMATED)
    quality[0, :length] = PUBLISHED
    quality[0, length:] = MISSING

    def read():
        view.outlooks = (
            SiteOutlook(
                "A",
                np.full_like(values, 100),
                np.ones_like(quality),
                policy_values=values,
                policy_quality=quality,
            ),
        )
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


def test_seasonal_household_recipe_keeps_policy_inputs_and_evaluation_aligned():
    from pathlib import Path

    import yaml

    from algorithms.configuration.project import validate_config

    source = yaml.safe_load(
        Path("configs/templates/rl/ti_marl_chapter7_household_evaluate.yaml").read_text()
    )
    validate_config(source)
    assert source["job"]["profile"] == "evaluate"
    assert source["training"]["episodes"] == 0 and source["evaluation"]["episodes"] == 1
    hyper = source["pipeline"][0]["hyperparameters"]
    assert hyper["hierarchy"]["training_phase"] == "local"
    assert hyper["actor"]["readout"] == "household_start"
    assert hyper["rolling_service_reserve"]
    for field, value in source["tracking"]["action_audit"].items():
        assert value == hyper[field]
    resource = Path(source["simulator"]["dataset_paths"][0]).parent
    assert Path(source["checkpointing"]["checkpoint_local_path"]).is_relative_to(resource)
