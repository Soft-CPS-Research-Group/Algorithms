import numpy as np
import pytest

from algorithms.ti_marl.learning.operating_reward import (
    SMOKE_PROFILE,
    TERM_WEIGHTS,
    operating_reward,
    proposal_exceedance_kwh,
)


def test_signed_community_account_fixed_reference_and_physical_service_terms():
    # Two active houses from a fixed population of 30. The DR revenue is EUR 2.
    # A 3 kWh loss below the EV minimum is distinct from its 1 kWh tolerance band.
    info = {
        "reward_components": {
            "community": {"community_settlement_cost_total": 7.0},
            "per_agent": [{"battery_throughput": 1.0}, {"battery_throughput": 2.0}],
        },
        "thesis_reward_terms": {
            "dr_cost_eur": -2,
            "proposal_exceedance_kwh": proposal_exceedance_kwh(2, [1, 2], [2], 900),
            "ev_deficit_kwh": 3.0,
            "programme_deficit_kwh": 0.5,
            "fixed_deficit_kwh": 0.25,
            "ev_tolerance_kwh": 1.0,
            "ev_excess_kwh": 2.0,
        },
    }
    result = operating_reward(info, reference_sites=30)
    assert result.value == pytest.approx(-(7 - 2 + 60 * 0.75 + 120 * 3.75 + 1 + 0.03 + 0.10) / 30)
    assert result.missing_terms == ()
    assert set(result.terms) == {*TERM_WEIGHTS, "ev_excess_kwh"}


def test_attributed_missing_terms_never_treated_as_zero_or_as_soc_penalties():
    info = {
        "reward_components": {
            "community": {"community_settlement_cost_total": 1.0},
            "per_agent": [
                {"battery_throughput": 2, "service_violation": 0.0, "ev_soc_deficit_sum": 8}
            ],
        }
    }
    with pytest.raises(ValueError, match="proposal_exceedance_kwh"):
        operating_reward(info, reference_sites=30)
    result = operating_reward(info, reference_sites=30, profile=SMOKE_PROFILE)
    assert result.value == pytest.approx(-1.02 / 30)
    assert len(result.missing_terms) == 6
    info["thesis_reward_terms"] = {"ev_deficit_kwh": 5.0}
    assert operating_reward(info, reference_sites=30, profile=SMOKE_PROFILE).value == result.value
    info["thesis_reward_terms"]["energy_cost_eur"] = 2.0
    with pytest.raises(ValueError, match="disagrees"):
        operating_reward(info, reference_sites=30, profile=SMOKE_PROFILE)


def test_rejects_corrupt_or_incomplete_optional_measurement():
    info = {"thesis_reward_terms": {"energy_cost_eur": 1.0, "stationary_throughput_kwh": 0.0}}
    with pytest.raises(ValueError, match="positive"):
        operating_reward(info, reference_sites=0, profile=SMOKE_PROFILE)
    info["thesis_reward_terms"]["ev_deficit_kwh"] = float("nan")
    with pytest.raises(ValueError, match="ev_deficit_kwh"):
        operating_reward(info, reference_sites=30, profile=SMOKE_PROFILE)
    with pytest.raises(ValueError, match="group excess"):
        proposal_exceedance_kwh(0, [0, 0, 0], [-1], 900)


def test_native_request_measures_passive_exceedance_with_unbound_neutral_slots():
    from types import SimpleNamespace

    from algorithms.runtime.action_audit import measure_requested_exceedance

    building = SimpleNamespace(
        name="A",
        electrical_service_enabled=True,
        _electrical_service_limits={"total": {"import_kw": 3.0}},
        deferrable_appliances=[],
        _ops_service=SimpleNamespace(_estimate_non_controllable_base_power=lambda: (4.0, {})),
    )
    env = SimpleNamespace(seconds_per_time_step=900, buildings=[building])
    snapshot = SimpleNamespace(groups_for=lambda site: ())
    assert measure_requested_exceedance(env, snapshot, ("A",), (("unknown",),), [[0]]) == 0.25
    assert measure_requested_exceedance(env, snapshot, ("A",), (("unknown",),), [[1]]) is None


def test_native_request_counts_charging_intent_before_equipment_deadband():
    from types import SimpleNamespace

    from algorithms.runtime.action_audit import measure_requested_exceedance

    building = SimpleNamespace(
        name="A", electrical_service_enabled=True, deferrable_appliances=[],
        _electrical_service_limits={"total": {"import_kw": 3.5}},
        _charger_lookup={"charger_1": SimpleNamespace(max_charging_power=10.0)},
        _charger_phase_map={"charger_1": "L1"},
        _ops_service=SimpleNamespace(
            _estimate_non_controllable_base_power=lambda: (3.0, {"L1": 3.0}),
            _charger_requested_power_kw=lambda charger, action: 0.0,
            _split_power_by_connection=lambda power, phase: {phase: power},
        ),
    )
    group = SimpleNamespace(
        adapter_target_entity_id="A/charger_1", module_id="charger_1",
        group_id="A:charger_1", group_type="ev_session", enabled=True,
    )
    env = SimpleNamespace(seconds_per_time_step=900, buildings=[building])
    snapshot = SimpleNamespace(groups_for=lambda site: (group,))
    assert measure_requested_exceedance(
        env, snapshot, ("A",), (("electric_vehicle_storage_charger_1",),), [[0.1]],
    ) == pytest.approx(0.125)


def test_artificial_calendar_cut_does_not_charge_terminal_storage(monkeypatch):
    from types import SimpleNamespace

    from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

    env = SimpleNamespace(time_step=1, topology_mode="static", buildings=[], seconds_per_time_step=900)
    feedback = SoftCPSRewardFeedback(measure_terminal_stock=True)
    monkeypatch.setattr(feedback, "_terminal_stock_deficit", lambda *_: 4.0)
    key = "stationary_terminal_deficit_kwh"
    continuing = feedback.transition_info(env, 0, {"algorithms_calendar_truncation": True})
    terminal = feedback.transition_info(env, 0, {})
    assert continuing["thesis_reward_terms"][key] == 0.0
    assert terminal["thesis_reward_terms"][key] == 4.0


@pytest.mark.parametrize("countdown, last_state, deficits, tolerance", [
    ([3, 2, 1, 0], 3, [3.5, 1.0, 1.0], 0.5),
    ([-1] * 4, 3, [0.0, 0.0, 5.5], 0.5),
    ([-1] * 4, 1, [0.0, 0.0, 0.0], 0.0),
    ([3, -1, -1, -1], 3, [3.5, 0.0, 2.0], 0.5),
])
def test_measured_ev_shortfall_is_counted_once_through_departure(countdown, last_state, deficits, tolerance):
    from types import SimpleNamespace

    from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

    ns = SimpleNamespace
    schedule = ns(
        electric_vehicle_charger_state=[1, 1, 1, last_state],
        electric_vehicle_session_id=["s"] * 4,
        electric_vehicle_id=["ev"] * 4,
        electric_vehicle_required_soc_departure=[0.8] * 4,
        electric_vehicle_departure_time=countdown,
    )
    ev = ns(battery=ns(capacity=10, soc=[0.2, 0.2, 0.2]))
    charger = ns(
        charger_id="c",
        past_connected_evs=[ev] * 3,
        charger_simulation=schedule,
        max_charging_power=4,
    )
    audit = ns(
        _normal_ev_id=str, _normalize_soc_target=float, _ev_departure_service_tolerance=lambda: 0.05
    )
    env = ns(
        topology_mode="static",
        seconds_per_time_step=900,
        _kpi_service=audit,
        buildings=[ns(name="A", electric_vehicle_chargers=[charger], deferrable_appliances=[])],
    )
    ledger = SoftCPSRewardFeedback()
    outcomes = []
    for step in range(3):
        env.time_step = step + 1
        actual = ledger(env, step)
        assert ledger(env, step) == actual  # repeated feedback reads are idempotent
        outcomes.append(actual)
    assert [row["ev_deficit_kwh"] for row in outcomes] == pytest.approx(deficits)
    assert [row["ev_tolerance_kwh"] for row in outcomes] == pytest.approx([0.0, 0.0, tolerance])
    assert outcomes[0]["programme_deficit_kwh"] == 0
    assert "fixed_deficit_kwh" not in outcomes[0]
    assert "dr_cost_eur" not in outcomes[0]


def test_native_evidence_is_preserved_and_conflicts_are_visible():
    from algorithms.ti_marl.runtime.reward_feedback import merge_reward_evidence

    reported = {"dr_cost_eur": -2.0, "ev_deficit_kwh": 1.5}
    measured = {"dr_cost_eur": -2.0, "fixed_deficit_kwh": 0.0}
    assert merge_reward_evidence(reported, measured) == {
        "dr_cost_eur": -2.0,
        "ev_deficit_kwh": 1.5,
        "fixed_deficit_kwh": 0.0,
    }
    with pytest.raises(ValueError, match="dr_cost_eur"):
        merge_reward_evidence(reported, {"dr_cost_eur": 2.0})


@pytest.mark.parametrize("session_id", ["s", None])
@pytest.mark.parametrize("handover", [
    "none", "same_after_gap", "different_after_gap", "same_immediate",
    "vacant_source", "different_target",
])
def test_removed_charger_defers_ev_shortfall_until_due(session_id, handover):
    from types import SimpleNamespace as Record

    from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

    schedule = Record(
        electric_vehicle_charger_state=[1, 1, 1, 3, 0],
        electric_vehicle_session_id=[session_id] * 3 + [None, None],
        electric_vehicle_id=["ev", "ev", "ev", None, None],
        electric_vehicle_required_soc_departure=[0.8] * 5,
        electric_vehicle_departure_time=[3, 2, 1, 0, 0],
    )
    vehicle = Record(name="ev", battery=Record(
        capacity=40.0, nominal_power=40.0, soc=[0.5, 0.5, 0.8], gross_energy_charge=[0.0] * 3,
        round_trip_efficiency=1.0,
    ))
    original = Record(
        charger_id="original", charger_simulation=schedule, past_connected_evs=[vehicle],
        connected_electric_vehicle=vehicle,
    )
    next_schedule = Record(**vars(schedule))
    if handover == "vacant_source":
        original.charger_simulation = Record(**vars(schedule))
        original.charger_simulation.electric_vehicle_charger_state = [1, 0, 0, 0, 0]
    if handover == "different_target":
        next_schedule.electric_vehicle_session_id = [None, None, "t" if session_id else None, None, None]
        next_schedule.electric_vehicle_required_soc_departure = [0.55] * 5
    if handover == "different_after_gap":
        next_schedule.electric_vehicle_session_id = [None, None, "t" if session_id else None, "t" if session_id else None, None]
        next_schedule.electric_vehicle_charger_state = [0, 0, 1, 1, 0]
        next_schedule.electric_vehicle_id = [None, None, "ev", "ev", None]
        next_schedule.electric_vehicle_departure_time = [0, 0, 2, 1, 0]
    receives_immediately = handover == "same_immediate"
    vehicle.battery.soc.append(0.8)
    vehicle.battery.gross_energy_charge.append(0.0)
    successor = Record(
        charger_id="successor", charger_simulation=next_schedule,
        past_connected_evs=[None, vehicle if receives_immediately else None, vehicle, vehicle],
        connected_electric_vehicle=vehicle,
    )
    ports = [
        {"original": original},
        {"successor": successor} if receives_immediately else {},
        {"successor": successor} if handover != "none" else {},
        {"successor": successor} if handover == "different_after_gap" else {},
        {},
    ]
    topology = Record(
        active_member_ids_at=lambda step: ("A",),
        active_chargers_at=lambda step, site: ports[step],
        active_ev_ids_at=lambda step: ("ev",),
        active_storage_at=lambda step, site: None,
        active_deferrable_appliances_at=lambda step, site: {},
        member_pool={"A": Record(name="A")},
    )
    env = Record(
        topology_mode="dynamic", seconds_per_time_step=900, _topology_service=topology,
        _community_market_settlement_history=[[{"settled_cost_eur": 0.0}]] * 4,
        _demand_response_service=Record(enabled=False),
        _kpi_service=Record(
            _normal_ev_id=str, _normalize_soc_target=float,
            _ev_departure_service_tolerance=lambda: 0.05,
            _service_energy=lambda *_: (np.zeros((1, 4)), np.zeros((1, 4))),
        ),
    )
    feedback = SoftCPSRewardFeedback(measure_ev_excess=True)
    evidence = []
    for step in range(4):
        env.time_step = step + 1
        info = {"thesis_reward_terms": {"proposal_exceedance_kwh": 0.0}}
        measured = feedback.transition_info(env, step, info)
        assert feedback.transition_info(env, step, info) == measured
        result = operating_reward(measured, reference_sites=1)
        assert result.missing_terms == ()
        evidence.append(measured["thesis_reward_terms"])
    protected, tolerance = (
        (10.0, 2.0) if handover in {"none", "different_after_gap", "different_target"} else (0.0, 0.0)
    )
    assert [row["ev_deficit_kwh"] for row in evidence] == pytest.approx([0.0, 0.0, protected, 0.0])
    assert [row["ev_tolerance_kwh"] for row in evidence] == pytest.approx([0.0, 0.0, tolerance, 0.0])
    assert [row["ev_excess_kwh"] for row in evidence] == [0.0] * 4


@pytest.mark.parametrize("topology_mode", ["static", "dynamic"])
@pytest.mark.parametrize("session_id", ["session", None])
@pytest.mark.parametrize("outcome", ["served", "shortfall", "new_session"])
def test_ev_service_follows_the_vehicle_across_installed_ports(topology_mode, session_id, outcome):
    from types import SimpleNamespace as Record

    from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

    final_soc = {"served": 0.8, "shortfall": 0.65, "new_session": 0.9}[outcome]
    ev = Record(name="car", battery=Record(capacity=40, nominal_power=40, soc=[0.5, 0.65, final_soc]))

    def port(name, states, target, sid, countdown, power):
        active = [state == 1 for state in states]
        return Record(
            charger_id=name, max_charging_power=power,
            charger_simulation=Record(
                electric_vehicle_charger_state=states,
                electric_vehicle_session_id=[sid if on else None for on in active],
                electric_vehicle_id=["car" if on else None for on in active],
                electric_vehicle_required_soc_departure=[target] * len(states),
                electric_vehicle_departure_time=countdown,
            ),
            past_connected_evs=[ev if on else None for on in active],
        )

    source = port("A", [1, 0, 0, 0], 0.8, session_id, [3, 0, 0, 0], 4)
    new_session = outcome == "new_session"
    # Without a session ID a different target identifies a different service.
    successor_id = "another" if session_id and new_session else session_id
    target = 0.9 if new_session and session_id is None else 0.8
    successor = port("B", [0, 1, 1, 0], target, successor_id, [0, 2, 1, 0], 40)
    ports = [source, successor]
    if topology_mode == "dynamic":
        # Cloned schedules can advertise the same connected car on an empty
        # physical port. This also applies to legacy calendars without IDs.
        clone = Record(**{**vars(source), "charger_id": "clone", "past_connected_evs": [None] * 4})
        ports.append(clone)
    site = Record(name="site", electric_vehicle_chargers=ports, deferrable_appliances=[])
    env = Record(
        topology_mode=topology_mode, seconds_per_time_step=900, buildings=[site],
        _topology_service=Record(
            member_pool={"site": site}, active_member_ids_at=lambda _: ["site"],
            active_ev_ids_at=lambda _: ["car"],
            active_chargers_at=lambda *_: {port.charger_id: port for port in ports},
            active_deferrable_appliances_at=lambda *_: {}, active_storage_at=lambda *_: None,
        ),
        _kpi_service=Record(
            _normal_ev_id=str, _normalize_soc_target=float, _ev_departure_service_tolerance=lambda: 0.05,
        ),
    )
    feedback = SoftCPSRewardFeedback()
    rows = []
    for step in range(3):
        env.time_step = step + 1
        for port in ports:
            port.connected_electric_vehicle = port.past_connected_evs[step + 1]
        rows.append(feedback(env, step))
        assert feedback(env, step) == rows[-1]
    expected_deficit = {"served": [0, 0, 0], "shortfall": [0, 0, 4], "new_session": [10, 0, 0]}
    expected_band = {"served": [0, 0, 0], "shortfall": [0, 0, 2], "new_session": [2, 0, 0]}
    assert [row["ev_deficit_kwh"] for row in rows] == pytest.approx(expected_deficit[outcome])
    assert [row["ev_tolerance_kwh"] for row in rows] == pytest.approx(expected_band[outcome])


def test_reward_uses_the_reconciled_request_or_the_wrapper_audit(monkeypatch):
    from types import SimpleNamespace

    from algorithms.ti_marl.operational import OperatingControl
    from algorithms.ti_marl.runtime import reservation_metrics

    ns = SimpleNamespace
    calls = []

    def measure(current, bundle, **kwargs):
        calls.append((bundle.agent_id, bundle.kwh))
        return bundle.kwh

    monkeypatch.setattr(reservation_metrics, "prelimit_exceedance_kwh", measure)
    terms = dict.fromkeys(TERM_WEIGHTS, 0.0)
    terms["ev_excess_kwh"] = 0.0
    del terms["proposal_exceedance_kwh"]
    pending = {
        "raw_bundles": [ns(agent_id="A", kwh=5), ns(agent_id="B", kwh=None)],
        # Reverse the ordering to check the site binding.
        "final_bundles": [ns(agent_id="B", kwh=2), ns(agent_id="A", kwh=0)],
        "prefix_traces": {
            "A": ns(supervised=False, unresolved=False),
            "B": ns(supervised=True, unresolved=False),
        },
        "reservations": {"B": {"verified": True}},
    }
    agent = ns(
        reward_profile="thesis_common_reward_v1",
        reward_penalties=None,
        realised_reward=None,
        _transition_info={"thesis_reward_terms": terms},
        _pending=pending,
        forecasts=ns(step_seconds=15),
        reference_sites=2,
        _latest_diagnostics={},
        compiler=ns(interface_registry=ns(for_agent=lambda _: ns(constraints={}))),
    )
    assert OperatingControl._real_reward(agent, None, []) == pytest.approx(-60)
    assert calls == [("B", 2), ("A", 0)]
    agent.realised_reward = None
    calls.clear()
    terms["proposal_exceedance_kwh"] = 1
    assert OperatingControl._real_reward(agent, None, []) == pytest.approx(-30)
    assert calls == []
    agent.realised_reward = None
    pending["reservations"]["B"]["verified"] = False
    with pytest.raises(ValueError, match="Unverified"):
        OperatingControl._real_reward(agent, None, [])


def test_programme_energy_is_charged_once_at_irreversibility_even_before_deadline():
    from types import SimpleNamespace

    from citylearn.internal.deferrable_service_audit import ServiceLedger

    from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

    class Appliance:
        pass

    programme = Appliance()
    cycle = dict(
        cycle_id="wash",
        earliest_start_time_step=0,
        latest_start_time_step=1,
        duration_steps=2,
        deadline_time_step=3,
        total_energy_kwh=3.0,
        load_profile=[1.0, 2.0],
    )
    programme.deferrable_appliance_simulation = SimpleNamespace(flexibility_schedule=[cycle])
    env = SimpleNamespace(
        buildings=[SimpleNamespace(deferrable_appliances=[programme])], topology_mode="static"
    )
    for started, expected in [(False, [0, 3, 0, 0]), (True, [0, 0, 1, 0])]:
        ledger = programme._service_ledger = ServiceLedger(0, 5)
        feedback = SoftCPSRewardFeedback()
        values = []
        for step in range(4):
            if started and step == 1:
                ledger.start(cycle, step)
            ledger.record(step, float(started and step in (1, 2)))
            values.append(feedback._programme_deficit(env))
        assert values == expected


def test_dr_revenue_is_signed_and_missing_active_settlement_is_unknown():
    from types import SimpleNamespace

    from algorithms.ti_marl.runtime.reward_feedback import SoftCPSRewardFeedback

    ns = SimpleNamespace
    dr = ns(
        enabled=True,
        _settlement_by_time_step={},
        requests=[ns(start_time_step=101, end_time_step=101)],
    )
    env = ns(
        topology_mode="dynamic",
        _demand_response_service=dr,
        episode_tracker=ns(episode_start_time_step=100),
    )
    feedback = SoftCPSRewardFeedback()
    env.time_step = 1
    assert feedback(env, 0) == {"dr_cost_eur": 0.0}
    env.time_step = 2
    assert "dr_cost_eur" not in feedback(env, 1)
    dr._settlement_by_time_step[1] = {
        "baseline_valid": True,
        "penalty_eur": 1.0,
        "revenue_eur": 3.0,
    }
    feedback = SoftCPSRewardFeedback()
    env.time_step = 1
    feedback(env, 0)
    env.time_step = 2
    assert feedback(env, 1) == {"dr_cost_eur": -2.0}


def test_service_penalties_can_be_selected_without_changing_physical_costs():
    from algorithms.configuration.agents import TIMARLRewardPenalties

    ledger = dict.fromkeys(TERM_WEIGHTS, 0.0)
    ledger.update(energy_cost_eur=4.0, ev_tolerance_kwh=2.0)
    selected = TIMARLRewardPenalties(ev_tolerance_kwh=3.0)
    result = operating_reward(
        {"thesis_reward_terms": ledger}, reference_sites=2, penalties=selected
    )
    assert result.value == -5.0
    assert result.terms["energy_cost_eur"] == 4.0
    with pytest.raises(ValueError):
        TIMARLRewardPenalties(ev_deficit_kwh=-1)
