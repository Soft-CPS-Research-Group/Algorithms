"""TI-MARL §6.6, including a physically checked prefix of the running example."""

from dataclasses import replace

import pytest

from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_inputs import (
    Battery,
    Equipment,
    PowerLimit,
    PowerMode,
    SiteInputs,
)

IDLE = PowerMode("IDLE", 0, 0.0, 0.0, 0.0)
CHARGE = PowerMode("CHARGE_EV", 1, 1.4, 7.0, 7.0)
START = PowerMode("START", 0, 0.0, 0.0, 0.0)


def example():
    a = Equipment("A", (IDLE, CHARGE), Battery(60.0, 30.0), 900.0, 31.5)
    b = Equipment("B", (IDLE, CHARGE), Battery(50.0, 20.0), 3600.0, 22.0)
    w = Equipment("W", (IDLE, START), deadline_seconds=7200.0, programme_kw=(2.0,) * 4)
    site = PowerLimit("site", {"A": 1.0, "B": 1.0, "W": 1.0}, "import", 10.0, constant=True)
    cc = PowerLimit("CC", {"A": 1.0, "B": 1.0}, "import", 9.0, constant=True)
    return SiteInputs((a, b, w), (site, cc))


def test_two_chargers_and_washer_running_example():
    site = SiteReservation(example())
    assert site.admissible_modes("A") == ("CHARGE_EV",)
    site.select_mode("A", "CHARGE_EV")
    assert set(site.admissible_modes("B")) == {"IDLE", "CHARGE_EV"}
    site.select_mode("B", "CHARGE_EV")
    site.select_mode("W", "START")
    assert tuple(x * 7.0 for x in site.fraction_bounds("A")) == pytest.approx((6.0, 6.6))
    site.select_fraction("A", 6.4 / 7.0)
    assert tuple(x * 7.0 for x in site.fraction_bounds("B")) == pytest.approx((1.4, 1.6))
    site.select_fraction("B", 1.5 / 7.0)
    site.select_fraction("W", 1.0)
    assert site.diagnostics["verified"]


def test_shared_phase_count_never_excludes_a_feasible_schedule():
    from itertools import product

    from algorithms.ti_marl.runtime.reservation import _shared_charge_excluded

    # Enumerate asymmetric minimum charges, outages, idle and shared slots.
    for capacities in product((0, 2, 4), repeat=3):
        slots = [
            [(a, b) for a in range(cap + 1) for b in range(cap - a + 1) if b != 1]
            for cap in capacities
        ]
        for schedule in product(*slots):
            a, b = map(sum, zip(*schedule))
            assert not _shared_charge_excluded(capacities, 1, 2, a, b)


def test_shared_phase_can_rule_out_early_completion_without_losing_any_power(monkeypatch):
    # The first five slots offer 3.75 kWh at the connectors. A needs
    # 2.75 kWh, leaving exactly 1 kWh for B before the last 0.75 kWh slot.
    # Two shared slots give B at most 0.81 kWh. One solo plus one shared
    # costs A at least 1.095 kWh, and three active slots need 1.035 kWh.
    # Both EVs can still finish in six slots.
    charge = replace(CHARGE, min_kw=1.38, rating_kw=3.68, current_max_kw=3.68)
    a = Equipment("A", (IDLE, charge), Battery(60, 10, 0.9), 5400, 10 + 11 * 0.25 * 0.9)
    b = Equipment("B", (IDLE, charge), Battery(60, 10, 0.8), 5400, 10 + 7 * 0.25 * 0.8)
    phase = PowerLimit("L2", {"A": 1.0, "B": 1.0}, "import", 3, constant=True, scope="phase")
    inputs = SiteInputs((a, b), (phase,))
    site = SiteReservation(inputs)
    assert site.protected == pytest.approx({"A": 1, "B": 1})
    excluded = site._shared_ev_bound("A")
    assert excluded(5)
    assert not excluded(6)

    def construct(domain):
        for key in ("A", "B"):
            domain.select_mode(key, "CHARGE_EV")
        return domain.early, domain.calendar, domain.fraction_bounds("A")

    early, calendar, bounds = construct(site)
    monkeypatch.setattr(SiteReservation, "_shared_ev_bound", lambda self, key: None)
    reference = SiteReservation(inputs)
    expected, choices, interval = construct(reference)
    assert site.model.solves < reference.model.solves
    assert early == expected and early["A"] == 5400
    assert calendar == choices
    assert bounds == pytest.approx(interval)


def test_shared_phase_count_leaves_nonstandard_ports_and_intervals_to_solver():
    a, b, _ = example().equipment
    phase = PowerLimit("L2", {"A": 1.0, "B": 1.0}, "import", 6, constant=True, scope="phase")
    for first, second, limit in (
        (a, replace(b, deadline_seconds=3150), phase),
        (a, b, replace(phase, coefficients={"A": 1.0, "B": 0.5})),
        (a, replace(b, modes=(IDLE, replace(CHARGE, forced_fraction=0.1))), phase),
        (a, replace(b, modes=(IDLE, CHARGE, PowerMode("DISCHARGE_EV", -1, 0, 4, 4))), phase),
        (replace(a, battery=replace(a.battery, hourly_loss=0.01)), b, phase),
    ):
        assert SiteReservation(SiteInputs((first, second), (limit,)))._shared_ev_bound("A") is None


def test_softcps_reservation_uses_the_decision_interval_for_site_and_phase(tmp_path):
    from types import SimpleNamespace

    from algorithms.runtime.simulator import SimulatorAdapter
    from algorithms.ti_marl.contracts.enums import HealthState
    from algorithms.ti_marl.contracts.models import (
        ActionDecision,
        LocalActionBundle,
        LocalConstraint,
    )
    from algorithms.ti_marl.operational import OperatingControl
    from algorithms.ti_marl.runtime.forecasts import ForecastInputs
    from algorithms.ti_marl.runtime.reservation_inputs import read_site_inputs
    from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
    from algorithms.ti_marl.runtime.reservation_solver import (
        ReservationInfeasible,
        ReservationUnavailable,
    )
    from tests.test_ti_marl_prefix import storage_site

    agent, base = storage_site(tmp_path)
    site, = base.agent_ids
    battery = base.groups_for(site)[0]
    template = base.observation_parts[0]
    meters = [
        replace(template, part_id=name, source_entity_id=site, sensor_id="self", sensor_type="building_meter",
                observation_id=name, values=(value,))
        for name, value in (("net_power_kw", 2.0), ("charging_phase_L1_power_kw", 2.0), ("non_shiftable_load", 2.0))
    ]
    constraints = tuple(
        LocalConstraint(f"{site}:{name}", site, kind, upper_bound=8.0, nameplate_kw=10.0,
                        member_group_ids=(battery.group_id,))
        for name, kind in (
            ("charging_headroom_kw", "charging_headroom_kw"),
            ("charging_phase_L1_headroom_kw", "charging_phase_headroom_kw"),
        )
    )
    base = replace(base, time_step=1, action_groups=(battery,), constraints=constraints,
                   observation_parts=(*base.observation_parts, *meters))
    payload = {"meta": {"spec_version": "entity_v1", "time_step": 1, "endogenous_time_step": 0}}
    building = SimpleNamespace(
        name=site, electrical_service_enabled=True, time_step=1,
        _ops_service=SimpleNamespace(_estimate_non_controllable_base_power=lambda: (8.0, {"L1": 8.0})),
    )
    wrapper = SimulatorAdapter(SimpleNamespace(buildings=[building], reset=lambda: (payload, {})))
    raw, info = wrapper.reset()
    controller = SimpleNamespace(forecasts=ForecastInputs(900), compiler=agent.compiler, archive=None, reservation_error=None)
    snapshot = OperatingControl._prepare_outlook(controller, base, raw, info)
    inputs = read_site_inputs(snapshot, site, 900, 0.05)
    assert {limit.scope: limit.current_kw for limit in inputs.limits} == {"site": 2.0, "phase": 2.0}
    domain = SiteReservation(inputs)
    with pytest.raises(ReservationInfeasible):
        domain.check_request({battery.group_id: ("CHARGE_STATIONARY", 4.5)})
    domain = SiteReservation(inputs)
    domain.check_request({battery.group_id: ("CHARGE_STATIONARY", 2.0)})
    assert domain.diagnostics["verified"]
    assert snapshot.constraints == constraints
    bundle = LocalActionBundle(site, (ActionDecision(battery.group_id, "CHARGE_STATIONARY", 0.9, 0),))
    declared = {"grid_import": {"max": 10.0}}
    assert prelimit_exceedance_kwh(snapshot, bundle, step_seconds=900, declared=declared) == pytest.approx(0.625)
    stale = replace(snapshot, observation_parts=(*base.observation_parts[:-1], replace(meters[-1], health=HealthState.STALE)))
    wrong_clock = {"meta": {**raw["meta"], "algorithms_decision_background": {
        **raw["meta"]["algorithms_decision_background"], "time_step": 0,
    }}}
    unavailable_frames = [stale, OperatingControl._prepare_outlook(controller, base, wrong_clock, info)]
    for reading in (None, (8.0, None)):
        building._ops_service._estimate_non_controllable_base_power = lambda: reading
        malformed, malformed_info = wrapper.reset()
        unavailable_frames.append(OperatingControl._prepare_outlook(controller, base, malformed, malformed_info))
    for unavailable in unavailable_frames:
        with pytest.raises(ReservationUnavailable, match="missing decision-time passive power"):
            read_site_inputs(unavailable, site, 900, 0.05)
        with_phase = {**declared, "phase_import": {"max": {"L1": 10.0}}}
        assert prelimit_exceedance_kwh(unavailable, bundle, step_seconds=900, declared=with_phase) is None


def test_same_deadline_fairness_is_fixed_before_policy_choice():
    a, b, _ = example().equipment
    b = replace(b, deadline_seconds=900.0, target_kwh=21.5)
    inputs = SiteInputs(
        (a, b), (PowerLimit("site", {"A": 1.0, "B": 1.0}, "import", 6.0, constant=True),)
    )
    site = SiteReservation(inputs)
    assert site.protected == pytest.approx({"A": 0.5, "B": 0.5})
    for key in site.group_order:
        site.select_mode(key, "CHARGE_EV")
    for key in site.group_order:
        assert site.fraction_bounds(key) == pytest.approx((3 / 7.0, 3 / 7.0))
        site.select_fraction(key, 3 / 7.0)


def test_charger_only_service_cannot_rely_on_future_rbc_discharge():
    from algorithms.ti_marl.contracts.models import ActionDecision

    ev = Equipment("EV", (IDLE, CHARGE), Battery(50, 20), 1800, 22)
    discharge = PowerMode("DISCHARGE_STATIONARY", -1, 0, 4, 4)
    battery = Equipment("B", (IDLE, discharge), Battery(10, 5))
    limit = PowerLimit("site", {"EV": 1.0, "B": 1.0}, "import", 4, (4, 0))
    inputs = SiteInputs((ev, battery), (limit,))
    assert SiteReservation(inputs).protected["EV"] == pytest.approx(1.0)
    domain = SiteReservation(inputs, charging_rule_decisions={"B": ActionDecision("B", "IDLE", 0, 0)})
    assert domain.protected["EV"] == pytest.approx(0.5)
    assert all(key != "B" or t == 0 for key, t, _ in domain.controls)


def test_missing_future_headroom_cannot_be_carried_forward():
    a, b, _ = example().equipment
    site = SiteReservation(SiteInputs((b,), (PowerLimit("site", {"B": 1.0}, "import", 7.0),)))
    assert site.protected["B"] == pytest.approx(0.875)
    assert site.admissible_modes("B") == ("CHARGE_EV",)


def test_cannot_start_cycle_with_future_capacity_gap():
    _, _, w = example().equipment
    cap = (10.0, 10.0, 1.0, 10.0, 10.0, 10.0, 10.0, 10.0)
    site = SiteReservation(SiteInputs((w,), (PowerLimit("site", {"W": 1.0}, "import", 10.0, cap),)))
    assert site.protected["W"] == 1.0
    assert site.admissible_modes("W") == ("IDLE",)


def test_small_timestep_preserves_physical_service_window():
    a, _, _ = example().equipment
    for seconds in (15.0, 60.0):
        site = SiteReservation(SiteInputs((a,), ()), step_seconds=seconds)
        assert site.edges == [0.0, seconds, 900.0]
        assert site.admissible_modes("A") == ("IDLE", "CHARGE_EV")


def test_subminute_capacity_uses_civil_quarter_boundary():
    # 10:14:00, followed by a different envelope at 10:15. Treating forecasts
    # as a fresh quarter hour at each local decision would incorrectly allow IDLE.
    car = Equipment("A", (IDLE, CHARGE), Battery(60.0, 30.0), 960.0, 30.0 + 7.0 / 60.0)
    cap = PowerLimit("site", {"A": 1.0}, "import", 7.0, (7.0, 0.0))
    site = SiteReservation(
        SiteInputs((car,), (cap,)), step_seconds=60.0, block_offset_seconds=840.0
    )
    assert site.edges == [0.0, 60.0, 960.0]
    assert site.admissible_modes("A") == ("CHARGE_EV",)
    site.select_mode("A", "CHARGE_EV")
    assert site.fraction_bounds("A") == pytest.approx((1.0, 1.0))


def test_taper_at_high_soc_matches_appendix_and_preserves_connector_minimum():
    # Appendix C, Member_025: 10.488 kW battery terminals, charger eta=.95.
    import math

    mode = PowerMode("CHARGE_EV", 1, 4.14, 11.04, 11.04)
    unit = Equipment(
        "EV",
        (IDLE, mode),
        Battery(50.0, 47.5, 0.95 * math.sqrt(0.96), taper_rating_kw=10.488 / 0.95),
    )
    site = SiteReservation(SiteInputs((unit,), ()))
    assert site.equipment_fraction_bounds("EV", "CHARGE_EV") == pytest.approx(
        (4.14 / 11.04, 6.9 / 11.04)
    )
    site.select_mode("EV", "CHARGE_EV")
    assert site.fraction_bounds("EV") == pytest.approx((4.14 / 11.04, 6.9 / 11.04))


def test_reconciliation_preserves_admissible_proposal_and_minimises_altered_modes():
    from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle

    def bundle(a_mode, a_fraction, b_fraction):
        return LocalActionBundle(
            "site",
            (
                ActionDecision("A", a_mode, a_fraction, int(a_mode != "IDLE")),
                ActionDecision("B", "CHARGE_EV", b_fraction, 1),
                ActionDecision("W", "START", 1.0, 1),
            ),
        )

    site = SiteReservation(example())
    valid = bundle("CHARGE_EV", 6.4 / 7.0, 1.5 / 7.0)
    applied = site.reconcile(valid)
    assert [d.mode for d in applied.decisions] == [d.mode for d in valid.decisions]
    assert [d.fraction for d in applied.decisions] == pytest.approx(
        [d.fraction for d in valid.decisions]
    )
    site = SiteReservation(example())
    changed = site.reconcile(bundle("IDLE", 0.0, 1.5 / 7.0))
    assert [d.mode for d in changed.decisions] == ["CHARGE_EV", "CHARGE_EV", "START"]
    assert site.diagnostics["verified"]


def test_declared_phase_topology_and_shared_circuit_compile(tmp_path):
    import yaml

    from algorithms.ti_marl.compiler import TypedInterfaceCompiler
    from scripts.generate_typed_interfaces import _building_constraints, _phase_routing
    from tests.ti_marl_fixtures import entity_payload, entity_specs, typed_interface_payload

    schema = {
        "buildings": {
            "Building_1": {
                "electrical_service": {
                    "mode": "three_phase",
                    "default_split": "L2",
                    "limits": {
                        "per_phase": {
                            "L1": {"import_kw": 0.0},
                            "L2": {"import_kw": 6.9},
                            "L3": {"import_kw": 0.0},
                        }
                    },
                },
                "chargers": {"c": {"attributes": {"phase_connection": "L3"}}},
            }
        }
    }
    bg = _building_constraints(schema, "Building_1")["background_phase_weights"]
    assert bg == {"L1": 0.0, "L2": 1.0, "L3": 0.0}
    assert _phase_routing(schema, "Building_1", "deferrable_appliance", "w") == bg
    assert _phase_routing(schema, "Building_1", "charger", "c") == {"L1": 0.0, "L2": 0.0, "L3": 1.0}
    assert _phase_routing(schema, "Building_1", "storage") == dict.fromkeys(bg, 1.0 / 3.0)
    payload = typed_interface_payload("Building_1")
    actuator_names = tuple(payload["actuators"])
    payload["constraints"].update(
        background_phase_weights=bg,
        charger_cluster={"members": [actuator_names[0]], "unit": "kW", "max": 4.0},
    )
    (tmp_path / "Building_1.yaml").write_text(yaml.safe_dump(payload))
    compiler = TypedInterfaceCompiler(contract_version="ti_marl_v1", typed_interfaces_dir=tmp_path)
    specs = entity_specs(("Building_1",))
    compiler.attach_entity_specs(specs)
    snap = compiler.compile(entity_payload(("Building_1",)))
    limit = next(c for c in snap.constraints if c.constraint_type == "group_import_limit_kw")
    assert limit.upper_bound == 4.0 and limit.member_group_ids == (
        f"Building_1:{actuator_names[0]}",
    )


def test_measured_exceedance_replaces_previous_signed_setpoint_and_avoids_double_counting():
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import (
        ActionDecision,
        LocalActionBundle,
        LocalConstraint,
    )
    from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh

    site = "house"
    key = site + ":battery"

    def reading(sensor, name, value):
        return SimpleNamespace(sensor_id=sensor, observation_id=name, values=(value,), valid=True)

    parts = [
        reading("self", "net_power_kw", 6.0),
        reading("self", "charging_phase_L1_power_kw", 6.0),
        reading("battery", "last_applied_power_kw", -2.0),
    ]
    group = SimpleNamespace(
        group_id=key,
        module_id="battery",
        group_type="stationary_storage",
        max_charge_power_kw=4.0,
        max_discharge_power_kw=4.0,
        ports=(SimpleNamespace(mode="CHARGE_STATIONARY", upper_bound=1.0),),
    )
    lim = LocalConstraint(
        site + ":charging_phase_L1_headroom_kw",
        site,
        "charging_phase_headroom_kw",
        upper_bound=4.0,
        member_group_ids=(key,),
        member_group_coefficients=((key, 1.0),),
    )
    snap = SimpleNamespace(
        groups_for=lambda _: (group,), parts_for=lambda _: parts, constraints=(lim,)
    )
    proposal = LocalActionBundle(site, (ActionDecision(key, "CHARGE_STATIONARY", 1.0, 1),))
    declared = {"grid_import": {"max": 10.0}, "phase_import": {"max": {"L1": 10.0}}}
    # New meter = 6 - (-2) + 4 = 12. Both the site and its phase exceed
    # by 2 kW; count the same event once, over 15 min.
    assert prelimit_exceedance_kwh(
        snap, proposal, step_seconds=900, declared=declared
    ) == pytest.approx(0.5)
    parts.pop()
    assert prelimit_exceedance_kwh(snap, proposal, step_seconds=900, declared=declared) is None


def test_oracle_and_reservation_share_the_native_thread_pool():
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint

    from algorithms.oracles.perfect_foresight_milp import _milp_primal_only

    def oracle():
        return _milp_primal_only(
            c=np.array([1.0]),
            integrality=np.array([1]),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint([[1.0]], 1.0, 1.0),
            options={"threads": 2},
        )

    def modes():
        return SiteReservation(example()).admissible_modes("A")

    assert oracle().status == 0
    # A worker's single-threaded reservation must not make the caller
    # forget that its own HiGHS scheduler still uses two threads.
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(modes).result() == ("CHARGE_EV",)
    assert modes() == ("CHARGE_EV",)
    assert oracle().status == 0


def test_continuous_completion_tiebreak_is_released_after_fixing_modes():
    _, b, _ = example().equipment
    site = SiteReservation(SiteInputs((b,), ()))
    physical_bounds = tuple(site.model.bounds)
    site.select_mode("B", "CHARGE_EV")
    first = site.edges.index(site.diagnostics["earliest_completion_seconds"]["B"])
    col = site.energy["B", first]
    assert site.model.bounds[col] == physical_bounds[col]
    assert site.model.bounds[col][0] < b.target_kwh
    assert site.diagnostics["protected_fractions"]["B"] == pytest.approx(1.0)


def test_disconnected_charger_replaces_previous_charge_on_its_declared_phase():
    from types import SimpleNamespace

    from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle
    from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh

    def reading(sensor, name, value):
        return SimpleNamespace(sensor_id=sensor, observation_id=name, values=(value,), valid=True)

    key = "Member_003:charger_1"
    # No valid live charger routing after the EV leaves. The previously
    # measured charge is on L3 and must be removed once from that phase.
    group = SimpleNamespace(
        group_id=key,
        module_id="charger_1",
        group_type="charger",
        phase_weights=(("L3", 1.0),),
        ports=(SimpleNamespace(mode="IDLE", upper_bound=1.0),),
    )
    parts = [
        reading("self", "net_power_kw", 8.0),
        reading("self", "charging_phase_L1_power_kw", 0.0),
        reading("self", "charging_phase_L3_power_kw", 8.0),
        reading("charger_1", "last_applied_power_kw", 4.75),
    ]
    snapshot = SimpleNamespace(
        groups_for=lambda _: (group,), parts_for=lambda _: parts, constraints=()
    )
    raw = LocalActionBundle("Member_003", (ActionDecision(key, "IDLE", 0.0, 0),))
    limits = {"grid_import": {"max": 20.0}, "phase_import": {"max": {"L1": 0.0, "L3": 3.0}}}
    assert prelimit_exceedance_kwh(
        snapshot, raw, step_seconds=900, declared=limits
    ) == pytest.approx(0.25 * 0.25)
    group.phase_weights = ()
    assert prelimit_exceedance_kwh(snapshot, raw, step_seconds=900, declared=limits) is None


def test_long_deadline_stays_in_ledger_and_subinterval_deadline_does_not_borrow_capacity():
    a, b, _ = example().equipment
    site = SiteReservation(
        SiteInputs((replace(a, deadline_seconds=172800.0), replace(b, deadline_seconds=30.0)), ()),
        step_seconds=60.0,
    )
    assert site.diagnostics["requested_service"] == {"A": 1.5, "B": 2.0}
    assert site.diagnostics["service_status"] == {
        "A": "beyond_reservation_horizon",
        "B": "deadline_before_next_command",
    }
    assert site.protected == {"B": 0.0}
    site.select_mode("A", "IDLE")
    assert site.admissible_modes("B") == ("IDLE",)


def test_held_setpoint_cannot_cross_quarter_hour_above_the_next_limit():
    car = replace(example().equipment[0], deadline_seconds=1800.0, target_kwh=30.01)
    cap = PowerLimit("site", {"A": 1.0}, "import", 7.0, (7.0, 0.0, 7.0))
    site = SiteReservation(
        SiteInputs((car,), (cap,)), step_seconds=60.0, block_offset_seconds=870.0
    )
    assert site.admissible_modes("A") == ("IDLE",)


def test_expired_budget_keeps_only_the_independently_checked_supervised_command():
    from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable

    site = SiteReservation(example())
    site.model.finish = 0.0
    with pytest.raises(ReservationUnavailable, match="time budget expired"):
        site.admissible_modes("A")
    bundle = site.verified_fallback("house")
    assert (
        len(bundle.decisions) == 3
        and bundle.interventions[0]["reason"] == "reservation_supervised_fallback"
    )
    site._initial_witness[0] = 1e8
    with pytest.raises(ReservationUnavailable, match="no longer verifies"):
        site.verified_fallback("house")


def test_lost_command_reserves_the_full_device_rating_until_stop_is_confirmed():
    _, b, washer = example().equipment
    lost = Equipment("A", (IDLE,), unconfirmed_import_kw=7.0)
    inputs = SiteInputs((lost, b, washer), example().limits)
    site = SiteReservation(inputs)
    site.select_mode("A", "IDLE")
    site.select_mode("B", "CHARGE_EV")
    assert site.remaining_margin_kw("B") == (3.0, 2.0)
    assert site.admissible_modes("W") == ("IDLE",)
    site.select_mode("W", "IDLE")
    # B needs 2 kWh in the remaining four quarters. The reserved
    # circuit allows exactly 2 kW throughout when A may still be active.
    assert tuple(v * 7.0 for v in site.fraction_bounds("B")) == pytest.approx((2.0, 2.0))
    recovered = SiteReservation(
        replace(inputs, equipment=(replace(lost, unconfirmed_import_kw=0.0), b, washer))
    )
    recovered.select_mode("A", "IDLE")
    recovered.select_mode("B", "CHARGE_EV")
    assert "START" in recovered.admissible_modes("W")


def test_unconfirmed_output_metadata_survives_checkpoint_and_requires_fresh_zero(tmp_path):
    from tests.test_ti_marl_compiler import compiler
    from tests.ti_marl_fixtures import entity_payload, stuck_sensor_status

    tic = compiler(tmp_path)
    status = stuck_sensor_status(duration=1, age=1)
    status["actuator_channels"] = [
        {
            "event_id": "loss",
            "event_ids": ["loss"],
            "target_type": "storage",
            "target_id": "Building_1/electrical_storage",
            "target_feature": "both",
            "availability": "UNAVAILABLE",
            "quality": "INVALID",
            "fault_mode": "dropout",
        }
    ]
    snapshot = tic.compile(entity_payload(runtime_status=status))
    battery = next(
        group for group in snapshot.action_groups if group.group_id == "Building_1:battery_1"
    )
    assert battery.output_unconfirmed
    state = tic.checkpoint_state()
    tic.reset_runtime_state()
    assert not tic.checkpoint_state()["unconfirmed_outputs"]
    tic.load_checkpoint_state(state)
    # This older fixture provides no timestamped last-applied-power feedback.
    # Disappearance of the injected fault alone cannot release its capacity.
    later = tic.compile(entity_payload(time_step=2))
    battery = next(
        group for group in later.action_groups if group.group_id == "Building_1:battery_1"
    )
    assert battery.output_unconfirmed


@pytest.mark.parametrize(
    "margin,expected_modes", [(0.0, ("IDLE", "CHARGE_EV")), (900.0, ("CHARGE_EV",))]
)
def test_optional_departure_margin_protects_loss_of_last_charging_interval(margin, expected_modes):
    car = replace(example().equipment[0], deadline_seconds=1800.0, target_kwh=31.0)
    site = SiteReservation(SiteInputs((car,), ()), departure_margin_seconds=margin)
    assert site.admissible_modes("A") == expected_modes
    assert site.protected["A"] == 1.0
    if margin:
        assert site.diagnostics["ev_early_reserve"]["A"]["protected_kwh"] == pytest.approx(31.0)
        site.select_mode("A", "CHARGE_EV")
        assert site.fraction_bounds("A")[0] * 7 == pytest.approx(4.0)


def test_unachievable_early_target_keeps_full_service_on_real_deadline():
    car = replace(example().equipment[0], deadline_seconds=1800.0, target_kwh=32.0)
    site = SiteReservation(SiteInputs((car,), ()), departure_margin_seconds=900.0)
    assert site.protected["A"] == 1.0
    record = site.diagnostics["ev_early_reserve"]["A"]
    assert record["shortfall_at_margin_kwh"] == pytest.approx(0.25)
    assert record["protected_kwh"] == pytest.approx(31.75)
    site.select_mode("A", "CHARGE_EV")
    assert site.fraction_bounds("A") == pytest.approx((1.0, 1.0))


def test_early_buffer_never_preempts_another_real_deadline():
    a, b, _ = example().equipment
    a = replace(a, target_kwh=31.75)
    b = replace(b, target_kwh=21.75, deadline_seconds=1800.0)
    site = SiteReservation(
        SiteInputs(
            (a, b), (PowerLimit("site", {"A": 1.0, "B": 1.0}, "import", 7.0, constant=True),)
        ),
        departure_margin_seconds=900.0,
    )
    assert site.protected == {"A": 1.0, "B": 1.0}
    assert site.early_reserve["B"]["shortfall_at_margin_kwh"] == pytest.approx(1.75)
    site.select_mode("A", "CHARGE_EV")
    assert site.admissible_modes("B") == ("IDLE",)


def test_another_native_solve_cannot_block_site_beyond_its_deadline():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from algorithms.ti_marl.runtime.reservation_solver import LinearModel, ReservationUnavailable
    from algorithms.utils.highs_scheduler import highs_scheduler

    # Occupy the common scheduler and keep it until after the assertion. A
    # blocking lock here would wait for the external oracle rather than falling back.
    entered, finish = Event(), Event()

    def other_solve():
        with highs_scheduler(None, 2):
            entered.set()
            assert finish.wait(timeout=2.0)

    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(other_solve)
        try:
            assert entered.wait(timeout=1.0)
            model = LinearModel(0.05)
            model.var()
            with pytest.raises(ReservationUnavailable, match="time budget expired"):
                model.solve()
            assert not job.done()
        finally:
            finish.set()


def test_retry_contradictory_infeasibility_requires_a_verified_witness(monkeypatch):
    import highspy

    from algorithms.ti_marl.runtime.reservation_solver import LinearModel, ReservationInfeasible

    model = LinearModel(5.0)
    col = model.var()
    previous = model.solve({col: -1.0})
    assert previous[col] == pytest.approx(1.0)
    actual_status = highspy.Highs.getModelStatus
    statuses = []

    def spurious_infeasibility(solver):
        statuses.append(solver.getOptionValue("presolve")[1])
        if len(statuses) == 1:
            return highspy.HighsModelStatus.kInfeasible
        return actual_status(solver)

    monkeypatch.setattr(highspy.Highs, "getModelStatus", spurious_infeasibility)
    optimum = model.solve({col: 1.0}, known_feasible=previous)
    assert optimum[col] == pytest.approx(0.0)
    assert statuses == ["choose", "off"]
    assert model.solver.getOptionValue("presolve")[1] == "choose"

    model.bound(col, 0.0, 0.0)
    statuses.clear()
    with pytest.raises(ReservationInfeasible):
        model.solve(known_feasible=previous)
    assert statuses == ["choose"]


def test_forecast_export_alert_keeps_measured_limits_and_complete_programmes():
    washer = Equipment("W", (IDLE, START), deadline_seconds=3600.0, programme_kw=(1.0,) * 3)
    export = PowerLimit("site", {"W": 1.0}, "export", 4.0, (4.0, 4.0, -3.0, 4.0), scope="site")
    data = SiteInputs((washer,), (export,))
    site = SiteReservation.plan(data)
    assert site.diagnostics["forecast_export_alert"] == {"at_seconds": 1800.0, "limit": "site"}
    assert site.diagnostics["verified"]
    assert site.edges[-1] == 1800
    assert site.admissible_modes("W") == ("IDLE",)
    from algorithms.ti_marl.runtime.reservation_solver import ReservationInfeasible

    # A present violation cannot be hidden by a forecast alert.
    with pytest.raises(ReservationInfeasible):
        SiteReservation.plan(replace(data, limits=(replace(export, current_kw=-3.0),)))
    # A held, irreversible action cannot be cut short for certification.
    with pytest.raises(ReservationInfeasible):
        SiteReservation.plan(replace(data, equipment=(replace(washer, running=True),)))


def test_available_absorption_preserves_the_full_export_witness():
    car = Equipment("A", (IDLE, CHARGE), Battery(60, 10), deadline_seconds=1800, target_kwh=11)
    export = PowerLimit("phase", {"A": 1.0}, "export", 1, (1, -3), scope="phase")
    site = SiteReservation.plan(SiteInputs((car,), (export,)))
    assert site.diagnostics["forecast_export_alert"] is None
    assert site.edges[-1] == 1800
    assert site.diagnostics["verified"]


def test_full_horizon_certification_does_not_drop_future_service():
    from algorithms.ti_marl.runtime.reservation_solver import ReservationInfeasible

    car = Equipment("A", (IDLE, CHARGE), Battery(60, 10), deadline_seconds=3600, target_kwh=11)
    export = PowerLimit("phase", {}, "export", 1, (1, -3, -3, -3), scope="phase")
    data = SiteInputs((car,), (export,))
    with pytest.raises(ReservationInfeasible, match="Unavoidable forecast export"):
        SiteReservation.plan(data, allow_partial_forecast_horizon=False)


def test_softcps_programme_uses_last_occupied_slot_and_separate_last_start():
    from types import SimpleNamespace

    from algorithms.ti_marl.runtime.reservation_inputs import _profiles

    group = SimpleNamespace(
        group_id="W",
        group_type="deferrable",
        reservation_profile={},
        ports=[],
        max_charge_power_kw=0,
        max_discharge_power_kw=0,
        output_unconfirmed=False,
    )
    values = dict(
        pending=1,
        running=0,
        cycle_duration_steps=4,
        cycle_peak_power_kw=1,
        hours_until_deadline=0.75,
        hours_until_latest_start=0,
    )
    for deadline in (0.75, 4.0):
        unit = _profiles(group, dict(values, hours_until_deadline=deadline), 900, 0.05, [])
        assert unit.deadline_seconds == 3600
        site = SiteReservation(SiteInputs((replace(unit, modes=(IDLE, START)),), ()))
        assert site.admissible_modes("W") == ("START",)


def test_programme_peak_is_not_guaranteed_absorption_of_forecast_solar():
    washer = Equipment("W", (IDLE, START), deadline_seconds=1800, programme_kw=(1, 4))
    cap = PowerLimit("phase", {"W": 1.0}, "export", 3, (3, -3), scope="phase")
    assert SiteReservation.plan(SiteInputs((washer,), (cap,))).admissible_modes("W") == ("START",)
    unknown_shape = replace(washer, programme_min_kw=(1, 0))
    domain = SiteReservation.plan(SiteInputs((unknown_shape,), (cap,)))
    assert domain.diagnostics["forecast_export_alert"]["at_seconds"] == 900
    assert domain.admissible_modes("W") == ("IDLE",)


def test_absorbable_forecast_export_cannot_hide_an_unrelated_import_conflict():
    from algorithms.ti_marl.runtime.reservation_solver import ReservationInfeasible

    car = Equipment("A", (IDLE, CHARGE), Battery(60, 10), deadline_seconds=1800, target_kwh=11)
    lost = Equipment("L", (IDLE,), unconfirmed_import_kw=3)
    export = PowerLimit("site", {"A": 1.0}, "export", 5, (5, -3), scope="site")
    branch = PowerLimit("branch", {"L": 1.0}, "import", 4, (4, 1), scope="group")
    with pytest.raises(ReservationInfeasible):
        SiteReservation.plan(SiteInputs((car, lost), (export, branch)))


def test_consecutive_solar_alerts_cannot_use_the_same_programme_start_twice():
    washer = Equipment("W", (IDLE, START), deadline_seconds=3600, programme_kw=(1,))
    cap = PowerLimit("phase", {"W": 1.0}, "export", 3, (3, -0.5, -0.5, 3), scope="phase")
    domain = SiteReservation.plan(SiteInputs((washer,), (cap,)))
    assert domain.diagnostics["forecast_export_alert"]["at_seconds"] == 900
    assert domain.edges == [0, 900]


def test_passive_import_forecast_rechecks_before_overload_and_preserves_committed_loads():
    from algorithms.ti_marl.runtime.reservation_solver import ReservationInfeasible

    washer = Equipment("W", (IDLE, START), deadline_seconds=3600, programme_kw=(1, 1))
    limit = PowerLimit("phase", {"W": 1.0}, "import", 3, (3, -0.8, 2), scope="phase")
    domain = SiteReservation.plan(SiteInputs((washer,), (limit,)))
    assert domain.diagnostics["forecast_import_alert"] == {"at_seconds": 900, "limit": "phase"}
    assert domain.diagnostics["forecast_export_alert"] is None
    assert domain.admissible_modes("W") == ("IDLE",)
    for unit, cap in [
        (replace(washer, running=True), limit),
        (washer, replace(limit, current_kw=-1)),
    ]:
        with pytest.raises(ReservationInfeasible):
            SiteReservation.plan(SiteInputs((unit,), (cap,)))


def test_certified_window_protects_a_complete_cycle_without_relaxing_export():
    washer = Equipment("W", (IDLE, START), deadline_seconds=3600, programme_kw=(1.0, 1.0))
    export = PowerLimit("site", {"W": 1.0}, "export", 4.0, (4.0, 4.0, -3.0, 4.0), scope="site")
    inputs = SiteInputs((washer,), (export,))
    legacy = SiteReservation.plan(inputs)
    assert set(legacy.admissible_modes("W")) == {"IDLE", "START"}
    enabled = SiteReservation.plan(inputs, reserve_programmes_in_certified_window=True)
    assert enabled.edges == legacy.edges and enabled.edges[-1] == 1800
    assert enabled.units["W"].deadline_seconds == 3600
    assert enabled.service_status["W"] == "in_certified_window"
    assert enabled.admissible_modes("W") == ("START",)
    too_long = replace(inputs, equipment=(replace(washer, programme_kw=(1.0,) * 3),))
    blocked = SiteReservation.plan(too_long, reserve_programmes_in_certified_window=True)
    assert blocked.admissible_modes("W") == ("IDLE",)
    assert blocked.service_status["W"] == "beyond_reservation_horizon"


def test_missing_running_state_cannot_certify_a_programme_as_stopped():
    from types import SimpleNamespace

    from algorithms.ti_marl.runtime.reservation_inputs import _profiles
    from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable

    group = SimpleNamespace(
        group_id="washer", group_type="deferrable", reservation_profile={}, ports=[],
        max_charge_power_kw=0, max_discharge_power_kw=0, output_unconfirmed=False,
    )
    pending = {"pending": 1.0, "cycle_peak_power_kw": 2.0}
    with pytest.raises(ReservationUnavailable, match="unknown running programme state"):
        _profiles(group, pending, 900, 0.05, [])
    with pytest.raises(ReservationUnavailable, match="unknown running programme state"):
        _profiles(group, {**pending, "pending": 0.0}, 900, 0.05, [])
    stopped = _profiles(group, {**pending, "running": 0.0}, 900, 0.05, [])
    assert stopped.unconfirmed_service and stopped.measured_request == 1.0


def test_running_programme_can_certify_its_tail_from_metered_energy():
    from types import SimpleNamespace

    from algorithms.ti_marl.runtime.reservation_inputs import _profiles
    from algorithms.ti_marl.runtime.reservation_solver import ReservationInfeasible

    group = SimpleNamespace(
        group_id="washer",
        group_type="deferrable",
        reservation_profile={},
        ports=[],
        max_charge_power_kw=0,
        max_discharge_power_kw=0,
        output_unconfirmed=False,
    )
    # A non-interruptible three-quarter programme has 0.10 kWh left after
    # this quarter. All of it could fall in either of the two later quarters.
    values = dict(
        running=1,
        remaining_duration_steps=3,
        cycle_peak_power_kw=2,
        hours_until_deadline=0.5,
        current_step_power_kw=1.6,
        current_step_energy_kwh=0.4,
        remaining_energy_kwh=0.5,
    )

    def equipment(observations):
        return replace(_profiles(group, observations, 900, 0.05, []), modes=(IDLE, START))

    washer = equipment(values)
    limit = PowerLimit("site", {"washer": 1}, "import", 1.0, (1, 0.5, 0.5), scope="site")
    inputs = SiteInputs((washer,), (limit,))
    reservation = SiteReservation.plan(inputs, allow_partial_forecast_horizon=False)
    assert reservation.diagnostics["verified"]
    assert reservation.edges == [0, 900, 1800, 2700]
    assert reservation.units["washer"].programme_kw == pytest.approx((1.6, 0.4, 0.4), abs=1e-5)
    assert reservation.units["washer"].programme_min_kw == (1.6, 0.0, 0.0)
    assert reservation.limits == (limit,)
    assert "washer:measured_running_energy_envelope" in reservation.notes

    loose = replace(limit, future_kw=(1, 3, 3))
    already_feasible = SiteReservation.plan(replace(inputs, limits=(loose,)))
    assert already_feasible.units["washer"].programme_kw == (1.6, 2, 2)

    # 0.10 kWh could all be used in one slot. An average over the two slots
    # would incorrectly admit this 0.30 kW limit.
    tight = replace(limit, future_kw=(1, 0.3, 0.3))
    with pytest.raises(ReservationInfeasible):
        SiteReservation.plan(replace(inputs, limits=(tight,)))
    export = replace(limit, direction="export", future_kw=(1, -0.1, -0.1))
    with pytest.raises(ReservationInfeasible):
        SiteReservation.plan(replace(inputs, limits=(limit, export)))

    for inconsistent in (
        {k: v for k, v in values.items() if k != "remaining_energy_kwh"},
        dict(values, remaining_energy_kwh=0.1),
        dict(values, current_step_energy_kwh=0.2),
        dict(values, remaining_energy_kwh=2.0),
    ):
        unverified = equipment(inconsistent)
        assert unverified.running_tail_max_kw is None
        with pytest.raises(ReservationInfeasible):
            SiteReservation.plan(SiteInputs((unverified,), (limit,)))
    group.output_unconfirmed = True
    assert equipment(values).running_tail_max_kw is None


def test_pending_programme_reserves_energy_for_the_announced_peak():
    from algorithms.ti_marl.runtime.reservation_inputs import _pending_programme_bounds

    # Same 15-minute first sample and peak, very little energy in the other slots.
    upper = (1.6, 2.0, 2.0, 2.0)
    summary = dict(cycle_peak_step_offset_ratio=2 / 3, cycle_energy_kwh=0.925)
    bounded = _pending_programme_bounds(upper, 1.6, 2, summary, 900)[1]
    lower, _ = _pending_programme_bounds(upper, 1.6, 2, summary, 900)
    assert lower[0] == 1.6 and 1.999 < lower[2] <= 2 and lower[1] == lower[3] == 0
    assert bounded[0] == 1.6 and bounded[2] == 2
    assert 0.1 <= bounded[1] == bounded[3] < 0.101
    for other in (
        {},
        dict(summary, cycle_energy_kwh=0.2),
        dict(summary, cycle_peak_step_offset_ratio=0.5),
        dict(summary, cycle_peak_step_offset_ratio=0),
    ):
        assert _pending_programme_bounds(upper, 1.6, 2, other, 900)[1] == upper
    assert _pending_programme_bounds(upper, None, 2, summary, 900)[1] == upper

    # When the peak is at the start its energy can be counted only once.
    upper = (2.0, 2.0, 2.0)
    peak_first = dict(cycle_peak_step_offset_ratio=0, cycle_energy_kwh=0.6)
    bounded = _pending_programme_bounds(upper, 2, 2, peak_first, 900)[1]
    assert bounded[0] == 2 and 0.4 <= bounded[1] == bounded[2] < 0.401


def test_measured_pending_energy_opens_a_verified_start_under_a_later_power_limit():
    from types import SimpleNamespace

    from algorithms.ti_marl.runtime.reservation_inputs import _profiles

    group = SimpleNamespace(
        group_id="dryer",
        group_type="deferrable",
        reservation_profile={},
        ports=[],
        max_charge_power_kw=0,
        max_discharge_power_kw=0,
        output_unconfirmed=False,
    )
    values = dict(
        pending=1,
        running=0,
        can_start=1,
        cycle_duration_steps=3,
        cycle_peak_power_kw=2.0,
        start_power_kw=1.7,
        cycle_peak_step_offset_ratio=0.5,
        cycle_energy_kwh=0.95,
        hours_until_deadline=0.5,
        hours_until_latest_start=0,
    )
    limit = PowerLimit("site", {"dryer": 1}, "import", 2.1, (2.1, 2.1, 0.2), scope="site")

    def modes(readings):
        unit = replace(_profiles(group, readings, 900, 0.05, []), modes=(IDLE, START))
        return SiteReservation.plan(SiteInputs((unit,), (limit,))).admissible_modes("dryer")

    assert modes(values) == ("START",)
    assert modes({k: v for k, v in values.items() if k != "cycle_energy_kwh"}) == ("IDLE",)
    assert modes(dict(values, cycle_energy_kwh=1.1)) == ("IDLE",)
    assert modes(dict(values, cycle_peak_step_offset_ratio=1.0)) == ("IDLE",)


def test_current_programme_preview_cannot_justify_delaying_a_certified_start():
    unit = Equipment(
        "dryer",
        (IDLE, START),
        programme_kw=(1.0, 2.0, 2.0),
        programme_min_kw=(1.0, 0.0, 0.0),
        start_now_upper_kw=(1.0, 2.0, 0.1),
        programme_step_seconds=900,
        deadline_seconds=3600,
    )
    # The first three quarters can cover the full peak. A delay would require
    # assuming that the last low-power slot is still certified at the next issue.
    limit = PowerLimit("site", {"dryer": 1}, "import", 2.1, (2.1, 2.1, 2.1, 0.2), scope="site")
    domain = SiteReservation.plan(SiteInputs((unit,), (limit,)))
    assert domain.admissible_modes("dryer") == ("START",)


def test_single_thread_site_models_can_hold_the_scheduler_together():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import highspy

    from algorithms.utils.highs_scheduler import highs_scheduler

    ready = Barrier(2, timeout=2)

    def verify_site():
        with highs_scheduler(highspy, 1, timeout=1):
            ready.wait()
            model = highspy.Highs()
            model.setOptionValue("output_flag", False)
            model.setOptionValue("threads", 1)
            model.addVar(1.0, 1.0)
            assert model.run() == highspy.HighsStatus.kOk
            assert model.getSolution().col_value == [1.0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(verify_site) for _ in range(2)]
        for future in futures:
            future.result()


def test_rolling_charge_reserves_distant_and_elapsed_connected_service(monkeypatch):
    from types import SimpleNamespace

    from algorithms.ti_marl.runtime import reservation

    unit = Equipment("car", (IDLE, CHARGE), Battery(50, 20, charge_efficiency=0.8), 172800, 24)
    inputs = SiteInputs((unit,), ())
    snapshot = SimpleNamespace(timestamp_seconds=0)
    monkeypatch.setattr(reservation, "group_order_for", lambda *_: ("car",))
    for deadline in (172800, 0):
        case = replace(inputs, equipment=(replace(unit, deadline_seconds=deadline),))
        monkeypatch.setattr(reservation, "read_site_inputs", lambda *_: case)
        site = SiteReservation.from_snapshot(snapshot, "site", rolling_service_reserve=True)
        if deadline:
            # There are three more decisions before the hourly service floor.
            assert set(site.admissible_modes("car")) == {"IDLE", "CHARGE_EV"}
            assert site.rolling_reserve["car"]["protected_kwh"] > 20
            snapshot.timestamp_seconds = 2700
            site = SiteReservation.from_snapshot(snapshot, "site", rolling_service_reserve=True)
        assert site.admissible_modes("car") == ("CHARGE_EV",)
        site.select_mode("car", "CHARGE_EV")
        lower, upper = site.fraction_bounds("car")
        assert 0 < lower <= upper <= 1
        assert site.ledger["car"] == 4
        if not deadline:
            assert lower == pytest.approx(1.0)


def test_rolling_prefix_requires_the_entire_cycle_before_the_phase_conflict():
    washer = Equipment("washer", (IDLE, START), deadline_seconds=3600, programme_kw=(1, 1))
    phase = PowerLimit("L2", {"washer": 1.0}, "import", 1, (1, 1, -3, 1), scope="phase")
    options = dict(rolling_service_reserve=True, reserve_programmes_in_certified_window=True)
    site = SiteReservation.plan(SiteInputs((washer,), (phase,)), **options)
    assert site.admissible_modes("washer") == ("START",)
    longer = replace(washer, programme_kw=(1, 1, 1))
    site = SiteReservation.plan(SiteInputs((longer,), (phase,)), **options)
    assert site.admissible_modes("washer") == ("IDLE",)


@pytest.mark.parametrize("scope, share", [("site", 1.0), ("phase", 1.0), ("phase", 1 / 3)])
def test_last_start_reserves_the_previous_meter_reading(scope, share):
    # The EV leaves before the next command. Its power can saturate the meter
    # and invalidate a dishwasher start even though it will then be unplugged.
    car = Equipment("car", (IDLE, CHARGE), Battery(60, 50), 900, 50)
    washer = Equipment(
        "washer", (IDLE, replace(START, available_now=False)),
        deadline_seconds=9 * 900, programme_kw=(1.412,) * 8,
    )
    limit = PowerLimit("supply", {"washer": share, "car": 1.0}, "import",
                       3.49, (3.49,) * 10, scope=scope)

    def cap(device, *, rolling=True, supply=limit):
        site = SiteReservation(SiteInputs((car, device), (supply,)), rolling_service_reserve=rolling)
        site.select_mode("car", "CHARGE_EV")
        assert site.admissible_modes("washer") == ("IDLE",)
        site.select_mode("washer", "IDLE")
        upper = site.fraction_bounds("car")[1]
        site.select_fraction("car", upper)
        assert site.diagnostics["verified"]
        return upper * 7

    assert cap(washer) == pytest.approx(3.49 - share * 1.412)
    known = replace(washer, programme_kw=(0.297884,) + (1.412,) * 7)
    assert cap(known) == pytest.approx(3.49 - share * 0.297884)
    assert cap(washer, rolling=False) == pytest.approx(3.49)
    assert cap(replace(washer, deadline_seconds=10 * 900)) == pytest.approx(3.49)
    assert cap(washer, supply=replace(limit, scope="group", constant=True)) == pytest.approx(3.49)


@pytest.mark.parametrize("mode", ["IDLE", "CHARGE_EV"])
def test_last_start_and_tiny_ev_shortfall_on_one_phase(mode):
    # A cached EV solution just below the floor can appear feasible while
    # the appliance's only remaining start competes for the same phase.
    charge = PowerMode("CHARGE_EV", 1, 1.38, 3.68, 3.68)
    car = Equipment("car", (IDLE, charge), Battery(60, 45 - 5e-7, charge_efficiency=0.95 * 0.96**0.5),
                    90 * 900, 45, requested_departure_kwh=48)
    washer = Equipment("washer", (IDLE, replace(START, available_now=False)),
                       deadline_seconds=9 * 900, programme_kw=(1.412,) * 8)
    phase = PowerLimit("L2", {"car": 1.0, "washer": 1.0}, "import", 3.49, constant=True, scope="phase")
    site = SiteReservation(SiteInputs((car, washer), (phase,)), rolling_service_reserve=True)
    assert site.protected == {"car": 1, "washer": 1}
    assert mode in site.admissible_modes("car")
    site.select_mode("car", mode)
    site.select_mode("washer", "IDLE")
    assert ("washer", 1, "START") in site.calendar
    if mode == "IDLE":
        assert ("car", 1, "CHARGE_EV") in site.calendar
        assert site.early["car"] == 1800
    else:
        upper = site.fraction_bounds("car")[1]
        assert upper * 3.68 == pytest.approx(3.49 - 1.412)
        site.select_fraction("car", upper)
        assert site.early["car"] == 900
    assert site.diagnostics["verified"]


def test_last_start_headroom_is_conditional_on_the_protected_programme():
    car = Equipment("car", (IDLE, CHARGE), Battery(60, 50), 900, 50.85)
    washer = Equipment("washer", (IDLE, START), deadline_seconds=1800, programme_kw=(1.0,))
    limit = PowerLimit("supply", {"washer": 1.0, "car": 1.0}, "import", 3.4, (3.4,) * 2, scope="site")
    site = SiteReservation(SiteInputs((car, washer), (limit,)), rolling_service_reserve=True)
    site.select_mode("car", "CHARGE_EV")
    assert site.admissible_modes("washer") == ("IDLE",)
    assert site.protected["car"] == pytest.approx(1.0)
    assert site.protected["washer"] == 0


def test_dishwasher_admission_after_ev_charge_uses_the_previous_quarter():
    # Observed single-phase limit and published programme peak. At the
    # penultimate decision the pending programme cannot yet be activated.
    peak = 1.411755
    first = 0.297884
    car = Equipment("car", (IDLE, CHARGE), Battery(60, 50), 900, 50)
    washer = Equipment("washer", (IDLE, replace(START, available_now=False)),
                       deadline_seconds=8100, programme_kw=(peak,) * 8)
    limit = PowerLimit("L1", {"washer": 1.0, "car": 1.0}, "import",
                       3.49 - 0.069, (2.5,) * 9, scope="phase")
    site = SiteReservation(SiteInputs((car, washer), (limit,)), rolling_service_reserve=True)
    site.select_mode("car", "CHARGE_EV")
    site.select_mode("washer", "IDLE")
    upper = site.fraction_bounds("car")[1]
    assert site.protected["washer"] == 1
    # The passive load rises after dispatch. Only the test environment sees it.
    settled = min(3.49, 0.187 + 7 * upper)
    assert settled + first <= 3.49
    due = Equipment("washer", (IDLE, START), deadline_seconds=7200,
                    programme_kw=(first,) + (peak,) * 7)
    phase = replace(limit, current_kw=3.49 - 0.187, coefficients={"washer": 1.0})
    next_site = SiteReservation(SiteInputs((due,), (phase,)), rolling_service_reserve=True)
    assert next_site.admissible_modes("washer") == ("START",)


@pytest.mark.parametrize("scope, share", [("site", 1.0), ("phase", 1 / 3)])
def test_last_start_does_not_depend_on_the_previous_solar_surplus(scope, share):
    # At the last wash opportunity the simulator will assess the *settled*
    # reading. The prior 0.428 kW of net PV fell to 0.231 kW before admission.
    car = Equipment("car", (IDLE, CHARGE), Battery(60, 50), 900, 50)
    washer = Equipment("washer", (IDLE, replace(START, available_now=False)),
                       deadline_seconds=8100, programme_kw=(1.941,) * 8)
    supply = PowerLimit("supply", {"car": 1.0, "washer": share}, "import",
                        3.49 + 0.428, (3.49,) * 10, scope=scope, previous_surplus_kw=0.428)

    def ceiling(device, limit):
        site = SiteReservation(SiteInputs((car, device), (limit,)), rolling_service_reserve=True)
        site.select_mode("car", "CHARGE_EV")
        site.select_mode("washer", "IDLE")
        fraction = site.fraction_bounds("car")[1]
        site.select_fraction("car", fraction)
        assert site.diagnostics["verified"]
        return fraction * 7

    guarded = ceiling(washer, supply)
    assert guarded == pytest.approx(3.49 - 1.941 * share)
    assert guarded - 0.231 + 1.941 * share < 3.49
    unguarded = ceiling(washer, replace(supply, previous_surplus_kw=0.0))
    assert unguarded - 0.231 + 1.941 * share > 3.49
    assert ceiling(replace(washer, deadline_seconds=9000), supply) == pytest.approx(3.918)


def test_start_headroom_discounts_only_lagged_passive_export():
    from types import SimpleNamespace

    from algorithms.ti_marl.runtime.reservation_inputs import read_site_inputs

    limit = SimpleNamespace(
        constraint_id="house:charging_headroom_kw", constraint_type="charging_headroom_kw",
        active=True, owner_agent_id="house", upper_bound=3.918, nameplate_kw=3.49,
        directional_meter_kw=-0.428, member_group_ids=(), member_group_coefficients=(),
    )
    snapshot = SimpleNamespace(
        groups_for=lambda _: (), parts_for=lambda _: (), constraints=(limit,),
    )

    def read():
        return read_site_inputs(snapshot, "house", 900, 0.05).limits[0]

    assert read().previous_surplus_kw == pytest.approx(0.428)
    assert read().current_kw == pytest.approx(3.918)
    limit.directional_meter_kw = 0.5
    assert read().previous_surplus_kw == 0.0
    assert read().current_kw == pytest.approx(2.99)
    snapshot.decision_background_kw = {"house": {"total": -0.428}}
    assert read().previous_surplus_kw == 0.0
    assert read().current_kw == pytest.approx(3.918)


def test_highs_budget_uses_cumulative_runtime_on_every_solve(monkeypatch):
    import highspy

    from algorithms.ti_marl.runtime.reservation_solver import LinearModel

    model = LinearModel(5)
    col = model.var()
    monkeypatch.setattr(highspy.Highs, "getRunTime", lambda _: 3.25)
    monkeypatch.setattr(model, "remaining_seconds", lambda: 1.5)
    model.solve({col: -1})
    assert model.solver.getOptionValue("time_limit")[1] == pytest.approx(4.75)


def test_continuous_ev_witness_must_obey_modes_and_certify_objective():
    from algorithms.ti_marl.runtime.reservation_solver import LinearModel

    # A fractional switch can supply the requested load below the technical
    # charging minimum. The true answer is 2 kW with the switch fully on.
    model = LinearModel(5.0)
    bit = model.var(binary=True)
    power = model.var(0, 4)
    model.row({power: 1, bit: -4}, hi=0)
    model.row({power: 1, bit: -2}, lo=0)
    model.row({power: 1}, lo=1)
    model.mode_powers[bit] = power
    model.try_relaxation = True
    result = model.solve({power: 1})
    assert model.verify(result) and result[bit] == 1 and result[power] == pytest.approx(2)
    # A new objective cannot reuse an old optimum as proof.
    result = model.solve({power: -1})
    assert model.verify(result) and result[power] == pytest.approx(4)


@pytest.mark.parametrize("offset", [0, 900, 1800, 2700])
def test_ev_just_below_floor_keeps_a_feasible_charge_after_idle(offset):
    charge = PowerMode("CHARGE_EV", 1, 1.38, 3.68, 3.68)
    car = Equipment(
        "EV1", (IDLE, charge), Battery(60, 45 - 5e-7, charge_efficiency=0.95 * 0.96**0.5),
        90 * 900 - offset, 45, requested_departure_kwh=48,
    )
    phase = PowerLimit("L2", {"EV1": 1.0}, "import", 3.68, constant=True, scope="phase")
    site = SiteReservation(
        SiteInputs((car,), (phase,)), rolling_service_reserve=True, block_offset_seconds=offset,
    )
    assert site.protected["EV1"] == 1
    if offset == 2700:
        # The hourly pacing target now requires charging immediately.
        assert site.admissible_modes("EV1") == ("CHARGE_EV",)
        site.select_mode("EV1", "CHARGE_EV")
        assert site.early["EV1"] == 900
    else:
        assert "IDLE" in site.admissible_modes("EV1")
        site.select_mode("EV1", "IDLE")
        assert site.early["EV1"] == 1800
        assert ("EV1", 1, "CHARGE_EV") in site.calendar


@pytest.mark.parametrize("remaining", [91, 90, 89])
def test_earliest_ev_completion_after_two_full_quarters_just_miss_the_floor(remaining):
    # Use the binary SOC values. The rounded CSV moves this request below
    # the energy deliverable in two quarters, reversing the expected answer.
    charge = PowerMode("CHARGE_EV", 1, 1.38, 3.68, 3.68)
    target = 0.7309684157371521
    car = Equipment(
        "EV1", (IDLE, charge), Battery(60, 0.6524236798286438 * 60, charge_efficiency=0.95 * 0.96**0.5),
        remaining * 900, (target - 0.05) * 60, requested_departure_kwh=target * 60,
    )
    phase = PowerLimit("L2", {"EV1": 1.0}, "import", 5.75, constant=True, scope="phase")
    site = SiteReservation(
        SiteInputs((car,), (phase,)), rolling_service_reserve=True, block_offset_seconds=(91 - remaining) * 900,
    )
    assert "IDLE" in site.admissible_modes("EV1")
    # Pick a valid cached solution independent of the solver's tie breaks.
    old = site._fix_mode("EV1", "IDLE")
    col = site.energy["EV1", 3]
    witness = site.model.solve({col: -1.0})
    assert site.model.verify(witness)
    assert 1e-8 < car.target_kwh - witness[col] < 1e-6
    site.mode_witnesses["EV1", "IDLE"] = witness
    for column, bounds in old.items():
        site.model.bound(column, *bounds)
    site.select_mode("EV1", "IDLE")
    assert site.early["EV1"] == 3600
    assert all(("EV1", step, "CHARGE_EV") in site.calendar for step in (1, 2, 3))
    assert site.diagnostics["verified"]


def test_fixed_charger_calendar_preserves_continuous_power_tolerance():
    from algorithms.ti_marl.runtime.reservation_solver import LinearModel, ReservationInfeasible

    model = LinearModel(5.0)
    charging = model.var(binary=True)
    power = model.var(0.0, 3.68)
    model.row({power: 1.0, charging: -3.68}, hi=0.0)
    calendar = model.solve({power: -1.0})
    assert calendar[charging] == pytest.approx(1.0)
    model.bound(charging, 1.0, 1.0)
    model.relax_fixed_integers()

    # Round-off in the February EV's protected energy implied another 1.7e-8 kW.
    model.row({power: 1.0}, lo=3.68 + 1.7e-8)
    for sign in (-1.0, 1.0):
        endpoint = model.solve({power: sign})
        assert model.verify(endpoint)
        assert endpoint[power] == pytest.approx(3.68, abs=1e-7)

    model.row({power: 1.0}, lo=3.6802)
    with pytest.raises(ReservationInfeasible):
        model.solve({power: 1.0})


def test_joint_ev_storage_preserves_integer_calendar_and_power_range(monkeypatch):
    charge = PowerMode("CHARGE_STATIONARY", 1, 0.0, 3.0, 3.0)
    discharge = PowerMode("DISCHARGE_STATIONARY", -1, 0.0, 3.0, 3.0)
    disabled = PowerMode("DISCHARGE_EV", -1, 0.0, 0.0, 0.0, available_now=False)
    battery = Equipment("battery", (IDLE, charge, discharge),
                        Battery(10, 4, hourly_loss=0.001, discharge_reserve_kwh=1))
    car = Equipment("car", (IDLE, CHARGE, disabled), Battery(50, 20), 8 * 900, 24)
    washer = Equipment("washer", (IDLE, START), deadline_seconds=7 * 900, programme_kw=(1.0, 2.0))
    limit = PowerLimit("site", {"battery": 1.0, "car": 1.0, "washer": 1.0}, "import",
                       4.0, constant=True)
    inputs = SiteInputs((battery, car, washer), (limit,))

    def resolve():
        site = SiteReservation(inputs, rolling_service_reserve=True)
        for key, name in (("battery", "IDLE"), ("car", "CHARGE_EV"), ("washer", "IDLE")):
            site.select_mode(key, name)
        return site.protected, site.early, site.calendar, site.fraction_bounds("car")

    expected = resolve()
    prioritise = SiteReservation._prioritise

    def integer_model(site):
        site.model.try_relaxation = False
        return prioritise(site)

    monkeypatch.setattr(SiteReservation, "_prioritise", integer_model)
    levels, early, calendar, bounds = resolve()
    assert expected[:3] == (levels, early, calendar)
    assert expected[3] == pytest.approx(bounds)


def test_binary_calendar_certificate_compares_discrete_ranks():
    import numpy as np

    from algorithms.ti_marl.runtime.reservation_solver import LinearModel

    model = LinearModel(5)
    high = model.var(binary=True)
    low = model.var(binary=True)
    model.row({high: 1}, lo=1)
    model.try_relaxation = True
    candidate = np.array([1 - 6e-7, 1.0])
    assert model.verify(candidate)
    optimal = model.solve({high: 2_000_000, low: 1}, known_feasible=candidate)
    assert tuple(np.rint(optimal)) == (1, 0)


def test_announced_ev_soc_paces_charge_after_contractual_floors_are_fixed():
    car = Equipment("car", (IDLE, CHARGE), Battery(50, 20), 8 * 900, 24,
                    requested_departure_kwh=26.5)
    other = Equipment("other", (IDLE, CHARGE), Battery(50, 20), 900, 21.5)
    limit = PowerLimit("site", {"car": 1.0, "other": 1.0}, "import", 7.0, constant=True)
    site = SiteReservation(SiteInputs((car, other), (limit,)), rolling_service_reserve=True)
    assert site.protected == {"car": 1.0, "other": 1.0}
    assert site.ledger["car"] == pytest.approx(4.0)
    assert site.rolling_reserve["car"]["target_kwh"] == pytest.approx(20 + 6.5 * 3600 / 4500)


def _shared_chargers(*, gap=0.27563, second_gap=7.32905, deadline=2700,
                     phase=3.54862, site_limit=4.0, shared=True, reverse=False,
                     rolling=True, other_min=1.38, margin=False):
    charger = PowerMode("CHARGE_EV", 1, 1.38, 3.68, 3.68)
    a = Equipment("early", (IDLE, charger), Battery(95, 39, 0.9308), deadline, 39 + gap)
    b = Equipment("late", (IDLE, replace(charger, min_kw=other_min)),
                  Battery(82, 55, 0.9308), 5400, 55 + second_gap)
    members = {"early": 1.0, "late": 1.0}
    limits = (
        PowerLimit("site", members, "import", site_limit, constant=True, scope="site"),
        PowerLimit("phase", members if shared else {"early": 1.0}, "import",
                   phase, constant=True, scope="phase"),
    )
    return SiteReservation(SiteInputs((b, a) if reverse else (a, b), limits),
                           rolling_service_reserve=rolling, shared_ev_charge_margin=margin)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("other_min", [1.38, 1.6])
def test_shared_phase_final_charge_survives_small_passive_load_increase(reverse, other_min):
    site = _shared_chargers(reverse=reverse, other_min=other_min)
    assert site.protected["early"] == pytest.approx(1.0)
    assert 0 < site.protected["late"] < 1
    for key in ("early", "late"):
        assert site.admissible_modes(key) == ("CHARGE_EV",)
        site.select_mode(key, "CHARGE_EV")
    total = 3.54862
    for key, floor in (("early", 1.38), ("late", other_min)):
        lo, hi = site.fraction_bounds(key)
        assert lo * 3.68 == pytest.approx(total * floor / (1.38 + other_min))
        assert hi == pytest.approx(lo)
        assert lo * 3.68 * (total - 0.024) / total > floor
        site.select_fraction(key, lo)
    assert site.diagnostics["verified"]


@pytest.mark.parametrize("change", [
    {"rolling": False}, {"shared": False}, {"gap": 0.5}, {"gap": 0},
    {"second_gap": 5.0}, {"deadline": 3600}, {"deadline": 5400},
    {"phase": 2.75}, {"site_limit": 2.7},
])
def test_shared_reserve_respects_service_and_electrical_constraints(change):
    site = _shared_chargers(**change)
    assert not any("shared_phase_charge_reserve" in note for note in site.notes)
    assert site.diagnostics["verified"]
    if "site_limit" in change:
        # A tighter site constraint invalidates the tentative simultaneous
        # charge. Restore both bounds so the original schedule remains legal.
        assert site.protected["early"] == pytest.approx(1.0)
        assert site.protected["late"] > 0


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("other_min", [1.38, 1.6])
def test_simultaneous_charging_survives_phase_derating_after_meter_reading(
    reverse, other_min,
):
    # PT-S0001, quarter 476. The physical headroom fell by 38 W after
    # scheduling, enough to turn a port at its exact threshold off.
    params = dict(phase=3.682361, gap=1.25, deadline=3600, reverse=reverse, other_min=other_min)
    control = _shared_chargers(**params)
    trial = _shared_chargers(**params, margin=True)
    assert trial.protected == pytest.approx(control.protected)
    assert trial.protected["early"] == 1
    assert 0 < trial.protected["late"] < 1
    assert "early:late:simultaneous_charge_margin" in trial.notes
    for site in (control, trial):
        for key in site.group_order:
            site.select_mode(key, "CHARGE_EV")
    assert control.fraction_bounds("late")[1] * 3.68 == pytest.approx(other_min)
    loads = {}
    for key in trial.group_order:
        lo, _ = trial.fraction_bounds(key)
        loads[key] = lo * 3.68
        trial.select_fraction(key, lo)
    assert sum(loads.values()) == pytest.approx(3.682361)
    assert loads["early"] * 3.644 / sum(loads.values()) > 1.38
    assert loads["late"] * 3.644 / sum(loads.values()) > other_min
    assert trial.diagnostics["verified"]


def test_simultaneous_margin_permits_solo_charging():
    site = _shared_chargers(margin=True, phase=3.682361, gap=2.2, deadline=3600)
    assert "early:late:simultaneous_charge_margin" in site.notes
    site.select_mode("early", "CHARGE_EV")
    site.select_mode("late", "IDLE")
    assert site.fraction_bounds("early") == pytest.approx((1, 1))
    site.select_fraction("early", 1.0)
    assert site.diagnostics["verified"]


def test_simultaneous_margin_cannot_reduce_later_contractual_service():
    # One minimum packet already overshoots the first target. The remaining
    # power is fully committed to the second port at its achievable optimum.
    site = _shared_chargers(margin=True, phase=3.55, gap=0.005, deadline=3600)
    assert "early:late:simultaneous_charge_margin" not in site.notes
    for key in site.group_order:
        assert site.model.bounds[site.controls[key, 0, "CHARGE_EV"]] == (0.0, 3.68)
        site.select_mode(key, "CHARGE_EV")
    assert site.fraction_bounds("late")[0] * 3.68 == pytest.approx(3.55 - 1.38)
    assert site.diagnostics["verified"]


@pytest.mark.parametrize("change", [
    {"rolling": False}, {"shared": False}, {"second_gap": 1.0},
    {"deadline": 5400}, {"phase": 2.8},
])
def test_simultaneous_margin_only_protects_competing_charges(change):
    params = dict(phase=3.682361, gap=1.25, deadline=3600)
    site = _shared_chargers(margin=True, **(params | change))
    assert "early:late:simultaneous_charge_margin" not in site.notes
    assert site.diagnostics["verified"]
