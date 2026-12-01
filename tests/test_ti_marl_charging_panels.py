"""Synthetic Chapter 7 comparisons through the public controller and PPO."""

from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from gymnasium.spaces import Box

from algorithms.comparators.paspo import PASPO
from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.contracts.enums import HealthState
from algorithms.ti_marl.contracts.models import InterfaceSnapshot, LocalConstraint
from algorithms.ti_marl.learning.prefix_ppo import PrefixStep
from algorithms.ti_marl.runtime.charging_view import charging_policy_view
from algorithms.ti_marl.runtime.fixed_allocation import (
    fixed_allocation_domain,
    fixed_allocation_view,
)
from algorithms.ti_marl.runtime.forecasts import OperatingSnapshot, SiteOutlook
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable
from tests.test_ti_marl_policy_runtime import agent_config, compile_snapshot
from tests.test_ti_marl_prefix import storage_site
from tests.ti_marl_fixtures import entity_specs

SITE = "Building_1"


@pytest.fixture
def charging_site(tmp_path):
    _, storage = storage_site(tmp_path / "storage")
    _, full = compile_snapshot(tmp_path / "ev", buildings=(SITE,))
    battery = storage.action_groups[0]
    charger = next(group for group in full.action_groups if group.group_type == "ev_session")
    charger = replace(
        charger,
        reservation_profile=(
            ("battery_efficiency", 1.0),
            ("hourly_loss", 0.0),
            ("ev_taper_start_soc", 0.8),
            ("ev_taper_at_full", 1.0),
            ("ev_battery_rating_kw", 7.0),
        ),
    )
    second = replace(
        charger,
        group_id=f"{SITE}:charger_2",
        module_id="charger_2",
        adapter_target_entity_id="charger_2",
    )
    template = next(part for part in full.observation_parts if part.sensor_id == charger.module_id)
    parts = [part for part in storage.observation_parts if part.sensor_id == battery.module_id]
    for group in (charger, second):
        readings = {
            "connected_state": 1.0,
            "connected_ev_soc": 0.25,
            "connected_ev_required_soc_departure": 0.3,
            "connected_ev_battery_capacity_kwh": 40.0,
            "hours_until_departure": 0.5,
            "charge_efficiency_at_max_ratio": 1.0,
        }
        parts.extend(
            replace(
                template,
                part_id=f"{group.group_id}/{key}",
                sensor_id=group.module_id,
                observation_id=key,
                feature_names=(key,),
                values=(value,),
            )
            for key, value in readings.items()
        )
    limits = (
        LocalConstraint("site", SITE, "group_import_limit_kw", upper_bound=5.0),
        LocalConstraint(
            "phase",
            SITE,
            "group_import_limit_kw",
            upper_bound=4.5,
            member_group_ids=(charger.group_id, second.group_id),
        ),
    )
    return OperatingSnapshot(
        **{
            **{field.name: getattr(full, field.name) for field in fields(InterfaceSnapshot)},
            "action_groups": (second, battery, charger),
            "observation_parts": tuple(parts),
            "constraints": limits,
        }
    )


@pytest.mark.parametrize("variant", ["V2-Site-Return", "V5-Choice-Critic"])
def test_fixed_allocation_replays_only_charging_power_in_paspo_domain(
    tmp_path, charging_site, variant
):
    config = agent_config(tmp_path / "test")
    modes = {
        group.group_id: "CHARGE_EV" if group.group_type == "ev_session" else "IDLE"
        for group in charging_site.action_groups
    }
    hyper = config["algorithm"]["hyperparameters"]
    hyper.update(method_variant=variant, fixed_allocation_modes=modes, ppo_epochs=1)
    model = TIMARL(config)
    comparison = SimpleNamespace(
        snapshot=charging_site,
        modes=modes,
        gather=False,
        settings=SimpleNamespace(
            ev_service_tolerance_ratio=0.05,
            reserve_programmes_in_certified_window=False,
            reservation_budget_seconds=5,
        ),
    )
    domain = PASPO._domain(comparison, SITE)
    with torch.no_grad():
        decision = model.actor(charging_site, deterministic=True)
    trace = decision.traces[SITE]
    assert trace.order == tuple(sorted(modes))
    assert [choice.stage for choice in trace.choices if choice.sampled] == ["power", "power"]
    assert all(len(choice.allowed) == 1 for choice in trace.choices if choice.stage == "mode")
    powers = {choice.group_id: choice for choice in trace.choices if choice.stage == "power"}
    for action in decision.executed[0].decisions:
        assert action.mode == modes[action.group_id]
        if action.group_id in powers:
            choice = powers[action.group_id]
            assert (choice.lower, choice.upper) == pytest.approx(
                domain.fraction_bounds(action.group_id)
            )
        domain.select_fraction(action.group_id, action.fraction)
    scores = model.actor.replay(charging_site, decision.traces, include_kl=True)[SITE]
    assert len(scores) == 2
    for index, log_prob, _, kl in scores:
        assert float(log_prob.detach()) == pytest.approx(
            trace.choices[index].old_log_prob, abs=1e-6
        )
        assert float(kl.detach()) == pytest.approx(0.0, abs=1e-6)
    for reward in (1.0, -1.0):
        model.learner.rollout.add(
            PrefixStep(charging_site, decision.traces, reward, {}, {}, True, False, 900)
        )
    assert model.learner.update()["sampled_choices"] == 4
    checkpoint = model.save_checkpoint(str(tmp_path / "checkpoint"), 2)
    TIMARL(config).load_checkpoint(checkpoint)
    hyper.pop("fixed_allocation_modes")
    with pytest.raises(ValueError, match="learning architecture"):
        TIMARL(config).load_checkpoint(checkpoint)


@pytest.mark.parametrize("storage_limit", [1.0, 0.2])
def test_charger_only_adapter_preserves_local_rule_and_no_policy_action_on_timeout(
    tmp_path,
    charging_site,
    monkeypatch,
    storage_limit,
):
    charging_site = replace(
        charging_site,
        action_groups=tuple(
            replace(
                group,
                ports=tuple(
                    replace(port, upper_bound=storage_limit)
                    if port.mode == "CHARGE_STATIONARY"
                    else port
                    for port in group.ports
                ),
            )
            if group.group_type == "stationary_storage"
            else group
            for group in charging_site.action_groups
        ),
    )
    config = agent_config(tmp_path / "rule")
    template = Path(__file__).resolve().parents[1] / "configs/templates/comparators/gnn-dt.yaml"
    local_rule = yaml.safe_load(template.read_text())["pipeline"][0]["hyperparameters"][
        "local_rule"
    ]
    config["algorithm"]["hyperparameters"].update(
        method_variant="V5-Choice-Critic",
        charger_only_local_rule=local_rule,
    )
    model = TIMARL(config)
    model.attach_environment(
        observation_names=[["non_shiftable_load"]],
        observation_space=[Box(0, 20, (1,))],
        action_names=[
            [
                "electrical_storage",
                "electric_vehicle_storage_charger_1",
                "electric_vehicle_storage_charger_2",
            ]
        ],
        action_space=[Box(-1.0, 1.0, (3,))],
        metadata={
            "interface": "entity",
            "seconds_per_time_step": 900,
            "building_names": [SITE],
            "entity_specs": entity_specs((SITE,)),
        },
    )
    model.on_episode_start(episode=0, training=False)
    model._current_snapshot = charging_site
    model.set_observation_context(raw_observations=[np.asarray([1.0])])
    model._decision_deadline = None
    # Inject a deterministic setpoint at the Local RBC attachment boundary.
    # Its EV setpoints must have no authority over the learned charger decisions.
    dispatches = []

    def rule_dispatch(*args):
        targets = model._charger_only_rule.rule.charging
        charging = [
            targets.get((SITE, name), 0.0)
            for name in model.codec.action_names[0][1:]
        ]
        dispatches.append(tuple(charging))
        return [[0.3 if any(charging) else 0.4, *charging]]

    monkeypatch.setattr(model._charger_only_rule, "predict", rule_dispatch)
    with torch.no_grad():
        head = model.actor.mode_heads["ev_session"]
        head.weight.zero_()
        head.bias.fill_(-20)
        head.bias[model.actor.group_modes["ev_session"].index("CHARGE_EV")] = 20.0
    storage, first, second = model.predict([], deterministic=True)[0]
    expected_storage = min(storage_limit, 0.3)
    assert storage == pytest.approx(expected_storage)
    assert first > 0 and second > 0
    assert dispatches == [(0.0, 0.0), pytest.approx((first, second))]
    assert sum(command.value for command in model._pending["typed_commands"]) <= 5.000001
    trace = model._pending["prefix_traces"][SITE]
    assert {choice.group_type for choice in trace.choices} == {"ev_session"}
    assert len(trace.order) == 2
    assert all(not choice.sampled or choice.group_type == "ev_session" for choice in trace.choices)

    def timeout(*args, **kwargs):
        raise ReservationUnavailable("synthetic timeout")

    monkeypatch.setattr(SiteReservation, "from_snapshot", timeout)
    assert model.predict([], deterministic=True)[0] == pytest.approx([min(storage_limit, 0.4), 0, 0])
    trace = model._pending["prefix_traces"][SITE]
    assert trace.unresolved and not trace.has_policy_decision
    assert not model.actor.replay(charging_site, {SITE: trace})[SITE]


def test_fixed_idle_battery_cannot_offer_discharge_in_the_continuation(charging_site):
    charger = next(
        group for group in charging_site.action_groups if group.group_type == "ev_session"
    )
    battery = next(
        group for group in charging_site.action_groups if group.group_type == "stationary_storage"
    )
    parts = tuple(
        replace(part, values=(0.375,))
        if part.sensor_id == charger.module_id
        and part.observation_id == "connected_ev_required_soc_departure"
        else part
        for part in charging_site.observation_parts
    )
    snapshot = replace(
        charging_site,
        observation_parts=parts,
        action_groups=(charger, battery),
        constraints=(LocalConstraint("site", SITE, "group_import_limit_kw", upper_bound=4.0),),
    )
    modes = {charger.group_id: "CHARGE_EV", battery.group_id: "IDLE"}
    domain = fixed_allocation_domain(
        snapshot,
        SITE,
        modes,
        tolerance_soc=0.05,
        reserve_programmes=False,
        budget=5,
    )
    assert domain.protected[charger.group_id] == pytest.approx(2 / 3)
    assert domain.fraction_bounds(charger.group_id) == pytest.approx((4 / 7, 4 / 7))
    for (group, _, mode), column in domain.controls.items():
        if group == battery.group_id and mode == "DISCHARGE_STATIONARY":
            assert domain.witness[column] == 0.0


def test_restricted_views_offer_only_shared_measurements_and_forecast_presence(charging_site):
    curve = SiteOutlook(
        SITE,
        ((0.2,) * 97, (2.0,) * 97, (3.0,) * 97),
        ((2,) * 97, (1,) * 97, (0,) + (3,) * 96),
    )
    snapshot = replace(
        charging_site,
        outlooks=(curve,),
        observation_parts=tuple(
            replace(part, health=HealthState.STALE, estimated=True, age_seconds=1800)
            for part in charging_site.observation_parts
        ),
    )
    charger_view = charging_policy_view(snapshot)
    assert all(group.group_type == "ev_session" for group in charger_view.groups_for(SITE))
    assert {part.sensor_id for part in charger_view.parts_for(SITE)} == {"charger_1", "charger_2"}
    for view in (charger_view, fixed_allocation_view(snapshot)):
        assert view.outlooks[0].quality == ((1,) * 96, (1,) * 96, (0,) + (1,) * 95)
        assert view.outlooks[0].values[2][0] == 0.0
        assert all(len(row) == 96 for row in view.outlooks[0].values)
        assert all(
            part.observation_id != "charge_efficiency_at_max_ratio" for part in view.parts_for(SITE)
        )
        assert all(
            part.health == HealthState.HEALTHY and not part.estimated and part.age_seconds == 0
            for part in view.parts_for(SITE)
        )
    assert len(snapshot.outlooks[0].values[0]) == 97


def test_fixed_allocation_policy_observes_only_the_binding_cap_per_slot(charging_site):
    redundant = LocalConstraint("redundant", SITE, "group_import_limit_kw", upper_bound=9)
    initial = replace(charging_site, constraints=(*charging_site.constraints, redundant))
    changed = replace(charging_site, constraints=(*charging_site.constraints, replace(redundant, upper_bound=15)))
    assert fixed_allocation_view(initial).constraints == fixed_allocation_view(changed).constraints


def test_charger_policy_view_materialises_the_same_fixed_wiring_features(charging_site):
    group = next(group for group in charging_site.action_groups if group.group_type == "ev_session")
    group = replace(group, phase_weights=(("L1", 0.0), ("L2", 1.0), ("L3", 0.0)))
    frame = replace(charging_site, action_groups=(group,))
    parts = {p.observation_id: p.values[0] for p in charging_policy_view(frame).parts_for(SITE)}
    assert parts["rated_charge_kw"] == group.max_charge_power_kw
    assert [parts[f"phase_L{phase}_share"] for phase in (1, 2, 3)] == [0, 1, 0]


@pytest.mark.parametrize("measured_phase", [0.0, None])
def test_missing_phase_headroom_never_removes_declared_limit(tmp_path, charging_site, measured_phase):
    compiler, base = compile_snapshot(tmp_path, buildings=(SITE,))
    declaration = compiler.interface_registry.for_agent(SITE).constraints
    declaration["phase_import"] = {"unit": "kW", "max": {"L1": 1.0}}
    declaration["phase_export"] = {"unit": "kW", "max": {"L1": 2.0}}
    groups = tuple(
        replace(group, phase_weights=(("L1", 1.0),))
        for group in charging_site.action_groups if group.group_type == "ev_session"
    )
    meter = next(p for p in base.parts_for(SITE) if p.observation_id == "net_power_kw")
    additions = [meter, *(
        replace(meter, part_id=name, observation_id=name, values=(value,))
        for name, value in (("charging_building_headroom_kw", 10.0), ("charging_building_export_headroom_kw", 10.0))
    )]
    if measured_phase is not None:
        additions.append(replace(
            meter, part_id="phase-net", observation_id="charging_phase_L1_power_kw", values=(measured_phase,),
        ))
    parts = (*charging_site.observation_parts, *additions, *(
        replace(meter, part_id=g.group_id, sensor_id=g.module_id,
                observation_id="last_applied_power_kw", values=(0.0,))
        for g in groups
    ))
    constraints = compiler._constraints(SimpleNamespace(active_agent_ids=(SITE,)), {}, groups, parts)
    ratings = {limit.constraint_type: limit.nameplate_kw for limit in constraints}
    assert ratings["charging_phase_headroom_kw"] == 1.0
    assert ratings["export_phase_headroom_kw"] == 2.0
    from algorithms.ti_marl.runtime.reservation_inputs import read_site_inputs

    snapshot = replace(charging_site, action_groups=groups, observation_parts=parts, constraints=constraints)
    if measured_phase is None:
        with pytest.raises(ReservationUnavailable, match="missing net meter"):
            read_site_inputs(snapshot, SITE, 900, 0.05)
    else:
        inputs = read_site_inputs(snapshot, SITE, 900, 0.05)
        assert {limit.direction: limit.current_kw for limit in inputs.limits if limit.scope == "phase"} == {
            "import": 1.0, "export": 2.0,
        }


def test_incomplete_phase_telemetry_does_not_replace_declared_wiring(tmp_path, charging_site):
    charger = next(group for group in charging_site.action_groups if group.group_type == "ev_session")
    declared = {phase: 1 / 3 for phase in ("L1", "L2", "L3")}
    charger = replace(charger, phase_weights=tuple(declared.items()))
    compiler, _ = compile_snapshot(tmp_path, buildings=(SITE,))
    template = next(part for part in charging_site.parts_for(SITE) if part.sensor_id == charger.module_id)
    wiring = tuple(
        replace(template, observation_id=f"phase_connection_{phase}", valid=phase == "L1", values=(1.0,))
        for phase in declared
    )
    assert compiler._group_phase_weights(
        wiring, SITE, (charger,), declared_phases=declared.keys(),
    ) == {charger.group_id: declared}
    assert compiler._group_phase_weights(
        wiring, SITE, (replace(charger, phase_weights=()),), declared_phases=declared.keys(),
    ) == {}
