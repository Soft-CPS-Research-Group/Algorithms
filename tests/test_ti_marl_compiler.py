from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from algorithms.runtime.simulator import SimulatorAdapter
from algorithms.ti_marl.compiler import TypedInterfaceCompiler
from algorithms.ti_marl.compiler.closure import validate_dependency_graph
from algorithms.ti_marl.contracts.enums import EventDomain, HealthState, QualityState
from algorithms.ti_marl.contracts.models import ActionDecision, LocalActionBundle
from algorithms.ti_marl.runtime.codec import CityLearnTypedActionCodec
from algorithms.ti_marl.runtime.commands import TypedCommandBuilder
from tests.ti_marl_fixtures import (
    entity_payload,
    entity_specs,
    stuck_sensor_status,
    typed_interface_payload,
    write_typed_interfaces,
)


def compiler(tmp_path, specs=None):
    interfaces = write_typed_interfaces(
        tmp_path / "interfaces",
        ("Building_1", "Building_2", "Building_3"),
    )
    instance = TypedInterfaceCompiler(
        contract_version="ti_marl_v1",
        typed_interfaces_dir=interfaces,
    )
    instance.attach_entity_specs(specs or entity_specs(), seconds_per_time_step=900)
    return instance


def test_stuck_cause_is_preserved_and_crosses_degraded_to_stale(tmp_path):
    tic = compiler(tmp_path)
    early = tic.compile(
        entity_payload(time_step=1, runtime_status=stuck_sensor_status(duration=1, age=1))
    )
    evidence = next(item for item in early.fault_evidence if item.fault_mode == "stuck")
    assert evidence.event_domain == EventDomain.SENSOR_CHANNEL
    assert evidence.fault_mode == "stuck"
    early_health = next(
        item for item in early.health if item.subject_id.startswith("SENSOR_CHANNEL:building:Building_1:net_power_kw")
    )
    assert early_health.state == HealthState.DEGRADED
    meter = next(part for part in early.parts_for("Building_1") if part.observation_id == "net_power_kw")
    assert meter.quality == QualityState.IMPAIRED
    assert meter.age_seconds == 900
    assert meter.fault_modes == ("stuck",)

    late = tic.compile(
        entity_payload(time_step=8, runtime_status=stuck_sensor_status(duration=8, age=8))
    )
    late_health = next(item for item in late.health if item.subject_id == early_health.subject_id)
    assert late_health.state == HealthState.STALE


@pytest.mark.parametrize(("config", "admitted"), [
    ({}, set()),
    ({"price_source": "known_future_market_input", "load_pv_method": "actual_future"}, set()),
    ({"price_source": "publication_aware_day_ahead_market_input", "load_pv_method": "actual_future"}, {"market"}),
    ({"price_source": "daily_persistence", "load_pv_method": "daily_persistence"}, {"market", "energy"}),
])
def test_native_forecast_requires_causal_provenance(tmp_path, config, admitted):
    site = "Building_1"
    specs = entity_specs()
    payload = entity_payload()
    payload["meta"]["forecast_config"] = config
    declaration = typed_interface_payload(site)
    forecast_fields = (
        ("self", "energy", "building", "forecast_pv_next_1h_kw", "kW", 9.0),
        ("community", "market", "district", "forecast_price_next_1h", "EUR/kWh", 4.0),
    )
    for sensor, channel, table, name, unit, value in forecast_fields:
        specs["tables"][table]["features"].append(name)
        values = payload["tables"][table]
        payload["tables"][table] = np.column_stack((values, np.full(len(values), value)))
        declaration["sensors"][sensor]["channels"][channel]["observations"][name] = {
            "unit": unit, "policy_input": True,
        }
    interfaces = write_typed_interfaces(tmp_path / "interfaces")
    (interfaces / f"{site}.yaml").write_text(yaml.safe_dump(declaration))
    tic = TypedInterfaceCompiler(contract_version="ti_marl_v1", typed_interfaces_dir=interfaces)
    tic.attach_entity_specs(specs, seconds_per_time_step=900)
    frame = tic.adapter.to_frame(payload)
    snapshot = tic.compile_frame(frame)
    parts = {part.observation_id: part for part in snapshot.parts_for(site)}
    for _, channel, table, name, _, value in forecast_fields:
        entity = next(entity for entity in frame.entities if entity.entity_type == table)
        if channel in admitted:
            assert parts[name].valid and parts[name].values == (value,)
            assert entity.values[name] == value
        else:
            assert not parts[name].valid
            assert name not in entity.values


@pytest.mark.parametrize("successor_session", [None, "other", "same", "other_at_same_port"])
def test_removed_charger_preserves_open_commitment_without_an_executable_port(tmp_path, successor_session):
    site = "Building_1"
    interfaces = write_typed_interfaces(tmp_path / "interfaces")
    declaration = typed_interface_payload(site)
    fields = {
        "connected_ev_required_soc_departure": ("fraction", 0.8),
        "connected_ev_battery_capacity_kwh": ("kWh", 40.0),
        "hours_until_departure": ("h", 0.75),
    }
    channel = declaration["sensors"]["charger_1"]["channels"]["ev_state"]["observations"]
    channel.update({name: {"unit": unit, "policy_input": True} for name, (unit, _) in fields.items()})
    (interfaces / f"{site}.yaml").write_text(yaml.safe_dump(declaration))
    specs = entity_specs()
    payload = entity_payload()
    specs["tables"]["charger"]["features"].extend(fields)
    payload["tables"]["charger"] = np.column_stack(
        (payload["tables"]["charger"], [[value for _, value in fields.values()]])
    )
    def new_compiler():
        tic = TypedInterfaceCompiler(contract_version="ti_marl_v1", typed_interfaces_dir=interfaces)
        tic.attach_entity_specs(specs, seconds_per_time_step=900)
        return tic

    tic = new_compiler()
    native_charger = SimpleNamespace(
        connected_electric_vehicle=object(),
        charger_simulation=SimpleNamespace(electric_vehicle_session_id=["same"]),
    )
    env = SimpleNamespace(
        topology_mode="dynamic",
        _topology_service=SimpleNamespace(
            active_member_ids_at=lambda _step: (site,),
            active_chargers_at=lambda _step, _site: {"charger_1": native_charger},
        ),
    )
    payload = SimulatorAdapter(env)._with_connected_sessions(payload)
    active = tic.compile(payload)
    group = next(group for group in active.groups_for(site) if group.group_type == "ev_session")
    assert group.enabled
    observed = {part.observation_id: part for part in active.parts_for(site) if part.sensor_id == "charger_1"}
    for name in fields:
        assert name in observed
        assert observed[name].valid, observed[name]
    frame = tic.adapter.to_frame(payload)
    original = next(item for item in frame.entities if item.entity_type == "charger")
    assert original.connected_ev_session_id == "same"
    removed = replace(
        frame, sequence=1, timestamp_seconds=900, topology_version=1,
        entities=tuple(item for item in frame.entities if item.entity_type != "charger"),
        samples=tuple(item for item in frame.samples if item.sensor_id != "charger_1"),
    )
    snapshot = tic.compile_frame(removed)
    retired = next(item for item in snapshot.groups_for(site) if item.group_id == group.group_id)
    assert retired.retired_pending_service
    assert retired.pending_service_kwh == pytest.approx((0.8 - 0.4) * 40)
    assert not retired.enabled
    assert [port.mode for port in retired.ports] == ["IDLE"]
    bundle = LocalActionBundle(site, (ActionDecision(group.group_id, "CHARGE_EV", 1.0, 0),))
    assert TypedCommandBuilder().build(snapshot, (bundle,)) == ()
    codec = CityLearnTypedActionCodec()
    codec.attach(
        building_names=(site,), action_names=(("electrical_storage",),),
        action_space=(SimpleNamespace(low=(-1.0,), high=(1.0,)),),
    )
    assert codec.encode(snapshot, (bundle,)) == [[0.0]]
    assert all(group.group_id not in limit.member_group_ids for limit in snapshot.constraints)

    restarted = new_compiler()
    restarted.load_checkpoint_state(tic.checkpoint_state())
    middle_frame = replace(removed, sequence=2, timestamp_seconds=1800)
    if successor_session is None:
        middle = restarted.compile_frame(middle_frame).groups_for(site)
    elif successor_session == "other_at_same_port":
        replacement = replace(original, connected_ev_session_id="other")
        restored = replace(
            frame, sequence=2, timestamp_seconds=1800, topology_version=2,
            entities=tuple(replacement if item == original else item for item in frame.entities),
        )
        middle_snapshot = restarted.compile_frame(restored)
        middle = middle_snapshot.groups_for(site)
        pending = [item for item in middle if item.retired_pending_service]
        assert len(pending) == 1
        assert pending[0].group_id != group.group_id
        assert pending[0].pending_service_kwh == retired.pending_service_kwh
        assert TypedCommandBuilder().build(
            middle_snapshot, (LocalActionBundle(site, (ActionDecision(pending[0].group_id, "CHARGE_EV", 1.0, 0),)),)
        ) == ()
        both = restarted.compile_frame(replace(removed, sequence=2, timestamp_seconds=1801)).groups_for(site)
        assert sorted(item.pending_service_kwh for item in both if item.retired_pending_service) == pytest.approx([16, 16])
    else:
        next_group = replace(
            group, group_id=f"{site}:charger_2", module_id="charger_2",
            adapter_target_entity_id=f"{site}/charger_2",
        )
        successor = replace(original, entity_id=next_group.adapter_target_entity_id, connected_ev_session_id=successor_session)
        middle = restarted._keep_pending_chargers(
            replace(middle_frame, entities=(*middle_frame.entities, successor)), (next_group,), {},
        )
        if successor_session == "same":
            # Identity alone is sufficient to move the last measured obligation.
            second_removal = restarted._keep_pending_chargers(
                replace(removed, sequence=2, timestamp_seconds=1801), (), {},
            )
            (retired_successor,) = second_removal
            assert retired_successor.group_id == next_group.group_id
            assert retired_successor.pending_service_kwh == retired.pending_service_kwh
    assert (group.group_id in {item.group_id for item in middle}) == (successor_session != "same")
    due = restarted.compile_frame(replace(removed, sequence=3, timestamp_seconds=2700))
    if successor_session != "other_at_same_port":
        assert group.group_id not in {item.group_id for item in due.groups_for(site)}
    else:
        assert {item.group_id for item in due.groups_for(site) if item.retired_pending_service} == {group.group_id}
    tic.reset_runtime_state()
    assert group.group_id not in {item.group_id for item in tic.compile_frame(removed).groups_for(site)}


def test_connection_availability_actuator_and_community_loss_have_distinct_closure(tmp_path):
    status = stuck_sensor_status(duration=1, age=1)
    status["sensor_channels"] = []
    status["active_events"] = []
    status["asset_connections"] = [
        {
            "source_type": "charger",
            "source_id": "Building_1/charger_1",
            "target_type": "ev",
            "target_id": None,
            "connection": "DISCONNECTED",
            "availability": "AVAILABLE",
            "quality": "NOMINAL",
            "event_ids": [],
        }
    ]
    status["asset_availability"] = [
        {
            "event_id": "storage-down",
            "event_ids": ["storage-down"],
            "target_type": "storage",
            "target_id": "Building_2/electrical_storage",
            "target_feature": "both",
            "availability": "UNAVAILABLE",
            "connection": "NOT_APPLICABLE",
            "quality": "INVALID",
            "fault_mode": "unavailable",
        }
    ]
    status["actuator_channels"] = [
        {
            "event_id": "storage-actuator",
            "event_ids": ["storage-actuator"],
            "target_type": "storage",
            "target_id": "Building_1/electrical_storage",
            "target_feature": "electrical_storage",
            "availability": "UNAVAILABLE",
            "connection": "NOT_APPLICABLE",
            "quality": "INVALID",
            "fault_mode": "dropout",
        }
    ]
    status["communication_links"] = [
        {
            "event_id": "cloud-loss",
            "event_ids": ["cloud-loss"],
            "target_type": "district",
            "target_id": "district_0",
            "target_feature": "electricity_pricing",
            "availability": "UNAVAILABLE",
            "connection": "NOT_APPLICABLE",
            "quality": "INVALID",
            "fault_mode": "missing",
        }
    ]
    snapshot = compiler(tmp_path).compile(entity_payload(runtime_status=status))
    domains = {item.event_domain for item in snapshot.fault_evidence}
    assert {
        EventDomain.ASSET_CONNECTION,
        EventDomain.ASSET_AVAILABILITY,
        EventDomain.ACTUATOR_CHANNEL,
        EventDomain.COMMUNICATION_LINK,
    } <= domains

    charger = next(group for group in snapshot.action_groups if group.group_type == "ev_session")
    assert charger.enabled
    assert all(not port.valid for port in charger.ports if port.mode != "IDLE")
    storage_1 = next(group for group in snapshot.action_groups if group.group_id == "Building_1:battery_1")
    assert not storage_1.enabled
    assert all(not port.valid for port in storage_1.ports if port.mode != "IDLE")
    storage_2 = next(group for group in snapshot.action_groups if group.group_id == "Building_2:battery_1")
    assert not storage_2.enabled
    assert any(part.valid for part in snapshot.parts_for("Building_1") if part.semantic_type != "community_signal")
    assert all(not part.valid for part in snapshot.parts_for("Building_1") if part.semantic_type == "community_signal")


@pytest.mark.parametrize(("feature", "live"), [("max_charging_power_kw", 11.0), ("min_charging_power_kw", 3.0)])
def test_stale_charger_rating_cannot_emit_a_normalized_command(tmp_path, feature, live):
    specs = entity_specs()
    payload = entity_payload()
    features = specs["tables"]["charger"]["features"]
    if feature in features:
        payload["tables"]["charger"][0, features.index(feature)] = live
    else:
        features.append(feature)
        payload["tables"]["charger"] = np.column_stack((payload["tables"]["charger"], [live]))
    tic = compiler(tmp_path, specs)
    snapshot = tic.compile(payload)
    group = next(group for group in snapshot.groups_for("Building_1") if group.group_type == "ev_session")
    port = next(port for port in group.ports if port.mode == "CHARGE_EV")
    assert not port.valid and port.upper_bound == 0.0
    assert "charger_rating_mismatch" in port.invalid_reasons
    bundle = LocalActionBundle("Building_1", (ActionDecision(group.group_id, "CHARGE_EV", 1.0, 0),))
    (command,) = TypedCommandBuilder().build(snapshot, (bundle,))
    assert command.value == 0.0


def test_recovery_hysteresis_prevents_instant_healthy_transition(tmp_path):
    tic = compiler(tmp_path)
    tic.compile(entity_payload(time_step=8, runtime_status=stuck_sensor_status(duration=8, age=8)))
    nominal = entity_payload(time_step=9)
    first = tic.compile(nominal)
    recovered_subject = next(
        item for item in first.health if item.subject_id.startswith("SENSOR_CHANNEL:building:Building_1")
    )
    assert recovered_subject.state == HealthState.DEGRADED
    second = tic.compile(entity_payload(time_step=10))
    assert next(item for item in second.health if item.subject_id == recovered_subject.subject_id).state == HealthState.HEALTHY


def test_recovery_preserves_the_failed_channels_safety_criticality(tmp_path):
    status = stuck_sensor_status(duration=1, age=1)
    status["active_events"] = []
    status["sensor_channels"] = []
    status["actuator_channels"] = [
        {
            "event_id": "actuator-loss",
            "event_ids": ["actuator-loss"],
            "fault_mode": "dropout",
            "target_type": "storage",
            "target_id": "Building_1/electrical_storage",
            "target_feature": "electrical_storage",
            "availability": "UNAVAILABLE",
            "connection": "NOT_APPLICABLE",
            "quality": "INVALID",
        }
    ]
    tic = compiler(tmp_path)
    failed = tic.compile(entity_payload(time_step=0, runtime_status=status))
    subject = next(
        item
        for item in failed.health
        if item.subject_id.startswith("ACTUATOR_CHANNEL:storage:Building_1")
    )
    assert subject.criticality == "safety"
    assert subject.state == HealthState.MISSING

    recovering = tic.compile(entity_payload(time_step=0))
    assessment = next(item for item in recovering.health if item.subject_id == subject.subject_id)
    assert assessment.criticality == "safety"
    assert assessment.state == HealthState.DEGRADED
    recovered = tic.compile(entity_payload(time_step=1))
    assessment = next(item for item in recovered.health if item.subject_id == subject.subject_id)
    assert assessment.criticality == "safety"
    assert assessment.state == HealthState.HEALTHY


def test_identical_facts_produce_identical_snapshot_hash(tmp_path):
    payload = entity_payload()
    first = compiler(tmp_path / "first").compile(deepcopy(payload))
    second = compiler(tmp_path / "second").compile(deepcopy(payload))
    assert first.snapshot_hash == second.snapshot_hash


def test_snapshot_hash_is_cached_after_first_canonicalisation(tmp_path, monkeypatch):
    tic = compiler(tmp_path)
    snapshot = tic.compile(entity_payload())

    from algorithms.ti_marl.contracts import models

    original = models.content_hash
    calls = 0

    def counting_content_hash(value):
        nonlocal calls
        calls += 1
        return original(value)

    monkeypatch.setattr(models, "content_hash", counting_content_hash)
    first = snapshot.snapshot_hash
    second = snapshot.snapshot_hash

    assert first == second
    assert calls == 1


def test_unknown_active_entity_type_is_not_controlled_automatically(tmp_path):
    specs = entity_specs()
    specs["tables"]["mystery_asset"] = {"ids": ["x"], "features": ["value"]}
    payload = entity_payload()
    payload["tables"]["mystery_asset"] = [[1.0]]
    snapshot = compiler(tmp_path, specs).compile(payload)
    assert all(group.module_id != "x" for group in snapshot.action_groups)


def test_ambiguous_asset_binding_fails_safely(tmp_path):
    payload = entity_payload()
    payload["edges"]["building_to_storage"] = payload["edges"]["building_to_storage"].copy()
    payload["edges"]["building_to_storage"][1, 1] = 0
    with pytest.raises(ValueError, match="ambiguous binding"):
        compiler(tmp_path).compile(payload)


def test_session_replacement_rebinds_stable_charger_without_stale_ev_identity(tmp_path):
    tic = compiler(tmp_path)
    first = tic.compile(entity_payload())
    assert any(entity.entity_id == "EV_1" for entity in first.entities)

    next_specs = entity_specs()
    next_specs["tables"]["ev"]["ids"] = ["EV_2"]
    next_payload = entity_payload(time_step=1, topology_version=1)
    next_payload["meta"]["runtime_status"]["asset_connections"][0]["target_id"] = "EV_2"
    tic.attach_entity_specs(next_specs, seconds_per_time_step=900)
    following = tic.compile(next_payload)
    ev_ids = {entity.entity_id for entity in following.entities if entity.entity_type == "ev"}
    assert ev_ids == {"EV_2"}
    assert any(
        group.module_id == "charger_1"
        and group.adapter_target_entity_id == "Building_1/charger_1"
        for group in following.action_groups
    )


def test_session_replacement_does_not_recompile_stable_action_structure(tmp_path):
    tic = compiler(tmp_path)
    tic.compile(entity_payload())

    next_specs = entity_specs()
    next_specs["tables"]["ev"]["ids"] = ["EV_2"]
    next_payload = entity_payload(time_step=1)
    next_payload["tables"]["ev"] = next_payload["tables"]["ev"].copy()
    next_payload["meta"]["runtime_status"]["asset_connections"][0][
        "target_id"
    ] = "EV_2"
    tic.attach_entity_specs(next_specs, seconds_per_time_step=900)

    following = tic.compile(next_payload)

    assert tic.structure_recompilations == 1
    assert {entity.entity_id for entity in following.entities if entity.entity_type == "ev"} == {
        "EV_2"
    }


def test_same_version_controlled_asset_change_recompiles_structure(tmp_path):
    tic = compiler(tmp_path)
    tic.compile(entity_payload())

    next_specs = entity_specs()
    next_specs["tables"]["storage"]["ids"] = ["Building_1/storage_2"]
    next_payload = entity_payload(time_step=1)
    tic.attach_entity_specs(next_specs, seconds_per_time_step=900)
    tic.compile(next_payload)

    assert tic.structure_recompilations == 2


def test_dependency_cycles_and_conflicts_are_rejected():
    with pytest.raises(ValueError, match="cycle"):
        validate_dependency_graph(
            [
                {"source_kind": "a", "target_group_type": "b", "consequence": "disable_group"},
                {"source_kind": "b", "target_group_type": "a", "consequence": "disable_group"},
            ]
        )
    with pytest.raises(ValueError, match="conflict"):
        validate_dependency_graph(
            [
                {"source_kind": "a", "target_group_type": "b", "consequence": "disable_group"},
                {"source_kind": "a", "target_group_type": "b", "consequence": "invalidate_non_idle_ports"},
            ]
        )


def _accepted_service_frame(directory):
    site = "Building_1"
    declaration = typed_interface_payload(site)
    specs = entity_specs((site,))
    payload = entity_payload((site,))
    payload["meta"]["algorithms_connected_ev_sessions"] = {f"{site}/charger_1": "session-1"}
    for sensor, table, channel, fields in (
        ("charger_1", "charger", "ev_state", {
            "connected_ev_required_soc_departure": ("fraction", 0.47),
            "connected_ev_battery_capacity_kwh": ("kWh", 40.0),
            "hours_until_departure": ("h", 0.75),
            "charge_efficiency_at_max_ratio": ("fraction", 1.0),
            "available_charge_energy_kwh_step": ("kWh", 1.0),
        }),
        ("deferrable_1", "deferrable_appliance", "schedule", {
            "cycle_duration_steps": ("count", 1.0), "cycle_peak_power_kw": ("kW", 1.5),
            "remaining_duration_steps": ("count", 0.0), "current_step_power_kw": ("kW", 0.0),
            "start_power_kw": ("kW", 1.5), "hours_until_deadline": ("h", 0.5),
        }),
    ):
        channel = declaration["sensors"][sensor]["channels"][channel]["observations"]
        channel.update({name: {"unit": unit, "policy_input": True} for name, (unit, _) in fields.items()})
        specs["tables"][table]["features"].extend(fields)
        payload["tables"][table] = np.column_stack((payload["tables"][table], [[v for _, v in fields.values()]]))
    declaration["actuators"]["charger_1"]["reservation_profile"] = {
        "battery_efficiency": 1.0, "hourly_loss": 0.0, "ev_battery_rating_kw": 7.0,
        "ev_taper_start_soc": 0.9, "ev_taper_at_full": 0.25,
    }
    directory.mkdir()
    (directory / f"{site}.yaml").write_text(yaml.safe_dump(declaration))
    compiler = TypedInterfaceCompiler(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
    compiler.attach_entity_specs(specs, seconds_per_time_step=900)
    return compiler, compiler.adapter.to_frame(payload)


def _service_interval(frame, step, *, missing=(), readings=None, session="session-1"):
    values = {"hours_until_departure": 0.75 - step / 4, "hours_until_deadline": 0.5 - step / 4}
    values.update(readings or {})
    return replace(
        frame, sequence=step, timestamp_seconds=900 * step,
        entities=tuple(replace(e, connected_ev_session_id=session) if e.entity_type == "charger" else e
                       for e in frame.entities),
        samples=tuple(replace(s, value=(values.get(s.observation_id, s.value[0]),), timestamp_seconds=900 * step)
                      for s in frame.samples if s.observation_id not in missing),
    )


def _reservation_for_group(frame, kind):
    from algorithms.ti_marl.contracts.models import LocalConstraint
    from algorithms.ti_marl.runtime.reservation import SiteReservation

    group = next(group for group in frame.action_groups if group.group_type == kind)
    limit = LocalConstraint("test-branch", group.owner_agent_id, "group_import_limit_kw", upper_bound=4.0)
    snapshot = replace(frame, action_groups=(group,), constraints=(limit,))
    return group, SiteReservation.from_snapshot(snapshot, group.owner_agent_id)


@pytest.mark.parametrize(("kind", "missing", "active"), [
    ("ev_session", ("connected_ev_required_soc_departure", "hours_until_departure"), "CHARGE_EV"),
    ("deferrable", ("pending", "cycle_duration_steps", "hours_until_deadline"), "START"),
])
def test_accepted_service_survives_missing_observation_and_keeps_flexible_choices(
    tmp_path, kind, missing, active,
):
    compiler, frame = _accepted_service_frame(tmp_path / "interfaces")
    compiler.compile_frame(_service_interval(frame, 0))
    saved = compiler.checkpoint_state()
    compiler.reset_runtime_state()
    compiler.load_checkpoint_state(saved)
    for step in (1, 2):
        snapshot = compiler.compile_frame(_service_interval(frame, step, missing=missing))
        group, reservation = _reservation_for_group(snapshot, kind)
        assert not group.forced_mode
        assert reservation.protected[group.group_id] == pytest.approx(1.0)
        modes = set(reservation.admissible_modes(group.group_id))
        assert active in modes
        assert ("IDLE" in modes) == (step == 1)
        original = next(p for p in snapshot.observation_parts if p.observation_id == missing[0])
        retained = next(p for p in snapshot.observation_parts if p.observation_id == "accepted_" + missing[0])
        assert not original.valid and retained.valid and retained.age_seconds == step * 900


def test_retained_terms_require_the_same_service_and_fresh_physical_evidence(tmp_path):
    compiler, frame = _accepted_service_frame(tmp_path / "interfaces")
    compiler.compile_frame(_service_interval(frame, 0))
    checkpoint = compiler.snapshot_state()
    swapped = compiler.compile_frame(_service_interval(
        frame, 1, missing=("connected_ev_required_soc_departure",), session="another-session",
    ))
    assert not next(g for g in swapped.action_groups if g.group_type == "ev_session" and g.enabled).retained_service
    compiler.restore_state(checkpoint)
    cancelled = compiler.compile_frame(_service_interval(frame, 1, readings={"pending": 0.0}))
    group, reservation = _reservation_for_group(cancelled, "deferrable")
    assert group.group_id not in reservation.diagnostics["requested_service"]
    next_frame = compiler.compile_frame(_service_interval(frame, 2, missing=("pending",)))
    assert not next(g for g in next_frame.action_groups if g.group_type == "deferrable").retained_service
    stale_soc = compiler.compile_frame(_service_interval(
        frame, 2, missing=("connected_ev_soc", "connected_ev_required_soc_departure"),
    ))
    group, reservation = _reservation_for_group(stale_soc, "ev_session")
    assert reservation.diagnostics["service_status"][group.group_id] == "service_state_unavailable"
    assert group.group_id not in reservation.protected


def test_moved_session_has_one_commitment_while_the_original_socket_stays_installed(tmp_path):
    compiler, frame = _accepted_service_frame(tmp_path / "interfaces")
    first = compiler.compile_frame(_service_interval(frame, 0))
    original = next(g for g in first.action_groups if g.group_type == "ev_session")
    destination = replace(original, group_id="Building_1:charger_2", module_id="charger_2",
                          adapter_target_entity_id="Building_1/charger_2")
    charger = next(e for e in frame.entities if e.entity_type == "charger")
    vacant = replace(charger, connected_ev_id=None, connected_ev_session_id=None)
    successor = replace(charger, entity_id=destination.adapter_target_entity_id)
    changed = replace(frame, sequence=1, timestamp_seconds=900, entities=(vacant, successor))
    measured = {(original.owner_agent_id, original.module_id): {"connected_state": 0.0},
                (destination.owner_agent_id, destination.module_id): {"connected_state": 1.0}}
    compiler._keep_pending_chargers(changed, (original, destination), measured)
    removed = replace(changed, sequence=2, timestamp_seconds=1800, entities=())
    retired, = compiler._keep_pending_chargers(removed, (), {})
    assert retired.retired_pending_service and retired.group_id == destination.group_id
    assert retired.pending_service_kwh == pytest.approx((0.47 - 0.4) * 40)


def test_running_programme_survives_lost_flag_only_with_corroborating_readings(tmp_path):
    compiler, frame = _accepted_service_frame(tmp_path / "interfaces")
    compiler.compile_frame(_service_interval(frame, 0, readings={
        "pending": 0.0, "running": 1.0, "remaining_duration_steps": 3.0, "current_step_power_kw": 1.5,
    }))
    same_cycle = _service_interval(frame, 1, missing=("running",), readings={
        "pending": 0.0, "remaining_duration_steps": 2.0, "current_step_power_kw": 1.5,
    })
    state = compiler.checkpoint_state()
    confirmed = compiler.compile_frame(same_cycle)
    group, reservation = _reservation_for_group(confirmed, "deferrable")
    assert reservation.diagnostics["service_status"][group.group_id] == "running_programme"
    assert reservation.units[group.group_id].programme_kw == (1.5, 1.5)
    assert set(reservation.admissible_modes(group.group_id)) == {"IDLE"}

    from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable

    for changed in (
        replace(same_cycle, samples=tuple(s for s in same_cycle.samples if s.observation_id != "current_step_power_kw")),
        _service_interval(frame, 1, missing=("running",), readings={"pending": 0.0, "remaining_duration_steps": 3.0}),
        _service_interval(frame, 3, missing=("running",), readings={"pending": 0.0, "remaining_duration_steps": 1.0}),
    ):
        compiler.load_checkpoint_state(state)
        with pytest.raises(ReservationUnavailable, match="unknown running programme state"):
            _reservation_for_group(compiler.compile_frame(changed), "deferrable")
