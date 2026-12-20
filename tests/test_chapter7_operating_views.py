"""Public operating evidence and fixed-policy fallback on synthetic records."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from algorithms.agents.baseline_policies import RBCSmartLocalPolicy
from algorithms.agents.rbc_agent import ElectricalServiceInfo
from algorithms.comparators.constructor import ConstructorPriceRule
from algorithms.comparators.hybrid_layout import (
    GROUP_WIDTH,
    InventoryLayout,
    Slot,
    group_features,
    outlook_vector,
    topology_vector,
)
from algorithms.comparators.interface import ComparatorView
from algorithms.comparators.nominal_forecasts import build_nominal_forecast_archive
from algorithms.comparators.observed_view import release_parts
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.comparators.rule_inputs import RuleInputs
from algorithms.ti_marl.contracts.enums import HealthState
from algorithms.ti_marl.contracts.models import (
    ActionDecision,
    LocalActionBundle,
    LocalConstraint,
    ObservationPart,
)
from algorithms.ti_marl.runtime.reservation import SiteReservation
from algorithms.ti_marl.runtime.reservation_solver import ReservationUnavailable
from tests.test_ti_marl_reservation import example
from tests.ti_marl_fixtures import (
    entity_payload,
    entity_specs,
    stuck_sensor_status,
    write_typed_interfaces,
)


def test_constructor_identity_uses_calibration_values_across_scenarios(tmp_path):
    from algorithms.registry import build_execution_unit
    from algorithms.runtime.evaluation import policy_digest
    from algorithms.ti_marl.runtime.forecasts import load_native_calibration

    interfaces = write_typed_interfaces(tmp_path / "interfaces", ("home",))
    bindings = tmp_path / "bindings.yaml"
    bindings.write_text("{}")

    def identity(name, margin=2.0, demand=1.0, threshold=0.6):
        path = tmp_path / f"{name}.json"
        calibration = {
            "schema_sha256": hashlib.sha256(name.encode()).hexdigest(),
            "start_step": 96,
            "margins_kw": {"home": [margin, 0.0]},
            "startup_demand": {
                "step_window": [0, 96],
                "seconds_per_step": 900,
                "unit": "kW",
                "sites": {"home": [demand] * 96},
            },
        }
        path.write_text(json.dumps(calibration))
        stage = {
            "algorithm": "ConstructorPriceRule",
            "hyperparameters": {
                "typed_interfaces_dir": str(interfaces),
                "simulator_bindings_path": str(bindings),
                "native_forecast_calibration_path": str(path),
                "local_rule": {
                    "thesis_thresholds": {
                        "pv_surplus": 0.025,
                        "local_import": threshold,
                        "low_headroom": 0.2,
                    }
                },
            },
        }
        unit = build_execution_unit({"pipeline": [stage]})
        before = policy_digest(unit)
        # After attachment the episode uses the values already in memory.
        unit.native_margins, unit.startup_demand = load_native_calibration(path)
        unit._attachment = {}
        path.unlink()
        assert policy_digest(unit) == before
        return before

    normal = identity("normal")
    assert normal == identity("disturbed")
    assert normal != identity("normal", margin=3.0)
    assert normal != identity("normal", demand=0.5)
    assert normal != identity("normal", threshold=0.7)


def test_hybrid_forecasts_expose_only_values_admitted_to_the_policy():
    curve = NS(
        values=np.full((3, 96), 40.0), quality=np.ones((3, 96)),
        policy_values=np.ones((3, 96)), policy_quality=np.ones((3, 96)),
        issued_at_seconds=0.0, received_at_seconds=0.0,
    )
    before = outlook_vector(curve, 0)
    curve.values *= 3
    np.testing.assert_array_equal(outlook_vector(curve, 0), before)
    curve.policy_quality[0, 0] = 0.0
    assert before[0] != 0 and outlook_vector(curve, 0)[0] == 0


def test_nominal_forecast_preparation_requires_the_expected_bytes(tmp_path, monkeypatch):
    manifest = tmp_path / "stage1.nominal-forecasts.json"
    output = tmp_path / "issued.jsonl"
    contents = b'{"site":"example"}\n'
    record = {
        "version": "algorithms.nominal-forecast-preparation.v1",
        "first_step": 0,
        "last_step": 6,
        "archive_sha256": hashlib.sha256(contents).hexdigest(),
    }
    manifest.write_text(json.dumps(record))

    def prepare(schema, dest, first, last, calibration_end, *, history_schema, frozen_calibration):
        assert (first, last, calibration_end) == (0, 6, None)
        assert schema == tmp_path / "schema.json"
        assert history_schema == tmp_path / "forecast-history/schema.json"
        assert frozen_calibration == tmp_path / "forecast-calibration.json"
        dest.write_bytes(contents)

    monkeypatch.setattr("algorithms.forecasting.reference_archive.prepare", prepare)
    build_nominal_forecast_archive(manifest, output)
    assert output.read_bytes() == contents
    output.unlink()

    manifest.write_text(json.dumps({**record, "archive_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="Prepared forecasts do not match"):
        build_nominal_forecast_archive(manifest, output)
    assert not output.exists()


def reading(sensor, kind, field, value, *, valid=True):
    return ObservationPart(
        f"home:{sensor}:{field}",
        "home",
        "home/" + sensor,
        "local_energy",
        (field,),
        (value,),
        HealthState.HEALTHY if valid else HealthState.MISSING,
        valid=valid,
        sensor_id=sensor,
        sensor_type=kind,
        channel_id="state",
        observation_id=field,
        policy_input=True,
    )


def test_real_compiler_uses_the_causal_boundary_without_starting_a_simulator(tmp_path):
    entries = ("Building_1", "Building_2")
    compiler = ComparatorCompiler(
        contract_version="ti_marl_v1",
        typed_interfaces_dir=write_typed_interfaces(tmp_path / "interfaces", entries),
    )
    compiler.attach_entity_specs(entity_specs(entries), seconds_per_time_step=900.0)
    snapshot = compiler.compile(entity_payload(entries))
    corrupted = entity_payload(entries)
    status = stuck_sensor_status(duration=2, age=2)
    status["sensor_channels"][0]["fault_mode"] = None
    corrupted["meta"]["runtime_status"] = status
    hidden = compiler.compile(corrupted)
    assert not any(
        e.fault_mode == "stuck" or "sensor-stuck" in e.event_ids for e in hidden.fault_evidence
    )
    assert snapshot.action_groups
    assert all(not e.values and e.entity_type != "ev" for e in snapshot.entities)
    assert all(p.sensor_type != "ev_session" and p.policy_input for p in snapshot.observation_parts)
    assert all(len(group_features(g)) == GROUP_WIDTH for g in snapshot.action_groups)
    layout = InventoryLayout(snapshot)
    assert InventoryLayout.from_signature(layout.signature).signature == layout.signature


def test_released_surplus_bounds_and_ev_deficit_follow_only_public_readings():
    def site(field, value, valid=True):
        return reading("self", "building_meter", field, value, valid=valid)

    def charger(field, value, valid=True):
        return reading("plug", "bidirectional_ev_charger", field, value, valid=valid)

    registry = NS(
        for_agent=lambda _: NS(
            constraints={"grid_import": {"max": 10.0}, "grid_export": {"max": 6.0}},
            sensors=(NS(sensor_type="pv_monitor", sensor_id="pv"),),
            actuators=(),
        )
    )
    parts = [
        site("non_shiftable_load", 1.0),
        site("solar_generation", 2.0),
        site("charging_building_headroom_kw", 99),
        site("charging_building_export_headroom_kw", 99),
        site("pv_surplus_power_kw", 100),
        reading("pv", "pv_monitor", "installed_power_kw", 8),
        charger("connected_state", 1),
        charger("connected_ev_soc", 0.4),
        charger("connected_ev_battery_capacity_kwh", 50),
        charger("connected_ev_required_soc_departure", 0.7),
        charger("max_charging_power_kw", 10),
        charger("connected_ev_departure_time_step", 12),
        charger("hours_until_departure", 999),
        charger("required_average_power_kw", 999),
        charger("energy_to_required_soc_kwh", 111),
        charger("charging_slack_kw", 111),
        charger("charging_priority_ratio", 111),
        reading("other", "ev_session", "soc", 0.99),
        site("robustness_active", 1),
        site("forecast_load_next_1h_kw", 999),
        site("forecast_pv_next_1h_kw", 6),
        charger("available_charge_action_normalized", 0.345),
        charger("incoming_ev_estimated_soc_arrival", 0.99),
    ]

    def values(parts):
        return {p.observation_id: p for p in release_parts(parts, registry, seconds=900, now=2)}

    observed = values(parts)
    assert {
        k
        for k in observed
        if ("forecast" in k and observed[k].policy_input)
        or "incoming" in k
        or "robustness" in k
        or k in {"soc", "available_charge_action_normalized"}
    } == {"forecast_load_next_1h_kw", "forecast_pv_next_1h_kw"}
    assert observed["forecast_load_next_1h_kw"].values == (999,)
    assert observed["forecast_pv_next_1h_kw"].values == (6,)
    for name, value in (
        ("pv_surplus_power_kw", 4.0),
        ("charging_building_headroom_kw", 14.0),
        ("charging_building_export_headroom_kw", 2.0),
        ("energy_to_required_soc_kwh", 15.0),
        ("hours_until_departure", 3.0),
        ("required_average_power_kw", 5.0),
        ("charging_slack_kw", 5.0),
        ("charging_priority_ratio", 0.5),
    ):
        assert observed[name].values == pytest.approx((value,))
    lost_pv = values(
        [replace(p, valid=False) if p.observation_id == "solar_generation" else p for p in parts]
    )
    assert not lost_pv["pv_surplus_power_kw"].valid
    assert lost_pv["charging_building_headroom_kw"].values == (6.0,)
    assert lost_pv["charging_building_export_headroom_kw"].values == (2.0,)
    lost = values(
        [
            replace(p, valid=False)
            if p.observation_id in {"connected_ev_soc", "non_shiftable_load"}
            else p
            for p in parts
        ]
    )
    for name in (
        "energy_to_required_soc_kwh",
        "required_average_power_kw",
        "charging_building_headroom_kw",
        "charging_building_export_headroom_kw",
    ):
        assert not lost[name].valid


@pytest.mark.parametrize(("seconds", "expected_kw"), [(900, 8.0), (1800, 4.0)])
def test_actor_inputs_preserve_physical_units_calendar_and_service_state(seconds, expected_kw):
    from algorithms.comparators.observation_features import reading_features
    from algorithms.ti_marl.policy.networks import TypedSnapshotEncoder

    def meter(sensor, kind, key, value, unit, valid=True):
        return replace(reading(sensor, kind, key, value, valid=valid), unit=unit)

    public = [
        meter("self", "building_meter", "non_shiftable_load", 2, "kWh"),
        meter("district", "community_aggregate_service", "hour_sin", -0.75, "scalar"),
        meter("district", "community_aggregate_service", "day_type", 8, "index"),
        meter("district", "community_aggregate_service", "is_weekend", 1, "boolean"),
        meter("district", "community_aggregate_service", "dr_active", 1, "boolean"),
        meter("district", "community_aggregate_service", "dr_direction", -1, "index"),
        meter("district", "community_aggregate_service", "dr_target_power_kw", 5, "kW"),
        meter("district", "community_aggregate_service", "dr_baseline_power_kw", 0, "kW"),
        meter("district", "community_aggregate_service", "dr_baseline_valid", 1, "boolean"),
        meter("plug", "bidirectional_ev_charger", "connected_state", 1, "boolean"),
        meter("plug", "bidirectional_ev_charger", "connected_ev_soc", 0.4, "fraction"),
        meter("plug", "bidirectional_ev_charger", "connected_ev_required_soc_departure", 0.7, "fraction"),
        meter("plug", "bidirectional_ev_charger", "connected_ev_departure_time_step", 8, "timestamp"),
        meter("plug", "bidirectional_ev_charger", "hours_until_departure", 999, "h"),
        meter("washer", "deferrable_appliance", "pending", 1, "boolean"),
        meter("washer", "deferrable_appliance", "can_start", 1, "boolean"),
        meter("washer", "deferrable_appliance", "latest_start_time_step", 18, "timestamp"),
        meter("washer", "deferrable_appliance", "deadline_time_step", 26, "timestamp"),
        meter("washer", "deferrable_appliance", "hours_until_deadline", 999, "h"),
    ]
    registry = NS(for_agent=lambda _: NS(constraints={}, sensors=(), actuators=()))
    def release(rows):
        return {p.observation_id: p for p in release_parts(rows, registry, seconds=seconds, now=10)}
    by_name = release(public)
    power = by_name["non_shiftable_load_power_kw"]
    assert power.unit == "kW" and power.values == (expected_kw,)
    assert by_name["non_shiftable_load"].values == (2,)
    for name, encoded in {
        "non_shiftable_load_power_kw": np.log1p(expected_kw),
        "hour_sin": -0.75, "day_type": 8, "is_weekend": 1,
        "dr_active": 1, "dr_direction": -1, "dr_target_power_kw": np.log1p(5),
        "dr_baseline_power_kw": 0, "connected_ev_soc": 0.4, "connected_ev_required_soc_departure": 0.7,
        "hours_until_departure": np.log1p(8 * seconds / 3600),
        "pending": 1, "can_start": 1, "hours_until_deadline": np.log1p(16 * seconds / 3600),
    }.items():
        part = by_name[name]
        assert part.valid
        assert TypedSnapshotEncoder._feature_array(part)[0] == pytest.approx(encoded)
        assert reading_features(part)[0] == pytest.approx(encoded)
    # On a zero-based charger the last connected interval is still usable.
    last_slot = release([
        replace(p, values=(0,)) if p.observation_id == "connected_ev_departure_time_step"
        else replace(p, values=(seconds / 3600,)) if p.observation_id == "hours_until_departure"
        else p for p in public
    ])
    assert last_slot["hours_until_departure"].values == (seconds / 3600,)
    unavailable = release([
        replace(p, values=(-1,)) if p.observation_id == "connected_ev_required_soc_departure"
        else replace(p, valid=False) if p.observation_id == "non_shiftable_load"
        else replace(p, values=(0,)) if p.observation_id == "dr_baseline_valid"
        else p for p in public
    ])
    for key in ("connected_ev_required_soc_departure", "dr_baseline_power_kw", "non_shiftable_load_power_kw"):
        assert not unavailable[key].valid and unavailable[key].values == (0,)
        assert reading_features(unavailable[key])[:2] == (0, 0)


def test_published_contract_survives_the_compiler_and_physical_audit(tmp_path):
    import yaml

    from algorithms.runtime.action_audit import _contract_issue
    from algorithms.runtime.simulator import published_service_contracts
    from algorithms.ti_marl.runtime.reservation_metrics import prelimit_exceedance_kwh
    from tests.ti_marl_fixtures import typed_interface_payload

    site = "Building_2"
    source = typed_interface_payload(site, controllable=False)
    source["constraints"] = {
        "grid_import": {"max": 10, "unit": "kW"},
        "phase_import": {"max": {"L1": 10}, "unit": "kW"},
        "background_phase_weights": {"L1": 1.0, "L2": 0.0, "L3": 0.0},
    }
    channels = source["sensors"]["self"]["channels"]
    for field in (
        "charging_phase_L1_power_kw",
        "charging_phase_L1_headroom_kw",
        "available_grid_power",
    ):
        channels["grid"]["observations"][field] = {"unit": "kW", "policy_input": True}
    (tmp_path / f"{site}.yaml").write_text(yaml.safe_dump(source), encoding="utf-8")
    compiler = ComparatorCompiler(contract_version="ti_marl_v1", typed_interfaces_dir=tmp_path)
    specs = entity_specs((site,))
    specs["tables"]["building"]["features"].extend(
        ("charging_phase_L1_power_kw", "charging_phase_L1_headroom_kw", "available_grid_power")
    )
    native = {"total": {"import_kw": 6}, "per_phase": {"L1": {"import_kw": 6}}}
    service = {"limits": native}

    def snapshot(*, measured):
        specs["published_service_contracts"] = published_service_contracts(
            [{"name": site, "electrical_service": service}]
        )
        compiler.attach_entity_specs(specs, seconds_per_time_step=900)
        payload = entity_payload((site,))
        # One measured kWh of demand (4 kW), no PV. Other native derivatives
        # deliberately describe a different underlying meter and must stay hidden.
        payload["tables"]["building"] = np.asarray([[1, 0, 900, 599, 700, 500, 300, measured]])
        return compiler.compile(payload)

    def verify(snap, rating, source_name):
        by_key = {l.constraint_id: l for l in snap.constraints}
        limit = by_key[site + ":charging_headroom_kw"]
        assert (limit.nameplate_kw, limit.rating_source) == (rating, source_name)
        parts = {p.observation_id: p for p in snap.parts_for(site)}
        assert parts["net_power_kw"].values == (4.0,)
        assert parts["charging_phase_L1_headroom_kw"].values == (2.0,)
        if rating is not None:
            assert parts["charging_building_headroom_kw"].values == (rating - 4.0,)
        else:
            assert not parts["charging_building_headroom_kw"].valid
        return prelimit_exceedance_kwh(
            snap, LocalActionBundle(site, ()), step_seconds=900, declared=source["constraints"]
        )

    mounted = snapshot(measured=float("nan"))
    assert verify(mounted, 6, "mounted_electrical_service") == 0
    assert _contract_issue(mounted.electrical_declarations[site], native) is None
    service["available_grid_power"] = "private-future-ratings.parquet"
    missing = snapshot(measured=float("nan"))
    assert verify(missing, None, "unpublished_variable_import") is None
    assert "not published" in _contract_issue(missing.electrical_declarations[site], native)
    published = snapshot(measured=3)
    assert verify(published, 3, "current_available_grid_power") == pytest.approx(0.25)
    assert "differs" in _contract_issue(published.electrical_declarations[site], native)


def test_rules_do_not_recover_private_flattened_values():
    index = {
        "charger::home/plug::connected_ev_soc": 0,
        "ev::private::soc": 1,
        "district__community_net_power_kw": 2,
        "robustness_active": 3,
    }
    rule = NS(_obs_index=[index])
    inputs = RuleInputs(rule)
    inputs.names = ["home"]
    parts = (
        reading("plug", "bidirectional_ev_charger", "connected_ev_soc", 0.55),
        reading("community", "community_aggregate_service", "community_net_power_kw", 8.0),
    )
    snapshot = NS(outlooks=(), parts_for=lambda site: parts)
    (row,) = inputs.observations(snapshot, [[0.99, 0.99, 99.0, 1.0]])
    assert row[[0, 2]].tolist() == [0.55, 8.0]
    assert np.isnan(row[[1, 3]]).all()


def test_constructor_prices_use_the_same_current_site_limits_as_the_local_rule():
    rule = RBCSmartLocalPolicy(
        {
            "algorithm": {
                "hyperparameters": {
                    "thesis_thresholds": {
                        "pv_surplus": 0.1,
                        "local_import": 0.7,
                        "low_headroom": 0.2,
                    }
                }
            }
        }
    )
    rule._agent_buildings = {0: "home"}
    original = {"electrical_service_info": {"home": ElectricalServiceInfo(total_import_kw=10)}}
    inputs = RuleInputs(rule)
    inputs.original_dataset = rule._dataset_info = original
    inputs.names = ()
    snapshot = NS(outlooks=(), electrical_declarations={"home": {"grid_import": {"max": 5}}})

    def read_threshold(rows):
        rule._set_site_thresholds(0)
        return rule.import_peak_threshold_kw

    constructor = NS(rule_inputs=inputs, snapshot=snapshot, _construct_actions=read_threshold)
    assert ConstructorPriceRule.predict(constructor, []) == pytest.approx(3.5)
    assert rule._dataset_info is original


def test_numeric_topology_follows_slots_and_exposes_frozen_bounds():
    a, b = Slot("home:a", "ev_session"), Slot("home:b", "ev_session")
    circuit = LocalConstraint(
        "home:circuit",
        "home",
        "group_import_limit_kw",
        upper_bound=5.0,
        member_group_ids=(a.group_id, b.group_id),
        member_group_coefficients=((a.group_id, 0.33), (b.group_id, 0.67)),
    )
    grid = LocalConstraint(
        "home:charging_headroom_kw",
        "home",
        "charging_headroom_kw",
        upper_bound=4.0,
        nameplate_kw=9.0,
        member_group_ids=(a.group_id,),
    )
    snap = NS(constraints=(circuit, grid), reservation_envelopes={grid.constraint_id: (0.0, 3.0)})
    normal = topology_vector(snap, "home", (a, b), 2, 1)
    reverse = topology_vector(snap, "home", (b, a), 2, 1)
    assert normal[5:7].tolist() == [1, 0] and reverse[5:7].tolist() == [0, 1]
    assert normal[8 * 7 + 5 : 9 * 7] == pytest.approx([0.33, 0.67])
    assert reverse[8 * 7 + 5 : 9 * 7] == pytest.approx([0.67, 0.33])
    assert normal[9 * 7 : 9 * 7 + 6] == pytest.approx([0, 1, np.arcsinh(3), 1, 0, 0])


def test_exogenous_bau_is_fixed_or_reported_uncertified():
    proposal = LocalActionBundle(
        "site",
        (
            ActionDecision("A", "CHARGE_EV", 0.99, 1),
            ActionDecision("B", "CHARGE_EV", 1.5 / 7, 1),
            ActionDecision("W", "START", 1, 1),
        ),
    )
    command = SiteReservation(example()).reconcile(proposal, fixed_group_ids={"B"})
    assert next(d.fraction for d in command.decisions if d.group_id == "B") == pytest.approx(
        1.5 / 7
    )

    def unavailable(_):
        raise ReservationUnavailable("incompatible with exogenous BAU")

    view = NS(
        reservation=unavailable,
        snapshot=NS(groups_for=lambda _: [NS(group_id=d.group_id) for d in proposal.decisions]),
    )
    view.isolate_site = lambda *args: ComparatorView.isolate_site(view, *args)
    result = ComparatorView.reconcile_site(view, proposal, fixed_group_ids={"A"})
    assert result.decisions[0] == proposal.decisions[0]
    assert [d.mode for d in result.decisions[1:]] == ["IDLE", "IDLE"]
    assert result.interventions[0]["verified"] is False


def test_mat_checkpoint_compares_attention_heads_even_with_identical_tensor_shapes(tmp_path):
    from algorithms.comparators.on_policy import OnPolicyLearner
    from tests.test_chapter7_learners import controller

    model, _ = controller("mat", "MAT")
    model.pending_restore = None
    model.learner = OnPolicyLearner(model.network, model.settings)
    state, _ = model.evaluation_policy_state()
    filename = model.save_checkpoint(tmp_path, 0)
    model.settings = model.settings.model_copy(update={"attention_heads": 2})
    changed, _ = model.evaluation_policy_state()
    assert state != changed
    with pytest.raises(ValueError, match="architecture"):
        model.load_checkpoint(filename)


def test_padded_checkpoint_keeps_the_training_columns_on_an_unseen_empty_site(tmp_path):
    import torch

    from algorithms.comparators.hybrid import HybridComparator
    from algorithms.comparators.hybrid_layout import PaddedInventory
    from tests.test_chapter7_learners import settings

    wrapper = HybridComparator.__new__(HybridComparator)
    torch.nn.Module.__init__(wrapper)
    wrapper.family, wrapper.padded = "PaddedMAPPO", True
    wrapper.settings = settings("padded-mappo")
    field = NS(channel_id="equipment", observation_id="installed_power_kw", policy_input=True)
    panel = NS(sensor_id="pv_1", sensor_type="pv_monitor", observations=[field])
    original = PaddedInventory(
        wrapper.settings, NS(interfaces={"train": NS(actuators=[], sensors=[panel])})
    )
    wrapper.layout = PaddedInventory(
        wrapper.settings, NS(interfaces={"deploy": NS(actuators=[], sensors=[])})
    )
    assert original.input_size != wrapper.layout.input_size
    state = {
        "family": wrapper.family,
        "layout": original.signature,
        "acting_settings": wrapper.acting_settings(),
        "training_seed": 17,
        "chapter7_schema": "inventory-observed-topology-ppo-v4",
    }
    path = tmp_path / "padded.pth"
    torch.save(state, path)
    with pytest.raises(ValueError, match="legacy_site"):
        wrapper.load_checkpoint(path)
    wrapper.settings = wrapper.settings.model_copy(update={"critic_pooling": "legacy_site"})
    wrapper.load_checkpoint(path)
    snapshot = NS(modules=[], outlooks=[], groups_for=lambda _: [], parts_for=lambda _: [])
    for layout in (original, wrapper.layout):
        names, rows, slots, outside = layout.project(snapshot, ["unseen"], None)
        assert names == ("unseen",) and not outside and all(s is None for s in slots["unseen"])
        assert rows.shape == (1, original.input_size)
    assert wrapper.pending_restore == state and wrapper.layout.signature == original.signature


def test_new_members_and_devices_use_their_own_ratings_wiring_and_physical_ids():
    from scripts.generate_typed_interfaces import (
        augment_dynamic_assets,
        generate,
        generate_simulator_bindings,
    )

    battery = {
        "nominal_power": 5,
        "capacity": 15,
        "efficiency": 0.9,
        "loss_coefficient": 0,
        "capacity_loss_coefficient": 0,
        "power_efficiency_curve": [[0, 0.9], [1, 0.9]],
        "capacity_power_curve": [[0, 1], [1, 1]],
        "phase_connection": "L1",
    }
    charger = {
        "attributes": {"nominal_power": 7, "min_charging_power": 1, "phase_connection": "L1"}
    }
    service = {"mode": "three_phase", "default_split": "L3", "limits": {"total": {"import_kw": 4}}}

    def addition(kind, **values):
        return dict(
            operation="add_asset",
            target_member_id="B",
            source_member_id="A",
            target_asset_type=kind,
            **values,
        )

    schema = {
        "buildings": {
            "A": {
                "chargers": {"charger_1": charger},
                "electrical_storage": {"attributes": battery},
                "deferrable_appliances": {"washer": {"type": "programme"}},
                "electrical_service": {"mode": "single_phase"},
            },
            "B": {
                "chargers": {"original": {"attributes": {"nominal_power": 3}}},
                "electrical_service": service,
            },
        },
        "electric_vehicles_def": {
            "EV": {
                "battery": {
                    "attributes": {
                        **battery,
                        "nominal_power": 7,
                        "capacity_power_curve": [[0, 1], [0.9, 1], [1, 0.25]],
                    }
                }
            }
        },
        "topology_events": [
            {"operation": "add_member", "target_member_id": "B"},
            addition(
                "charger",
                source_asset_id="charger_1",
                target_asset_id="new",
                overrides={"max_charging_power": 11, "phase_connection": "L2"},
            ),
            addition("electrical_storage"),
            addition("deferrable_appliance", source_asset_id="washer", target_asset_id="copy"),
        ],
    }
    specs, payload = entity_specs(("A",)), entity_payload(("A",))
    interfaces, _ = generate(specs, payload, schema)
    future = augment_dynamic_assets(interfaces, schema, specs)
    mounted = generate_simulator_bindings(specs, payload, interfaces, future)["agents"]["B"]
    b = interfaces["B"]
    assert b["constraints"]["grid_import"]["max"] == 4
    assert mounted["sensors"]["charger_1"]["entity_id"] == "B/original"
    assert b["actuators"]["charger_1"]["actions"]["charge"]["parameter"]["bounds"] == [0, 3]
    for key, physical in (
        ("charger_2", "new"),
        ("battery_1", "electrical_storage"),
        ("deferrable_1", "copy"),
    ):
        assert (
            mounted["sensors"][key]["entity_id"]
            == mounted["actuators"][key]["entity_id"]
            == "B/" + physical
        )
    plug = b["actuators"]["charger_2"]
    assert plug["actions"]["charge"]["parameter"]["bounds"] == [1, 11]
    assert plug["phase_weights"] == {"L1": 0, "L2": 1, "L3": 0}
    assert plug["reservation_profile"]["ev_battery_rating_kw"] == 7
    assert b["actuators"]["battery_1"]["reservation_profile"]["battery_efficiency"] == 0.9
    assert b["actuators"]["deferrable_1"]["phase_weights"]["L3"] == 1


def test_arrival_estimate_requires_a_received_notice_for_the_charger(tmp_path):
    import yaml

    from tests.ti_marl_fixtures import typed_interface_payload

    site = "Building_1"
    name = "incoming_ev_estimated_arrival_time_step"
    definition = typed_interface_payload(site)
    definition["sensors"]["charger_1"]["channels"]["schedule"] = {
        "observations": {name: {"unit": "timestamp", "policy_input": True}}
    }
    (tmp_path / f"{site}.yaml").write_text(yaml.safe_dump(definition))
    compiler = ComparatorCompiler(contract_version="ti_marl_v1", typed_interfaces_dir=tmp_path)
    specs = entity_specs((site,))
    specs["tables"]["charger"]["features"].append(name)
    compiler.attach_entity_specs(specs, seconds_per_time_step=900)
    payload = entity_payload((site,), time_step=1)
    payload["tables"]["charger"] = np.column_stack((payload["tables"]["charger"], [4.0]))
    frame = compiler.adapter.to_frame(payload)
    sample = next(s for s in frame.samples if s.observation_id == name)

    def exposed(source, received):
        notice = replace(sample, provenance=source, timestamp_seconds=880, received_at_seconds=received)
        samples = tuple(notice if s is sample else s for s in frame.samples)
        parts = compiler.compile_frame(replace(frame, samples=samples)).observation_parts
        return [p.values[0] for p in parts if p.observation_id == name and p.valid]

    assert exposed(sample.provenance, 900) == []
    assert exposed("received_ev_forecast", None) == []
    assert exposed("received_ev_forecast", 879) == []
    assert exposed("received_ev_forecast", 901) == []
    assert exposed("member_request", 899) == [4.0]
    assert exposed("received_ev_forecast", 900) == [4.0]


def test_repeated_lisbon_hour_retains_quarter_and_dst_in_actor_readings():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from algorithms.ti_marl.policy.networks import TypedSnapshotEncoder

    def inputs(stamp):
        local = datetime.fromisoformat(stamp).astimezone(ZoneInfo("Europe/Lisbon"))
        hour = local.hour + 1  # SoftCPS numbers its civil hours from one.
        angle = 2 * np.pi * (hour + local.minute / 60) / 24
        clock = dict(hour=hour, minutes=local.minute, day_type=local.isoweekday(),
                     month=local.month, hour_sin=np.sin(angle), hour_cos=np.cos(angle),
                     daylight_savings_status=int(bool(local.dst())))
        readings = [reading("district", "community_aggregate_service", key, value)
                    for key, value in clock.items()]
        registry = NS(for_agent=lambda _: NS(constraints={}, sensors=(), actuators=()))
        parts = release_parts(readings, registry, seconds=900, now=0)
        return {p.observation_id: TypedSnapshotEncoder._feature_array(p)[0] for p in parts}

    first = inputs("2024-10-27T00:15:00+00:00")
    second = inputs("2024-10-27T01:15:00+00:00")
    assert first.pop("daylight_savings_status") == 1
    assert second.pop("daylight_savings_status") == 0
    assert first == second and first["minutes"] == pytest.approx(np.log1p(15))
    next_quarter = inputs("2024-10-27T01:30:00+00:00")
    assert first["hour"] == next_quarter["hour"]
    assert first["hour_sin"] != next_quarter["hour_sin"]
    assert first["hour_cos"] != next_quarter["hour_cos"]
