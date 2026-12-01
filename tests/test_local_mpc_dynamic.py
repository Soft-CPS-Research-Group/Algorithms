"""Decision-input and solver-matrix contracts. No environment or solver is run."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from algorithms.comparators.local_mpc import LocalMPC, SiteMPC
from algorithms.comparators.mpc_inventory import (
    SiteUnavailable,
    current_declarations,
    ev_connections,
    local_fault,
    service_limits,
    site_schema,
    unavailable_devices,
)
from algorithms.oracles import total_energy_milp as milp
from algorithms.oracles.citylearn_contract import validate_static_oracle_schema
from algorithms.oracles.perfect_foresight_milp import SolveOptions


def test_only_applied_equipment_changes_modify_the_attached_site():
    nameplate = {"attributes": {"capacity": 7, "nominal_power": 2}}
    events = [
        dict(id="join", operation="add_member", target_member_id="B", source_member_id="A"),
        dict(
            id="out",
            operation="remove_asset",
            target_member_id="B",
            target_asset_type="electrical_storage",
            target_asset_id="old",
        ),
        dict(
            id="in",
            operation="add_asset",
            target_member_id="B",
            source_member_id="A",
            target_asset_type="electrical_storage",
            target_asset_id="new",
            overrides={"capacity": 12},
        ),
    ]
    schema = {
        "topology_mode": "dynamic",
        "topology_events": events,
        "buildings": {"A": {"energy_simulation": "a.parquet", "electrical_storage": nameplate}},
    }
    before = current_declarations(schema, [])
    assert "B" not in before
    removed = current_declarations(schema, [("join", "B"), ("out", "B")])
    assert "electrical_storage" not in site_schema(schema, "B", removed, [])["buildings"]["B"]
    with pytest.raises(SiteUnavailable, match="missing physical model"):
        site_schema(schema, "B", removed, ["electrical_storage"])
    after = current_declarations(schema, [("join", "B"), ("out", "B"), ("in", "B")])
    model = site_schema(schema, "B", after, ["electrical_storage"])
    assert model["buildings"]["B"]["electrical_storage"]["attributes"]["capacity"] == 12
    assert nameplate["attributes"]["capacity"] == 7
    assert "B" not in current_declarations(schema, [("join", "B"), ("unregistered", "B")])
    validate_static_oracle_schema(model)
    with pytest.raises(ValueError, match="static topology"):
        validate_static_oracle_schema(schema)


def test_current_connections_and_faults_are_site_local():
    tables = {"charger": {"ids": ["B/c", "A/c"]}, "ev": {"ids": ["first", "second"]}}
    edges = {
        "charger_to_ev_connected": [[1, 1], [0, 0]],
        "charger_to_ev_connected_mask": [1, 0],
        "charger_to_ev_incoming": [[0, 0]],
    }
    assert ev_connections(tables, edges) == {"A/c": "second"}
    status = {
        "sensor_channels": [{"target_type": "ev", "target_id": "second", "fault_mode": "stuck"}],
        "active_events": [{"target_type": "district", "end_time_step": 200}],
    }
    assert "stuck" in local_fault(status, "A", {"second"})
    assert local_fault(status, "B", set()) is None


def test_signed_service_limits_and_missing_headroom():
    service = {
        "limits": {
            "total": {"import_kw": 10.0, "export_kw": 6.0},
            "per_phase": {"L1": {"import_kw": 8.0}},
        }
    }
    row = {
        "charging_total_service_power_kw": -2.0,
        "charging_building_headroom_kw": 6.0,
        "charging_building_export_headroom_kw": 1.0,
        "charging_phase_L1_power_kw": -1.0,
        "charging_phase_L1_headroom_kw": 1.0,
    }
    actual = service_limits(service, row.get, required=True)["limits"]
    assert actual["total"] == {"import_kw": 4.0, "export_kw": 3.0}
    assert actual["per_phase"]["L1"]["import_kw"] == 0
    row["charging_phase_L1_headroom_kw"] = 9.0
    assert (
        service_limits(service, row.get, required=True)["limits"]["per_phase"]["L1"]["import_kw"]
        == 8.0
    )
    del row["charging_building_headroom_kw"]
    with pytest.raises(SiteUnavailable):
        service_limits(service, row.get, required=True)


def test_only_first_interval_has_measured_device_limits(monkeypatch):
    storage = milp.StorageAsset(
        "A", "electrical_storage", 10, 5, 0, 4, 4, first_charge_kw=1, first_discharge_kw=0
    )
    ev = milp.EVSession("ev", "A", "c", 0, 1, 20, 2, 5, 0, 8, 0, first_charge_kw=2)
    problem = milp.TotalEnergyProblem(
        "contract",
        0.25,
        ("A",),
        np.ones(2),
        np.zeros((1, 2)),
        stationary_storage=(storage,),
        ev_sessions=(ev,),
    )
    layout = milp._Layout.build(problem)

    class MatrixChecked(Exception):
        pass

    def inspect(*, bounds, **kwargs):
        np.testing.assert_allclose(bounds.ub[layout.storage[0].charge], [0.25, 1.0])
        np.testing.assert_allclose(bounds.ub[layout.storage[0].discharge], [0.0, 1.0])
        np.testing.assert_allclose(bounds.ub[layout.ev[0].charge], [0.5, 2.0])
        raise MatrixChecked

    monkeypatch.setattr(milp, "_milp_primal_only", inspect)
    with pytest.raises(MatrixChecked):
        milp.solve_total_energy_schedule(problem, options=SolveOptions())


def test_running_appliance_is_restored_from_confirmed_tail(monkeypatch):
    unit = SiteMPC.__new__(SiteMPC)
    unit.site = "A"
    observations = {
        "running": 1,
        "earliest_start_time_step": 8,
        "latest_start_time_step": 10,
        "cycle_duration_steps": 3,
        "cycle_energy_kwh": 1.0,
        "remaining_duration_steps": 2,
        "remaining_energy_kwh": 0.75,
        "current_step_energy_kwh": 0.5,
    }
    monkeypatch.setattr(unit, "_value", lambda *args: observations[args[-1]])
    frames = {
        "requests": pd.DataFrame(
            [
                dict(
                    earliest_start_time_step=8,
                    latest_start_time_step=10,
                    cycle_id="week1",
                    profile_id="p",
                )
            ]
        ),
        "profiles": pd.DataFrame([dict(profile_id="p", load_profile=[0.25, 0.5, 0.25])]),
    }
    monkeypatch.setattr(unit, "_source", lambda root, name: frames[name])
    inputs = (
        "d",
        {"cycle_profiles_file": "profiles", "flexibility_schedule_file": "requests"},
        {"electrical_service": {}},
        None,
        11,
        None,
    )
    active = {}
    assert unit._request_frame(*inputs, active).empty
    start, cycle = active["A::d::week1"]
    assert start == 11 and cycle.load_profile_kwh == (0.5, 0.25)
    observations["remaining_energy_kwh"] = 0.4
    with pytest.raises(SiteUnavailable, match="unconfirmed"):
        unit._request_frame(*inputs, {})


def test_dynamic_attachment_fault_and_recovery(tmp_path, monkeypatch):
    data = tmp_path / "schema.json"
    site = dict(energy_simulation="input", pricing="tariff", electrical_storage={"attributes": {}})
    data.write_text(json.dumps({"seconds_per_time_step": 900, "buildings": {"A": site, "B": site}}))
    forecasts = tmp_path / "forecasts.jsonl"
    forecasts.write_text("")
    policy = LocalMPC(
        {
            "simulator": {"dataset_path": str(data), "simulation_end_time_step": 100},
            "algorithm": {
                "hyperparameters": {
                    "issued_forecasts_path": str(forecasts),
                    "forecast_error_kw": 0.0,
                    "mip_relative_gap": 0.01,
                    "time_limit_seconds": 2.0,
                }
            },
        }
    )

    def attach(names):
        specs = {"tables": {"building": {"ids": names, "features": ["power_outage"]}}}
        policy.attach_environment(
            metadata={
                "interface": "entity",
                "topology_mode": "dynamic",
                "building_names": names,
                "seconds_per_time_step": 900,
                "entity_specs": specs,
            },
            action_names=[["electrical_storage"] for _ in names],
            action_space=[SimpleNamespace(low=np.array([-1]), high=np.array([1])) for _ in names],
            observation_names=[["power_outage"] for _ in names],
            observation_space=[None] * len(names),
        )

    attach(["A"])
    policy.on_episode_start(episode=2, training=False)
    old = policy.snapshot_topology_state()
    attach(["B", "A"])
    assert policy.order == ("B", "A")
    policy.restore_topology_state(old)
    assert policy.order == ("A",)
    attach(["B", "A"])

    def measured_solve(unit, observations, deterministic):
        return [[0.25]]

    monkeypatch.setattr("algorithms.agents.milp_policy.MILPPolicy.predict", measured_solve)

    def decide(rows, status):
        policy.set_entity_observation_context(
            observation_payload={"meta": {"runtime_status": status}, "tables": {"building": rows}},
            info={"episode_start_time_step": 12},
        )
        return policy.predict(rows)

    fault = {
        "actuator_channels": [{"building_id": "A", "target_id": "A/bat", "fault_mode": "stuck"}]
    }
    assert decide([[0], [0]], fault) == [[0.25], [0.0]]
    assert decide([[0], [1]], {}) == [[0.25], [0.0]]
    assert decide([[0], [-9999]], {}) == [[0.25], [0.0]]
    assert decide([[0], [0]], {}) == [[0.25], [0.25]]
    attach(["A"])
    artifacts = policy.export_artifacts(tmp_path / "bundle")["artifacts"]
    assert len(artifacts) == 2  # B left; its stable directory and decision history survive.


def test_builds_site_problem_from_current_vehicle_and_caps(tmp_path):
    # An intentionally absent charger file ensures an EV cannot be selected by peeking at its calendar.
    battery = {
        "capacity": 20,
        "nominal_power": 6,
        "depth_of_discharge": 1,
        "initial_soc": 0.5,
        "loss_coefficient": 0,
        "capacity_loss_coefficient": 0,
        "efficiency": 0.95,
        "power_efficiency_curve": [[0, 0.95], [1, 0.95]],
        "capacity_power_curve": [[0, 1], [1, 1]],
    }
    site = {
        "energy_simulation": "load.parquet",
        "pricing": "price.parquet",
        "electrical_storage": {"attributes": battery},
        "chargers": {
            "c": {
                "charger_simulation": "absent.parquet",
                "attributes": {
                    "efficiency": 0.95,
                    "max_charging_power": 4,
                    "min_charging_power": 1,
                    "max_discharging_power": 0,
                    "min_discharging_power": 0,
                },
            }
        },
        "electrical_service": {"limits": {"total": {"import_kw": 9}}},
    }
    schema = {
        "seconds_per_time_step": 900,
        "topology_mode": "dynamic",
        "random_seed": 0,
        "buildings": {"A": site},
        "electric_vehicles_def": {"v": {"battery": {"attributes": battery}}},
    }
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(schema))
    (tmp_path / "load.parquet").touch()  # Only used to locate the dataset directory.
    issued = tmp_path / "issued.jsonl"
    issued.write_text(
        json.dumps(
            {
                "site": "A",
                "issued_at_seconds": 0,
                "received_at_seconds": 0,
                "valid_from_seconds": 0,
                "interval_seconds": 900,
                "mpc_candidate": "previous_day",
                "non_shiftable_kw": [2] * 96,
                "solar_kw": [8] * 96,
                "price_eur_per_kwh": [0.1] * 96,
            }
        )
        + "\n"
    )
    policy = LocalMPC(
        {
            "simulator": {"dataset_path": str(path), "simulation_end_time_step": 96},
            "algorithm": {
                "hyperparameters": {
                    "issued_forecasts_path": str(issued),
                    "forecast_error_kw": 0,
                    "time_limit_seconds": 1,
                    "mip_relative_gap": 0.01,
                }
            },
        }
    )
    features = {
        "building": (
            ["A"],
            [
                "non_shiftable_load",
                "solar_generation",
                "electricity_pricing",
                "charging_total_service_power_kw",
                "charging_building_headroom_kw",
                "charging_building_export_headroom_kw",
            ],
            [[0.25, 0, 0.2, 2, 3, 1e6]],
        ),
        "storage": (
            ["A/electrical_storage"],
            [
                "soc",
                "capacity_kwh",
                "available_charge_power_kw",
                "available_discharge_power_kw",
                "can_charge",
                "can_discharge",
            ],
            [[0.5, 20, 1, 0, 1, 0]],
        ),
        "ev": (["v"], [], [[]]),
        "charger": (
            ["A/c"],
            [
                "connected_state",
                "connected_ev_soc",
                "connected_ev_departure_time_step",
                "connected_ev_required_soc_departure",
                "connected_ev_battery_capacity_kwh",
                "available_charge_power_kw",
                "available_discharge_power_kw",
                "can_charge",
                "can_discharge",
            ],
            [[1, 0.6, 8, 0.8, 20, 2, 0, 1, 0]],
        ),
    }
    policy.attach_environment(
        metadata={
            "interface": "entity",
            "topology_mode": "dynamic",
            "building_names": ["A"],
            "seconds_per_time_step": 900,
            "entity_specs": {
                "tables": {k: {"ids": v[0], "features": v[1]} for k, v in features.items()}
            },
        },
        action_names=[["electrical_storage", "electric_vehicle_storage_c"]],
        observation_names=[[]],
        observation_space=[None],
        action_space=[SimpleNamespace(low=np.array([-1, 0]), high=np.ones(2))],
    )
    policy.set_entity_observation_context(
        observation_payload={
            "meta": {},
            "tables": {k: v[2] for k, v in features.items()},
            "edges": {"charger_to_ev_connected": [[0, 0]], "charger_to_ev_connected_mask": [1]},
        }
    )
    unit = policy.sites["A"]
    problem = unit._build_problem(0, 96, [[]])
    assert (problem.settlement, problem.horizon) == ("individual", 96)
    assert problem.electrical_services[0].total_import_kw == 5
    assert problem.stationary_storage[0].first_charge_kw == 1
    (ev,) = problem.ev_sessions
    assert ev.end_time_step == 7 and ev.first_charge_kw == 2
    assert ev.required_final_energy_kwh == pytest.approx(16)
    assert unit._measured(problem, [[]])[1][("A", ev.action_name)] == pytest.approx((12, 20))
    np.testing.assert_allclose(problem.base_net_load_kwh[0, :2], [0.25, 0.5])
    # Export an issued-forecast decision, then remove access to the dataset
    # before replay. Both the current measurements and the forecast are needed.
    from algorithms.export.references import begin_capture, set_capture_step
    from algorithms.export.bundle import export_tree
    from algorithms.export.consumer import BundleRuntime
    from algorithms.export.portable import decode
    from algorithms.runtime.interaction import decide
    from algorithms.registry import agent_spec

    policy.agent_name = "LocalMPC"
    policy.capabilities = agent_spec(policy.agent_name).capabilities
    begin_capture(policy, {})
    set_capture_step(policy, 0)
    payload = {
        "meta": {"time_step": 0},
        "tables": {k: v[2] for k, v in features.items()},
        "edges": {"charger_to_ev_connected": [[0, 0]], "charger_to_ev_connected_mask": [1]},
    }
    policy.set_entity_observation_context(observation_payload=payload)
    expected = decide(policy, [[]], True)
    source = tmp_path / "bundle"
    exported = export_tree(policy, source, {"config": {"training": {"seed": 22}}})
    assert exported["deployment"]["eligible"]
    runtime = BundleRuntime(
        source, {"execution": exported["composition"], "agent": exported}, validate=False
    )
    (tmp_path / "load.parquet").unlink()
    issued.unlink()
    np.testing.assert_allclose(
        runtime.predict([[]], entity_frame=decode(policy._export_references[0]["entity_frame"])),
        expected,
    )
    # Exercise the actual site package with a visiting vehicle and no source datasets.
    from algorithms.export.entity_delivery import EntityDelivery, prepare_entity
    from algorithms.export.local_entity import project_frame

    limits = {"low": [-1, 0], "high": [1, 1]}
    labels = ["electrical_storage", "electric_vehicle_storage_c"]
    source_manifest = {
        "agent": exported, "algorithm": {"name": "LocalMPC"},
        "execution": exported["composition"], "deployment": exported["deployment"],
        "environment": {"building_names": ["A"], "action_names": labels, "action_bounds": [limits]},
        "provenance": {},
    }
    (source / "artifact_manifest.json").write_text(json.dumps(source_manifest))
    package = tmp_path / "local-mpc"
    prepare_entity(source, package, source_manifest, "A", "house", "cpu",
                   dict(zip(labels, ("battery", "charger"), strict=True)), {})
    local = project_frame(decode(policy._export_references[0]["entity_frame"]),
                          policy._attachment["metadata"]["entity_specs"], "A")
    assert local["payload"]["meta"]["local_ev_ids"] == ["v"]
    commands = EntityDelivery(package).predict({
        "site_id": "house", "sequence": 0, "observations": {"A": {}}, "entity_frame": local,
    })
    np.testing.assert_allclose([c["value"] for c in commands], expected[0])
    assert all(c["unit"] == "model_unit" for c in commands)
    (tmp_path / "load.parquet").touch()

    unit.live.status = {
        "asset_availability": [
            {
                "target_type": "storage",
                "target_id": "A/electrical_storage",
                "building_id": "A",
                "availability": "UNAVAILABLE",
                "fault_mode": "unavailable",
            }
        ]
    }
    unit.live.unavailable = unavailable_devices(unit.live.status)
    assert unit.live.fault("A") is None
    unavailable = unit._build_problem(0, 96, [[]])
    assert unavailable.stationary_storage[0].first_charge_kw == 0
    assert unavailable.ev_sessions[0].first_charge_kw == 2
