"""Decision-input and solver-matrix contracts. No environment or solver is run."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from algorithms.comparators.local_mpc import LiveObservation, LocalMPC, SiteMPC
from algorithms.comparators.mpc_inventory import (
    SiteUnavailable,
    current_declarations,
    ev_connections,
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


@pytest.mark.parametrize(
    ("phase", "mode", "expected"),
    [
        ("L1", "three_phase", "L1"),
        ("L3", "three_phase", "L3"),
        ("all_phases", "three_phase", "all_phases"),
        (None, "three_phase", "all_phases"),
        (None, "single_phase", "L1"),
    ],
)
@pytest.mark.parametrize("removed_first", [False, True])
def test_commissioned_battery_uses_receiving_site_wiring(phase, mode, expected, removed_first):
    source = {"capacity": 8, "nominal_power": 4, "phase_connection": "L2"}
    receiver = {"capacity": 0, "nominal_power": 0, "phase_connection": phase}
    asset = dict(target_member_id="B", target_asset_type="electrical_storage", target_asset_id="b")
    schema = {
        "buildings": {
            "A": {"electrical_storage": {"attributes": source}},
            "B": {"electrical_storage": {"attributes": receiver}, "electrical_service": {"mode": mode}},
        },
        "topology_events": [
            dict(asset, id="out", operation="remove_asset"),
            dict(asset, id="in", operation="add_asset", source_member_id="A", overrides={"capacity": 6}),
        ],
    }
    applied = [("out", "B")] if removed_first else []
    after = current_declarations(schema, [*applied, ("in", "B")])
    assert after["B"]["electrical_storage"]["attributes"] == {
        "capacity": 6, "nominal_power": 4, "phase_connection": expected,
    }
    assert source["phase_connection"] == "L2" and receiver["capacity"] == 0


def test_current_connections_and_faults_are_site_local():
    tables = {"charger": {"ids": ["B/c", "A/c"]}, "ev": {"ids": ["first", "second"]}}
    edges = {
        "charger_to_ev_connected": [[1, 1], [0, 0]],
        "charger_to_ev_connected_mask": [1, 0],
        "charger_to_ev_incoming": [[0, 0]],
    }
    assert ev_connections(tables, edges) == {"A/c": "second"}
    status = {
        "active_events": [
            {"event_id": "hidden", "event_domain": "SENSOR_CHANNEL", "fault_mode": "stuck"},
            {"event_id": "known", "event_domain": "ACTUATOR_CHANNEL", "fault_mode": "stuck"},
        ],
        "sensor_channels": [
            {"target_type": "ev", "target_id": "second", "event_ids": ["hidden"]},
        ],
        "actuator_channels": [{"target_id": "B/c", "fault_mode": "stuck", "event_id": "known"}],
    }
    reading = LiveObservation(
        {"meta": {"runtime_status": status}, "edges": edges}, tables, {}, -9999
    )
    assert reading.fault("A") is None
    assert "stuck" in reading.fault("B")


def test_only_missing_solar_uses_local_pv_envelope():
    fields = {"solar_generation": 0, "pv_power_kw": 1}
    indices = {"building": ({"A": 0, "B": 1}, fields)}

    def read(raw, status):
        return LiveObservation(
            {"meta": {"runtime_status": status}, "tables": {"building": [[raw, 50], [0.2, 20]]}},
            {},
            indices,
            -99,
        )

    for mode in ("stuck", "clip", "noise", "bias"):
        row = {
            "target_type": "building",
            "target_id": "A",
            "target_feature": "solar_generation",
            "fault_mode": mode,
        }
        adapted = read(0.1, {"sensor_channels": [row]})
        assert adapted.fault("A") is None and adapted.current_solar("A") == 0.1
    row["fault_mode"] = "missing"
    adapted = read(0.1, {"value_quality": [row]})
    assert adapted.fault("A") is None and adapted.current_solar("A") is None
    assert adapted.current_solar("B") == 0.2
    assert read(-99, {}).current_solar("A") is None
    assert read(float("nan"), {}).current_solar("A") is None
    row["target_feature"] = "non_shiftable_load"
    assert "non_shiftable_load" in read(0.1, {"sensor_channels": [row]}).fault("A")


def test_mounted_service_contract_and_current_variable_import():
    service = {
        "limits": {
            "total": {"import_kw": 10, "export_kw": 6},
            "per_phase": {"L1": {"import_kw": 4}},
        }
    }
    contract = {
        "grid_import": {"unit": "kW", "max": 8},
        "phase_import": {"unit": "kW", "max": {"L1": 6}},
    }
    # A previous endogenous headroom/power pair cannot convey a changed contract.
    old_measurements = {"charging_building_headroom_kw": 1, "charging_total_service_power_kw": 1}
    data, sources = service_limits(service, contract, old_measurements.get)
    assert data["limits"]["total"] == {"import_kw": 8, "export_kw": 6}
    assert data["limits"]["per_phase"]["L1"]["import_kw"] == 6
    assert sources["grid_import"] == "mounted_electrical_service"
    service["available_grid_power"] = "private-future.parquet"
    with pytest.raises(SiteUnavailable, match="available_grid_power"):
        service_limits(service, contract, old_measurements.get)
    for received, expected in ((2, 2), (15, 8), (0, 0)):
        data, sources = service_limits(service, contract, {"available_grid_power": received}.get)
        assert data["limits"]["total"]["import_kw"] == expected
        assert "available_grid_power" not in data
        assert sources["grid_import"] == "current_available_grid_power"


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


@pytest.mark.parametrize(("settled_meters", "latest_start"), [(False, 10), (True, 10), (True, 12)])
def test_running_appliance_is_restored_from_confirmed_tail(monkeypatch, settled_meters, latest_start):
    unit = SiteMPC.__new__(SiteMPC)
    unit.site = "A"
    observations = {
        "running": 1,
        "earliest_start_time_step": 8,
        "latest_start_time_step": latest_start,
        "cycle_duration_steps": 3,
        "cycle_energy_kwh": 1.0,
        "remaining_duration_steps": 2,
        "remaining_energy_kwh": 0.75,
        "current_step_energy_kwh": 0.5,
    }
    if settled_meters:
        unit.live = SimpleNamespace(settled_meters=True)
        observations.pop("earliest_start_time_step")
        observations.pop("latest_start_time_step")
        observations.pop("current_step_energy_kwh")
        observations.update(
            hours_until_latest_start=0.0,
            hours_until_deadline=(latest_start + 2 - 11) * 0.25,
            current_step_power_kw=2.0,
        )
    monkeypatch.setattr(unit, "_value", lambda *args: observations[args[-1]])
    frames = {
        "requests": pd.DataFrame(
            [
                dict(
                    earliest_start_time_step=8,
                    latest_start_time_step=latest_start,
                    deadline_time_step=latest_start + 2,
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


def test_pending_appliance_uses_the_announced_terminal_start_limit(monkeypatch):
    unit = SiteMPC.__new__(SiteMPC)
    unit.site = "A"
    unit.live = SimpleNamespace(settled_meters=True)
    observations = {
        "pending": 1,
        "running": 0,
        "can_start": 1,
        "hours_until_latest_start": 1.0,
        "start_window_width_hours": 1.0,
        "hours_until_deadline": 9.5,
        "cycle_duration_steps": 4,
        "cycle_energy_kwh": 1.0,
        "must_run": 1,
    }
    frames = {
        "requests": pd.DataFrame(
            [
                dict(
                    cycle_id="expected",
                    profile_id="p",
                    earliest_start_time_step=3928,
                    latest_start_time_step=3963,
                    deadline_time_step=3966,
                ),
                dict(
                    cycle_id="other",
                    profile_id="p",
                    earliest_start_time_step=3928,
                    latest_start_time_step=3964,
                    deadline_time_step=3967,
                ),
            ]
        ),
        "profiles": pd.DataFrame([dict(profile_id="p", load_profile=[0.25] * 4)]),
    }
    monkeypatch.setattr(unit, "_value", lambda *args: observations[args[-1]])
    monkeypatch.setattr(unit, "_source", lambda root, name: frames[name])
    inputs = (
        "d",
        {"cycle_profiles_file": "profiles", "flexibility_schedule_file": "requests"},
        {},
        None,
        3928,
        None,
        {},
    )
    request, = unit._request_frame(*inputs, end=3936).to_dict(orient="records")
    assert request == {
        "cycle_id": "expected",
        "profile_id": "p",
        "earliest_start_time_step": 0,
        "latest_start_time_step": 4,
        "must_run": True,
    }
    observations["hours_until_deadline"] = 10.0
    with pytest.raises(SiteUnavailable, match="no unique model"):
        unit._request_frame(*inputs, end=3936)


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

    reads = []

    def delivery(now):
        reads.append(now)
        return {site: {"site": site, "time": now} for site in ("A", "B")}

    monkeypatch.setattr(policy.archive, "at", delivery)
    for now in (900, 1800, 0):  # A new episode can move the clock backwards.
        for site in policy.order:
            assert policy.sites[site].site_forecast(site, now) == {"site": site, "time": now}
    assert reads == [900, 1800, 0]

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


@pytest.mark.parametrize("demand_and_solar", ["issued", "perfect"])
@pytest.mark.parametrize(
    ("candidate", "windows"),
    [("previous_day", False), ("previous_day", True), ("four_matching_days_with_ev", False)],
)
def test_builds_site_problem_from_current_vehicle_and_caps(tmp_path, demand_and_solar, candidate, windows):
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
    # There is no PV record for this site. Only the perfect variant may read future load.
    pd.DataFrame(
        {"non_shiftable_load": np.full(96, 0.75), "solar_generation": np.full(96, 100.0)}
    ).to_parquet(tmp_path / "load.parquet")
    if windows:
        from algorithms.comparators.mpc_windows import FORMAT
        from algorithms.runtime.atomic import file_hash

        schema.update(
            start_date="2025-01-01", timezone="UTC",
            derived_forecasts={
                "price_source": "publication_aware_day_ahead_market_input",
                "price_publication_time_local": "13:00",
                "price_unpublished_fallback": "daily_persistence",
            },
        )
        path.write_text(json.dumps(schema))
        pd.DataFrame({"electricity_pricing": np.full(96, 0.1)}).to_parquet(tmp_path / "price.parquet")
        issued = tmp_path / "startup.json"
        issued.write_text(json.dumps({
            "version": FORMAT, "schema_sha256": file_hash(path),
            "start_utc": "2025-01-01T00:00:00+00:00",
            "previous_day_kwh": {"A": [[0.5, 2.0]] * 96},
            "previous_day_price": [0.1] * 96,
            "calibration": {"A": {
                "calibration_end_utc": "2025-01-01T00:00:00Z", "calibration_error_kw": [0.5, 0.5]
            }},
        }))
    else:
        issued = tmp_path / "issued.jsonl"
        issued.write_text(
            json.dumps(
                {
                    "site": "A",
                    "issued_at_seconds": 0,
                    "received_at_seconds": 0,
                    "valid_from_seconds": 0,
                    "interval_seconds": 900,
                    "mpc_candidate": candidate,
                    **(
                        {"expected_arrivals_kw": [0] + [3] * 95}
                        if candidate == "four_matching_days_with_ev"
                        else {}
                    ),
                    "non_shiftable_kw": [2] * 96,
                    "solar_kw": [8] * 96,
                    "price_eur_per_kwh": [0.1] * 96,
                }
            )
            + "\n"
        )
    policy = LocalMPC(
        {
            "simulator": {"dataset_path": str(path), "simulation_end_time_step": 1},
            "algorithm": {
                "hyperparameters": {
                    ("mpc_window_inputs_path" if windows else "issued_forecasts_path"): str(issued),
                    "demand_and_solar": demand_and_solar,
                    "forecast_candidate": candidate,
                    "forecast_error_kw": 0.5,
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
                "nominal_power_kw",
                "available_charge_power_kw",
                "available_discharge_power_kw",
                "can_charge",
                "can_discharge",
            ],
            [[0.5, 20, 1, 0, 0, 0, 0]],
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
                "max_charging_power_kw",
                "max_discharging_power_kw",
                "available_charge_power_kw",
                "available_discharge_power_kw",
                "can_charge",
                "can_discharge",
            ],
            [[1, 0.6, 8, 0.8, 20, 2, 0, 0, 0, 0, 0]],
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
    assert problem.export_reserve_kw[1] == 0.5  # Only the load can vary with no PV installed.
    assert problem.electrical_services[0].total_import_kw == 9
    original_settings = unit.local_settings
    unit.local_settings = original_settings.model_copy(update={"reserve_slack_eur_per_kwh": 1.0})
    elastic = unit._build_problem(0, 96, [[]])
    unit.local_settings = original_settings
    assert elastic.reserve_slack_eur_per_kwh == 1.0 and elastic.protect_first_reserve
    assert elastic.electrical_services == problem.electrical_services
    assert elastic.import_reserve_kw == problem.import_reserve_kw
    assert elastic.export_reserve_kw == problem.export_reserve_kw
    assert problem.stationary_storage[0].first_charge_kw == 1
    (ev,) = problem.ev_sessions
    assert ev.end_time_step == 7 and ev.first_charge_kw == 2
    assert ev.required_final_energy_kwh == pytest.approx(16)
    assert unit._measured(problem, [[]])[1][("A", ev.action_name)] == pytest.approx((12, 20))
    next_load = 0.5 if demand_and_solar == "issued" else 0.75
    if candidate == "four_matching_days_with_ev":
        next_load += 3 * 0.25
    np.testing.assert_allclose(problem.base_net_load_kwh[0, :2], [0.25, next_load])
    if candidate == "four_matching_days_with_ev":
        record = unit.site_forecast("A", 0)
        arrivals = record.pop("expected_arrivals_kw")
        # Older deliveries included the anticipated EVs in the total load.
        original = record["non_shiftable_kw"]
        record["non_shiftable_kw"] = list(np.add(original, arrivals))
        if demand_and_solar == "issued":
            legacy = unit._build_problem(0, 96, [[]])
            np.testing.assert_allclose(legacy.base_net_load_kwh, problem.base_net_load_kwh)
        else:
            with pytest.raises(ValueError, match="separate expected_arrivals_kw"):
                unit._build_problem(0, 96, [[]])
        record.update(non_shiftable_kw=original, expected_arrivals_kw=arrivals)
    # A site without a PV unit need not expose a solar meter.
    del unit.live.indices["building"][1]["solar_generation"]
    no_panel = unit._build_problem(0, 96, [[]])
    np.testing.assert_array_equal(no_panel.base_net_load_kwh, problem.base_net_load_kwh)
    # An attached unit requires a declared model and bounds the missing measurement.
    unit.live.indices["pv"] = ({"A/panel": 0}, {})
    with pytest.raises(SiteUnavailable, match="PV"):
        unit._build_problem(0, 96, [[]])
    unit.declaration = {
        **unit.declaration,
        "pv": {"attributes": {"nominal_power": 4, "generation_mode": "per_kw"}},
    }
    missing_pv = unit._build_problem(0, 96, [[]])
    assert missing_pv.base_net_load_kwh[0, 0] == 0.25
    assert (missing_pv.import_reserve_kw[0], missing_pv.export_reserve_kw[0]) == (0, 4)
    assert unit.current_pv_bounds_kw == (0, 4)
    del unit.live.indices["pv"]
    if demand_and_solar == "issued":
        # Export an issued-forecast decision, then remove access to the dataset
        # before replay. Both the current measurements and the forecast are needed.
        from algorithms.export.bundle import export_tree
        from algorithms.export.consumer import BundleRuntime
        from algorithms.export.portable import decode
        from algorithms.export.references import begin_capture, set_capture_step
        from algorithms.registry import agent_spec
        from algorithms.runtime.interaction import decide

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
