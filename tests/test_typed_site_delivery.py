"""Compile a single-house meter sequence and compare exported typed commands without an env."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml

from algorithms.export.bundle import export_tree
from algorithms.export.site_delivery import prepare
from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.runtime.bindings import SimulatorBindingMap
from algorithms.ti_marl.runtime.contracts import (
    TypedObservationSample,
    TypedRuntimeEntity,
    TypedRuntimeFrame,
)
from algorithms.ti_marl.runtime.forecasts import CHANNELS, reservation_envelopes
from algorithms.ti_marl.runtime.site_delivery import BoundSitePolicy
from tests.test_ti_marl_policy_runtime import agent_config
from tests.ti_marl_fixtures import typed_interface_payload
from utils.training_provenance import digest, file_digest

AGENT = "Building_1"
ASSETS = {"battery_1": "ess-01", "charger_1": "evse-01", "deferrable_1": "washer-01"}


def make_sequence(directory, checkpoint=None, device="cpu"):
    from dataclasses import replace

    cfg = agent_config(directory)
    h = cfg["algorithm"]["hyperparameters"]
    h.update(method_variant="v2", torch_device="cpu", reservation_error_kw=0.25)
    if checkpoint:
        h["actor"].update(d_model=128, relation_layers=2, readout="household_start")
    for unused in ("Building_2", "Building_3"):
        (directory / "interfaces" / f"{unused}.yaml").unlink()
    definitions = typed_interface_payload(AGENT)
    definitions["sensors"]["self"]["channels"]["energy"]["observations"]["non_shiftable_load"][
        "unit"
    ] = "kWh"
    definitions["constraints"]["grid_export"] = {"unit": "kW", "max": 10.0}
    battery = definitions["actuators"]["battery_1"]
    battery["reservation_profile"] = {"battery_efficiency": 0.94, "hourly_loss": 0.0}
    definitions["actuators"]["charger_1"]["reservation_profile"] = {
        **battery["reservation_profile"],
        "ev_battery_rating_kw": 7.0,
        "ev_taper_start_soc": 0.8,
        "ev_taper_at_full": 0.2,
    }
    additions = {
        ("deferrable_1", "schedule"): {
            "cycle_duration_steps": "count",
            "hours_until_deadline": "h",
            "start_power_kw": "kW",
            "cycle_peak_power_kw": "kW",
        },
        ("battery_1", "storage_state"): {"capacity_kwh": "kWh", "last_applied_power_kw": "kW"},
        ("charger_1", "ev_state"): {
            "last_applied_power_kw": "kW",
            "connected_ev_battery_capacity_kwh": "kWh",
            "connected_ev_required_soc_departure": "fraction",
            "hours_until_departure": "h",
            "charger_efficiency_ratio": "fraction",
        },
    }
    for (sensor, channel), additions_ in additions.items():
        definitions["sensors"][sensor]["channels"][channel]["observations"].update(
            {name: {"unit": unit, "policy_input": True} for name, unit in additions_.items()}
        )
    directory.joinpath("interfaces", f"{AGENT}.yaml").write_text(yaml.safe_dump(definitions))
    from algorithms.registry import AGENT_SPECS

    agent = TIMARL(cfg)
    agent.capabilities = AGENT_SPECS["TIMARL"].capabilities
    from algorithms.ti_marl.runtime.forecasts import ForecastInputs

    agent.forecasts = ForecastInputs(900)
    agent.actor.step_seconds = agent.compiler.seconds_per_time_step = 900.0
    if checkpoint:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor"]
        agent.actor.load_state_dict(weights, strict=True)
    agent.actor.eval()
    agent.actor.to("cpu")
    trained = directory / "source"
    exported = export_tree(agent, trained, {"config": cfg})
    fixture = (
        Path(__file__).resolve().parents[1]
        / "contracts/bundle/v2/fixtures/valid_policy/artifact_manifest.json"
    )
    manifest = json.loads(fixture.read_text())
    identity = {"sites": [{"building_id": AGENT, "site_id": "house-demo"}]}
    manifest["agent"] = exported
    manifest.update(
        execution=exported["composition"],
        deployment=exported["deployment"],
        evidence={},
        algorithm={"name": "TIMARL"},
        provenance={**identity, "identity_sha256": digest(identity)},
    )
    manifest["environment"]["building_names"] = [AGENT]
    manifest["files"] = {
        p.relative_to(trained).as_posix(): file_digest(p) for p in trained.rglob("*") if p.is_file()
    }
    (trained / "artifact_manifest.json").write_text(json.dumps(manifest))
    actuator_names = ASSETS
    bindings = {
        "actuators": actuator_names,
        "pv_lag_steps": 0,
        "observations": {"battery_1.storage_state.soc": "ems.soc"},
        "forecasts": dict(zip(CHANNELS, ("tariff", "demand", "pv"))),
    }
    destination = prepare(
        trained, directory / device, AGENT, "house-demo", device=device, typed_bindings=bindings
    )
    compiler = agent.compiler
    compiler.adapter.bindings = SimulatorBindingMap(
        {
            "version": "ti_marl_simulator_bindings_v1",
            "agents": {
                AGENT: {"actuators": {k: {"entity_id": v} for k, v in actuator_names.items()}}
            },
        }
    )
    interface = compiler.interface_registry.for_agent(AGENT)
    frames, expected = [], []
    for step in range(4):
        t = float(step * 900)
        common = {
            "soc": 0.4 + step / 100,
            "capacity_kwh": 20,
            "available_charge_action_normalized": 1,
            "available_discharge_action_normalized": 1,
            "max_charge_power_kw": 5,
            "max_discharge_power_kw": 5,
            "connected_state": 1,
            "connected_ev_soc": 0.40 + step / 100,
            "connected_ev_battery_capacity_kwh": 40,
            "connected_ev_required_soc_departure": 0.5,
            "hours_until_departure": 2 - step / 4,
            "charger_efficiency_ratio": 0.95,
            "charging_building_headroom_kw": 12,
            "charging_building_export_headroom_kw": 9,
            "pending": int(step == 2),
            "can_start": int(step == 2),
            "must_run": int(step == 2),
            "start_power_kw": 0.5,
            "cycle_peak_power_kw": 0.5,
            "cycle_duration_steps": 1,
            "hours_until_deadline": 0.0,
            "net_power_kw": 1,
            "electricity_pricing": 0.12 + step / 10,
            "non_shiftable_load": 0.5,
        }
        readings, samples = {}, []
        for sensor in interface.sensors:
            for obs in sensor.observations:
                val = float(common.get(obs.observation_id, 0))
                sample = TypedObservationSample(
                    AGENT,
                    sensor.sensor_id,
                    obs.channel_id,
                    obs.observation_id,
                    (val,),
                    (1,),
                    obs.unit,
                    t,
                    provenance="meter",
                )
                samples.append(sample)
                readings[bindings["observations"].get(obs.path, obs.path)] = {
                    "unit": obs.unit,
                    "timestamp_seconds": t,
                    "value": [val],
                    "provenance": "meter",
                }
        entities = tuple(
            TypedRuntimeEntity(
                actuator_names[a.actuator_id],
                a.source_entity_type,
                AGENT,
                True,
                {
                    "available_charge_action_normalized": 1.0,
                    "available_discharge_action_normalized": 1.0,
                    "can_start": float(step == 2),
                },
            )
            for a in interface.actuators
        )
        frame = TypedRuntimeFrame(
            "typed_runtime_v1",
            f"m-{step}",
            t,
            step,
            1,
            (AGENT,),
            (AGENT,),
            tuple(samples),
            (),
            entities,
            provenance="site_telemetry",
        )
        fc = {
            "issued_at_seconds": t - 30,
            "received_at_seconds": t - 10,
            "valid_from_seconds": t,
            "interval_seconds": 900,
            "channels": {
                "tariff": [0.1 + 0.05 * (j % 4) for j in range(96)],
                "pv": [float((j + step) % 4) for j in range(96)],
                "demand": [1.5] * 96,
            },
        }
        record = {k: v for k, v in fc.items() if k != "channels"}
        record.update({key: fc["channels"][name] for key, name in bindings["forecasts"].items()})
        snapshot = compiler.compile_frame(frame)
        selected = agent.forecasts.live.at(t, None, {AGENT: {"site": AGENT, **record}})
        snapshot = agent.forecasts.snapshot(
            snapshot, selected, t, error_kw=agent.reservation_error, pv_lag_steps=0
        )
        snapshot = replace(
            snapshot,
            reservation_envelopes=reservation_envelopes(
                snapshot, compiler.interface_registry, agent.reservation_error
            ),
        )
        with torch.inference_mode():
            commands = agent.command_builder.build(
                snapshot, agent.actor(snapshot, deterministic=True).executed
            )
        expected.append(
            [dict(asdict(c), equipment_id=actuator_names[c.actuator_id]) for c in commands]
        )
        frames.append(
            {
                "site_id": "house-demo",
                "frame_id": frame.frame_id,
                "timestamp_seconds": t,
                "sequence": step,
                "topology_version": 1,
                "observations": readings,
                "forecasts": fc,
                "health_evidence": [],
                "execution_feedback": [],
                "entities": [asdict(e) for e in entities],
            }
        )
    return destination, frames, json.loads(json.dumps(expected))


def test_site_telemetry_replays_original_commands(tmp_path):
    path, frames, expected = make_sequence(tmp_path)
    site = BoundSitePolicy(path.parent, json.loads(path.read_text()))
    assert any(c["action_id"] == "start" for row in expected for c in row)
    for message, reference in zip(frames, expected):
        result = json.loads(json.dumps(site.decide(message)))
        assert len(result) == len(reference) == 3
        for cmd, trained in zip(result, reference):
            assert {**cmd, "value": trained["value"]} == trained
            assert cmd["value"] == pytest.approx(trained["value"], abs=1e-5)
    with pytest.raises(ValueError, match="different installation"):
        site.decide({**frames[0], "site_id": "different"})


def test_replay_checks_equipment_source_for_bound_observation(tmp_path):
    path, frames, _ = make_sequence(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["bindings"]["observation_sources"] = {"battery_1.storage_state.soc": "ess-01"}
    policy = BoundSitePolicy(path.parent, manifest)
    reading = frames[0]["observations"]["ems.soc"]
    reading["source_entity_id"] = "another-battery"
    with pytest.raises(ValueError, match="Unexpected equipment"):
        policy.decide(frames[0])
    reading["source_entity_id"] = "ess-01"
    assert policy.decide(frames[0])


def test_resumed_actor_matches_uninterrupted_decisions(tmp_path):
    path, frames, expected = make_sequence(tmp_path)
    manifest = json.loads(path.read_text())
    running = BoundSitePolicy(path.parent, manifest)
    for frame in frames[:2]:
        running.decide(frame)
    state = json.loads(json.dumps(running.checkpoint_before(2), allow_nan=False))
    resumed = BoundSitePolicy(path.parent, manifest)
    with pytest.raises(ValueError):
        resumed.restore_before(3, state)
    resumed.restore_before(2, state)
    assert resumed.policy.forecasts.live.records == running.policy.forecasts.live.records
    assert resumed.policy.forecasts.policy_history == running.policy.forecasts.policy_history
    assert resumed.policy.forecasts.issued_margins == running.policy.forecasts.issued_margins
    assert resumed.policy.forecasts.live.records[AGENT]
    for frame, reference in zip(frames[2:], expected[2:]):
        # A missing forecast makes previously measured load relevant after recovery.
        frame = {**frame, "forecasts": None}
        left = running.decide(frame)
        assert resumed.decide(frame) == left
        assert len(left) == len(reference)



def test_typed_delivery_accepts_legacy_v2_alias_and_rejects_other_control_profiles(tmp_path):
    from algorithms.ti_marl.runtime.site_policy import TypedSitePolicy

    directory, _, _ = make_sequence(tmp_path)
    source = directory.parent / "actor.pth"
    compiler = BoundSitePolicy(directory.parent, json.loads(directory.read_text())).policy.compiler
    state = torch.load(source, map_location="cpu", weights_only=True)
    state["method_variant"] = state["serving_contract"]["actor_constructor"]["variant"] = "v2"
    settings = state["serving_contract"]
    settings["adaptive_reservation_error"] = True
    settings["evaluation_order_seed"] = 2
    path = tmp_path / "adapted.pth"
    torch.save(state, path)
    policy = TypedSitePolicy(path, compiler)
    assert policy.actor.variant == "V5-Choice-Critic"
    assert policy.actor.order_seed == 2 and policy.forecasts.adaptive_reservation_error

    for changes in (
        {"requires_community_coordinator": True},
        {"comparison_settings": {"charger_only_local_rule": "RBC"}},
        {"comparison_settings": {"fixed_allocation_modes": {"ev": "CHARGE_EV"}}},
        {"actor_constructor": {**settings["actor_constructor"], "variant": "V2-Site-Return"}},
    ):
        torch.save({**state, "serving_contract": {**settings, **changes}}, path)
        with pytest.raises(ValueError, match="standalone V5-Choice-Critic"):
            TypedSitePolicy(path, compiler)
