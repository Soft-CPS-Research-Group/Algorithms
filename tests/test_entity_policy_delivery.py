"""Contract parity on artificial meter frames, with no simulator, training or dispatch."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from algorithms.export.bundle import export_tree
from algorithms.export.entity_delivery import replay
from algorithms.export.references import begin_capture, set_capture_step
from algorithms.export.site_delivery import prepare
from algorithms.registry import agent_spec, import_symbol
from algorithms.runtime.interaction import decide
from tests.ti_marl_fixtures import entity_payload, entity_specs, write_typed_interfaces


@pytest.mark.parametrize(
    "recipe",
    [
        "local-rbc",
        "local-rbc-series",
        "community-rbc-series",
        "mappo-series",
        "community-rbc",
        "constructor-price-rule",
        "mappo",
        "mat",
        "maddpg",
        "matd3",
        "padded-mappo",
        "mappo-lagrangian",
        "gnn-dt",
        "gnn-dt-mid-episode",
        "local-rbc-mid-episode",
        "mappo-lagrangian-mid-episode",
        "paspo",
    ],
)
def test_entity_delivery_round_trip(tmp_path, recipe):
    series = recipe.endswith("-series")
    recipe = recipe.removesuffix("-series")
    mid_episode = recipe.endswith("-mid-episode")
    recipe = recipe.removesuffix("-mid-episode")
    ev_controller = recipe in ("paspo", "gnn-dt")
    sites = ["Building_1" if ev_controller else "Building_2"]
    if recipe in ("mat", "community-rbc", "local-rbc"):
        sites.append("Building_3")
    record = yaml.safe_load(
        (Path(__file__).parents[1] / "configs/templates/comparators" / f"{recipe}.yaml").read_text()
    )
    stage = record["pipeline"][0]
    name = stage["algorithm"]
    hp = stage["hyperparameters"]
    hp["typed_interfaces_dir"] = str(write_typed_interfaces(tmp_path / "int", sites))
    path = tmp_path / "int" / f"{sites[0]}.yaml"
    definition = yaml.safe_load(path.read_text())
    definition["actuators"]["battery_1"]["reservation_profile"] = {
        "battery_efficiency": 0.94,
        "hourly_loss": 0.0,
    }
    definition["sensors"]["battery_1"]["channels"]["storage_state"]["observations"][
        "capacity_kwh"
    ] = {"unit": "kWh", "policy_input": True}
    definition["sensors"]["battery_1"]["channels"]["storage_state"]["observations"][
        "last_applied_power_kw"
    ] = {"unit": "kW", "policy_input": True}
    charger_values = {
        "last_applied_power_kw": ("kW", 0.0),
        "connected_ev_battery_capacity_kwh": ("kWh", 40.0),
        "connected_ev_required_soc_departure": ("fraction", 0.55),
        "hours_until_departure": ("h", 6.0),
        "connected_ev_departure_time_step": ("index", 24.0),
        "charger_efficiency_ratio": ("fraction", 0.95),
    }
    if ev_controller:
        definition["constraints"]["grid_export"] = {"unit": "kW", "max": 7.0}
        for key in ("battery_1", "deferrable_1"):
            del definition["actuators"][key]
            del definition["sensors"][key]
        definition["actuators"]["charger_1"]["reservation_profile"] = {
            "ev_battery_rating_kw": 7.0,
            "ev_taper_start_soc": 0.8,
            "ev_taper_at_full": 0.2,
            "battery_efficiency": 0.94,
            "hourly_loss": 0.0,
        }
        definition["sensors"]["charger_1"]["channels"]["ev_state"]["observations"].update(
            {key: {"unit": unit, "policy_input": True} for key, (unit, _) in charger_values.items()}
        )
    if recipe == "paspo":
        hp.update(phase="evaluate", fixed_modes={"Building_1:charger_1": "CHARGE_EV"})
    if recipe == "gnn-dt":
        hp.update(phase="evaluate", return_target=1.0)
    for site in sites:
        definition["agent"]["id"] = site
        (path.parent / f"{site}.yaml").write_text(yaml.safe_dump(definition))
    schema = tmp_path / "schema.json"
    schema.write_text(
        json.dumps(
            {
                "buildings": {
                    site: {
                        "electrical_storage": {"attributes": {"capacity": 10, "nominal_power": 5}},
                        "electrical_service": {
                            "limits": {"total": {"import_kw": 10, "export_kw": 7}}
                        },
                    }
                    for site in sites
                }
            }
        )
    )
    binding = tmp_path / "bindings.json"
    binding.write_text("{}")
    hp.update(simulator_bindings_path=str(binding), issued_forecasts_path=None)
    if "reference_sites" in hp:
        hp["reference_sites"] = len(sites)
    cfg = {
        "algorithm": {"name": name, "hyperparameters": hp},
        "training": {"seed": 22, "episodes": 0},
        "simulator": {"topology_mode": "static", "dataset_path": str(schema)},
    }
    spec = agent_spec(name)
    unit = import_symbol(spec.implementation)(cfg)
    if recipe == "paspo":
        unit.fitted_slots = set(unit.slots)
    if recipe == "gnn-dt":
        from algorithms.ti_marl.runtime.charging_view import PANEL_FORECAST_SIZE

        unit.target_profile = (1.0,) * unit.settings.return_horizon_steps
        unit.selected_percentile = unit.settings.return_percentile
        unit.return_profiles = {q: unit.target_profile for q in (50, 75, 90)}
        unit.ready, unit.return_range = True, (0.0, 2.0)
        if mid_episode:
            import torch

            # Give the fixture a reproducible sensitivity to the last load forecast slot.
            with torch.no_grad():
                for linear in (*unit.network.node_embeddings, *unit.network.states, unit.network.output):
                    linear.weight.zero_()
                    linear.bias.zero_()
                unit.network.node_embeddings[0].weight[0, -PANEL_FORECAST_SIZE + 96 + 95] = 1.0
                for linear in unit.network.states:
                    linear.weight[0, 0] = 1.0
                unit.network.output.bias[0] = 4.0
    unit.agent_name, unit.capabilities = name, spec.capabilities
    labels = ["electrical_storage"]
    specs = entity_specs(sites)
    specs["tables"]["storage"]["features"].extend(["capacity_kwh", "last_applied_power_kw"])
    if ev_controller:
        labels = ["electric_vehicle_storage_charger_1"]
        specs["tables"]["charger"]["features"].extend(charger_values)
    obs_names = ["hour", "electricity_pricing"]
    limits = {"low": [-1.0], "high": [1.0]}
    unit.attach_environment(
        observation_names=[obs_names] * len(sites),
        action_names=[labels] * len(sites),
        observation_space=[SimpleNamespace(low=np.zeros(2), high=np.ones(2))] * len(sites),
        action_space=[SimpleNamespace(**limits)] * len(sites),
        metadata={
            "interface": "entity",
            "topology_mode": "static",
            "entity_specs": specs,
            "building_names": sites,
            "seconds_per_time_step": 900,
        },
    )
    unit.on_episode_start(episode=0, training=False)
    begin_capture(unit, cfg)
    frames, outputs = [], []
    previous_payload = None
    for step in range(3 if mid_episode else 2):
        if mid_episode and step == 1:
            begin_capture(unit, cfg)
            if recipe == "local-rbc":
                unit.compiler._mismatch_counts = {(site, "battery_1"): 1 for site in sites}
                unit.rule._last_demand_kw = {site: float(i + 1) for i, site in enumerate(sites)}
            frames.clear()
            outputs.clear()
        set_capture_step(unit, step)
        payload = entity_payload(sites, time_step=step)
        if series:
            from tests.ti_marl_fixtures import with_series
            with_series(payload, sites, step=step)
        if mid_episode:
            load_column = specs["tables"]["building"]["features"].index("non_shiftable_load")
            payload["tables"]["building"][:, load_column] = [
                1.0 + 2 * step + i for i in range(len(sites))
            ]
        payload["tables"]["storage"] = np.column_stack(
            (payload["tables"]["storage"], [10.0] * len(sites), [0.0] * len(sites))
        )
        if ev_controller:
            readings = [
                [value - step if field == "connected_ev_departure_time_step" else value]
                for field, (_, value) in charger_values.items()
            ]
            if recipe == "paspo" and step == 1:
                # A changed departure leaves an unsettled service record for the
                # former visit without adding a new physical charging slot.
                readings[list(charger_values).index("connected_ev_departure_time_step")] = [24.0]
            payload["tables"]["charger"] = np.column_stack((payload["tables"]["charger"], *readings))
        if recipe == "gnn-dt" and step:
            from algorithms.ti_marl.learning.operating_reward import OPTIONAL_TERMS, TERM_WEIGHTS

            unit.info = {
                "thesis_reward_terms": dict.fromkeys((*TERM_WEIGHTS, *OPTIONAL_TERMS), 0.0),
                "entity_action_execution": {
                    "entries": [
                        {
                            "agent_id": sites[0],
                            "owner_module_id": sites[0] + "/charger_1",
                            "action_name": "electric_vehicle_storage",
                            "applied_power_kw": 2.1,
                        }
                    ]
                },
            }
            unit.observe_transition(actions=unit.requested)
            graph, keys = unit.current[sites[0]]
            for node, (_, rating) in keys.items():
                assert graph.actions[node].item() == pytest.approx(2.1 / rating)
        rows = [[12.0, 0.2 + step + i / 10] for i in range(len(sites))]
        if mid_episode and step == 1 and recipe == "mappo-lagrangian":
            unit.set_entity_transition_context(
                observation_payload=previous_payload, next_observation_payload=payload, info={}
            )
        unit.set_entity_observation_context(observation_payload=payload, info={})
        if series:
            by_site = {curve.site: curve for curve in unit.snapshot.outlooks}
            assert by_site[sites[-1]].values[1][3] == pytest.approx(2.03 + step + len(sites) - 1)
        previous_payload = payload
        outputs.append(decide(unit, rows, True)[-1])
        if recipe == "paspo" and step == 1:
            assert any(g.retired_pending_service for g in unit.snapshot.groups_for(sites[0]))
            assert [d.group_id for d in unit.sample.bundle.decisions] == list(unit.slots)
        if recipe == "gnn-dt":
            assert unit.current[sites[0]][1], "the network must control an active EV"
        frames.append(
            {
                "sequence": step,
                "site_id": "rh01",
                "observations": {
                    site: dict(zip(obs_names, row, strict=True))
                    for site, row in zip(sites, rows, strict=True)
                },
                "entity_frame": unit._export_references[-1]["entity_frame"],
            }
        )
    root = tmp_path / "source"
    result = export_tree(unit, root, {"config": cfg})
    assert result["deployment"]["eligible"]
    from algorithms import __version__
    from utils.training_provenance import digest, file_digest

    fixture = (
        Path(__file__).parents[1]
        / "contracts/bundle/v2/fixtures/valid_policy/artifact_manifest.json"
    )
    source = json.loads(fixture.read_text())
    source.update(
        agent=result, execution=result["composition"], deployment=result["deployment"], evidence={}
    )
    source["build"]["versions"]["energaize-algorithms"] = __version__
    source["algorithm"] = {"name": name}
    mapping = {"sites": [{"building_id": sites[-1], "site_id": "rh01"}]}
    source["provenance"] = {**mapping, "identity_sha256": digest(mapping)}
    source["environment"].update(
        building_names=sites,
        action_bounds=[limits] * len(sites),
        observation_names=[obs_names] * len(sites),
        action_names_by_agent={str(i): labels for i in range(len(sites))},
        encoders=source["environment"]["encoders"] * len(sites),
    )
    source["topology"].update(
        num_agents=len(sites),
        observation_dimensions=[2] * len(sites),
        action_dimensions=[1] * len(sites),
    )
    source["files"] = {
        p.relative_to(root).as_posix(): file_digest(p) for p in root.rglob("*") if p.is_file()
    }
    (root / "artifact_manifest.json").write_text(json.dumps(source))
    delivery = tmp_path / "delivery"
    prepare(
        root, delivery, sites[-1], "rh01", equipment_by_action={k: "device-" + k for k in labels}
    )
    if recipe == "local-rbc":
        from algorithms.export.local_entity import project_frame
        from algorithms.export.portable import decode, encode

        for frame in frames:
            frame["observations"] = {sites[-1]: frame["observations"][sites[-1]]}
            frame["entity_frame"] = encode(
                project_frame(decode(frame["entity_frame"]), specs, sites[-1])
            )
            if series:
                local = decode(frame["entity_frame"])["payload"]["forecasts"]
                assert local["solar_kw"].shape == (1, 96)
                assert local["valid"]["price_per_kwh"].shape == (1, 96)
                assert local["published_price"].shape == (1, 96)
                assert local["solar_kw"][0, 0] == pytest.approx(4 + frame["sequence"])
        execution = json.loads((delivery / "artifact_manifest.json").read_text())["execution"]
        assert execution["buildings"] == [sites[-1]]
        assert execution["step_seconds"] == 900
        assert execution["site_verification"]["samples"] == len(frames)
        assert not (delivery / "interfaces" / (sites[0] + ".yaml")).exists()
        assert "community_net_power_kw" not in execution["entity_tables"]["district"]["features"]
    if mid_episode:
        from algorithms.export.entity_delivery import EntityDelivery
        from algorithms.ti_marl.runtime.forecasts import ESTIMATED

        loaded = EntityDelivery(delivery)
        assert set(loaded.policy.unit.forecasts.history[0]) == set(loaded.policy.names)
        if recipe == "local-rbc":
            assert loaded.policy.unit.compiler.checkpoint_state()["mismatch_counts"] == {
                (sites[-1], "battery_1"): 1
            }
            assert loaded.policy.unit.rule._last_demand_kw == {sites[-1]: float(len(sites))}
        if hasattr(unit.settings, "reference_sites"):
            assert loaded.policy.unit.initial_population == unit.initial_population
        first_commands = loaded.predict(frames[0])
        curve = loaded.policy.unit.snapshot.outlooks[-1]
        previous_kw = 4.0 * len(sites)
        assert curve.quality[1][95] == ESTIMATED
        assert curve.values[1][95] == previous_kw
        assert curve.values[1][0] == previous_kw + 8.0
        if recipe == "gnn-dt":
            graph = loaded.policy.unit.current[sites[-1]][0]
            outlook = graph.features[0, -PANEL_FORECAST_SIZE:][:288].reshape(3, 96)
            np.testing.assert_allclose(outlook[1:].numpy(), np.arcsinh(curve.policy_values[1:]), atol=1e-6)
            without_load_history = EntityDelivery(delivery)
            without_load_history.policy.unit.forecasts.history.clear()
            without_load_history.policy.unit.forecasts.policy_history.clear()
            cold_commands = without_load_history.predict(frames[0])
            assert first_commands[0]["value"] != pytest.approx(cold_commands[0]["value"])
    commands = replay(delivery, frames)
    assert np.allclose([[c["value"] for c in row] for row in commands], outputs)
    if len(sites) > 1 and recipe != "local-rbc":
        with pytest.raises(ValueError, match="complete trained observation layout"):
            replay(
                delivery,
                [{**frames[0], "observations": {sites[-1]: frames[0]["observations"][sites[-1]]}}],
            )
    from copy import deepcopy

    if recipe == "gnn-dt":
        missing = deepcopy(frames[1])
        del missing["entity_frame"]["previous_feedback"]["entity_action_execution"]
        with pytest.raises(ValueError, match="metered charger execution"):
            replay(delivery, [frames[0], missing])
    changed = deepcopy(frames[0])
    changed["entity_frame"]["payload"]["meta"]["topology_version"] = "unbound-layout"
    with pytest.raises(ValueError, match="Topology changed"):
        replay(delivery, [changed])
    with pytest.raises(ValueError, match="consecutive"):
        replay(delivery, [frames[0], frames[0]])


@pytest.mark.parametrize(
    "name", ["CCLevel1", "CCLevel2", "CCLevel2Capacity", "CommunityCoordinator"]
)
def test_coordinator_reproduces_interval(tmp_path, name):
    from algorithms.export.consumer import BundleRuntime
    from algorithms.export.portable import decode

    spec = agent_spec(name)
    cfg = {
        "algorithm": {
            "hyperparameters": {"num_buildings": 2, "num_steps": 8, "cc_action_interval": 2}
        }
    }
    unit = import_symbol(spec.implementation)(cfg)
    unit.agent_name, unit.capabilities = name, spec.capabilities
    from algorithms.agents.cc_level2_agent import (
        _CC_LEVEL2_BUILDING_FEATURES,
        _CC_LEVEL2_DISTRICT_FEATURES,
    )

    channels = [*_CC_LEVEL2_DISTRICT_FEATURES, *_CC_LEVEL2_BUILDING_FEATURES]
    unit.attach_environment(
        observation_names=[channels] * 2,
        action_names=[["electrical_storage"]] * 2,
        action_space=[None] * 2,
        observation_space=[None] * 2,
        metadata={},
    )
    begin_capture(unit, cfg)
    for step in range(4):
        set_capture_step(unit, step)
        clock = getattr(unit, "set_episode_context", None)
        if clock:
            clock(episode_step=step, next_episode_step=None)
        decide(unit, [np.full(len(channels), step), np.full(len(channels), step + 1)], True)
    result = export_tree(unit, tmp_path, {"config": cfg})
    assert result["deployment"]["eligible"]
    runtime = BundleRuntime(
        tmp_path, {"agent": result, "execution": result["composition"]}, validate=False
    )
    for sample in unit._export_references:
        assert np.allclose(
            runtime.predict(decode(sample["observations"]), episode_step=sample["episode_step"]),
            decode(sample["output"]),
        )


@pytest.mark.parametrize("name", ["BCAgent", "IQLAgent"])
def test_offline_target_and_companion_rows(tmp_path, name):
    from algorithms.offline_rl import schema as cols
    from algorithms.offline_rl.bc_dataset import ObservationStandardiser
    from algorithms.offline_rl.bc_policy import BCPolicy
    from algorithms.offline_rl.iql_networks import GaussianPolicy

    w, a = len(cols.OBSERVATION_NAMES), len(cols.ACTION_NAMES)
    spec = agent_spec(name)
    model = (BCPolicy if name == "BCAgent" else GaussianPolicy)(w, a, [8])
    unit = import_symbol(spec.implementation)(
        model,
        ObservationStandardiser(np.ones(w), np.ones(w), list(cols.OBSERVATION_NAMES)),
        rbc_config={},
    )
    unit.agent_name, unit.capabilities = name, spec.capabilities
    unit.attach_environment(
        observation_names=[list(cols.OBSERVATION_NAMES)] * 5,
        action_names=[list(cols.ACTION_NAMES)] * 5,
        observation_space=[SimpleNamespace(low=np.zeros(w), high=np.ones(w))] * 5,
        action_space=[SimpleNamespace(low=-np.ones(a), high=np.ones(a))] * 5,
        metadata={},
    )
    begin_capture(unit, {})
    for step in range(2):
        set_capture_step(unit, step)
        decide(unit, [np.full(w, step + site / 10) for site in range(5)], True)
    result = export_tree(unit, tmp_path, {"config": {}})
    assert result["deployment"]["eligible"]

    from algorithms.export.site_delivery import _native_artifact

    source = {"execution": result["composition"], "agent": result}
    node, actor = _native_artifact(source, unit._target_idx)
    assert actor["path"] == "target.onnx" and node["input"] == "raw"
    assert _native_artifact(source, 0) is None


def test_offline_trace_preserves_site_membership_and_source_clock(tmp_path):
    import gzip

    from algorithms.export.recorded import CONTRACT, DecisionRecording, read_intervals

    trace = DecisionRecording(2, 1000)
    trace.append(3, ["A", "B"], [["ev"], ["battery"]], [[0.7], [-0.5]])
    trace.append(4, ["B"], [["battery"]], [[0.2]])
    info = trace.publish(tmp_path)
    trace.close()
    assert info["intervals"] == 2 and info["first_step"] == 3 and info["last_step"] == 4
    with gzip.open(tmp_path / info["path"], "rt") as source:
        assert json.loads(source.readline()) == [3, {"A": {"ev": 0.7}, "B": {"battery": -0.5}}]
        assert json.loads(source.readline()) == [4, {"B": {"battery": 0.2}}]
    (tmp_path / "artifact_manifest.json").write_text(
        json.dumps({"contract": CONTRACT, "metadata": {"site_id": "house"}})
    )
    with gzip.open(tmp_path / "site.jsonl.gz", "wt") as target:
        target.write('[1003,{"ev":0.7}]\n')
    assert read_intervals(tmp_path, [{"site_id": "house", "sequence": 1003}]) == [{"ev": 0.7}]
    with pytest.raises(ValueError, match="no recorded action"):
        read_intervals(tmp_path, [{"site_id": "house", "sequence": 1004}])


def test_local_mpc_frame_keeps_only_the_selected_charger_and_its_visiting_ev():
    from algorithms.export.local_entity import project_frame

    specs = {
        "tables": {
            "district": {"ids": ["district_0"], "features": ["hour", "community_import_power_kw"]},
            "building": {"ids": ["A", "B"], "features": ["load"]},
            "charger": {"ids": ["A/c", "B/c"], "features": ["soc"]},
            "ev": {"ids": ["vehicle1", "vehicle2"], "features": ["capacity"]},
        }
    }
    payload = {
        "meta": {
            "time_step": 8,
            "algorithms_connected_ev_sessions": {"A/c": "first", "B/c": "second"},
            "algorithms_forecast_disturbances": {
                "native_baselines": {
                    "building:A": {"forecast_load_next_1h": 3},
                    "building:B": {"forecast_load_next_1h": 4},
                    "district:district_0": {
                        "forecast_price_next_1h": 0.1,
                        "forecast_load_next_1h": 7,
                    },
                },
                "events": [
                    {"target_type": "building", "target_id": site, "target_feature": "*"}
                    for site in ("A", "B", "*")
                ],
            },
            "runtime_status": {
                "asset_availability": [
                    {"target_id": "vehicle2"},
                    {"building_id": "B", "target_id": "vehicle1"},
                ]
            },
        },
        "tables": {
            "district": [[12, 21]],
            "building": [[9], [3]],
            "charger": [[0.3], [0.8]],
            "ev": [[50], [40]],
        },
        "edges": {
            "building_to_charger": [[0, 0], [1, 1]],
            "charger_to_ev_connected": [[0, 1], [1, 0]],
            "charger_to_ev_connected_mask": [1, 1],
        },
    }
    source = {
        "episode_start_time_step": 0,
        "payload": payload,
        "issued": {"A": 1, "B": 2},
        "appliance_tables": {"A": {}, "B": {}},
    }
    frame = project_frame(source, specs, "B")
    projected = frame["payload"]
    assert projected["meta"]["local_ev_ids"] == ["vehicle1"]
    assert projected["meta"]["algorithms_connected_ev_sessions"] == {"B/c": "second"}
    disturbances = projected["meta"]["algorithms_forecast_disturbances"]
    assert [row["target_id"] for row in disturbances["events"]] == ["B", "*"]
    assert disturbances["native_baselines"] == {
        "building:B": {"forecast_load_next_1h": 4},
        "district:district_0": {"forecast_price_next_1h": 0.1},
    }
    assert projected["meta"]["runtime_status"]["asset_availability"] == [
        {"building_id": "B", "target_id": "vehicle1"}
    ]
    assert projected["edges"]["charger_to_ev_connected"] == [[0, 0]]
    assert projected["tables"]["ev"].tolist() == [[50]]
    assert projected["tables"]["district"].tolist() == [[12]]
    assert frame["issued"] == {"B": 2} and frame["appliance_tables"] == {"B": {}}


def test_projected_site_retains_its_contract_and_pending_service(tmp_path):
    from algorithms.export.local_entity import project_policy
    from algorithms.export.portable import decode, encode

    sites = ["A", "AB"]
    specs = {
        "tables": {"building": {"ids": sites, "features": ["load"]}},
        "published_service_contracts": {"A": {"import_kw": 4}, "AB": {"import_kw": 12}},
    }
    attach = {
        "metadata": {"entity_specs": specs},
        "observation_names": [["load"], ["load"]],
        "action_names": [[], []],
        "observation_space": [{"low": [0], "high": [10]}] * 2,
        "action_space": [{"low": [], "high": []}] * 2,
    }
    checkpoint = {
        "health": {},
        "mismatch_counts": {},
        "unconfirmed_outputs": {},
        "observed_bindings": {(site, "charger", f"{site}/port") for site in sites},
        "charger_commitments": {f"{site}:port:pending:1": {"vehicle": site} for site in sites},
        "programme_commitments": {(f"{site}:wash", f"{site}/washer"): {} for site in sites},
    }
    data = {
        "algorithm": "ThesisLocalRBC",
        "attachment": encode(attach),
        "inventories": {},
        "context_history": {"sites": dict.fromkeys(sites, {}), "compiler": encode(checkpoint)},
    }
    ref = {
        "episode_start_time_step": 0,
        "payload": {"tables": {"building": [[1], [4]]}, "meta": {}},
    }
    (tmp_path / "bindings.json").write_text("{}")
    local, _, _ = project_policy(tmp_path, data, "A", 0, ref)
    assert local["metadata"]["entity_specs"]["published_service_contracts"] == {
        "A": {"import_kw": 4}
    }
    local_state = decode(data["context_history"]["compiler"])
    assert local_state["observed_bindings"] == {("A", "charger", "A/port")}
    assert local_state["charger_commitments"] == {"A:port:pending:1": {"vehicle": "A"}}
    assert local_state["programme_commitments"] == {("A:wash", "A/washer"): {}}
