"""Contract checks with small files and tensors. No simulator or solver is opened."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from algorithms.comparators.gnn_dt import GRAPH_SCHEMA, feature_width, load_trajectories
from algorithms.comparators.paspo import deterministic_beta
from algorithms.runtime.action_audit import _applied_measurement
from algorithms.runtime.annual_handover import verify_annual_origin
from algorithms.runtime.chapter7_selection import THESIS_PROFILE, verify_confirmation_selection
from algorithms.runtime.evaluation import policy_digest


def test_settled_phase_violation_needs_same_interval_and_meter_reconciliation():
    building = SimpleNamespace(
        net_electricity_consumption=[1.5],
        _charging_constraints_enabled=True,
        _electrical_service_enabled=True,
        _electrical_service_allocation=(0, 0.0),
        _charging_phase_power_history_kw={"L1": [4.0], "L2": [1.0], "L3": [1.0]},
        _ops_service=SimpleNamespace(record_settled_electrical_service_state=lambda: None),
    )
    phases = ("L1", "L2", "L3")
    limits = {"total": {"import_kw": 9.0}, "per_phase": {p: {"import_kw": 3.0} for p in phases}}
    measured = _applied_measurement(building, 0, limits, 900, phases)
    assert measured["exceedance_kwh"] == pytest.approx(0.25)
    assert measured["source"] == "site_meter_and_settled_simulator_phase_balance"
    building._electrical_service_allocation = (1, 0.0)
    assert _applied_measurement(building, 0, limits, 900, phases)["exceedance_kwh"] is None
    building._electrical_service_allocation = (0, 0.0)
    building._charging_phase_power_history_kw["L1"] = [7.0]
    assert _applied_measurement(building, 0, limits, 900, phases)["exceedance_kwh"] is None


@pytest.mark.parametrize(
    "a,b,value", [(1, 1, 0.5), (1, 0.5, 1), (0.5, 1, 0), (0.5, 0.5, 0), (2, 4, 0.25)]
)
def test_paspo_deterministic_beta_including_boundary_modes(a, b, value):
    beta = torch.distributions.Beta(torch.tensor(float(a)), torch.tensor(float(b)))
    assert deterministic_beta(beta, "mode").item() == pytest.approx(value)
    assert deterministic_beta(beta, "mean").item() == pytest.approx(a / (a + b))


def test_archive_random_access_preserves_sparse_edges_and_partial_block_returns(tmp_path):
    sha = "a" * 64
    manifest = {
        "stage1_sites": ["home"],
        "stage1_manifest_sha256": sha,
        "datasets": {sha: {"calendar_origin": "2023-01-01", "members": ["home"]}},
    }
    graph = {
        "features": [[int(k == t) for k in range(feature_width(()))] for t in (0, 1, 2)],
        "edges": [[0, 1], [1, 2]],
        "actions": [0.0, 0.0, 0.75],
        "targets": [0.0, 0.0, 0.6],
        "active": [False, False, True],
    }
    row = {
        "steps": [
            {"site_graphs": {"home": graph}, "absolute_time_step": t, "reward": t + 1}
            for t in range(3)
        ],
        "split": "train",
        "site_fields": [],
        "graph_schema": GRAPH_SCHEMA,
        "source": "bau",
        "reward_contract": {},
        "eligible_start": 0,
        "eligible_end_exclusive": 3,
        "continuation_end_exclusive": 3,
        "provenance": {
            "dataset_sha256": sha,
            "calendar_origin": "2023-01-01",
            "teacher": "bau",
            "producer": "run",
            "teacher_parameters": {"storage_min_soc": 0.1, "storage_max_soc": 1.0},
            "input_identity": sha,
            "members": ["home"],
            "stage1_manifest_sha256": sha,
        },
    }
    path = tmp_path / "teacher.jsonl"
    path.write_text(json.dumps(row))
    blocks, *_, full_returns, _ = load_trajectories(
        path, gamma=0.5, horizon=2, manifest=manifest, split="train", fields=(), reward_contract={}
    )
    assert full_returns == [[2.0, 2.0]]
    assert [len(block) for block in blocks] == [2, 1]
    assert blocks[1][0].rtg == 3.0
    last = blocks[0][:][-1]
    assert last.block_step == 1
    assert last.actions.tolist() == [0.0, 0.0, 0.75]
    assert last.targets.tolist() == pytest.approx([0.0, 0.0, 0.6])
    assert last.active.tolist() == [False, False, True]
    from algorithms.comparators.gnn_dt import frame

    original = frame(graph["features"], graph["edges"], graph["actions"], graph["active"], 2.0)
    torch.testing.assert_close(last.adjacency, original.adjacency)
    blocks[0].store.file.close()


def test_confirmation_follows_selected_policy_not_only_weights(tmp_path):
    class Policy:
        checkpoint_training_seed = 22
        selected_percentile = 90

        def evaluation_policy_state(self):
            return self.selected_percentile, {"actor": torch.tensor([1.0])}

    agent = Policy()
    selection = {
        "schema": "chapter7-validation-selection-v1",
        "algorithm": "GNNDT",
        "objective": THESIS_PROFILE,
        "gamma_per_hour": 0.99,
        "training_seed": 22,
        "return_percentile": 90,
        "selected_checkpoint_sha256": "a" * 64,
        "selected_policy_sha256": policy_digest(agent),
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection))
    protocol = {
        "selected_checkpoint_sha256": "a" * 64,
        "selection_record_path": str(path),
        "selection_record_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    verify_confirmation_selection(protocol, "GNNDT", agent)
    agent.selected_percentile = 75
    with pytest.raises(ValueError, match="return_percentile"):
        verify_confirmation_selection(protocol, "GNNDT", agent)
    path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_confirmation_selection(protocol, "GNNDT", agent)


def test_annual_requires_matching_measured_reset_including_satisfied_evs(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from algorithms.runtime import annual_handover

    hp = SimpleNamespace(bau_handover_path=None)
    controller = SimpleNamespace(
        model=SimpleNamespace(settings=hp),
        env=SimpleNamespace(
            time_step=0, episode_tracker=SimpleNamespace(episode_start_time_step=0)
        ),
    )
    assert not verify_annual_origin(controller)["bau_origin_verified"]
    state = {"stationary_kwh": {"s": 2.0}, "connected_evs": [{"session": "already-charged"}]}
    record = {
        "schema": "chapter7-bau-handover-v1",
        "policy": "NormalTargetPolicy",
        "source_dataset_sha256": "a" * 64,
        "source_input_sha256": "b" * 64,
        "requested_actions_sha256": "d" * 64,
        "history_intervals": 96,
        "history_start_utc": "2024-12-31T00:00:00+00:00",
        "handover_utc": "2025-01-01T00:00:00+00:00",
        "state": state,
    }
    hp.bau_handover_path = tmp_path / "handover.json"
    hp.bau_handover_path.write_text(json.dumps(record))
    hp.bau_handover_sha256 = hashlib.sha256(hp.bau_handover_path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        annual_handover, "_dated_inputs", lambda c: (datetime(2025, 1, 1, tzinfo=timezone.utc), {})
    )
    monkeypatch.setattr(annual_handover, "inventory", lambda env: state)
    assert verify_annual_origin(controller)["bau_origin_verified"]
    monkeypatch.setattr(annual_handover, "inventory", lambda env: {**state, "connected_evs": []})
    with pytest.raises(ValueError, match="connected_evs"):
        verify_annual_origin(controller)


def test_graph_store_rejects_an_active_site_or_disconnected_ev():
    from algorithms.comparators.graph_archive import GraphStore

    store = GraphStore(4)
    try:
        with pytest.raises(ValueError, match="connected EV"):
            store.append(
                {
                    "features": [[1, 0, 0, 0]],
                    "edges": [],
                    "actions": [1],
                    "targets": [1],
                    "active": [True],
                }
            )
        with pytest.raises(ValueError, match="equipment connection"):
            store.append(
                {
                    "features": [[1, 0, 0, 0], [0, 0, 1, 0]],
                    "edges": [],
                    "actions": [0, 1],
                    "targets": [0, 1],
                    "active": [False, True],
                }
            )
    finally:
        store.file.close()


def test_gnndt_rejects_reinterpreting_weights_with_different_heads(tmp_path):
    from algorithms.comparators.gnn_dt import GNNDT

    path = tmp_path / "weights.pth"
    settings = SimpleNamespace(heads=4, width=8, context_steps=20, return_horizon_steps=96)
    agent = object.__new__(GNNDT)
    agent.settings = settings
    torch.save({"architecture": agent._architecture()}, path)
    settings.heads = 2
    with pytest.raises(ValueError, match="attention heads"):
        agent.load_checkpoint(path)


def test_handover_distinguishes_running_programmes_with_same_served_energy():
    from algorithms.runtime.annual_handover import inventory

    cycle = {"cycle_id": "load", "load_profile": [1.0, 3.0, 0.0]}
    appliance = SimpleNamespace(
        name="dryer", deferrable_appliance_simulation=SimpleNamespace(flexibility_schedule=[cycle])
    )
    site = SimpleNamespace(
        name="home",
        electrical_storage=None,
        electric_vehicle_chargers=[],
        deferrable_appliances=[appliance],
    )
    row = dict(
        member_id="home",
        appliance_id="dryer",
        cycle_id="load",
        state="running",
        earliest_start_time_step=0,
        latest_start_time_step=2,
        deadline_time_step=4,
        start_time_step=0,
        requested_energy_kwh=4.0,
        served_energy_kwh=1.0,
    )
    env = SimpleNamespace(
        time_step=1,
        episode_tracker=SimpleNamespace(episode_start_time_step=0),
        buildings=[site],
        get_deferrable_service_audit=lambda: {"records": [row]},
    )
    measured = inventory(env)["programmes"]
    cycle["load_profile"] = [1.0, 0.0, 3.0]
    assert measured[0]["remaining_profile_kwh"] == [3.0, 0.0]
    assert inventory(env)["programmes"] != measured


def test_ideal_archive_can_collect_a_short_prefix_of_the_full_solve():
    from pathlib import Path

    import yaml

    from algorithms.configuration.project import validate_config

    config = yaml.safe_load(Path("configs/templates/comparators/gnn-dt-collect.yaml").read_text())
    hp = config["pipeline"][0]["hyperparameters"]
    hp.update(
        archive_teacher="ideal_optimisation",
        collect_transitions=312,
        teacher_solver={"forecast": "perfect_week", "continuation_hours": 24},
    )
    start = config["simulator"]["simulation_start_time_step"]
    config["simulator"].update(simulation_end_time_step=start + 768, episode_time_steps=769)
    hp["eligible_end_exclusive"] = start + 768
    validated = validate_config(config)
    assert validated.pipeline[0].hyperparameters.collect_transitions == 312
    hp["collect_transitions"] = 673
    with pytest.raises(ValueError, match="prefix"):
        validate_config(config)


def test_teacher_assets_are_bound_to_each_release_and_fit_job():
    from algorithms.comparators.archive_source import verify_operating_assets

    fit = {"dataset_sha256": "2023", "operating_inputs_sha256": "a" * 64}
    other = {"dataset_sha256": "2024", "operating_inputs_sha256": "b" * 64}
    manifest = {"datasets": {"2023": {}, "2024": {"operating_inputs_sha256": "b" * 64}}}
    verify_operating_assets(other, fit, manifest)
    with pytest.raises(ValueError, match="operating inputs"):
        verify_operating_assets({**other, "operating_inputs_sha256": "a" * 64}, fit, manifest)
    with pytest.raises(ValueError, match="operating inputs"):
        verify_operating_assets(other, fit, {"datasets": {"2023": {}, "2024": {}}})


@pytest.mark.parametrize("variant", ["V1-Independent", "V5-Choice-Critic"])
def test_thesis_minibatches_cover_the_rollout_once_per_epoch(variant):
    from algorithms.ti_marl.learning.prefix_ppo import PrefixPPO

    ppo = object.__new__(PrefixPPO)
    ppo.minibatch_steps = 32
    ppo.variant = variant
    batches = ppo._minibatches(128)
    assert [len(b) for b in batches] == [32] * 4
    assert sorted(torch.cat(batches).tolist()) == list(range(128))


@pytest.mark.parametrize(
    "variant,adaptive",
    [("V1-Independent", False), ("V2-Site-Return", False), ("V5-Choice-Critic", False),
     ("V5-Choice-Critic", True)],
)
def test_chapter7_keeps_the_selected_calibration_after_reset(variant, adaptive):
    from algorithms.ti_marl.operational import OperatingControl

    class Attached:
        def attach_environment(self, **kwargs):
            pass

        def on_episode_start(self, *, episode, training):
            pass

    class Operating(OperatingControl, Attached):
        pass

    policy = object.__new__(Operating)
    policy.method_variant = variant
    policy.thesis_method = True
    policy.manager = policy.forecasts = None
    policy.archive = policy._default_archive_path = None
    policy.adaptive_reservation_error = adaptive
    policy.metered_export_reserve = False
    policy.attach_environment(metadata={"seconds_per_time_step": 900})
    assert policy.forecasts.frozen_calibration is (not adaptive)
    policy.on_episode_start(episode=1, training=True)
    assert policy.forecasts.frozen_calibration is (not adaptive)
    assert policy.forecasts.net_meters is None
    from types import SimpleNamespace

    policy.actor = SimpleNamespace(rolling_service_reserve=True)
    policy.on_episode_start(episode=2, training=True)
    assert policy.forecasts.frozen_calibration is (not adaptive)
    assert policy.forecasts.net_meters is not None
