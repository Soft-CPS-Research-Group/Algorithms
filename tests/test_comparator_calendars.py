"""Calendar, input provenance and replay budgets with no simulator construction."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from algorithms.configuration.project import validate_config
from algorithms.runtime.atomic import file_hash
from algorithms.runtime.community_episodes import CommunityEpisodeSource
from algorithms.runtime.inputs import validate_inputs
from algorithms.runtime.resume import capture_runtime, restore_runtime, resume_signature
from algorithms.utils.replay_memory import chapter7_replay_memory
from scripts.prepare_comparator_calendar import schedule, training_windows
from scripts.prepare_timarl_chapter7 import REFERENCE, load_calendar, training_job


def test_budget_uses_one_clean_segment_per_community_including_successor():
    windows = {
        "resolution_minutes": 15,
        "test_2025": {"step_window": [5500, 9000]},
        "validation_blocks": [{"step_window": [2800, 3200]}],
        "validation_guard_blocks": [{"step_window": [3200, 3300]}],
        "training_eligible_segments": [{"step_window": [0, 2800]}, {"step_window": [3300, 5500]}],
    }
    pool = {str(i) for i in range(280)}
    options = dict(
        sample=lambda _, seed, **kw: {"step_window": [0, 576], "seed": seed},
        pick_sites=lambda case, cat, seed: sorted(pool)[seed % 50 : seed % 50 + 25],
        catalogue=None,
        segments=training_windows(windows),
        pool=pool,
    )

    def draw(seed):
        return list(schedule({}, None, seed, 2001, **options))

    first = draw(22)
    assert first == draw(22) and first != draw(23)
    assert len({tuple(c["sites"]["ids"]) for c in first}) > 1
    assert sum(c["step_window"][1] - c["step_window"][0] - 1 for c in first) == 2001
    for case in first:
        a, b = case["step_window"]
        assert 480 <= b - a - 1 <= 672
        assert any(lo <= a < b <= hi for lo, hi in options["segments"])
    with pytest.raises(ValueError, match="overlap"):
        training_windows({**windows, "training_eligible_segments": [{"step_window": [0, 2801]}]})


def test_timarl_phase_recipes_use_registered_inputs_and_budget(tmp_path):
    example = {
        "community_id": "draw-1",
        "dataset_path": "/data/datasets/cap7-draw-1/schema.json",
        "issued_forecasts_path": "/data/datasets/cap7-draw-1/forecasts.jsonl",
        "simulation_start_time_step": 15,
        "simulation_end_time_step": 40,
        "random_seed": 22,
    }
    calendar = tmp_path / "calendar.yaml"
    calendar.write_text(yaml.safe_dump([example]))
    site = load_calendar(calendar, 25)
    with pytest.raises(ValueError, match="25 transitions; expected 5"):
        load_calendar(calendar, 5)
    calendar.write_text(yaml.safe_dump([{**example, "simulation_end_time_step": 20}]))
    coordinator = load_calendar(calendar, 5)
    reference = yaml.safe_load(REFERENCE.read_text())
    registry = Path("/data/datasets/cap7-registry/interfaces")
    site_config = training_job(reference, site, registry, 22, "local")
    coordinator_config = training_job(
        reference, coordinator, registry, 22, "coordinator", Path("/data/checkpoints/prepared.pth")
    )
    assert "forecast_observations" not in site_config["pipeline"][0]
    assert (
        site_config["tracking"]["action_audit"]["issued_forecasts_path"]
        == example["issued_forecasts_path"]
    )
    assert site_config["simulator"]["dataset_name"] == "cap7-draw-1"
    assert site_config["training"]["community_episodes"][0]["community_id"] == "draw-1"
    assert coordinator_config["checkpointing"]["resume_mode"] == "weights"
    assert coordinator_config["checkpointing"]["restore_optimizers"] is False
    assert coordinator_config["evaluation"]["episodes"] == 0


@pytest.mark.parametrize("with_archive", [False, True])
def test_timarl_calendar_observations_do_not_inherit_the_first_archive(tmp_path, with_archive):
    first = {
        "community_id": "one",
        "dataset_path": "/data/datasets/one/schema.json",
        "simulation_start_time_step": 0,
        "simulation_end_time_step": 25,
        "random_seed": 22,
    }
    second = {**first, "community_id": "two", "dataset_path": "/data/datasets/two/schema.json"}
    if with_archive:
        first["issued_forecasts_path"] = "/data/datasets/one/issued.jsonl"
    calendar = tmp_path / "calendar.yaml"
    calendar.write_text(yaml.safe_dump([first, second]))
    config = training_job(
        yaml.safe_load(REFERENCE.read_text()),
        load_calendar(calendar, 50),
        Path("/data/datasets/registry/interfaces"),
        22,
        "local",
    )
    stage = config["pipeline"][0]
    assert stage["forecast_observations"]["hours"] == 24
    assert stage["hyperparameters"]["issued_forecasts_path"] is None
    assert config["tracking"]["action_audit"]["issued_forecasts_path"] is None
    cases = config["training"]["community_episodes"]
    assert cases[0].get("issued_forecasts_path") == first.get("issued_forecasts_path")
    assert not cases[1].get("issued_forecasts_path")


@pytest.mark.parametrize("recipe", ["padded-mappo", "mappo-lagrangian"])
@pytest.mark.parametrize("topology", ["static", "dynamic"])
def test_calendar_selects_case_inputs_then_restores_diagnostic(
    monkeypatch, tmp_path, recipe, topology
):
    config = yaml.safe_load(Path(f"configs/templates/comparators/{recipe}.yaml").read_text())
    case_schema = tmp_path / "schema.json"
    assembled_schema = {"topology_mode": topology}
    if topology == "dynamic":
        assembled_schema["topology_events"] = [{"time_step": 3}]
    case_schema.write_text(json.dumps(assembled_schema))
    archive, diagnostic = tmp_path / "case.jsonl", tmp_path / "diagnostic.jsonl"
    archive.touch()
    diagnostic.touch()
    config["pipeline"][0]["hyperparameters"]["issued_forecasts_path"] = str(diagnostic)
    config["tracking"]["action_audit"]["issued_forecasts_path"] = str(diagnostic)
    proof = tmp_path / "provenance.json"
    proof.write_text(
        json.dumps(
            {
                "community_id": "sample",
                "simulation_window": [0, 500],
                "random_seed": 123,
                "bootstrap_on_end": False,
                "schema_sha256": file_hash(case_schema),
            }
        )
    )
    config["training"].update(
        episodes=1,
        community_episodes=[
            dict(
                community_id="sample",
                dataset_path=str(case_schema),
                random_seed=123,
                topology_mode=None,
                issued_forecasts_path=str(archive),
                simulation_start_time_step=0,
                simulation_end_time_step=500,
                preparation_record_path=str(proof),
            )
        ],
    )
    config = validate_config(config).to_dict()
    calls = []

    def open_inputs(config, *args, **kwargs):
        calls.append(config)
        return SimpleNamespace(seconds_per_time_step=900)

    monkeypatch.setattr("algorithms.runtime.simulator.create_environment", open_inputs)
    source = CommunityEpisodeSource(config, tmp_path)
    case = source.open(0, training=True)
    evaluation = source.open(1, training=False)
    assert case.metadata["topology_mode"] == calls[0]["simulator"]["topology_mode"] == topology
    assert source.training_transitions() == 500
    assert case.boundary(499, True, False) == (True, False)
    with pytest.raises(ValueError, match="planned training window"):
        case.boundary(300, True, False)
    with pytest.raises(ValueError, match="planned training window"):
        case.boundary(499, False, False)
    assert case.metadata["preparation"]["schema_sha256"] == file_hash(case_schema)
    assert case.metadata["issued_forecasts_path"] == str(archive)
    assert evaluation.metadata["issued_forecasts_path"] == str(diagnostic)
    assert [c["tracking"]["action_audit"]["issued_forecasts_path"] for c in calls] == [
        str(archive),
        str(diagnostic),
    ]
    case_schema.write_text(json.dumps({**assembled_schema, "different": True}))
    with pytest.raises(ValueError, match="preparation record"):
        source.open(0, training=True)


@pytest.mark.parametrize("column", ["timestamp", "timestamp_utc"])
def test_exact_resume_accepts_old_calendar_only_with_identical_inputs_and_policy(tmp_path, column):
    file = tmp_path / "load.csv"
    file.write_text(f"{column},load\n2023-01-01T00:00:00Z,1\n2023-01-01T01:00:00Z,2\n")
    schema = {"root_directory": str(tmp_path), "weather": file.name}
    config = {
        "simulator": {"episodes": 2},
        "pipeline": [{"algorithm": "MADDPG"}],
        "training": {"seed": 1},
        "checkpointing": {"resume_mode": "episode"},
    }
    modern = validate_inputs(config, schema)
    report = deepcopy(modern)
    del report["identity_sha256"]
    calendar = report["files"][0]["table"]["calendar"]
    if column == "timestamp":
        del calendar["column"]
    else:
        report["files"][0]["table"]["calendar"] = {
            "kind": "indexed",
            "timezone": None,
            "absolute_dates": "not_declared",
        }
    old_identity = hashlib.sha256(
        json.dumps(report, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    assert old_identity != modern["identity_sha256"]
    assert old_identity == config["runtime"]["legacy_calendar_identity"]
    env = SimpleNamespace(episode_tracker=SimpleNamespace(episode=0))
    wrapper = SimpleNamespace(
        config=config,
        env=SimpleNamespace(unwrapped=env),
        model=SimpleNamespace(agent_name="MADDPG"),
        _at_episode_boundary=True,
        get_episode_execution_history=lambda: [],
        global_step=37,
        _next_episode=1,
    )
    state = capture_runtime(wrapper)
    state["signature"] = resume_signature(config, input_identity=old_identity)
    restore_runtime(wrapper, state)
    assert wrapper._resume_episode == 1
    config["training"]["seed"] = 2
    with pytest.raises(ValueError, match="identity differs"):
        restore_runtime(wrapper, state)
    config["training"]["seed"] = 1
    file.write_text(file.read_text().replace(",2\n", ",3\n"))
    validate_inputs(config, schema)
    with pytest.raises(ValueError, match="identity differs"):
        restore_runtime(wrapper, state)


def test_typed_replay_memory_counts_unique_tensor_storages():
    sites, inputs, slots, capacity = 2, 17, 3, 5

    def frame():
        return (
            torch.zeros(sites, inputs),
            torch.zeros(sites, slots, 3, dtype=torch.bool),
            torch.zeros(sites, slots, 3, 2),
        )

    def used(reuse):
        x = frame()
        rows = []
        for i in range(capacity):
            y = frame()
            if reuse and i == capacity - 1:
                y = (y[0], x[1], x[2])  # Terminal inventory only needs its successor state.
            rows.append(
                (*x, *y, torch.zeros(sites, slots * 4), torch.tensor(0.5), torch.tensor(False))
            )
            x = y if reuse else frame()
        allocations = {
            tensor.data_ptr(): tensor.untyped_storage().nbytes() for row in rows for tensor in row
        }
        return sum(allocations.values())

    budget = chapter7_replay_memory(capacity, sites, inputs, slots)
    assert budget["full_replay_tensor_bytes_min"] == used(True)
    assert budget["full_replay_tensor_bytes_max"] == used(False)
    assert budget["active_checkpoint_payload_bytes"] == 0


def test_materialization_is_repeatable_and_checks_future_members(tmp_path):
    from scripts.prepare_comparator_calendar import materialize

    case = {"name": "week", "sites": {"ids": ["A"]}, "step_window": [112, 613]}
    evidence = {"simulation_window": [0, 500], "community_id": "week"}
    builds = []

    def build(case, folder):
        builds.append(folder)
        folder.mkdir()
        (folder / "manifest.json").write_text("{}")
        (folder / "schema.json").write_text(
            json.dumps(
                {"simulation_end_time_step": 500, "buildings": {"A": {}, "B": {"include": False}}}
            )
        )
        return {"steps_15min": 501, "base_sites": ["A"]}

    with pytest.raises(ValueError, match="population or window"):
        materialize(build, case, tmp_path, evidence, {"A"})
    assert not (tmp_path / "week").exists()
    materialize(build, case, tmp_path, evidence, {"A", "B"})
    assert materialize(build, case, tmp_path, evidence, {"A", "B"}) == "static"
    assert json.loads((tmp_path / "week/preparation.json").read_text())["topology_mode"] == "static"
    assert len(builds) == 2
    (tmp_path / "week/schema.json").write_text("{}")
    with pytest.raises(ValueError, match="differs"):
        materialize(build, case, tmp_path, evidence, {"A", "B"})


def test_comparator_switches_issued_archive_on_new_attachment(tmp_path):
    from unittest.mock import Mock

    from algorithms.comparators.interface import ComparatorView

    feeds = []
    for site in ("A", "B"):
        path = tmp_path / (site + ".jsonl")
        path.write_text(
            json.dumps({
                "site": site, "issued_at_seconds": 0, "received_at_seconds": 0,
                "valid_from_seconds": 0, "interval_seconds": 900, "solar_kw": [1.0],
            }) + "\n"
        )
        feeds.append(path)
    view = ComparatorView.__new__(ComparatorView)
    view.compiler = Mock()
    view.codec = Mock()
    view.settings = SimpleNamespace(issued_forecasts_path=feeds[0])
    view.archive = view.forecasts = None
    view.metered_export_reserve = False
    metadata = dict(
        interface="entity", entity_specs={}, seconds_per_time_step=900, building_names=[]
    )
    for site, path in zip(("B", "A"), reversed(feeds), strict=True):
        view.attach_environment(
            metadata={**metadata, "community_episode": {"issued_forecasts_path": path}},
            action_names=[],
            action_space=[],
        )
        assert set(view.archive.at(0)) == {site}
