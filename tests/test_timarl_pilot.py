import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from algorithms.configuration.comparators import thesis_penalties
from algorithms.runtime.atomic import file_hash
from algorithms.runtime.chapter7_selection import BLOCK_TRANSITIONS, BLOCKS, THESIS_PROFILE
from scripts.timarl_pilot import PROTOCOL, REFERENCE, budget, evaluate, historical_margin, read


def scored_blocks(root, values, protocol):
    records, entries = [], {}
    for i, value in enumerate(values, 1):
        step = protocol["checkpoint_interval"] * i
        checkpoint = f"{i:064x}"
        entries[step] = (Path(f"{i}.pth"), checkpoint)
        for day in BLOCKS:
            date = day.isoformat()
            row = dict(
                algorithm="TIMARL",
                method_variant="V5-Choice-Critic",
                training_phase="local",
                observed_view=protocol["observed_view"],
                actor_readout=protocol["actor_readout"],
                civil_start=date + "T00:00:00Z",
                civil_end_exclusive=(day + timedelta(days=14)).isoformat() + "T00:00:00Z",
                complete=True,
                missing_terms_by_interval={},
                transitions=BLOCK_TRANSITIONS,
                window=[0, BLOCK_TRANSITIONS],
                seconds_per_step=900,
                objective=THESIS_PROFILE,
                penalties=thesis_penalties().model_dump(),
                gamma_per_hour=0.99,
                reference_sites=24,
                dataset_sha256="a" * 64,
                pairing_sha256="b" * 64,
                policy_sha256="d" * 64,
                schema_sha256=protocol["validation"][date]["schema_sha256"],
                training_seed=protocol["training_seed"],
                checkpoint_training_step=step,
                checkpoint_sha256=checkpoint,
                discounted_return=value,
            )
            path = root / f"{i}-{date}.json"
            path.write_text(json.dumps(row))
            records.append(path)
    return records, entries


@pytest.mark.parametrize(
    ("values", "selected"),
    [
        ([-100, -99, -98.02, -20], 3),  # exactly 1% at checkpoint two, less at three
        ([0, 0], 2),
        ([0, 1], None),
        ([-10, -11], 2),
        ([-100, -90, -80], None),
        ([1, 2, 3, 4, 5, 6, 6.01], None),  # final fifth spans more than one observation
    ],
)
def test_first_plateau_uses_best_so_far(tmp_path, values, selected):
    protocol = read(PROTOCOL)
    records, entries = scored_blocks(tmp_path, values, protocol)
    result = budget(reversed(records), entries, protocol)
    expected = selected * protocol["checkpoint_interval"] if selected else None
    assert result["budget"] == expected
    assert result["coordinator_budget"] == (expected // 5 if expected else None)
    if selected:
        assert result["selected_checkpoint_sha256"] in [
            v[1] for k, v in entries.items() if k <= expected
        ]


def test_score_requires_one_complete_paired_training_run(tmp_path):
    protocol = read(PROTOCOL)
    records, entries = scored_blocks(tmp_path, [-1, -1], protocol)
    with pytest.raises(ValueError, match="lacks validation"):
        budget(records[:-1], entries, protocol)
    with pytest.raises(ValueError, match="foreign"):
        budget(records[8:], entries, protocol)
    with pytest.raises(ValueError, match="foreign"):
        budget(records, {}, protocol)
    for field, value in (
        ("schema_sha256", "1" * 64),
        ("reference_sites", 30),
        ("observed_view", "chapter7_v4"),
        ("observed_view", None),
        ("actor_readout", "household_start"),
        ("ev_initialisation_sha256", "d" * 64),
        ("training_seed", 0),
        ("training_phase", "coordinator"),
    ):
        row = read(records[0])
        records[0].write_text(json.dumps({**row, field: value}))
        with pytest.raises(ValueError, match="frozen TI-MARL"):
            budget(records, entries, protocol)
        records[0].write_text(json.dumps(row))


@pytest.mark.parametrize("prefix", [None, "cap7-pilot-v2-"])
def test_frozen_recipes_use_indexed_artifact_and_block_inputs(tmp_path, prefix):
    protocol = read(PROTOCOL)
    generation = tmp_path / "step_1"
    generation.mkdir()
    (generation / ".complete").touch()
    artifact = generation / "latest_checkpoint.pth"
    artifact.write_bytes(b"fixture")
    step = protocol["checkpoint_interval"]
    index = tmp_path / "index.json"
    index.write_text(
        json.dumps(
            {
                "version": "algorithms.checkpoints.v1",
                "entries": [
                    dict(
                        step=step,
                        directory=generation.name,
                        artifact=artifact.name,
                        reason="episode_end",
                        files=[dict(path=artifact.name, sha256=file_hash(artifact))],
                    )
                ],
            }
        )
    )
    base = yaml.safe_load(REFERENCE.read_text())
    base["training"]["community_episodes"] = []
    base["pipeline"][0]["hyperparameters"]["hierarchy"] = dict(
        signal="learned_per_site", training_phase="local"
    )
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "calendar.json").write_text("{}")
    blocks = {
        date: dict(
            record, name=Path(record["community"]).name, topology_mode="static", random_seed=42
        )
        for date, record in protocol["validation"].items()
    }
    (tmp_path / "pilot.json").write_text(
        json.dumps(
            dict(
                validation=blocks,
                mount="/data/pilot",
                **({"dataset_prefix": prefix} if prefix else {}),
                checkpoint_steps=[step],
                protocol_sha256=file_hash(PROTOCOL),
                calendar_sha256=file_hash(tmp_path / "calendar.json"),
                train_config_sha256=file_hash(tmp_path / "train.yaml"),
            )
        )
    )
    args = SimpleNamespace(
        plan=tmp_path,
        step=step,
        index=index,
        checkpoint_mount=Path("/data/checkpoints"),
        output=tmp_path / "eval",
    )
    evaluate(args, protocol)
    assert len(list(args.output.glob("*.yaml"))) == 8
    for path in args.output.glob("*.yaml"):
        job = yaml.safe_load(path.read_text())
        assert job["training"]["episodes"] == 0 and job["evaluation"]["episodes"] == 1
        assert (
            job["job"]["profile"] == "evaluate" and job["simulator"]["episode_time_steps"] == 1345
        )
        assert (
            job["checkpointing"]["checkpoint_local_path"]
            == "/data/checkpoints/step_1/latest_checkpoint.pth"
        )
        assert job["tracking"]["action_audit"]["issued_forecasts_path"] is None
        dataset = (prefix or "cap7-pilot-v1-") + path.stem
        assert job["simulator"]["dataset_name"] == dataset
        assert job["tracking"]["action_audit"]["native_forecast_calibration_path"] == (
            f"/data/pilot/{dataset}/native-calibration.json"
        )
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="missing or changed"):
        evaluate(args, protocol)


def test_native_margins_ignore_validation_guards_and_future_measurements():
    history = np.ones((1000, 2))
    history[110] = [3.0, 4.0]
    history[200:400] = 10000
    history[550:] = 9999
    assert historical_margin(history, [(0, 200), (400, 800)], 550) == pytest.approx([2.2, 3.3])


@pytest.mark.parametrize("job_seed", [None, 72201])
def test_frozen_policy_identity_is_independent_of_site_inputs(tmp_path, job_seed):
    from algorithms.runtime.evaluation import policy_digest
    from algorithms.ti_marl.agent import TIMARL
    from tests.test_ti_marl_policy_runtime import agent_config

    def create(folder, seed, root_seed=None):
        config = agent_config(folder)
        config["training"]["seed"] = seed
        if root_seed is not None:
            config.setdefault("runtime", {})["randomness"] = {"training_seed": root_seed}
        config["algorithm"]["hyperparameters"]["method_variant"] = "V5-Choice-Critic"
        return TIMARL(config)

    trained = create(tmp_path / "training", 22, job_seed)
    checkpoint = trained.save_checkpoint(str(tmp_path / "checkpoint"), 2880)
    frozen = create(tmp_path / "validation", 101, 42)
    frozen.load_checkpoint(checkpoint)
    assert frozen.checkpoint_training_seed == (22 if job_seed is None else job_seed)
    assert frozen.checkpoint_training_step == 2880
    assert policy_digest(trained) == policy_digest(frozen)


def test_startup_demand_uses_only_complete_prior_training_day_and_initial_members(tmp_path):
    import pandas as pd

    from scripts.timarl_pilot import prepare_calibration

    source = tmp_path / "communities/thesis_preparation/pt_sites_400_no_thermal_2023_2025"
    source.mkdir(parents=True)
    (tmp_path / "splits").mkdir()
    origin = pd.Timestamp("2023-01-01", tz="UTC")
    sites = {
        "resident": {"energy_simulation": "r.parquet"},
        "joiner": {"energy_simulation": "j.parquet"},
    }
    (source / "schema.json").write_text(json.dumps({"buildings": sites}))
    for site in sites.values():
        pd.DataFrame(
            {"non_shiftable_load": np.arange(600) / 4, "solar_generation": 0.0}
        ).to_parquet(source / site["energy_simulation"])
    windows = {
        "resolution_minutes": 15,
        "training_eligible_segments": [
            {"step_window": [0, 260], "start_utc": origin.isoformat()},
            {"step_window": [300, 600]},
        ],
        "validation_blocks": [{"step_window": [260, 300]}],
        "validation_guard_blocks": [],
        "test_2025": {"step_window": [600, 700]},
    }
    (tmp_path / "splits/temporal_windows.json").write_text(json.dumps(windows))
    folders = []
    for stop in (320, 400):
        folder = tmp_path / str(stop)
        folder.mkdir()
        (folder / "manifest.json").write_text(
            json.dumps(
                {
                    "period": [(origin + pd.Timedelta(minutes=15 * stop)).isoformat()],
                    "base_sites": ["resident"],
                }
            )
        )
        (folder / "schema.json").write_text(
            json.dumps(
                {
                    "derived_forecasts": {
                        "load_pv_method": "daily_persistence",
                        "price_source": "publication_aware_day_ahead_market_input",
                    },
                    "seconds_per_time_step": 900,
                    "buildings": sites,
                }
            )
        )
        folders.append(folder)
    prepare_calibration(tmp_path, folders)
    assert "startup_demand" not in read(folders[0] / "native-calibration.json")
    assert read(folders[1] / "native-calibration.json")["startup_demand"] == {
        "sites": {"resident": list(range(304, 400))},
        "step_window": [304, 400],
        "seconds_per_step": 900,
        "unit": "kW",
    }


def test_programme_meter_uses_earlier_eligible_days_by_delivery_quarter():
    from scripts.timarl_pilot import programme_meter_calibration

    days = np.zeros((23, 96, 2))
    days[:8, 3, 0] = 2
    days[10:17, 3, 0] = 3
    days[10:17, 7, 1] = 4
    days[8:10, :, 0] = 999  # excluded validation block
    days[17:, :, 1] = 999  # later than the episode origin
    meters = days.reshape(-1, 2)
    eligible = [(0, 8 * 96), (10 * 96, 23 * 96)]
    limits = programme_meter_calibration(meters, eligible, 17 * 96)
    assert limits[0][3] == pytest.approx(3.1)
    assert limits[1][7] == pytest.approx(4.4)
    assert limits[0][7] == 0 and limits[1][3] == -2
    assert programme_meter_calibration(meters, eligible, 10 * 96) is None
