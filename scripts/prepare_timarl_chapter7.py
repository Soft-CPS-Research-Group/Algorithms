"""Prepare the two Chapter 7 TI-MARL training jobs without submitting either job."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import yaml

from algorithms.configuration.common import CommunityEpisodeConfig
from algorithms.configuration.project import validate_config
from algorithms.runtime.atomic import atomic_text

REFERENCE = (
    Path(__file__).resolve().parents[1] / "configs/templates/rl/ti_marl_chapter7_reference.yaml"
)


def load_calendar(path: Path, budget: int) -> list[CommunityEpisodeConfig]:
    # Accept a standalone list or a job recipe from prepare_comparator_calendar.
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        rows = rows.get("training", {}).get("community_episodes")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} must contain a non-empty community calendar")
    cases = [CommunityEpisodeConfig.model_validate(row) for row in rows]
    steps = sum(case.simulation_end_time_step - case.simulation_start_time_step for case in cases)
    if steps != budget:
        raise ValueError(f"{path} has {steps} transitions; expected {budget}")
    return cases


def training_job(reference, cases, interfaces, seed, phase, checkpoint=None):
    config = deepcopy(reference)
    first = cases[0]
    start, end = first.simulation_start_time_step, first.simulation_end_time_step
    dataset = Path(first.dataset_path)
    dataset_name = (
        dataset.parent.name
        if dataset.name == "schema.json" and dataset.parent.parent == Path("/data/datasets")
        else first.community_id
    )
    config["metadata"]["run_name"] = f"TI-MARL learned per-site {phase} training"
    config["simulator"].update(
        dataset_name=dataset_name,
        dataset_path=first.dataset_path,
        simulation_start_time_step=start,
        simulation_end_time_step=end,
        episode_time_steps=end - start + 1,
        topology_mode=first.topology_mode or "static",
    )
    config["training"].update(
        episodes=len(cases),
        seed=seed,
        community_episodes=[case.model_dump(exclude_none=True) for case in cases],
    )
    archived = all(case.issued_forecasts_path for case in cases)
    paths = {
        "typed_interfaces_dir": str(interfaces),
        "simulator_bindings_path": str(interfaces / "technology_bindings/simulator.yaml"),
        "issued_forecasts_path": first.issued_forecasts_path if archived else None,
    }
    if archived:
        # Legacy Predictor calendars must not request a second source.
        config["pipeline"][0].pop("forecast_observations", None)
    if all(case.native_forecast_calibration_path for case in cases):
        paths["native_forecast_calibration_path"] = first.native_forecast_calibration_path
    config["tracking"]["action_audit"].update(paths)
    config["pipeline"][0]["hyperparameters"].update(
        **paths,
        hierarchy={"signal": "learned_per_site", "training_phase": phase},
    )
    config["evaluation"]["episodes"] = 0
    config["outputs"]["model_artifacts"] = "checkpoint"
    config["checkpointing"] = {"checkpoint_on_episode_end": True, "save_final": True}
    if checkpoint is not None:
        config["checkpointing"].update(
            resume_training=True,
            checkpoint_local_path=str(checkpoint),
            resume_mode="weights",
            restore_optimizers=False,
            restore_replay_buffer=False,
        )
    validate_config(config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-calendar", type=Path, required=True)
    parser.add_argument("--coordinator-calendar", type=Path, required=True)
    parser.add_argument("--interfaces", type=Path, required=True, help="Registry path in the job")
    parser.add_argument(
        "--site-checkpoint",
        type=Path,
        required=True,
        help="Prepared site checkpoint path in the coordinator job",
    )
    parser.add_argument(
        "--budget", type=int, required=True, help="Common site budget in simulator transitions"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.budget <= 0 or args.budget % 5:
        parser.error("--budget must be a positive multiple of five transitions")
    reference = yaml.safe_load(REFERENCE.read_text(encoding="utf-8"))
    try:
        site = load_calendar(args.site_calendar, args.budget)
        coordinator = load_calendar(args.coordinator_calendar, args.budget // 5)
        jobs = {
            "ti-marl-site.yaml": training_job(reference, site, args.interfaces, args.seed, "local"),
            "ti-marl-coordinator.yaml": training_job(
                reference,
                coordinator,
                args.interfaces,
                args.seed,
                "coordinator",
                args.site_checkpoint,
            ),
        }
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    for name, config in jobs.items():
        atomic_text(args.output / name, yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    main()
