"""Prepare the Chapter 7 modular training calendar and job configs without starting SoftCPS."""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from algorithms.runtime.atomic import atomic_json, atomic_text, file_hash
from algorithms.runtime.community_episodes import schema_topology

MIN_STEPS, MAX_STEPS = 480, 672


def budget_fits(steps):
    return (steps + MAX_STEPS - 1) // MAX_STEPS <= steps // MIN_STEPS


def training_windows(windows):
    cutoff = windows["test_2025"]["step_window"][0]
    blocked = [
        block["step_window"]
        for key in ("validation_blocks", "validation_guard_blocks")
        for block in windows[key]
    ]
    eligible = [tuple(seg["step_window"]) for seg in windows["training_eligible_segments"]]
    if (
        windows["resolution_minutes"] != 15
        or not eligible
        or any(
            not (0 <= a < b <= cutoff) or any(a < stop and start < b for start, stop in blocked)
            for a, b in eligible
        )
        or any(a < b for (_, b), (a, _) in zip(eligible, eligible[1:]))
    ):
        raise ValueError("Invalid training segments or overlap with a reserved block")
    return eligible


def sample_window(segments, length, rng):
    # Both the actions and the final successor observation must lie inside one training segment.
    ranges = [(a, b - length - a) for a, b in segments if b - a > length]
    if not ranges:
        raise ValueError("No eligible segment includes the episode and its successor")
    ticket = rng.randrange(sum(count for _, count in ranges))
    for start, count in ranges:
        if ticket < count:
            return [start + ticket, start + ticket + length + 1]
        ticket -= count
    raise AssertionError("Training window index outside its domain")


def schedule(
    protocol,
    root,
    seed,
    budget,
    *,
    sample,
    pick_sites,
    catalogue,
    segments,
    pool,
    checkpoint_interval=None,
):
    if budget <= 0 or not budget_fits(budget):
        raise ValueError("The exact training budget must admit episodes of 480 to 672 transitions")
    rng = random.Random(seed)
    remaining = budget
    if checkpoint_interval is not None and (
        checkpoint_interval <= 0
        or budget % checkpoint_interval
        or not budget_fits(checkpoint_interval)
    ):
        raise ValueError("The calendar must contain complete checkpoint intervals")
    while remaining:
        case_seed = rng.randrange(2**31 - 100000)
        case = sample(
            protocol, case_seed, base_dir=root, domain_randomisation=True, include_events=True
        )
        desired = case["step_window"][1] - case["step_window"][0]
        # Preserve the generator's five/six/seven-day draw wherever the remaining
        # exact transition budget admits another complete episode.
        available = remaining
        if checkpoint_interval:
            available = remaining % checkpoint_interval or checkpoint_interval
        length = min(
            (
                n
                for n in range(MIN_STEPS, min(MAX_STEPS, available) + 1)
                if budget_fits(available - n)
            ),
            key=lambda n: abs(n - desired),
        )
        case["step_window"] = sample_window(segments, length, rng)
        case["initial_state"] = "bau" if case["step_window"][0] else "library"
        ids = pick_sites(case, catalogue, case_seed)
        if not (12 <= len(ids) <= 48 and len(set(ids)) == len(ids) and set(ids) <= pool):
            raise ValueError("The sampled community is outside the Chapter 7 training site split")
        case["sites"] = {"ids": sorted(ids)}
        yield case
        remaining -= length


def materialize(build, case, parent, evidence, pool, *, folder_name=None):
    folder = parent / (folder_name or case["name"])
    # The upstream builder replaces its output. Always build in a new directory.
    if not folder.exists():
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as staging:
            assembled = Path(staging) / "community"
            report = build(case, assembled)
            schema = json.loads((assembled / "schema.json").read_text())
            mode = schema_topology(schema)
            members = set(schema["buildings"])
            if (
                not members <= pool
                or sorted(report["base_sites"]) != case["sites"]["ids"]
                or report["steps_15min"] != case["step_window"][1] - case["step_window"][0]
                or schema.get("simulation_end_time_step") != evidence["simulation_window"][1]
            ):
                raise ValueError(
                    "Assembled community does not match the sampled population or window"
                )
            atomic_json(
                assembled / "preparation.json",
                {
                    **evidence,
                    "sites_including_joiners": sorted(members),
                    "topology_mode": mode,
                    "schema_sha256": file_hash(assembled / "schema.json"),
                    "generator_manifest_sha256": file_hash(assembled / "manifest.json"),
                },
            )
            assembled.rename(folder)
    else:
        saved = json.loads((folder / "preparation.json").read_text())
        mode = schema_topology(json.loads((folder / "schema.json").read_text()))
        if (
            any(saved.get(key) != value for key, value in evidence.items())
            or saved.get("topology_mode", mode) != mode
            or saved["schema_sha256"] != file_hash(folder / "schema.json")
            or saved["generator_manifest_sha256"] != file_hash(folder / "manifest.json")
        ):
            raise ValueError(f"Existing assembly differs from this calendar: {folder}")
    return mode


def prepare_calendar(args, *, checkpoint_interval=None, dataset_prefix=None):
    generator = args.generator.resolve()
    # Import the designated, versioned data builder only during offline preparation.
    sys.path.insert(0, str(generator))
    from builder.build import build, select_sites
    from builder.protocol import load_protocol, sample_training_episode_config

    config_file = generator / "configs" / "thesis_protocol.yaml"
    protocol, root = load_protocol(config_file)
    registry = root / protocol["splits"]["train_pool"]
    temporal = root / protocol["splits"]["temporal_windows"]
    pool = set(registry.read_text().splitlines())
    if len(pool) != 280:
        raise ValueError("The official Chapter 7 registry must contain 280 unique training sites")
    segments = training_windows(json.loads(temporal.read_text()))
    catalogue_path = root / protocol["library"] / "catalogs" / "sites.parquet"
    catalogue = pd.read_parquet(catalogue_path)
    source = {
        "train_sites_sha256": file_hash(registry),
        "temporal_windows_sha256": file_hash(temporal),
        "protocol_sha256": file_hash(config_file),
        "catalogue_sha256": file_hash(catalogue_path),
        "sampler_sha256": file_hash(generator / "builder/protocol.py"),
        "builder_sha256": file_hash(generator / "builder/build.py"),
    }
    out = args.output.resolve()
    mount = args.mount or out
    if not mount.is_absolute():
        raise ValueError("The input mount must be an absolute path in the job container")
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    cases = []
    parent = out / ("datasets" if dataset_prefix else "communities")
    for case in schedule(
        protocol,
        root,
        args.seed,
        args.budget,
        sample=sample_training_episode_config,
        pick_sites=select_sites,
        catalogue=catalogue,
        segments=segments,
        pool=pool,
        checkpoint_interval=checkpoint_interval,
    ):
        name = f"episode-{len(cases) + 1:05d}"
        case["name"] = name
        start, stop = case["step_window"]
        simulation = [0, stop - start - 1]
        bootstrap = any(lo <= start < stop < hi for lo, hi in segments)
        evidence = {
            "community_id": name,
            "calendar_seed": args.seed,
            "random_seed": case["seed"],
            "library_rows": [start, stop],
            "simulation_window": simulation,
            "base_sites": case["sites"]["ids"],
            "event_seed": case["event_seed"],
            "builder_conditions": case["conditions"],
            "sources": source,
            "bootstrap_on_end": bootstrap,
        }
        # A sampled condition can produce no actual event. Until the builder emits
        # its schema the job leaves mode unset and resolves it when opening the case.
        mode = None
        directory = (dataset_prefix or "") + name
        if args.assemble or (parent / directory).exists():
            mode = materialize(build, case, parent, evidence, pool, folder_name=directory)
        plan.append({**evidence, "topology_mode": mode})
        folder = mount / directory if dataset_prefix else mount / "communities" / name
        cases.append(
            {
                "community_id": name,
                "dataset_path": str(folder / "schema.json"),
                "simulation_start_time_step": 0,
                "simulation_end_time_step": simulation[1],
                "preparation_record_path": str(folder / "preparation.json"),
                "random_seed": case["seed"],
                "issued_forecasts_path": str(
                    folder / "forecasts.jsonl"
                    if dataset_prefix
                    else mount / "forecasts" / (name + ".jsonl")
                ),
                "topology_mode": mode,
                "bootstrap_on_end": bootstrap,
            }
        )
    atomic_json(out / "calendar.json", {"training_transitions": args.budget, "episodes": plan})
    return cases


def prepare(args):
    cases = prepare_calendar(args)
    # Write both jobs from the same draws so their community-level training budgets agree.
    for recipe in ("padded-mappo", "mappo-lagrangian"):
        cfg = yaml.safe_load((args.recipes / (recipe + ".yaml")).read_text())
        cfg["training"].update(episodes=len(cases), seed=args.seed, community_episodes=cases)
        atomic_text(args.output / (recipe + ".yaml"), yaml.safe_dump(cfg, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generator", required=True, type=Path, help="Checkout of citylearn-dataset-generator"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mount", type=Path, help="Same output directory as seen by Docker")
    parser.add_argument(
        "--budget", type=int, required=True, help="Exact pilot-selected transition budget"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--assemble", action="store_true", help="Materialize datasets using the upstream builder"
    )
    parser.add_argument(
        "--recipes",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/templates/comparators",
        help="Directory with the two recipes and the chosen diagnostic and controller input paths",
    )
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
