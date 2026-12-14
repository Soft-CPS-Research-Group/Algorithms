"""Prepare and score the Chapter 7 budget pilot. These commands do not launch jobs."""

import argparse
import hashlib
import json
import shutil
import tempfile
from bisect import bisect_right
from collections import defaultdict
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from algorithms.comparators.mpc_data import apply_pv_nameplates
from algorithms.configuration.common import CommunityEpisodeConfig
from algorithms.configuration.project import validate_config
from algorithms.runtime.atomic import atomic_json, atomic_text, file_hash
from algorithms.runtime.chapter7_selection import (
    BLOCK_TRANSITIONS,
    BLOCKS,
    rank_checkpoints,
    utc_midnight,
)
from algorithms.runtime.checkpoint_index import INDEX_VERSION
from algorithms.runtime.community_episodes import schema_topology
from scripts.prepare_comparator_calendar import prepare_calendar, training_windows
from scripts.prepare_timarl_chapter7 import REFERENCE, training_job

PROTOCOL = REFERENCE.with_name("ti_marl_pilot_protocol.json")
DATASET_PREFIX = "cap7-pilot-v2-"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_job(path, config):
    validate_config(config)
    atomic_text(path, yaml.safe_dump(config, sort_keys=False))


def validation_blocks(protocol, generator, output, assemble):
    suite = generator / "communities/thesis_validation"
    pool = set((generator / "splits/train_sites.txt").read_text().splitlines())
    blocks = {}
    for start in BLOCKS:
        record = protocol["validation"][start.isoformat()]
        source = suite / record["community"]
        if assemble:
            # Stage the original build once, never change the external generator checkout.
            target = output / "datasets" / (DATASET_PREFIX + source.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                    copy = Path(temp) / "block"
                    shutil.copytree(source, copy)
                    verify_block(copy, record, start, pool)
                    copy.rename(target)
            source = target
        blocks[start.isoformat()] = verify_block(source, record, start, pool)
    return blocks


def verify_block(folder, record, start, pool):
    meta = read(folder / "manifest.json")
    schema = read(folder / "schema.json")
    sites = sorted(key for key, value in schema["buildings"].items() if value.get("include", True))
    first, last = map(utc_midnight, meta["period"])
    if (
        first != start
        or last != start + timedelta(days=14)
        or meta["steps_15min"] != BLOCK_TRANSITIONS + 1
        or schema["seconds_per_time_step"] != 900
        or schema["simulation_end_time_step"] != BLOCK_TRANSITIONS
        or len(sites) != 24
        or set(sites) != set(meta["base_sites"])
        or not set(sites) <= pool
        or file_hash(folder / "schema.json") != record["schema_sha256"]
    ):
        raise ValueError(f"Incorrect official seasonal block: {folder}")
    # Reproduce the upstream builder's digest over names and bytes (before manifest creation).
    content = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.relative_to(folder).parts[0] not in {
            "manifest.json",
            "interfaces",
            "native-calibration.json",
        }:
            content.update(path.relative_to(folder).as_posix().encode())
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    content.update(chunk)
    if (
        content.hexdigest() != meta["content_sha256"]
        or content.hexdigest() != record["content_sha256"]
    ):
        raise ValueError(f"Seasonal data differ from the frozen build: {folder}")
    return dict(
        name=Path(record["community"]).name,
        sites=sites,
        random_seed=schema["random_seed"],
        topology_mode=schema_topology(schema),
        **record,
    )


def interface_paths(mount, name, prefix=DATASET_PREFIX):
    registry = mount / (prefix + name) / "interfaces"
    return dict(
        typed_interfaces_dir=str(registry),
        simulator_bindings_path=str(registry / "technology_bindings/simulator.yaml"),
        native_forecast_calibration_path=str(registry.parent / "native-calibration.json"),
    )


def historical_margin(physical_kw, segments, cutoff):
    """Same daily-persistence residual as the generator, restricted to completed training data."""
    maxima = []
    for lo, hi in segments:
        past = physical_kw[lo : min(hi, cutoff)]
        if len(past) > 96:
            maxima.append(np.abs(past[96:] - past[:-96]).max(axis=0))
    if not maxima:
        raise ValueError("No previous clean training day with paired calibration observations")
    margins = 1.1 * np.max(maxima, axis=0)
    if not np.isfinite(margins).all():
        raise ValueError("Invalid training measurements in native forecast calibration")
    return margins.tolist()


def programme_meter_calibration(physical_kw, segments, cutoff):
    """Bound signed passive kW by UTC delivery quarter using completed training days."""
    # The generator's training segments have UTC midnight boundaries. Discard
    # partial days and keep the held-out days strictly later than the fit.
    days = []
    for lo, hi in segments:
        first = ((lo + 95) // 96) * 96
        stop = (min(hi, cutoff) // 96) * 96
        if stop > first:
            net = physical_kw[first:stop, 0] - physical_kw[first:stop, 1]
            days.extend(net.reshape(-1, 96))
    held = min(28, len(days) // 2)
    if held < 7:
        return None
    samples = np.asarray(days)
    if not np.isfinite(samples).all():
        return None
    def upper(sign):
        fit = (sign * samples[:-held]).max(axis=0)
        validation = (sign * samples[-held:]).max(axis=0)
        return (fit + 1.1 * np.maximum(0.0, validation - fit)).tolist()
    return [upper(1), upper(-1)]


def prepare_calibration(generator, folders):
    history = generator / "communities/thesis_preparation/pt_sites_400_no_thermal_2023_2025"
    history_schema = read(history / "schema.json")
    windows = read(generator / "splits/temporal_windows.json")
    segments = training_windows(windows)
    origin = pd.Timestamp(windows["training_eligible_segments"][0]["start_utc"])
    cutoffs = defaultdict(set)
    results = {}
    for folder in folders:
        schema = read(folder / "schema.json")
        forecasts = schema["derived_forecasts"]
        if (
            forecasts.get("load_pv_method") != "daily_persistence"
            or forecasts.get("price_source") != "publication_aware_day_ahead_market_input"
            or schema["seconds_per_time_step"] != 900
        ):
            raise ValueError(
                f"Dataset does not supply the Chapter 7 native forecast convention: {folder}"
            )
        stamp = pd.Timestamp(read(folder / "manifest.json")["period"][0])
        delta = (stamp - origin).total_seconds()
        if delta < 0 or delta % 900:
            raise ValueError(f"Dataset origin differs from the training clock: {folder}")
        cutoff = int(delta // 900)
        results[folder] = dict(
            start_step=cutoff,
            start_utc=stamp.isoformat(),
            schema_sha256=file_hash(folder / "schema.json"),
            margins_kw={},
        )
        for site in schema["buildings"]:
            cutoffs[site].add(cutoff)
    # The same eligible UTC interval supplies each member's own settled meter.
    base_sites = {folder: set(read(folder / "manifest.json")["base_sites"]) for folder in folders}
    for result in results.values():
        stop = result["start_step"]
        if any(lo <= stop - 96 and stop <= hi for lo, hi in segments):
            result["startup_demand"] = dict(
                step_window=[stop - 96, stop], seconds_per_step=900, unit="kW", sites={}
            )
    by_site = {}
    programme_bounds = {}
    for site, site_cutoffs in cutoffs.items():
        data = pq.ParquetFile(history / history_schema["buildings"][site]["energy_simulation"])
        end = max(site_cutoffs)
        batches, remaining = [], end
        for batch in data.iter_batches(
            columns=["non_shiftable_load", "solar_generation"], batch_size=4096
        ):
            batches.append(
                batch.slice(0, min(len(batch), remaining)).to_pandas().to_numpy(dtype=float)
            )
            remaining -= len(batches[-1])
            if remaining == 0:
                break
        if remaining:
            raise ValueError(f"Incomplete calibration history for {site}")
        kw = np.concatenate(batches) * 4
        for folder, result in results.items():
            startup = result.get("startup_demand")
            if startup is not None and site in base_sites[folder]:
                lo, hi = startup["step_window"]
                meter = kw[lo:hi, 0]
                if len(meter) == 96 and np.all(np.isfinite(meter) & (meter >= 0)):
                    startup["sites"][site] = meter.tolist()
        apply_pv_nameplates(kw, history_schema, site, 0)
        programme_bounds[site] = {stop: programme_meter_calibration(kw, segments, stop) for stop in site_cutoffs}
        by_site[site] = {stop: historical_margin(kw, segments, stop) for stop in site_cutoffs}
    for folder, result in results.items():
        result["margins_kw"] = {
            site: by_site[site][result["start_step"]]
            for site in read(folder / "schema.json")["buildings"]
        }
        bounds = {
            site: limits for site in result["margins_kw"]
            if (limits := programme_bounds[site][result["start_step"]]) is not None
        }
        if bounds:
            result["programme_meter"] = dict(unit="kW", seconds_per_step=900,
                                            cutoff_step=result["start_step"], sites=bounds)
        atomic_json(folder / "native-calibration.json", result)


def prepare_interfaces(folder, target, reference):
    from scripts.generate_typed_interfaces import generate_for_config, write_generated

    schema = folder / "schema.json"
    identity = file_hash(schema)
    if target.exists():
        if read(target / "interface_manifest.json")["source"] != identity:
            raise ValueError(f"Existing interface registry differs from {schema}")
        return
    config = validate_config(reference).to_dict()
    config["simulator"].update(
        dataset_path=str(schema),
        topology_mode=schema_topology(read(schema)),
        simulation_start_time_step=0,
        simulation_end_time_step=1,
        episode_time_steps=2,
    )
    interfaces, coverage, bindings = generate_for_config(config)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "registry"
        write_generated(stage, interfaces, coverage, source=identity, simulator_bindings=bindings)
        stage.rename(target)


def prepare(args, protocol):
    for relative, expected in protocol["generator_sources"].items():
        if file_hash(args.generator / relative) != expected:
            raise ValueError(f"Pilot generator input changed: {relative}")
    interval = protocol["checkpoint_interval"]
    count = args.checkpoints if args.checkpoints is not None else protocol["initial_checkpoints"]
    if count < 2:
        raise ValueError("At least two checkpoint observations are needed")
    args.budget = interval * count
    args.seed = protocol["calendar_seed"]
    mount = args.mount or args.output.resolve() / "datasets"
    args.mount = mount
    blocks = validation_blocks(protocol, args.generator, args.output, args.assemble)
    rows = prepare_calendar(args, checkpoint_interval=interval, dataset_prefix=DATASET_PREFIX)
    reference = yaml.safe_load(REFERENCE.read_text())
    for row in rows:
        row.update(interface_paths(mount, row["community_id"]))
        row["issued_forecasts_path"] = None
    if args.assemble:
        names = [row["community_id"] for row in rows] + [block["name"] for block in blocks.values()]
        folders = [args.output.resolve() / "datasets" / (DATASET_PREFIX + name) for name in names]
        prepare_calibration(args.generator, folders)
        for folder in folders:
            prepare_interfaces(folder, folder / "interfaces", reference)
    episodes = [CommunityEpisodeConfig.model_validate(row) for row in rows]
    job = training_job(
        reference,
        episodes,
        Path(rows[0]["typed_interfaces_dir"]),
        protocol["training_seed"],
        "local",
    )
    job["simulator"]["dataset_name"] = DATASET_PREFIX + rows[0]["community_id"]
    write_job(args.output / "train.yaml", job)
    atomic_json(
        args.output / "pilot.json",
        {
            "protocol_sha256": file_hash(PROTOCOL),
            "calendar_sha256": file_hash(args.output / "calendar.json"),
            "train_config_sha256": file_hash(args.output / "train.yaml"),
            "mount": str(mount),
            "dataset_prefix": DATASET_PREFIX,
            "validation": blocks,
            "checkpoint_steps": list(range(interval, args.budget + 1, interval)),
        },
    )


def indexed_checkpoints(index_path, interval):
    index = read(index_path)
    if index.get("version") != INDEX_VERSION:
        raise ValueError("Expected the checkpoint index of one training job")
    checkpoints = {}
    for row in index["entries"]:
        step = row["step"]
        if row["reason"] != "episode_end" or step <= 0 or step % interval:
            continue
        artifact = next((f for f in row["files"] if f["path"] == row["artifact"]), None)
        if artifact is None or step in checkpoints:
            raise ValueError(f"Missing or ambiguous episode checkpoint at {step}")
        checkpoints[step] = (Path(row["directory"]) / row["artifact"], artifact["sha256"])
    return checkpoints


def evaluate(args, protocol):
    plan = read(args.plan / "pilot.json")
    if (
        file_hash(PROTOCOL) != plan["protocol_sha256"]
        or file_hash(args.plan / "train.yaml") != plan["train_config_sha256"]
        or file_hash(args.plan / "calendar.json") != plan["calendar_sha256"]
    ):
        raise ValueError("Pilot plan or training recipe changed")
    if args.step not in plan["checkpoint_steps"]:
        raise ValueError("Step outside the declared pilot schedule")
    entries = indexed_checkpoints(args.index, protocol["checkpoint_interval"])
    if args.step not in entries:
        raise ValueError(f"No completed episode checkpoint at {args.step}")
    relative, expected_hash = entries[args.step]
    actual = args.index.resolve().parent / relative
    if not (actual.parent / ".complete").is_file() or file_hash(actual) != expected_hash:
        raise ValueError("Training checkpoint is missing or changed")
    checkpoint = str((args.checkpoint_mount or args.index.resolve().parent) / relative)
    base = yaml.safe_load((args.plan / "train.yaml").read_text())
    write_evaluations(base, plan, protocol, checkpoint, args.step, args.output)


def write_evaluations(base, plan, protocol, checkpoint, step, output):
    mount = Path(plan["mount"])
    prefix = plan.get("dataset_prefix", "cap7-pilot-v1-")
    base["training"].update(episodes=0)
    del base["training"]["community_episodes"]
    base["job"]["profile"] = "evaluate"
    base["evaluation"]["episodes"] = 1
    base["outputs"]["model_artifacts"] = "none"
    base["checkpointing"] = dict(
        resume_training=True,
        checkpoint_local_path=checkpoint,
        restore_optimizers=False,
        restore_replay_buffer=False,
        save_final=False,
    )
    for start, block in plan["validation"].items():
        if block["schema_sha256"] != protocol["validation"][start]["schema_sha256"]:
            raise ValueError(f"Validation plan changed for {start}")
        name = block["name"]
        dataset = mount / (prefix + name)
        base["simulator"].update(
            dataset_name=dataset.name,
            dataset_path=str(dataset / "schema.json"),
            simulation_start_time_step=0,
            simulation_end_time_step=BLOCK_TRANSITIONS,
            episode_time_steps=BLOCK_TRANSITIONS + 1,
            random_seed=block["random_seed"],
            topology_mode=block["topology_mode"],
        )
        paths = {**interface_paths(mount, name, prefix), "issued_forecasts_path": None}
        base["pipeline"][0]["hyperparameters"].update(paths)
        base["tracking"]["action_audit"].update(paths)
        base["metadata"]["run_name"] = f"TI-MARL pilot validation {step} {start}"
        write_job(output / f"{name}.yaml", base)


def budget(scores, entries, protocol):
    selection = rank_checkpoints(scores, pilot=protocol)
    ranked = sorted(selection["ranking"], key=lambda row: row["training_transitions"])
    interval = protocol["checkpoint_interval"]
    history, bests, steps = [], [], []
    selected = None
    for i, row in enumerate(ranked, start=1):
        step = row["training_transitions"]
        if (
            step != i * interval
            or step not in entries
            or entries[step][1] != row["checkpoint_sha256"]
        ):
            raise ValueError(f"Missing, out-of-order or foreign training checkpoint at {step}")
        score = Decimal(str(row["mean_discounted_return"]))
        best = max(bests[-1], score) if bests else score
        # The observed best is a step function between scheduled evaluations.
        previous = bisect_right(steps, 4 * step // 5) - 1
        gain = None
        if previous >= 0:
            baseline = bests[previous]
            difference = best - baseline
            if baseline:
                gain = difference / abs(baseline)
            elif not difference:
                gain = Decimal(0)
            if selected is None and gain is not None and gain < Decimal("0.01"):
                selected = step
        history.append(
            dict(
                transitions=step,
                mean_return=float(score),
                best_return=float(best),
                baseline_step=steps[previous] if previous >= 0 else None,
                relative_gain=str(gain) if gain is not None else None,
            )
        )
        steps.append(step)
        bests.append(best)
    best_checkpoint = next(
        (
            row["checkpoint_sha256"]
            for row in selection["ranking"]
            if selected is not None and row["training_transitions"] <= selected
        ),
        None,
    )
    return dict(
        status="selected" if selected else "needs_more_validation",
        budget=selected,
        coordinator_budget=selected // 5 if selected else None,
        history=history,
        selected_checkpoint_sha256=best_checkpoint,
        protocol_sha256=file_hash(PROTOCOL),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("prepare")
    plan.add_argument("--generator", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--mount", type=Path)
    plan.add_argument("--checkpoints", type=int)
    plan.add_argument("--assemble", action="store_true")
    evaluate_parser = commands.add_parser("evaluate", help="Write eight frozen evaluation recipes")
    evaluate_parser.add_argument("--plan", type=Path, required=True)
    evaluate_parser.add_argument("--index", type=Path, required=True)
    evaluate_parser.add_argument("--checkpoint-mount", type=Path)
    evaluate_parser.add_argument("--step", type=int, required=True)
    evaluate_parser.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--index", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("scores", type=Path, nargs="+")
    args = parser.parse_args()
    protocol = read(PROTOCOL)
    try:
        if args.command == "prepare":
            prepare(args, protocol)
        elif args.command == "evaluate":
            evaluate(args, protocol)
        else:
            entries = indexed_checkpoints(args.index, protocol["checkpoint_interval"])
            atomic_json(args.output, budget(args.scores, entries, protocol))
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
