"""Rank checkpoints of one Chapter 7 training run on the eight UTC validation blocks."""

import argparse
import json
import math
import re
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from algorithms.configuration.comparators import thesis_penalties
from algorithms.runtime.atomic import atomic_json
from algorithms.ti_marl.learning.operating_reward import THESIS_PROFILE

BLOCKS = tuple(date(year, month, 1) for year in (2023, 2024) for month in (2, 5, 8, 11))
BLOCK_TRANSITIONS = 14 * 24 * 4


def utc_midnight(value):
    """Require the UTC instant recorded at the physical boundary."""
    if not isinstance(value, str):
        raise ValueError("Missing civil-date evidence for this episode")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError(f"Unqualified validation timestamp: {value}")
    stamp = stamp.astimezone(timezone.utc)
    if stamp.time() != time.min:
        raise ValueError(f"Validation boundary is not midnight UTC: {value}")
    return stamp.date()


def digest(record, field):
    value = record.get(field)
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError(f"Missing or invalid {field}")
    return value


def rank_checkpoints(paths, *, pilot=None):
    by_checkpoint = defaultdict(dict)
    paired = {}
    identities = {}
    steps = {}
    family = training_seed = return_percentile = None
    for path in paths:
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(row, dict):
                raise ValueError("Expected a validation-return record")
            if (
                row.get("complete") is not True
                or row.get("missing_terms_by_interval") != {}
                or row.get("transitions") != BLOCK_TRANSITIONS
                or row.get("seconds_per_step") != 900
            ):
                raise ValueError("Validation needs 1344 complete quarter-hour reward measurements")
            if (
                row.get("objective") != THESIS_PROFILE
                or row.get("penalties") != thesis_penalties().model_dump()
                or row.get("gamma_per_hour") != 0.99
            ):
                raise ValueError("Reward profile, term weights or discount differ from Chapter 7")
            start = utc_midnight(row.get("civil_start"))
            end = utc_midnight(row.get("civil_end_exclusive"))
            if start not in BLOCKS or end != start + timedelta(days=14):
                raise ValueError(f"{start} to {end} is not a seasonal validation block")
            window = row.get("window")
            if (
                not isinstance(window, list)
                or len(window) != 2
                or any(type(step) is not int or step < 0 for step in window)
                or window[1] - window[0] != BLOCK_TRANSITIONS
            ):
                raise ValueError("Simulator episode window does not cover the complete block")
            algorithm = row.get("algorithm")
            if (
                not isinstance(algorithm, str)
                or not algorithm
                or (family is not None and algorithm != family)
            ):
                raise ValueError("A selection requires checkpoints of one algorithm")
            family = algorithm
            if family == "GNNDT":
                percentile = row.get("return_percentile")
                if type(percentile) is not int or percentile not in (50, 75, 90):
                    raise ValueError(
                        "GNN-DT requires the fitted 50th, 75th or 90th return percentile"
                    )
                if return_percentile is not None and percentile != return_percentile:
                    raise ValueError(
                        "Rank GNN-DT checkpoints separately for each return percentile"
                    )
                return_percentile = percentile
            seed = row.get("training_seed")
            if type(seed) is not int or (training_seed is not None and seed != training_seed):
                raise ValueError("A selection requires one identified training seed")
            training_seed = seed
            population = row.get("reference_sites")
            if type(population) is not int or population < 1:
                raise ValueError("Missing initial community population")
            if algorithm in {"PaddedMAPPO", "MAPPOLagrangian"} and population != 24:
                raise ValueError("Modular policies require the 24-site validation community")
            if (
                algorithm in {"ThesisMAPPO", "MAT", "ThesisMADDPG", "ThesisMATD3"}
                and row.get("fixed_training_inventory") is not True
            ):
                raise ValueError("Fixed policies require their original training inventory")
            expected = (digest(row, "dataset_sha256"), digest(row, "pairing_sha256"), population)
            if paired.setdefault(start, expected) != expected:
                raise ValueError(f"Unequal dataset, community or scenario on {start}")
            checkpoint = digest(row, "checkpoint_sha256")
            if pilot is not None:
                block = pilot["validation"][start.isoformat()]
                step = row.get("checkpoint_training_step")
                if (
                    algorithm != "TIMARL"
                    or row.get("method_variant") != "V5-Choice-Critic"
                    or row.get("training_phase") != "local"
                    or row.get("observed_view") != pilot["observed_view"]
                    or row.get("actor_readout") != pilot["actor_readout"]
                    or row.get("ev_initialisation_sha256") is not None
                    or seed != pilot["training_seed"]
                    or population != 24
                    or digest(row, "schema_sha256") != block["schema_sha256"]
                    or type(step) is not int
                    or step <= 0
                    or steps.setdefault(checkpoint, step) != step
                ):
                    raise ValueError("Record differs from the frozen TI-MARL pilot protocol")
            policy = digest(row, "policy_sha256")
            if identities.setdefault(checkpoint, policy) != policy:
                raise ValueError("The same checkpoint produced different policy identities")
            if start in by_checkpoint[checkpoint]:
                raise ValueError(f"Duplicate validation block {start} for checkpoint {checkpoint}")
            score = row.get("discounted_return")
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("Invalid discounted validation return")
            by_checkpoint[checkpoint][start] = {
                "start": start.isoformat(),
                "discounted_return": score,
                "record": str(path),
                "checkpoint_path": row.get("checkpoint_path"),
            }
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not by_checkpoint:
        raise ValueError("No validation records supplied")

    ranking = []
    for checkpoint, scores in by_checkpoint.items():
        missing = [block.isoformat() for block in BLOCKS if block not in scores]
        if missing:
            raise ValueError(
                f"Checkpoint {checkpoint} lacks validation blocks: {', '.join(missing)}"
            )
        ordered = [scores[block] for block in BLOCKS]
        ranking.append(
            {
                "checkpoint_sha256": checkpoint,
                "policy_sha256": identities[checkpoint],
                **({"training_transitions": steps[checkpoint]} if pilot is not None else {}),
                "mean_discounted_return": math.fsum(item["discounted_return"] for item in ordered)
                / len(BLOCKS),
                "blocks": ordered,
            }
        )
    # Equal measured means do not establish superiority. Report every tied
    # checkpoint while deterministically returning one reproducible artifact.
    ranking.sort(
        key=lambda result: (-result["mean_discounted_return"], result["checkpoint_sha256"])
    )
    best = ranking[0]
    return {
        "schema": "chapter7-validation-selection-v1",
        "algorithm": family,
        "training_seed": training_seed,
        "return_percentile": return_percentile,
        "objective": THESIS_PROFILE,
        "gamma_per_hour": 0.99,
        "selected_checkpoint_sha256": best["checkpoint_sha256"],
        "selected_policy_sha256": best["policy_sha256"],
        "best_ties": [
            item["checkpoint_sha256"]
            for item in ranking
            if item["mean_discounted_return"] == best["mean_discounted_return"]
        ],
        "ranking": ranking,
    }


def verify_confirmation_selection(protocol, algorithm, agent):
    """Match the actual loaded policy, including its operating return target, before replay."""
    import hashlib

    from algorithms.runtime.evaluation import policy_digest

    record = Path(protocol["selection_record_path"]).expanduser().read_bytes()
    if hashlib.sha256(record).hexdigest() != protocol["selection_record_sha256"]:
        raise ValueError("Chapter 7 selection record SHA-256 mismatch")
    selection = json.loads(record)
    expected = {
        "schema": "chapter7-validation-selection-v1",
        "algorithm": algorithm,
        "objective": THESIS_PROFILE,
        "gamma_per_hour": 0.99,
        "training_seed": getattr(agent, "checkpoint_training_seed", None),
        "return_percentile": getattr(agent, "selected_percentile", None),
        "selected_checkpoint_sha256": protocol["selected_checkpoint_sha256"],
        "selected_policy_sha256": policy_digest(agent),
    }
    if expected["training_seed"] is None or expected["selected_policy_sha256"] is None:
        raise ValueError("Cannot identify the restored Chapter 7 policy before confirmation")
    for field, value in expected.items():
        if field not in selection or selection[field] != value:
            raise ValueError(f"Chapter 7 selection mismatch: {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scores", type=Path, nargs="+", help="Frozen validation-return episode JSON files"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Selected checkpoint and ranked block scores"
    )
    args = parser.parse_args()
    try:
        selection = rank_checkpoints(args.scores)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    atomic_json(args.output, selection)


if __name__ == "__main__":
    main()
