"""Replace demand/PV in a causal forecast archive with a thesis Local MPC candidate."""

import argparse
from pathlib import Path

from algorithms.forecasting.local_mpc_archive import (
    irradiance_reader,
    prepare,
    read_history,
    record_key,
)

__all__ = ["irradiance_reader", "prepare", "read_history", "record_key"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schema", type=Path)
    parser.add_argument("source", type=Path, help="Issued tariff archive")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "candidate", choices=("previous_day", "four_matching_days", "four_matching_days_with_ev")
    )
    parser.add_argument("--irradiance", type=Path, help="Issued 96-slot irradiance JSONL")
    parser.add_argument(
        "--history-schema",
        type=Path,
        help="Earlier UTC-aligned observed site release, covering the start of this scenario",
    )
    parser.add_argument("--arrivals", type=Path, help="Site training-days and arrival-profile JSON")
    parser.add_argument(
        "--published-release",
        type=Path,
        help="Delivered candidate JSONL with its supplier's .publication.json manifest",
    )
    parser.add_argument(
        "--development-meters",
        type=Path,
        help="Parquet of site-received meter history, including missing readings",
    )
    args = parser.parse_args()
    prepare(
        args.schema,
        args.source,
        args.output,
        args.candidate,
        irradiance_path=args.irradiance,
        arrivals_path=args.arrivals,
        history_schema=args.history_schema,
        published_release=args.published_release,
        development_meters=args.development_meters,
    )


if __name__ == "__main__":
    main()
