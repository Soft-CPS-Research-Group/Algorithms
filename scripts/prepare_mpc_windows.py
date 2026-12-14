"""Write the frozen LocalMPC warm-up once, without issuing any forecast files."""

import argparse
from pathlib import Path

from algorithms.comparators.mpc_windows import prepare_inputs
from algorithms.runtime.atomic import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schema", type=Path)
    parser.add_argument("history_schema", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    atomic_json(args.output, prepare_inputs(args.schema, args.history_schema, args.calibration))


if __name__ == "__main__":
    main()
