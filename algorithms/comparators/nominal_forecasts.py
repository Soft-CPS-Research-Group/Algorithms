"""Rebuild an exact nominal forecast archive from its frozen preparation inputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from algorithms.runtime.atomic import file_hash


def build_nominal_forecast_archive(preparation: Path, output: Path) -> None:
    from algorithms.forecasting.reference_archive import prepare

    record = json.loads(preparation.read_text(encoding="utf-8"))
    if record.get("version") != "algorithms.nominal-forecast-preparation.v1":
        raise ValueError(f"Unsupported forecast preparation format in {preparation}")
    dataset = preparation.parent
    prepare(
        dataset / "schema.json",
        output,
        record["first_step"],
        record["last_step"],
        None,
        history_schema=dataset / "forecast-history/schema.json",
        frozen_calibration=dataset / "forecast-calibration.json",
    )
    if file_hash(output) != record["archive_sha256"]:
        output.unlink()
        raise ValueError(f"Prepared forecasts do not match {preparation}")


def build_nominal_mpc_archive(preparation: Path, output: Path, candidate: str) -> None:
    """Rebuild the nominal MPC candidate from the frozen common forecast preparation."""
    from algorithms.forecasting.local_mpc_archive import prepare

    record = json.loads(preparation.read_text(encoding="utf-8"))
    if record.get("version") != "algorithms.nominal-mpc-preparation.v1":
        raise ValueError(f"Unsupported MPC forecast preparation format in {preparation}")
    if candidate != "previous_day" or record.get("forecast_candidate") != candidate:
        raise ValueError("Compact nominal MPC preparation requires the previous-day candidate")
    name = record.get("reference_preparation")
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or not name.endswith(".nominal-forecasts.json")
    ):
        raise ValueError("The common forecast preparation must be in the same dataset directory")

    dataset = preparation.parent
    with TemporaryDirectory(prefix="common-forecasts-", dir=output.parent) as scratch:
        reference = Path(scratch) / "common-issued.jsonl"
        build_nominal_forecast_archive(dataset / name, reference)
        prepare(
            dataset / "schema.json",
            reference,
            output,
            candidate,
            history_schema=dataset / "forecast-history/schema.json",
        )
    if file_hash(output) != record["archive_sha256"]:
        output.unlink()
        raise ValueError(f"Prepared MPC forecasts do not match {preparation}")
