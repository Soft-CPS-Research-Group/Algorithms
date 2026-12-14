"""Offline publication of already-issued records and development observation inputs."""

import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from algorithms.runtime.atomic import file_hash
from algorithms.runtime.forecast_publication import publication_path, verify_release


def import_release(archive, output, schema_path, schema, root, method, first, last, reference=None):
    """Retain the publisher's exact bytes, late receipts and frozen calibration."""
    report = publication_path(output)
    if output.exists() or report.exists():
        raise FileExistsError(output if output.exists() else report)
    if reference is not None:
        verify_release(reference, schema_path, schema, root, "reference", first, last)
    release = verify_release(
        archive, schema_path, schema, root, method, first, last, reference=reference
    )
    with (
        NamedTemporaryFile(dir=output.parent) as data,
        NamedTemporaryFile(dir=output.parent) as meta,
    ):
        with Path(archive).open("rb") as source:
            shutil.copyfileobj(source, data)
        data.flush()
        if file_hash(data.name) != release["archive_sha256"]:
            raise ValueError("Predictor release changed during publication")
        meta.write((json.dumps(release, indent=2, allow_nan=False) + "\n").encode())
        meta.flush()
        os.link(meta.name, report)
        try:
            os.link(data.name, output)
        except BaseException:
            report.unlink()
            raise


def observed_meters(path, site, first, last, *, irradiance=False):
    """Read public site measurements, including unavailable readings as nulls."""
    fields = ["step", "non_shiftable_kw", "solar_kw"] + (["irradiance"] if irradiance else [])
    frame = pd.read_parquet(
        path,
        columns=fields,
        filters=[("site", "==", site), ("step", ">=", first), ("step", "<", last)],
    ).sort_values("step")
    if not np.array_equal(frame["step"].to_numpy(), np.arange(first, last)):
        raise ValueError(
            f"{site}: need one observed meter row per step, with null for missing readings"
        )
    values = frame[fields[1:]].to_numpy(dtype=float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError("Observed meters need nonnegative kW/irradiance or null")
    return values


def public_vector(values):
    return [float(v) if np.isfinite(v) else None for v in values]
