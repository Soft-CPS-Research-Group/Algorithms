"""Acceptance checks on complete, frozen 1,249-transition seasonal evaluations.

Set TIMARL_SEASONAL_RESULTS to a directory with one results directory for each
val_<year>_<month>-<seed>. The directories can link to local or downloaded
job exports. These tests read the settled SOC at the last connected quarter.
"""

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from scripts.timarl_pilot import PROTOCOL, read

CHECKPOINTS = {
    72201: "48ae7f0219a744eb538cad3fc85b2c31595ec05901233ab45e92e53155bd2f67",
    72202: "2595be48537545cca079356986613789625fdd31131a53952e3aa02b562491da",
}


@pytest.mark.parametrize("seed", CHECKPOINTS)
@pytest.mark.parametrize("block,vehicle,step,requested", [
    ("val_2024_aug", "pt-s0001-ev1", 507, 0.4628064341458611),
    ("val_2024_feb", "pt-s0191-ev2", 1283, 0.9678821867047919),
])
def test_departure_meets_minimum(block, vehicle, step, requested, seed):
    folder = os.environ.get("TIMARL_SEASONAL_RESULTS")
    if folder is None:
        pytest.skip("Set TIMARL_SEASONAL_RESULTS to the paired simulator exports")
    results = Path(folder) / f"{block}-{seed}"
    episode = json.loads((results / "validation-return" / "episode-0.json").read_text())
    reference = next(v for v in read(PROTOCOL)["validation"].values()
                     if Path(v["community"]).name == block)
    assert episode["complete"] and episode["transitions"] == 1344 and episode["reference_sites"] == 24
    assert episode["schema_sha256"] == reference["schema_sha256"]
    assert episode["checkpoint_training_step"] == 1249
    assert episode["checkpoint_sha256"] == CHECKPOINTS[seed]
    files = sorted(results.glob(f"simulation_data/**/exported_data_{vehicle}_ep0_part*.parquet"))
    series = pd.concat([pd.read_parquet(f, columns=["timestamp", "electric_vehicle_soc"])
                        for f in files], ignore_index=True)
    clock = pd.to_datetime(series.timestamp, utc=True)
    assert len(clock) == 1344 and clock.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    assert series.electric_vehicle_soc.iloc[step] >= requested - 0.05 - 1e-6
