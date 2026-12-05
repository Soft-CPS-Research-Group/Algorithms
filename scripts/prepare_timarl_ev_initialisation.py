"""Prepare matched step-zero TI-MARL weights for the Core-30 EV transfer experiment."""

import argparse
import hashlib
import io
import os
import tempfile
from pathlib import Path

import torch
import yaml

from algorithms.configuration.project import validate_config
from algorithms.registry import build_execution_unit

# Verified Core-30 width-128 household_start checkpoint. Its two EV heads
# use the same feature order, units and action meanings as the target actor.
CORE30_SHA256 = "d87e4f4fa76ba4a68db687064bfbd3fd1404fe92c09813eb897b567ad2a4226e"


def prepare(config_path: Path, output: Path, source: Path | None = None) -> None:
    config = validate_config(yaml.safe_load(config_path.read_text())).to_dict()
    stages = config["pipeline"]
    if len(stages) != 1 or stages[0]["algorithm"] != "TIMARL" or stages[0]["count"] != 1:
        raise ValueError("Select one TI-MARL site actor")
    unit = build_execution_unit(config)
    if (
        unit.method_variant != "V5-Choice-Critic"
        or unit.actor_readout != "household_start"
        or unit.actor.d_model != 128
        or getattr(unit.compiler, "observed_view", None) != "chapter7_v5"
    ):
        raise ValueError("Select the Chapter 7 V5 household_start actor with width 128")

    if source is not None:
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != CORE30_SHA256:
            raise ValueError("Source differs from the verified Core-30 EV checkpoint")
        # This historical checkpoint contains NumPy RNG state. Deserialize
        # only the exact trusted bytes checked above.
        old = torch.load(io.BytesIO(content), map_location="cpu", weights_only=False)["actor"]
        for name in ("ev_gate", "ev_watts"):
            prefix = name + "."
            weights = {
                k[len(prefix) :]: tensor for k, tensor in old.items() if k.startswith(prefix)
            }
            getattr(unit.actor, name).load_state_dict(weights, strict=True)
        unit.ev_initialisation_sha256 = CORE30_SHA256

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        checkpoint = unit.save_checkpoint(tmp, 0)
        os.link(checkpoint, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Omit to prepare the matched random control")
    args = parser.parse_args()
    prepare(args.config, args.output, args.source)


if __name__ == "__main__":
    main()
