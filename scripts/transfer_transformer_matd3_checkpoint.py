"""Rebind a frozen Jorge actor to a compatible asset layout without stepping either dataset."""

from __future__ import annotations

import argparse
import tempfile
from copy import deepcopy
from pathlib import Path

import yaml

from algorithms.configuration.project import validate_config
from algorithms.registry import build_execution_unit
from algorithms.runtime.checkpoint_index import discover_legacy
from algorithms.runtime.controller import SimulationController
from algorithms.runtime.simulator import SimulatorAdapter, create_environment


def transfer(config_path: Path, source: Path, checkpoint: Path, target: Path, output: Path) -> Path:
    config = validate_config(yaml.safe_load(config_path.read_text())).to_dict()
    stages = config["pipeline"]
    if len(stages) != 1 or stages[0]["algorithm"] != "AgentTransformerMATD3":
        raise ValueError("Select the source TransformerMATD3 training recipe")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    stages[0]["frozen"] = True
    config["checkpointing"]["checkpoint_mode"] = "inference"
    config["tracking"]["mlflow_enabled"] = False
    config["simulator"]["export"]["mode"] = "none"
    model = build_execution_unit(config=config)
    with tempfile.TemporaryDirectory(prefix="jorge-transfer-") as directory:
        for index, schema in enumerate((source, target)):
            checked = deepcopy(config)
            checked["runtime"].update(job_dir=directory, log_dir=directory)
            checked["simulator"]["dataset_path"] = str(schema.resolve(strict=True))
            if index:
                checked["simulator"]["topology_mode"] = "dynamic"
            env = create_environment(checked, directory)
            try:
                wrapper = SimulationController(env, config=checked)
                members = tuple(wrapper._resolve_building_names() or ())
                if not members or len(set(members)) != len(members):
                    raise ValueError("Both schemas must identify the buildings unambiguously")
                if index and members != source_members:
                    raise ValueError("Transfer requires the same buildings in the same order")
                # Reattachment uses the same feature, action and bound checks as a live asset change.
                wrapper.set_model(model)
                if not index:
                    source_members = members
                    payload = discover_legacy(checkpoint.resolve(strict=True))
                    model.load_checkpoint(str(payload), recorded_layout=True)
            finally:
                SimulatorAdapter(env).close()
    output.mkdir(parents=True, exist_ok=False)
    return Path(model.save_checkpoint(str(output), step=0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "source-schema", "checkpoint", "target-schema", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(
        transfer(
            args.config, args.source_schema, args.checkpoint, args.target_schema, args.output_dir
        )
    )


if __name__ == "__main__":
    main()
