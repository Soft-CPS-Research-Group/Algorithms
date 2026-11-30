"""Check bundled job configs and import their numerical implementations in the image."""

import sys
from pathlib import Path

import yaml

from algorithms.configuration.project import validate_config
from algorithms.registry import ALGORITHM_REGISTRY


def main(paths):
    agents = set()
    for path in paths:
        config = validate_config(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
        agents.update(stage.algorithm for stage in config.pipeline)
    for name in sorted(agents):
        implementation = ALGORITHM_REGISTRY[name]
        print(f"{name}: {implementation.__module__}.{implementation.__name__}")


if __name__ == "__main__":
    main(sys.argv[1:])
