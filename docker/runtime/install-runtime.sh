#!/bin/sh
# Install the producer wheel in a separate environment from the hosting API.
set -eu
cd /runtime
sha256sum -c SHA256SUMS
set -- "${1:?Select cpu or cu124}" /runtime/energaize_algorithms-*.whl
test "$#" -eq 2
test -f "$2"
python -m venv /opt/algorithms
python=/opt/algorithms/bin/python
case "$1:$(uname -m)" in
    cpu:x86_64) index=https://download.pytorch.org/whl/cpu ;;
    cpu:aarch64) index=https://pypi.org/simple ;;
    cu124:x86_64) index=https://download.pytorch.org/whl/cu124 ;;
    *) echo "Unsupported Algorithms backend: $1 on $(uname -m)" >&2; exit 1 ;;
esac
torch_wheels=$(mktemp -d)
trap 'rm -rf "$torch_wheels"' EXIT
"$python" -m pip download --no-cache-dir --no-deps --only-binary=:all: --dest "$torch_wheels" \
    --index-url "$index" torch==2.5.1 torchvision==0.20.1
"$python" -m pip install --no-cache-dir -c /runtime/constraints.txt "$torch_wheels"/*.whl "$2[training,export,solver,offline]"
"$python" -m pip check
"$python" -I - "$1" <<'PY'
import importlib.metadata
import json
import sys
import torch
import highspy
from algorithms.export import entity_delivery, entity_stream, recorded, serving_worker, site_delivery
from algorithms.ti_marl.runtime import site_delivery as typed_delivery

expected = None if sys.argv[1] == "cpu" else "12.4"
if torch.version.cuda != expected:
    raise RuntimeError(f"Expected CUDA version {expected}, found {torch.version.cuda}")
identity = importlib.metadata.distribution("energaize-algorithms").locate_file("algorithms/_build_info.json")
print("Installed Algorithms", json.loads(identity.read_text()), "backend", sys.argv[1])
PY
/opt/algorithms/bin/algorithms-inference --help >/dev/null
