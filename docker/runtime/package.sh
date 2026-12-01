#!/bin/sh
# Stage the same architecture-independent wheel for both consumers.
set -eu
wheel=${1:?Supply the producer wheel}
dest=${2:?Supply a new staging directory}
case "$(basename "$wheel")" in
    energaize_algorithms-*-py3-none-any.whl) ;;
    *) echo "Expected an architecture-independent Algorithms wheel" >&2; exit 1 ;;
esac
mkdir "$dest"
cp "$wheel" "$dest/"
cp "$(dirname "$0")/install-runtime.sh" "$dest/"
cp "$(dirname "$0")/../../constraints/runtime-py310.txt" "$dest/constraints.txt"
(cd "$dest" && sha256sum ./*.whl > SHA256SUMS)
