"""CPU policy worker for installations using a separately pinned Algorithms environment."""

import hashlib
import json
import math
import sys
from pathlib import Path

from algorithms.export.consumer import BundleRuntime, verify_bundle
from algorithms.export.portable import decode, read_json
from algorithms.export.site_delivery import (
    _sample_rows,
    _verify_widths,
    local_rule_node,
    site_layout,
)


def projected_rule(root, source, node, index):
    """Restrict independent local control to its trained row without changing equipment identities."""
    runtime = BundleRuntime(root)
    model = runtime.models[node["id"]]
    for field in ("_obs_index", "_action_labels", "_action_bounds"):
        setattr(model, field, [getattr(model, field)[index]])
    for field in (
        "_agent_buildings",
        "_ev_action_mapping",
        "_ev_action_position_mapping",
        "_observed_storage_info",
    ):
        mapping = getattr(model, field, {})
        setattr(model, field, {0: mapping[index]} if index in mapping else {})
    model._obs_match_cache = {}
    model._dispatch_budgets = {}
    runtime.manifest["environment"]["action_bounds"] = [
        source["environment"]["action_bounds"][index]
    ]
    return runtime


def serve(root, building, reply):
    source = read_json(root / "artifact_manifest.json")
    index = source["environment"]["building_names"].index(building)
    layout, names, actions = site_layout(source, index)
    # Replay in a separate instance so live state starts at the exported boundary.
    verify_bundle(root)
    node = local_rule_node(source)
    if node:
        from algorithms.export.verification import _compare

        trial = projected_rule(root, source, node, index)
        for sample in _verify_widths(root, source, layout, index):
            output = trial.predict(
                [_sample_rows(sample, "raw")[index]], episode_step=sample["episode_step"]
            )
            expected = decode(sample.get("submitted_actions", sample["output"]))[index]
            _compare(output[0], expected, {"maximum_absolute_error": 0.0}, 1e-5, 1e-4)
        runtime = projected_rule(root, source, node, index)
        index = 0
    else:
        runtime = BundleRuntime(root)
    boundary = json.dumps([["episode_step", *names], actions], separators=(",", ":")).encode()
    reply({"ready": True, "interface_sha256": hashlib.sha256(boundary).hexdigest()})
    first_step = (
        _verify_widths(
            root, source, layout, source["environment"]["building_names"].index(building)
        )[0]["episode_step"]
        or 0
    )
    last_step, last_request, last_row = None, None, None
    for line in sys.stdin:
        values = json.loads(line)
        if (
            not isinstance(values, list)
            or len(values) != 1 + len(names)
            or not all(type(v) in (float, int) and math.isfinite(v) for v in values)
        ):
            raise ValueError("Incomplete or nonfinite input vector")
        step = values[0]
        if step == last_step and values == last_request:
            reply({"values": last_row})
            continue
        if step != int(step) or step < 0 or (last_step is not None and step != last_step + 1):
            reply({"input_error": "Stateful serving requires consecutive physical intervals"})
            continue
        if last_step is None and step != first_step:
            reply({"input_error": f"Start or replay this activation from interval {first_step}"})
            continue
        features = dict(zip(names, values[1:], strict=True))
        views = {
            f"{kind}_observations": [[features[n] for n in row] for row in rows]
            for kind, rows in layout.items()
        }
        predicted = runtime.predict(next(iter(views.values())), episode_step=int(step), **views)
        row = predicted[index]
        if len(row) != len(actions) or not all(math.isfinite(v) for v in row):
            raise ValueError("Policy returned an invalid action vector")
        last_step, last_request, last_row = step, values, row
        reply({"values": row})


if __name__ == "__main__":
    from algorithms.export.worker_protocol import replies

    with replies() as reply:
        try:
            serve(Path(sys.argv[1]), sys.argv[2], reply)
        except Exception as exc:
            reply({"error": str(exc)})
            sys.exit(1)
