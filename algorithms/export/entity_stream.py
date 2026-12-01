"""One resident house policy for a chronological observation session."""

import json
import sys
from pathlib import Path

from algorithms.export.portable import read_json


def serve(root, reply):
    manifest = read_json(root / "artifact_manifest.json")
    if manifest["contract"] == "algorithms.entity_site.v1":
        from algorithms.export.entity_delivery import EntityDelivery

        predict = EntityDelivery(root).predict
    elif manifest["contract"] == "algorithms.typed_site.v1":
        from algorithms.ti_marl.runtime.site_delivery import BoundSitePolicy

        predict = BoundSitePolicy(root, manifest).decide
    else:
        raise ValueError("Expected a site policy")
    reply({"ready": True})
    for line in sys.stdin:
        try:
            commands = predict(json.loads(line))
            reply({"commands": commands})
        except (ValueError, KeyError, TypeError) as exc:
            # Prediction may have changed state before rejecting the frame.
            reply({"input_error": str(exc)[:500]})
            return


if __name__ == "__main__":
    from algorithms.export.worker_protocol import replies

    with replies() as reply:
        serve(Path(sys.argv[1]), reply)
