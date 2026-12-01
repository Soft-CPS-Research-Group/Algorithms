"""One resident house policy for a chronological observation session."""

import json
import sys
from pathlib import Path

from algorithms.export.portable import read_json


def serve(root, reply, *, resume_v1=False):
    manifest = read_json(root / "artifact_manifest.json")
    if manifest["contract"] == "algorithms.entity_site.v1":
        from algorithms.export.entity_delivery import EntityDelivery

        resume_v1 = False
        predict = EntityDelivery(root).predict
    elif manifest["contract"] == "algorithms.typed_site.v1":
        from algorithms.ti_marl.runtime.site_delivery import BoundSitePolicy

        policy = BoundSitePolicy(root, manifest)
        predict = policy.decide
    else:
        raise ValueError("Expected a site policy")
    reply({"ready": True, "resume_version": 1} if resume_v1 else {"ready": True})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if resume_v1:
                if set(request) == {"checkpoint_before"}:
                    reply({"state": policy.checkpoint_before(request["checkpoint_before"])})
                    continue
                if set(request) == {"restore_before", "state"}:
                    policy.restore_before(request["restore_before"], request["state"])
                    reply({"restored": True})
                    continue
                request = request["predict"]
            commands = predict(request)
            reply({"commands": commands})
        except (ValueError, KeyError, TypeError) as exc:
            # Prediction may have changed state before rejecting the frame.
            reply({"input_error": str(exc)[:500]})
            return


if __name__ == "__main__":
    from algorithms.export.worker_protocol import replies

    with replies() as reply:
        serve(Path(sys.argv[1]), reply, resume_v1=sys.argv[2:] == ["--resume-v1"])
