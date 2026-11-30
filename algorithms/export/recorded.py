"""Chronological, read-only decisions of a completed offline evaluation."""

import gzip
import json
import shutil
from pathlib import Path
from tempfile import TemporaryFile

from algorithms.export.portable import confined_path, read_json
from algorithms.runtime.atomic import atomic_json
from utils.training_provenance import file_digest

OFFLINE_METHODS = {
    "MILP",
    "FixedServiceOracleReplayPolicy",
    "TotalHomeOracleReplayPolicy",
    "TotalOracleReplayPolicy",
}
CONTRACT = "algorithms.recorded_decisions.v1"


def needs_recording(stages):
    return any(
        s["algorithm"] in OFFLINE_METHODS
        or (
            s["algorithm"] == "LocalMPC"
            and s["hyperparameters"].get("demand_and_solar") == "perfect"
        )
        for s in stages
    )


class DecisionRecording:
    def __init__(self, episode, origin):
        self.episode = episode
        self.origin = origin
        self.count = 0
        self.first = self.last = None
        self.file = TemporaryFile()
        self.writer = gzip.GzipFile(fileobj=self.file, mode="wb", mtime=0)

    def append(self, step, buildings, labels, actions):
        if self.last is not None and step != self.last + 1:
            raise ValueError("Nonconsecutive offline reference intervals")
        if len(set(buildings)) != len(buildings):
            raise ValueError("Ambiguous buildings in offline reference")
        sites = {}
        for site, names, values in zip(buildings, labels, actions, strict=True):
            if len(set(names)) != len(names):
                raise ValueError("Ambiguous reference outputs")
            sites[site] = dict(zip(names, map(float, values), strict=True))
        self.writer.write(
            (json.dumps([step, sites], separators=(",", ":"), allow_nan=False) + "\n").encode()
        )
        self.first = step if self.first is None else self.first
        self.last = step
        self.count += 1

    def close(self):
        self.writer.close()
        self.file.close()

    def publish(self, root):
        if not self.count:
            raise ValueError("The offline controller has no submitted decisions")
        self.writer.close()
        self.file.seek(0)
        path = Path(root) / "recorded-decisions.jsonl.gz"
        with path.open("wb") as target:
            shutil.copyfileobj(self.file, target)
        return {
            "contract": CONTRACT,
            "path": path.name,
            "episode": self.episode,
            "episode_start_time_step": self.origin,
            "first_step": self.first,
            "last_step": self.last,
            "intervals": self.count,
            "semantics": "submitted_actions",
            "dispatch": False,
        }


def project(root, package, source, building, site):
    """Select one building's dated commands. The site may enter and leave the layout."""
    from utils.bundle_validator import validate_bundle_contract

    validate_bundle_contract(source, root)
    entry = source["offline_reference"]
    if entry["contract"] != CONTRACT:
        raise ValueError("Unsupported recorded decisions contract")
    matched = 0
    count = 0
    with (
        gzip.open(confined_path(root, entry["path"]), "rt") as rows,
        gzip.open(package / "site.jsonl.gz", "wt") as dest,
    ):
        for i, line in enumerate(rows):
            step, sites = json.loads(line)
            if step != entry["first_step"] + i:
                raise ValueError("Missing or repeated source interval")
            if building in sites:
                dest.write(
                    json.dumps(
                        [entry["episode_start_time_step"] + step, sites[building]], allow_nan=False
                    )
                    + "\n"
                )
                matched += 1
            count += 1
    if not matched or count != entry["intervals"] or step != entry["last_step"]:
        raise ValueError("Incomplete recorded reference or unknown building")
    atomic_json(
        package / "artifact_manifest.json",
        {
            "contract": CONTRACT,
            "manifest_version": 1,
            "algorithm": source["algorithm"],
            "agent": {"format": "recorded_decisions"},
            "execution": {"device": "cpu"},
            "metadata": {
                "site_id": site,
                "training_building": building,
                "source_manifest_sha256": file_digest(root / "artifact_manifest.json"),
                "delivery_files": {"site.jsonl.gz": file_digest(package / "site.jsonl.gz")},
            },
        },
    )


def read_intervals(root, frames):
    manifest = read_json(confined_path(root, "artifact_manifest.json"))
    if manifest["contract"] != CONTRACT:
        raise ValueError("Expected recorded decisions")
    site = manifest["metadata"]["site_id"]
    requested = set()
    for frame in frames:
        if (
            set(frame) != {"site_id", "sequence"}
            or frame["site_id"] != site
            or type(frame["sequence"]) is not int
        ):
            raise ValueError("Submit a site and absolute source interval")
        requested.add(frame["sequence"])
    found = {}
    with gzip.open(confined_path(root, "site.jsonl.gz"), "rt") as source:
        for line in source:
            step, actions = json.loads(line)
            if step in requested:
                found[step] = actions
    if requested != found.keys():
        raise ValueError("This building has no recorded action for the requested interval")
    return [found[frame["sequence"]] for frame in frames]


if __name__ == "__main__":
    import sys

    atomic_json(Path(sys.argv[2]), read_intervals(Path(sys.argv[1]), json.load(sys.stdin)))
