"""Reconcile Stage 5 recovery windows and service at risk with the scenario event ledger."""

import argparse
import csv
import json
import math
from itertools import groupby
from pathlib import Path


def audit(scenario):
    schema = json.loads((scenario / "schema.json").read_text())
    if schema["seconds_per_time_step"] != 900 or schema["topology_mode"] != "static":
        raise ValueError("The Stage 5 panel requires static membership and 15-minute intervals")
    site_ids = set(schema["buildings"])
    episode_stop = schema["simulation_end_time_step"] + 1
    with (scenario / "events" / "discrete_faults.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    events = {}
    by_site = {site: [] for site in site_ids}
    for row in rows:
        event = row["cause_id"]
        start = int(row["start_time_step"])
        clearance = int(row["end_time_step"]) + 1
        energy = float(row["service_at_risk_kwh"])
        members = sorted(site_ids if row["site_id"] == "*" else site_ids.intersection(row["site_id"].split(";")))
        if (
            event in events or not members or not 0 <= start < clearance <= episode_stop
            or not math.isfinite(energy) or energy < 0
        ):
            raise ValueError(f"Invalid event or service-at-risk record: {event}")
        events[event] = {
            "cause_id": event, "sites": members, "category": row["category"],
            "channel": row["channel"], "start_step": start, "clearance_step": clearance,
            "service_at_risk_kwh": energy,
        }
        for member in members:
            by_site[member].append((start, event))

    next_fault = {}
    for site, site_events in by_site.items():
        site_events.sort()
        groups = [(start, list(faults)) for start, faults in groupby(site_events, key=lambda fault: fault[0])]
        for (_, current_group), (start, following_group) in zip(groups, groups[1:]):
            candidate = (start, following_group[0][1], site)
            for _, current in current_group:
                if current not in next_fault or candidate < next_fault[current]:
                    next_fault[current] = candidate

    for event, window in events.items():
        clearance = window["clearance_step"]
        uncensored_stop = min(episode_stop, clearance + 96)
        following = next_fault.get(event)
        if following is not None and following[0] < uncensored_stop:
            window["stop_step_exclusive"] = max(clearance, following[0])
            window["censored_by"] = "next_disturbance"
            window["next_disturbance"] = {
                "step": following[0], "cause_id": following[1], "site": following[2],
            }
        else:
            window["stop_step_exclusive"] = uncensored_stop
            window["censored_by"] = "year_end" if uncensored_stop < clearance + 96 else None
        window["observed_intervals"] = window["stop_step_exclusive"] - clearance

    return {
        "scenario": schema["dataset_id"], "events": len(events),
        "total_service_at_risk_kwh": math.fsum(window["service_at_risk_kwh"] for window in events.values()),
        "minimum_gap_between_events_intervals": min((
            start - events[event]["clearance_step"]
            for event, (start, _, _) in next_fault.items()
        ), default=None),
        "windows": list(events.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.scenario), indent=2, allow_nan=False))
