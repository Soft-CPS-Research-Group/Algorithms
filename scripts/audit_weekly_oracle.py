"""Verify weekly solver inputs and executed starts against one continuous Simulator export."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


def audit(job):
    manifests = list((job / "results/simulation_data").rglob("exported_kpis.manifest.json"))
    if len(manifests) != 1:
        raise ValueError("Expected one exported evaluation episode.")
    export = manifests[0].parent
    manifest = json.loads(manifests[0].read_text())
    first = manifest["episode_start_time_step"]
    end = manifest["episode_end_time_step"]
    total = manifest["completed_intervals"]
    seconds = manifest["seconds_per_time_step"]
    week, remainder = divmod(7 * 86400, seconds)
    if remainder or end - first != total:
        raise ValueError("Incomplete episode or nonintegral week.")
    logs = list((job / "offline_training").rglob("milp_decisions.jsonl"))
    if len(logs) != 1:
        raise ValueError("Expected one community oracle decision log.")
    decisions = [json.loads(line) for line in logs[0].read_text().splitlines()]
    continuation = decisions[0].get("continuation_steps", 0) if decisions else 0
    first_plan = end - int(week) - continuation if continuation else first
    if continuation and (continuation * seconds != 86400 or first_plan < first):
        raise ValueError("The scored week requires exactly one further day of execution.")
    expected_starts = [first_plan] if continuation else list(range(first, end, int(week)))
    if [r["source_start"] for r in decisions] != expected_starts:
        raise ValueError("Missing, repeated or misaligned weekly solve.")
    comparison_file = job / "results/comparison-week.json"
    cost_error = None
    if continuation and (first_plan > first or comparison_file.is_file()):
        comparison = json.loads(comparison_file.read_text())
        if (
            comparison["start_time_step"] != first_plan
            or comparison["scored_steps"] != week
            or comparison["continuation_steps"] != continuation
        ):
            raise ValueError("The comparison and solver score different intervals.")
        cost_error = abs(comparison["billed_eur"] - decisions[0]["model_cost_scored_week_eur"])
        if not np.isfinite(cost_error) or cost_error > 1e-4:
            raise ValueError(
                f"The settled weekly bill differs from the replay by {cost_error} EUR."
            )

    @lru_cache(None)
    def column(stem, name):
        parts = sorted(export.glob(f"exported_data_{stem}_ep0_part*.parquet"))
        if not parts:
            raise ValueError(f"Missing export for {stem}.")
        data = pd.concat(
            [
                pd.read_parquet(p, columns=[name], use_threads=False, pre_buffer=False)[name]
                for p in parts
            ],
            ignore_index=True,
        )
        if len(data) != total:
            raise ValueError(f"Incomplete trajectory for {stem}.")
        return data

    times = pd.to_datetime(column("community", "timestamp"), utc=True)
    if not times.diff().iloc[1:].eq(pd.Timedelta(seconds=seconds)).all():
        raise ValueError("Simulator timestamps skip or repeat intervals.")
    ledger = json.loads((export / "exported_kpis.deferrable_service.json").read_text())
    offered = {
        "::".join((r["member_id"], r["appliance_id"], r["cycle_id"])): r
        for r in ledger["records"]
        if r["included"]
    }
    carried = decisions[0].get("carried_running_programmes", {})
    selected = {cid: row["start"] for cid, row in carried.items()}
    profiles = {cid: row["profile"] for cid, row in carried.items()}
    if any(
        cid not in offered
        or offered[cid]["start_time_step"] != at
        or not at < first_plan < at + len(profiles[cid])
        for cid, at in selected.items()
    ):
        raise ValueError("The oracle's carried programme disagrees with the BAU prefix.")
    audited_offers = {
        cid: row
        for cid, row in offered.items()
        if cid in carried
        or (
            row["latest_start_time_step"] >= first_plan
            and (row["start_time_step"] is None or row["start_time_step"] >= first_plan)
        )
    }
    omitted = set()
    boundaries = []
    max_net_error = 0.0
    for decision in decisions:
        start = decision["source_start"]
        stop = min(start + int(week) + continuation, end)
        offset = start - first
        if (
            decision["source_end_exclusive"] != stop
            or decision["failed"]
            or not decision["solver"]["has_solution"]
        ):
            raise ValueError(f"Incomplete solve at {start}.")
        block = logs[0].parent / f"episode-{decision['episode']}" / f"week-{start}"
        issue = json.loads((block / "problem.json").read_text())
        plan = json.loads((block / "result.json").read_text())
        meta = issue["metadata"]
        # Building totals cover every battery flow, EV action and appliance phase.
        for bid, model in zip(issue["building_ids"], plan["building_net_load_kwh"], strict=True):
            physical = column(bid.lower(), "Net Electricity Consumption-kWh").iloc[
                offset : stop - first
            ]
            if len(model) != len(physical):
                raise ValueError(f"Wrong trajectory length for {bid}.")
            error = float(np.max(np.abs(physical.to_numpy() - model)))
            if not np.isfinite(error) or error > 1e-4:
                raise ValueError(f"Building {bid} at {start}: {error} kWh replay error.")
            max_net_error = max(max_net_error, error)

        running = set(decision["running_cycle_ids"])
        actual_running = {
            cid for cid, began in selected.items() if began < start < began + len(profiles[cid])
        }
        if running != actual_running:
            raise ValueError("Running appliance identities changed at the weekly boundary.")
        cycles = {c["cycle_id"]: c for c in issue["deferrable_cycles"]}
        if offset:
            bess, ev, arrivals = {}, {}, {}
            for a in issue["stationary_storage"]:
                bid = a["building_id"]
                raw = (
                    float(column(bid.lower() + "_battery", "Battery Soc-%")[offset - 1])
                    * a["capacity_kwh"]
                )
                expected = raw * (1 - a["loss_coefficient"])
                bess[bid] = {
                    "stored_kwh": raw,
                    "model_initial_kwh": a["initial_energy_kwh"],
                    "error_kwh": abs(a["initial_energy_kwh"] - expected),
                }
            sessions = {
                (s["building_id"], s["action_name"]): s
                for s in issue["ev_sessions"]
                if s["start_time_step"] == 0
            }
            for entry in meta["action_inventory"]:
                action = entry["action_name"]
                if not action.startswith("electric_vehicle_storage_"):
                    continue
                bid = entry["building_id"]
                stem = bid.lower() + "_" + action.removeprefix("electric_vehicle_storage_")
                states = column(stem, "EV Charger State")
                s = sessions.get((bid, action))
                if (states[offset] == 1) != (s is not None):
                    raise ValueError(f"Wrong connected charger at {start}: {stem}.")
                if s is None:
                    continue
                identity = meta["ev_identity_by_session"][s["session_id"]]
                names = column(stem, "EV Name")
                if names[offset] != identity:
                    raise ValueError(f"Wrong connected EV at {start}: {stem}.")
                soc = column(identity.lower(), "electric_vehicle_soc")
                continuing = states[offset - 1] == 1 and names[offset - 1] == identity
                if "continuing_ev_sessions_at_boundary" in meta:
                    continuing = s["session_id"] in meta["continuing_ev_sessions_at_boundary"]
                    if continuing and (states[offset - 1] != 1 or names[offset - 1] != identity):
                        raise ValueError(f"Continuing EV identity changed at {start}: {stem}.")
                if continuing:
                    raw = float(soc[offset - 1]) * s["capacity_kwh"]
                    group = ev
                else:
                    # At a fresh arrival the previous disconnected SOC is not the
                    # arrival state. Undo the first executed (charge-only) interval.
                    delivered = max(float(column(stem, "Charger Consumption-kWh")[offset]), 0)
                    raw = (
                        float(soc[offset]) * s["capacity_kwh"] - delivered * s["charge_efficiency"]
                    )
                    group = arrivals
                group[identity] = {
                    "charger": stem,
                    "stored_kwh": raw,
                    "model_initial_kwh": s["initial_energy_kwh"],
                    "error_kwh": abs(s["initial_energy_kwh"] - raw),
                }
            if any(
                not np.isfinite(x["error_kwh"]) or x["error_kwh"] > 1e-4
                for x in [*bess.values(), *ev.values(), *arrivals.values()]
            ):
                raise ValueError("Measured BESS or continuing EV energy was not transferred.")
            for cid in running:
                residual = profiles[cid][start - selected[cid] :][: stop - start]
                if cycles[cid]["load_profile_kwh"] != residual:
                    raise ValueError(f"Wrong appliance phase at {start}: {cid}.")
            pending = [
                cid
                for cid, rec in audited_offers.items()
                if rec["earliest_start_time_step"] < start <= rec["latest_start_time_step"]
                and (rec["start_time_step"] is None or rec["start_time_step"] >= start)
            ]
            if not set(pending).issubset(cycles):
                raise ValueError("An outstanding appliance request disappeared.")
            boundaries.append(
                {
                    "utc": times.iloc[offset].isoformat(),
                    "storage": bess,
                    "continuing_evs": ev,
                    "arriving_evs": arrivals,
                    "running_cycles": sorted(running),
                    "pending_cycles": sorted(pending),
                }
            )
        for cid, step in plan["selected_deferrable_starts"].items():
            if cid in running:
                continue
            if step is None:
                c = cycles[cid]
                if c["must_run"] and not c.get("allow_service_shortfall"):
                    raise ValueError(f"Solver skipped a hard programme: {cid}.")
                if c["must_run"] and not np.isclose(
                    plan["programme_shortfall_by_cycle_kwh"][cid],
                    sum(c["load_profile_kwh"]),
                    rtol=1e-6,
                    atol=1e-6,
                ):
                    raise ValueError(f"Missing model service shortfall for {cid}.")
                omitted.add(cid)
                continue
            if (
                cid in selected
                or cid not in offered
                or offered[cid]["start_time_step"] != start + step
            ):
                raise ValueError(f"Duplicate, missing or mistimed appliance start: {cid}.")
            selected[cid] = start + step
            profiles[cid] = cycles[cid]["load_profile_kwh"]
            omitted.discard(cid)

    district = ledger["district"]
    if (
        set(selected) | omitted != set(audited_offers)
        or any(offered[cid]["state"] != "completed" for cid in selected)
        or any(
            offered[cid]["start_time_step"] is not None
            or offered[cid]["state"] not in {"missed", "pending"}
            or abs(offered[cid]["served_energy_kwh"]) > 1e-6
            for cid in omitted
        )
        or district["duplicate_offered_count"]
        or abs(district["physical_balance_residual_kwh"]) > 1e-4
        or abs(district["service_balance_residual_kwh"]) > 1e-4
    ):
        raise ValueError("Appliance starts, completion or executed energy do not reconcile.")
    return {
        "passed": True,
        "intervals": total,
        "bau_prefix_intervals": first_plan - first,
        "scored_intervals": end - first_plan - continuation,
        "continuation_intervals": continuation,
        "solves": len(decisions),
        "completed_cycles": len(selected),
        "unstarted_cycles": len(omitted),
        "scored_cost_replay_error_eur": cost_error,
        "max_building_replay_error_kwh": max_net_error,
        "boundaries": boundaries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", required=True, type=Path)
    print(json.dumps(audit(parser.parse_args().job_dir), indent=2, allow_nan=False))
