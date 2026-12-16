"""Score Chapter 7 runs against the native physical charging and service evidence."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.runtime.atomic import file_hash

EPSILON = 1e-6
CHARGER_COLUMNS = (
    "timestamp", "EV Charger State", "EV Departure Time", "EV Name", "EV Required SOC Departure-%",
)
BATTERY_COLUMNS = ("timestamp", "electric_vehicle_soc", "Battery capacity")


def read_json(path):
    return json.loads(path.read_text())


def export_table(folder, entity, columns):
    files = sorted(folder.glob(f"exported_data_{entity}_ep0_part*.parquet"))
    if not files:
        return None
    data = pd.concat([pd.read_parquet(file, columns=columns) for file in files], ignore_index=True)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    return data.set_index("timestamp").sort_index()


def session_ends(active, vehicles, sessions, countdown):
    """Match the native schedule transitions, including adjacent distinct sessions."""
    vehicle_switch = (vehicles[:-1] != "") & (vehicles[1:] != "") & (vehicles[:-1] != vehicles[1:])
    session_switch = (sessions[:-1] != "") & (sessions[1:] != "") & (sessions[:-1] != sessions[1:])
    countdown_due = (0 <= countdown) & (countdown <= 1 + EPSILON)
    legacy_reset = (
        (sessions[:-1] == "") & (sessions[1:] == "")
        & countdown_due[:-1] & (countdown[1:] > countdown[:-1] + EPSILON)
    )
    return active & np.r_[~active[1:] | vehicle_switch | session_switch | legacy_reset, countdown_due[-1]]


def connected_start(active, observed_ids, positions, departure_schedule, end):
    start = end
    while start > 0 and (
        positions[start - 1] + 1 == positions[start]
        and active[start - 1]
        and observed_ids[start - 1] == observed_ids[end]
        and not departure_schedule[positions[start - 1]]
    ):
        start -= 1
    return start


def event_service_profile(events, departures, elapsed_intervals):
    """Bucket departures by 24-hour periods from each change at the same site."""
    events_by_site = {}
    for event in events:
        site_events = events_by_site.setdefault(event["target_member_id"], {})
        site_events.setdefault(event["time_step"], []).append(event)

    profile = []
    for site, site_events in sorted(events_by_site.items()):
        change_steps = sorted(step for step in site_events if 0 < step < elapsed_intervals)
        for start, stop in zip(change_steps, change_steps[1:] + [elapsed_intervals]):
            bins = [
                {"intervals": min(96, stop - day_start), "departures": 0, "ev_deficit_kwh": 0.0}
                for day_start in range(start, stop, 96)
            ]
            for step, deficit in departures.get(site, ()):
                if start <= step < stop:
                    bucket = bins[(step - start) // 96]
                    bucket["departures"] += 1
                    bucket["ev_deficit_kwh"] += deficit
            profile.append({
                "changes": [
                    {"id": event["id"], "operation": event["operation"]}
                    for event in site_events[start]
                ],
                "site": site,
                "start_step": start, "stop_step_exclusive": stop, "days": bins,
            })
    return profile


def validate_episode(manifest, window_steps, kpis_path):
    # Keep both audited export formats readable. The ladder still requires
    # identical simulator and physics versions within each comparison.
    version = manifest["simulator_version"]
    if (
        version not in ("3.0.2", "3.2.0", "3.2.1")
        or (version in ("3.2.0", "3.2.1") and manifest.get("physics_version") != 2)
        or manifest["completed_intervals"] != window_steps
        or manifest["seconds_per_time_step"] != 900
        or manifest["episode_start_time_step"] != 0
    ):
        raise ValueError(f"Unexpected episode in {kpis_path}")


def score(
    results, schema_path, *, event_service=False, validation_block=False,
    include_session_ledger=False, expected_annual_steps=35040, use_declared_calendar=False,
    input_path_aliases=None,
):
    result = read_json(results / "result.json")
    if result["status"] != "completed":
        raise ValueError(f"{results} did not finish")
    kpis_path, = results.glob("simulation_data/*/exported_kpis.parquet")
    folder = kpis_path.parent
    manifest_path = kpis_path.with_suffix(".manifest.json")
    manifest = read_json(manifest_path)
    window_steps = 1344 if validation_block else expected_annual_steps
    validate_episode(manifest, window_steps, kpis_path)
    kpis = pd.read_parquet(kpis_path).set_index("KPI")
    district = kpis["District"]
    schema = read_json(schema_path)
    root = schema_path.parent / schema.get("root_directory", ".")
    aliases = input_path_aliases or {}

    def verified_input(name):
        path = root / name
        if file_hash(path) != manifest["data_files_sha256"].get(aliases.get(name, name)):
            raise ValueError(f"Input does not match the episode manifest: {path}")
        return path

    robustness = schema.get("robustness") or {}
    if validation_block and not (
        schema["dataset_id"].startswith("stage1_30_val_")
        or (schema["dataset_id"].startswith("val_") and len(schema["buildings"]) == 24
            and not robustness.get("enabled") and schema["simulation_end_time_step"] == 1344)
    ):
        raise ValueError("Expected an official Stage 1 VAL or a nominal 24-site VAL")
    if validation_block or use_declared_calendar:
        calendar = verified_input(schema["time_axis"]["calendar_file"])
        times = pd.read_parquet(calendar, columns=["timestamp_utc"])["timestamp_utc"]
        clock = pd.DatetimeIndex(pd.to_datetime(times.iloc[:window_steps], utc=True))
        if len(clock) != window_steps or not clock.equals(
            pd.date_range(clock[0], periods=window_steps, freq="15min")
        ):
            raise ValueError("The comparison needs a continuous input calendar")
    else:
        clock = pd.date_range("2025-01-01", periods=window_steps, freq="15min", tz="UTC")
    if robustness.get("enabled"):
        events = pd.read_parquet(
            verified_input(robustness["events_file"]), columns=["module", "category"]
        )
        observes_or_acts = events["module"].isin(["observation", "forecast", "action"])
        unavailable_equipment = (
            events["module"].eq("asset")
            & events["category"].isin([
                "storage_unavailable", "charger_unavailable", "appliance_unavailable", "pv_unavailable",
            ])
        )
        if not (observes_or_acts | unavailable_equipment).all():
            raise ValueError("Disturbances that change physical schedules require the realised session ledger")
    net = export_table(folder, "community", ("timestamp", "Net Electricity Consumption-kWh"))
    if not net.index.equals(clock):
        raise ValueError("The community export differs from the declared comparison calendar")

    prefix = "district_ev_departure_audit_"
    native_departures = int(district[prefix + "departures_count"])
    native_observed = int(district[prefix + "service_observed_count"])
    topology_events = schema.get("topology_events", [])
    if event_service and not topology_events:
        raise ValueError("An event service profile requires a scenario with topology changes")
    if (event_service or include_session_ledger) and topology_events != (
        manifest["effective_schema"].get("topology_events") or []
    ):
        raise ValueError("Topology changes do not match the episode manifest")
    event_sites = {event["target_member_id"] for event in topology_events} if event_service else set()
    event_departures = {}
    session_ledger = []
    ledger_departures = Counter()
    ledger_observed = Counter()
    batteries = {}
    tariffs = {}
    ev_deficit = ev_cost = 0.0

    for site, building in schema["buildings"].items():
        if not building.get("chargers"):
            continue
        for charger, declaration in building["chargers"].items():
            data = export_table(folder, f"{site.lower()}_{charger}", CHARGER_COLUMNS)
            if data is None:
                continue
            tariff = building["pricing"]
            if tariff not in tariffs:
                prices = pd.read_parquet(verified_input(tariff), columns=["electricity_pricing"])
                tariffs[tariff] = prices["electricity_pricing"].to_numpy()
            prices = tariffs[tariff]
            if len(prices) < len(clock) or not np.isfinite(prices[:len(clock)]).all():
                raise ValueError(f"The purchase tariff for {site} does not cover the calendar")
            positions = clock.get_indexer(data.index)
            if not data.index.is_unique or min(positions, default=0) < 0:
                raise ValueError(f"Invalid timestamps for {charger}")
            schedule = pd.read_parquet(verified_input(declaration["charger_simulation"]))
            if len(schedule) < len(clock):
                raise ValueError(f"The scheduled sessions for {site} do not cover the calendar")
            active_schedule = schedule.electric_vehicle_charger_state.eq(1).to_numpy()[:len(clock)]
            session_ids = schedule.electric_vehicle_session_id.fillna("").to_numpy()[:len(clock)]
            vehicle_ids = schedule.electric_vehicle_id.fillna("").str.lower().to_numpy()[:len(clock)]
            countdown = schedule.electric_vehicle_departure_time.to_numpy()[:len(clock)]
            departure_schedule = session_ends(active_schedule, vehicle_ids, session_ids, countdown)
            active = data["EV Charger State"].eq(1).to_numpy()
            observed_ids = data["EV Name"].fillna("").str.lower().to_numpy()
            targets = data["EV Required SOC Departure-%"].to_numpy()
            if robustness.get("enabled"):
                active_positions = positions[active]
                scheduled_targets = schedule.electric_vehicle_required_soc_departure.to_numpy()[active_positions]
                # SoftCPS exports -1 for a departure outside the visible schedule.
                scheduled_departure = np.where(np.isnan(countdown), -1.0, countdown)[active_positions]
                reported_departure = data["EV Departure Time"].fillna(-1.0).to_numpy()[active]
                if (
                    not np.array_equal(active, active_schedule[positions])
                    or not np.array_equal(observed_ids[active], vehicle_ids[active_positions])
                    or not np.allclose(reported_departure, scheduled_departure, rtol=0, atol=EPSILON)
                    or not np.allclose(targets[active], scheduled_targets, rtol=0, atol=EPSILON)
                ):
                    raise ValueError(f"{charger}: physical EV observations differ from the input schedule")
            departures = np.flatnonzero(active & departure_schedule[positions])
            ledger_departures[site] += len(departures)
            for end in departures:
                start = connected_start(active, observed_ids, positions, departure_schedule, end)
                vehicle = observed_ids[end]
                target = targets[end]
                if not vehicle or not 0 <= target <= 1:
                    continue
                if vehicle not in batteries:
                    batteries[vehicle] = export_table(folder, vehicle, BATTERY_COLUMNS)
                battery = batteries[vehicle]
                timestamp = data.index[end]
                if battery is None or timestamp not in battery.index:
                    continue
                soc, capacity = battery.loc[timestamp, ["electric_vehicle_soc", "Battery capacity"]]
                if not (0 <= soc <= 1 and np.isfinite(capacity) and capacity > 0):
                    continue
                ledger_observed[site] += 1
                deficit = max(0.0, target - soc) * capacity
                ev_deficit += deficit
                deficit_eur = deficit * float(prices[positions[start]:positions[end] + 1].mean())
                ev_cost += deficit_eur
                if site in event_sites:
                    event_departures.setdefault(site, []).append((positions[end], deficit))
                if include_session_ledger:
                    session = session_ids[positions[end]]
                    if not session:
                        raise ValueError(f"{charger}: observed departure lacks a session identity")
                    session_ledger.append({
                        "site": site, "charger": charger, "session": session, "vehicle": vehicle,
                        "start": int(positions[start]), "stop": int(positions[end]) + 1,
                        "target_soc": float(target), "capacity_kwh": float(capacity),
                        "departure_soc": float(soc), "deficit_kwh": float(deficit),
                        "deficit_eur": float(deficit_eur),
                    })
            if (
                include_session_ledger and len(positions) and positions[-1] == len(clock) - 1
                and active[-1] and not departure_schedule[positions[-1]]
            ):
                start = connected_start(active, observed_ids, positions, departure_schedule, len(active) - 1)
                session = session_ids[positions[-1]]
                if not session:
                    raise ValueError(f"{charger}: open connection lacks a session identity")
                session_ledger.append({
                    "site": site, "charger": charger, "session": session, "vehicle": observed_ids[-1],
                    "start": int(positions[start]), "stop": None,
                    "target_soc": None, "capacity_kwh": None, "departure_soc": None, "deficit_kwh": None,
                    "deficit_eur": None,
                })
    net = net["Net Electricity Consumption-kWh"].to_numpy()
    billed = district["district_cost_community_market_settled_total_eur"]
    departures = sum(ledger_departures.values())
    observed = sum(ledger_observed.values())

    def native_count_by_site(metric):
        return kpis.loc[f"building_ev_departure_audit_{metric}"].drop("District").fillna(0)

    native_at_site = native_count_by_site("departures_count")
    complete_at_site = native_count_by_site("service_observed_count")
    mismatched_sites = sorted(
        site
        for site in set(native_at_site.index) | set(ledger_departures)
        if native_at_site.get(site, 0) != ledger_departures[site]
        or complete_at_site.get(site, 0) != ledger_observed[site]
    )
    complete = native_departures == native_observed == departures == observed and not mismatched_sites

    def audit(key):
        return int(district[prefix + key])

    summary = {
        "scenario": schema["dataset_id"],
        "input_schema_sha256": file_hash(schema_path),
        "native_manifest_sha256": file_hash(manifest_path),
        "intervals": len(clock), "billed_eur": billed, "equal_service_eur": billed + ev_cost if complete else None,
        "ev_deficit_kwh": ev_deficit if complete else None, "ev_deficit_eur": ev_cost if complete else None,
        "ev_min": [audit("min_acceptable_feasible_service_met_count"),
                   audit("min_acceptable_feasible_service_observed_count")],
        "ev_target": [audit("target_feasible_service_met_count"),
                      audit("target_feasible_service_observed_count")],
        "ev_native_counts": [native_departures, native_observed],
        "ev_reconstructed_counts": [departures, observed],
        "ev_mismatched_sites": mismatched_sites,
        "cycles": [int(district["district_deferrable_appliance_audit_completed_count"]),
                   int(district["district_deferrable_appliance_audit_offered_count"])],
        "peak_kw": max(0., float(net.max())) * 4,
        "mean_daily_peak_kw": float(np.maximum(0., net.reshape(-1, 96).max(axis=1)).mean()) * 4,
        "requested_phase_kwh": district["district_electrical_service_phase_requested_pressure_energy_total_kwh"],
        "applied_phase_kwh": district["district_electrical_service_phase_violations_energy_total_kwh"],
    }
    if event_service:
        if not complete:
            raise ValueError(f"Unreconciled EV departures at these sites: {mismatched_sites}")
        summary["event_service"] = event_service_profile(topology_events, event_departures, len(clock))
    if include_session_ledger:
        if not complete:
            raise ValueError(f"Unreconciled EV departures at these sites: {mismatched_sites}")
        summary["ev_sessions"] = session_ledger
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Completed job's results directory")
    parser.add_argument("schema", type=Path, help="Original local dataset schema")
    parser.add_argument(
        "--event-service", action="store_true",
        help="Include EV departures and deficits in 24-hour bins between consecutive changes at each site",
    )
    parser.add_argument(
        "--validation-block", action="store_true", help="Score an official 30-site 14-day VAL episode",
    )
    args = parser.parse_args()
    print(json.dumps(score(
        args.results, args.schema, event_service=args.event_service, validation_block=args.validation_block,
    ), indent=2, allow_nan=False))
