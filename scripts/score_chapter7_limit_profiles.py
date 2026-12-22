"""Compare Stage 4 BAU profiles with the same measured initial state and service requests."""

import argparse
import csv
import json
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import pandas as pd

from algorithms.runtime.atomic import file_hash
from scripts.score_chapter7_annual import read_json, score
from scripts.score_chapter7_disturbance_service import recorded_requests


def native_manifest(results):
    path, = results.glob("simulation_data/*/exported_kpis.manifest.json")
    return read_json(path)


def physical_scenario(manifest):
    schema = dict(manifest["effective_schema"])
    schema.pop("root_directory", None)
    inputs = ("random_seed", "simulator_version", "physics_version", "data_files_sha256", "community_market")
    return schema, tuple(manifest[key] for key in inputs)


def charger_paths(schema):
    return {charger: spec["charger_simulation"] for declaration in schema["buildings"].values()
            for charger, spec in (declaration.get("chargers") or {}).items()}


def restricted_groups(schema_path):
    """Use the declared Stage 4 inventory, never select sites by their outcomes."""
    schema = read_json(schema_path)
    registry = schema_path.parent / schema.get("root_directory", ".") / "events/restricted_limits.csv"
    with registry.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    sites = {row["site_id"] for row in rows}
    multiple = {row["site_id"] for row in rows if int(row["action_groups"]) >= 2}
    if (len(rows), len(sites), len(multiple)) != (18, 18, 13) or not sites <= schema["buildings"].keys():
        raise ValueError(f"{registry}: expected 18 restricted sites including 13 with multiple action groups")
    return {"restricted": sorted(sites), "multiple_action_groups": sorted(multiple)}


def group_scores(kpis, groups, sessions, summary):
    """Sum site settlements and the actual session adjustments. The peak remains district-wide."""
    costs = defaultdict(list)
    energy = defaultdict(list)
    for session in sessions:
        if session["stop"] is not None:
            costs[session["site"]].append(session["deficit_eur"])
            energy[session["site"]].append(session["deficit_kwh"])
    sites = kpis.columns.drop("District")
    if not costs.keys() <= set(sites) or not sites.is_unique or not kpis.index.is_unique:
        raise ValueError("Unrecognised EV site or duplicate KPI label")

    def totals(members):
        def metric(name):
            values = kpis.loc["building_" + name, members]
            if not all(math.isfinite(x) for x in values):
                raise ValueError(f"Incomplete site KPI {name}")
            return math.fsum(values)

        billed = metric("cost_community_market_settled_total_eur")
        adjustment = math.fsum(v for site in members for v in costs.get(site, ()))
        return {
            "sites": list(members),
            "billed_eur": billed, "equal_service_eur": billed + adjustment,
            "ev_deficit_kwh": math.fsum(v for site in members for v in energy.get(site, ())),
            "ev_deficit_eur": adjustment,
            "ev_min": [int(metric("ev_departure_audit_min_acceptable_feasible_service_" + suffix))
                       for suffix in ("met_count", "observed_count")],
            "cycles": [int(metric("deferrable_appliance_audit_" + suffix))
                       for suffix in ("completed_count", "offered_count")],
            "requested_phase_kwh": metric("electrical_service_phase_requested_pressure_energy_total_kwh"),
            "applied_phase_kwh": metric("electrical_service_phase_violations_energy_total_kwh"),
        }

    for key, value in totals(sites).items():
        if key == "sites":
            continue
        if isinstance(value, list):
            matches = value == summary[key]
        else:
            matches = math.isclose(value, summary[key], abs_tol=1e-6)
        if not matches:
            raise ValueError(f"Site totals do not reconcile with the district for {key}")
    return {name: totals(members) for name, members in groups.items()}


def restricted_scores(results, schema_path, sessions, summary):
    path, = results.glob("simulation_data/*/exported_kpis.parquet")
    kpis = pd.read_parquet(path).set_index("KPI")
    return group_scores(kpis, restricted_groups(schema_path), sessions, summary)


def load_profile(results, schema_path):
    schema = read_json(schema_path)
    provenance = read_json(schema_path.with_name("bau_origin_provenance.json"))
    manifest = native_manifest(results)
    native = manifest["effective_schema"]
    if schema["dataset_id"] != native["dataset_id"]:
        raise ValueError(f"{results}: exported dataset differs from the declared profile")

    initial_soc = {
        site: declaration["electrical_storage"]["attributes"]["initial_soc"]
        for site, declaration in schema["buildings"].items()
        if (declaration.get("electrical_storage") or {}).get("attributes", {}).get("initial_soc") is not None
    }
    for site, soc in initial_soc.items():
        if native["buildings"][site]["electrical_storage"]["attributes"]["initial_soc"] != soc:
            raise ValueError(f"{results}: initial stationary SOC differs at {site}")
    paths = charger_paths(schema)
    executed_paths = charger_paths(native)
    edited_schedules = provenance["charger_schedule_sha256_before_after"]
    for charger, (_, expected) in edited_schedules.items():
        if manifest["data_files_sha256"].get(executed_paths[charger]) != expected:
            raise ValueError(f"{results}: measured initial session is missing for {charger}")

    origin = (provenance["handover_sha256"], manifest["random_seed"], initial_soc, edited_schedules)
    aliases = {paths[charger]: executed_paths[charger] for charger in edited_schedules}
    summary = score(results, schema_path, include_session_ledger=True, input_path_aliases=aliases)
    ledger = recorded_requests(results, summary.pop("ev_sessions"))
    return origin, summary, ledger


def matched_deficits(normal, restricted):
    if normal.keys() != restricted.keys():
        raise ValueError("The profiles contain different service request identities")

    differences = defaultdict(lambda: defaultdict(list))
    unresolved = defaultdict(int)
    for key, reference in normal.items():
        actual = restricted[key]
        if any(reference[field] != actual[field] for field in ("start", "stop", "request")):
            raise ValueError(f"The request or service window changed for {key}")
        site, kind, _, _ = key
        if reference["deficit"] is None or actual["deficit"] is None:
            unresolved[kind] += 1
        else:
            differences[kind][site].append(actual["deficit"] - reference["deficit"])

    outcome = {}
    for kind in ("ev", "programme"):
        by_site = differences[kind]
        changes = [change for site in sorted(by_site) for change in by_site[site]]
        outcome[kind] = {
            "closed_requests": len(changes),
            "unresolved_requests": unresolved[kind],
            "added_deficit_kwh": math.fsum(changes),
            "added_deficit_by_site_kwh": {site: math.fsum(values) for site, values in sorted(by_site.items())},
        }
    return outcome


def compare_profiles(normal_results, normal_schema, profiles):
    origin, normal, baseline = load_profile(normal_results, normal_schema)
    if normal["scenario"] != "stage1_normal":
        raise ValueError("The reference must be the Normal Stage 1 BAU run")
    rows = []
    for results, schema in profiles:
        restricted_origin, restricted, ledger = load_profile(results, schema)
        if origin != restricted_origin:
            raise ValueError(f"{results}: profiles differ in BAU handover or random seed")
        rows.append({**restricted, "matched": matched_deficits(baseline, ledger)})
    return {"handover_sha256": origin[0], "seed": origin[1], "normal": normal, "limits": rows}


def canonical_profile_inputs(manifest, schema_path):
    """Normalize only the known portable names of measured charger schedules."""
    schema = deepcopy(manifest["effective_schema"])
    expected = charger_paths(read_json(schema_path))
    executed = charger_paths(schema)
    provenance = read_json(schema_path.with_name("bau_origin_provenance.json"))
    edited = provenance["charger_schedule_sha256_before_after"]
    aliases = {executed[charger]: expected[charger] for charger in edited}
    sha_by_input = {}
    for path, digest in manifest["data_files_sha256"].items():
        canonical = aliases.get(path, path)
        if canonical in sha_by_input and sha_by_input[canonical] != digest:
            raise ValueError(f"Conflicting native data hashes for {canonical}")
        sha_by_input[canonical] = digest
    schema.pop("root_directory", None)
    for declaration in schema["buildings"].values():
        for charger, spec in (declaration.get("chargers") or {}).items():
            if charger in edited:
                spec["charger_simulation"] = expected[charger]
    return schema, sha_by_input


def annual_bounds(records, expected_sites):
    """Keep mathematical bounds distinct from complete, measured replay evidence."""
    if not expected_sites or {r["site"] for r in records} != expected_sites or len(records) != len(expected_sites):
        raise ValueError("Missing or repeated annual site result")
    objectives = {r.get("annual_objective", "combined_shortfall") for r in records}
    if len(objectives) != 1 or not objectives <= {"combined_shortfall", "ev_deficit"}:
        raise ValueError("Mixed or unknown annual objectives")

    def complete_sum(key):
        values = [r.get(key) for r in records]
        if any(v is None for v in values):
            return None
        if not all(math.isfinite(v) and v >= -1e-6 for v in values):
            raise ValueError(f"Invalid annual bound: {key}")
        return math.fsum(max(0.0, v) for v in values)

    infeasible = [r["site"] for r in records if r.get("service_phase_status") == "infeasible"]
    for row in records:
        lb, ub = row.get("service_lower_bound_kwh"), row.get("service_shortfall_incumbent_kwh")
        if lb is not None and ub is not None and lb > ub + 1e-6:
            raise ValueError(f"Inconsistent annual bounds for {row['site']}")
        if row.get("model_minimum_certified") is True:
            minimum = row.get("minimum_service_shortfall_kwh")
            if minimum is None or any(v is None or not math.isclose(v, minimum, abs_tol=1e-6)
                                      for v in (lb, ub)):
                raise ValueError(f"Inconsistent annual minimum for {row['site']}")
    certified = not infeasible and all(r.get("model_minimum_certified") is True for r in records)
    minimum = complete_sum("minimum_service_shortfall_kwh") if certified else None
    verified = [r for r in records if r["replay_status"] == "verified"]
    return {
        "annual_objective": objectives.pop(),
        "infeasible_sites": sorted(infeasible),
        "model_lower_bound_kwh": complete_sum("service_lower_bound_kwh") if not infeasible else None,
        "model_feasible_deficit_kwh": complete_sum("service_shortfall_incumbent_kwh") if not infeasible else None,
        "certified_model_minimum_kwh": minimum,
        "verified_sites": len(verified),
        "verified_minimum_sum_kwh": minimum if len(verified) == len(records) else None,
    }


def compare_annual_oracle(bau_results, oracle_results, schema_path, *, replay_handover=None):
    bau_manifest = native_manifest(bau_results)
    oracle_manifest = native_manifest(oracle_results)
    if canonical_profile_inputs(bau_manifest, schema_path) != canonical_profile_inputs(oracle_manifest, schema_path):
        raise ValueError("The annual oracle and BAU use different physical profile inputs")
    initial, bau, bau_requests = load_profile(bau_results, schema_path)
    origin, oracle, oracle_requests = load_profile(oracle_results, schema_path)
    if origin != initial:
        raise ValueError("The annual oracle does not have the same measured BAU state and seed")
    schema = read_json(schema_path)
    registry = schema_path.parent / schema.get("root_directory", ".") / "events/restricted_limits.csv"
    with registry.open(newline="") as stream:
        restricted_sites = {row["site_id"] for row in csv.DictReader(stream)}
    records = read_json(oracle_results / "annual-site-service.json")
    registry_hash = file_hash(registry)
    all_sites = {site for site, b in schema["buildings"].items() if b.get("include", True)}
    full = any(r.get("annual_objective") == "ev_deficit" for r in records)
    if full and (len(all_sites) != 30 or len(restricted_sites) != 18):
        raise ValueError("Unexpected Stage 4 site inventory")
    bounds = annual_bounds(records, all_sites if full else restricted_sites)
    replay_hash = initial[0]
    if replay_handover is not None:
        replay_hash = file_hash(replay_handover)
        link = read_json(replay_handover.with_name("bau-replay-handover-provenance.json"))
        if (link["original_preparation_handover_sha256"] != initial[0]
                or link["replay_handover_sha256"] != replay_hash):
            raise ValueError("Unverified link between preparation and BAU replay")
    if any(
        not r.get("bau_origin_verified") or r["bau_handover_sha256"] != replay_hash
        or r["restricted_sites_sha256"] != registry_hash
        or r["configured_replay_intervals"] != oracle["intervals"]
        for r in records
    ):
        raise ValueError("The annual service certificates do not match the paired restricted profile")
    matched = matched_deficits(bau_requests, oracle_requests)
    return {
        "handover_sha256": initial[0], "seed": initial[1], "bau": bau, "oracle": oracle,
        "matched": matched, "restricted_sites": len(restricted_sites),
        "replay_handover_sha256": replay_hash, "modelled_sites": len(records), **bounds,
        "site_certificates": [{key: r[key] for key in (
            "site", "replay_policy", "replay_status", "minimum_service_shortfall_kwh", "replay_evidence",
        )} for r in sorted(records, key=lambda row: row["site"])],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Stage 4 runs from the same measured BAU state.")
    parser.add_argument("reference_results", type=Path)
    parser.add_argument("reference_schema", type=Path)
    comparison = parser.add_mutually_exclusive_group(required=True)
    comparison.add_argument("--profile", type=Path, nargs=2, action="append", metavar=("RESULTS", "SCHEMA"))
    comparison.add_argument("--annual-oracle", type=Path, metavar="RESULTS")
    parser.add_argument("--replay-handover", type=Path, help="BAU replay file with adjacent provenance")
    args = parser.parse_args()
    report = (compare_annual_oracle(args.reference_results, args.annual_oracle, args.reference_schema,
                                    replay_handover=args.replay_handover)
              if args.annual_oracle else compare_profiles(args.reference_results, args.reference_schema, args.profile))
    print(json.dumps(report, indent=2, allow_nan=False))
