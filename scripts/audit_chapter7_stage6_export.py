"""Reconcile the export exceedance and quantify storage headroom at PT-S0213."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.oracles.citylearn_total_energy import _electrical_service, _stationary_asset
from algorithms.oracles.perfect_foresight_milp import SolveOptions
from algorithms.oracles.total_energy_milp import TotalEnergyProblem, solve_total_energy_schedule
from scripts.score_chapter7_annual import export_table, read_json

SITE = "PT-S0213"
DT_HOURS = 0.25
SOC = "Battery Soc-%"
TRANSFER = "Battery (Dis)Charge-kWh"
NET = "Net Electricity Consumption-kWh"


def replay_storage(storage, declaration, commands):
    from citylearn import __version__ as simulator_version
    from citylearn.base import EpisodeTracker
    from citylearn.energy_model import Battery

    if simulator_version != "3.0.2":
        raise ValueError("Use the pinned SoftCPS 3.0.2 runtime for physical replay")
    tracker = EpisodeTracker(0, len(commands))
    tracker.next_episode(
        len(commands) + 1, rolling_episode_split=False, random_episode_split=False, random_seed=22,
    )
    attributes = dict(declaration["attributes"])
    attributes.pop("phase_connection", None)
    attributes["initial_soc"] = storage.initial_energy_kwh / storage.capacity_kwh
    battery = Battery(
        **attributes, seconds_per_time_step=900, time_step_ratio=1.0,
        episode_tracker=tracker, random_seed=22,
    )
    battery.reset()
    realized = []
    for step, kw in enumerate(commands):
        if step:
            battery.next_time_step()
        battery.charge(kw * DT_HOURS)
        realized.append(float(battery.energy_balance[step]))
    return np.asarray(realized), float(battery.soc[len(commands) - 1] * battery.capacity)


def audit(folder, schema_path, utc_day, *, native_replay=False):
    schema = read_json(schema_path)
    if schema["dataset_id"] not in {"stage6_medium_30_combined_r2", "stage6_large_60_combined_r1"}:
        raise ValueError("This diagnostic requires the published PT-S0213 service contract")
    root = schema_path.parent / schema.get("root_directory", ".")
    building = schema["buildings"][SITE]
    limits = _electrical_service(SITE, building, reserve_kw=0.0)
    asset = _stationary_asset(SITE, building, conservative_capacity_ratio=1.0)
    native = export_table(folder, SITE.lower(), ("timestamp", NET))[NET]
    battery = export_table(folder, f"{SITE.lower()}_battery", ("timestamp", SOC, TRANSFER))
    clock = pd.date_range(utc_day, periods=96, freq="15min")
    first = (utc_day - pd.Timestamp("2025-01-01", tz="UTC")) // pd.Timedelta(minutes=15)
    year = pd.read_parquet(root / building["energy_simulation"], columns=["power_outage"])
    if len(year.iloc[first:first + 96]) != 96 or year.power_outage.iloc[first:first + 96].any():
        raise ValueError("The chosen UTC day requires 96 grid-connected intervals")
    observed = native.loc[clock].to_numpy()
    observed_battery = battery.loc[clock]
    initial = float(battery.at[utc_day - pd.Timedelta(minutes=15), SOC] * asset.capacity_kwh)
    end = float(observed_battery[SOC].iat[-1] * asset.capacity_kwh)
    storage = replace(asset, initial_energy_kwh=initial, final_energy_min_kwh=max(initial, end))
    tariffs = pd.read_parquet(root / building["pricing"], columns=["electricity_pricing"])
    prices = tariffs.electricity_pricing.iloc[first:first + 96].to_numpy()
    base = observed - observed_battery[TRANSFER].to_numpy()
    observed_peak = float(max(0.0, observed.max()) / DT_HOURS)
    no_extra_import_peak = replace(
        limits,
        total_import_kw=min(limits.total_import_kw, observed_peak),
        phase_import_kw={phase: min(value, observed_peak / 3) for phase, value in limits.phase_import_kw.items()},
    )
    problem = TotalEnergyProblem(
        problem_id=f"{schema['dataset_id']}-{SITE}-{utc_day.date()}",
        timestep_hours=DT_HOURS,
        building_ids=(SITE,),
        price_eur_per_kwh=prices,
        base_net_load_kwh=base[None, :],
        stationary_storage=(storage,),
        electrical_services=(no_extra_import_peak,),
    )
    solution = solve_total_energy_schedule(
        problem, SolveOptions(time_limit_seconds=120, mip_relative_gap=0.001, threads=1),
    )
    floor = -limits.total_export_kw * DT_HOURS
    violating = native < floor - 1e-5 * DT_HOURS
    active_soc = battery.loc[native.index[violating], SOC]
    report = {
        "site": SITE,
        "utc_day": str(utc_day.date()),
        "annual_export_exceedance_kwh": float((floor - native[violating]).sum()),
        "annual_export_exceedance_intervals": int(violating.sum()),
        "min_soc_during_exceedance": float(active_soc.min()) if len(active_soc) else None,
        "stationary_energy_initial_kwh": initial,
        "stationary_energy_terminal_floor_kwh": storage.final_energy_min_kwh,
        "observed_day_export_exceedance_kwh": float(np.maximum(floor - observed, 0).sum()),
        "observed_import_peak_kw": observed_peak,
        "observed_export_peak_kw": float(-observed.min() / DT_HOURS),
        "solver": solution.solver.to_dict(),
    }
    if solution.building_net_load_kwh is not None:
        net = np.asarray(solution.building_net_load_kwh[0])
        report.update(
            model_export_exceedance_kwh=float(np.maximum(floor - net, 0).sum()),
            model_import_peak_kw=float(net.max() / DT_HOURS),
            model_export_peak_kw=float(-net.min() / DT_HOURS),
        )
        if native_replay:
            events = pd.read_csv(root / "events" / "discrete_faults.csv")
            storage_fault = events[
                events.site_id.isin([SITE, "*"]) & events.category.str.startswith("storage_")
                & events.channel.isin(["commands", "equipment"])
                & (events.start_time_step < first + 96) & (events.end_time_step >= first)
            ]
            if not storage_fault.empty:
                raise ValueError("This battery replay requires a day without a storage command or availability fault")
            series, = [item for item in solution.schedule.series if item.action_name == storage.action_name]
            replayed, stock = replay_storage(storage, building["electrical_storage"], series.values)
            actual = base + replayed
            report.update(
                replayed_export_exceedance_kwh=float(np.maximum(floor - actual, 0).sum()),
                replayed_import_peak_kw=float(actual.max() / DT_HOURS),
                replayed_export_peak_kw=float(-actual.min() / DT_HOURS),
                replayed_stationary_terminal_kwh=stock,
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_folder", type=Path)
    parser.add_argument("schema", type=Path)
    parser.add_argument("day", help="UTC calendar day, for example 2025-05-26")
    parser.add_argument("--native-replay", action="store_true", help="Replay the storage commands in SoftCPS 3.0.2")
    args = parser.parse_args()
    print(json.dumps(audit(
        args.native_folder, args.schema, pd.Timestamp(args.day, tz="UTC"), native_replay=args.native_replay,
    ), indent=2, allow_nan=False))
