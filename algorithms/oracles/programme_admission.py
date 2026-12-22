"""SoftCPS electrical admission of non-interruptible programme starts."""

from collections import defaultdict

import numpy as np


def _net_energy_bounds(service, start, dt):
    """Signed kWh of passive and appliance energy allowed by every active phase."""
    tolerance_kw = 1e-6  # BuildingOperations._electrical_service_allows
    lower_kw, upper_kw = -np.inf, np.inf
    if service.total_export_kw is not None:
        lower_kw = -service.total_export_kw - tolerance_kw
    if service.total_import_kw is not None:
        upper_kw = service.total_import_kw + tolerance_kw
    if service.available_grid_power_kw:
        # Admission uses the rating at the start, including for legacy previews.
        # Operating constraints separately use the rating in force at each delivery.
        upper_kw = min(upper_kw, service.available_grid_power_kw[start] + tolerance_kw)
    for phase, fraction in service.fractions(None).items():
        if not fraction:
            continue
        imp, exp = service.phase_import_kw[phase], service.phase_export_kw[phase]
        if imp is not None:
            upper_kw = min(upper_kw, (imp + tolerance_kw) / fraction)
        if exp is not None:
            lower_kw = max(lower_kw, (-exp - tolerance_kw) / fraction)
    return lower_kw * dt, upper_kw * dt


def add_programme_admission_rows(problem, layout, upper_bounds, add_row, *, soften_reserve=False):
    """Check admission without flexible EV/BESS power over the requested preview.

    Previously accepted profiles have already been written into the simulator's load
    history. For simultaneous starts SoftCPS visits appliances in active-action order.
    Bounds on earlier optional loads only activate when the candidate itself starts.
    """
    dt = problem.timestep_hours
    current_only = problem.metadata.get("programme_start_check") == "current_step"
    carried = set(problem.metadata.get("carried_running_programmes", ()))
    services = {service.building_id: service for service in problem.electrical_services}
    inventory = problem.metadata.get("action_inventory", ())
    priority = {
        (item["building_id"], item["action_name"]): rank for rank, item in enumerate(inventory)
    }
    active = defaultdict(list)
    committed = defaultdict(float)
    bounds = {}
    for cycle, variables in zip(problem.deferrable_cycles, layout.cycles, strict=True):
        site, action = cycle.building_id, cycle.action_name
        if site not in services:
            continue
        if cycle.cycle_id in carried:
            for t, energy in enumerate(cycle.load_profile_kwh):
                committed[site, t] += float(np.float32(energy))
            continue
        rank = priority.setdefault((site, action), len(priority))
        profile = np.asarray(cycle.load_profile_kwh, dtype=np.float32)
        for start, var in zip(variables.starts, variables.variables, strict=True):
            if (site, start) not in bounds:
                bounds[site, start] = _net_energy_bounds(services[site], start, dt)
            for offset, energy in enumerate(profile[: problem.horizon - start]):
                active[site, start + offset].append((start, rank, int(var), float(energy)))

    site_indices = {site: i for i, site in enumerate(problem.building_ids)}
    for (site, t), options in active.items():
        passive = float(problem.base_net_load_kwh[site_indices[site], t]) + committed[site, t]
        # Prior entries from the candidate's own appliance are already mutually
        # exclusive with it by the occupancy constraints. At most one option
        # from each other appliance can contribute energy in this interval.
        prior = defaultdict(list)
        maximum = {}
        for start, rank, var, energy in sorted(options):
            if upper_bounds[var] == 0:
                continue
            if current_only and start != t:
                # SoftCPS 3.2 checks admission at the start. Later loads still
                # constrain the operating envelope and concurrent new starts.
                if energy:
                    prior[rank].append((var, energy))
                    maximum[rank] = max(maximum.get(rank, 0.0), energy)
                continue
            lo, hi = bounds[site, start]
            error = problem.future_passive_error_kw if t else 0.0
            imp_error = problem.import_reserve_kw[t] if problem.import_reserve_kw else error
            exp_error = problem.export_reserve_kw[t] if problem.export_reserve_kw else error
            # Required range for the selected earlier programs' contribution.
            need = lo + dt * exp_error - passive - energy
            room = hi - dt * imp_error - passive - energy
            other_max = sum(value for earlier, value in maximum.items() if earlier != rank)
            imp_slack = int(layout.import_slack[t]) if soften_reserve else None
            exp_slack = int(layout.export_slack[t]) if soften_reserve else None
            imp_available = upper_bounds[imp_slack] if imp_slack is not None else 0.0
            exp_available = upper_bounds[exp_slack] if exp_slack is not None else 0.0
            if room + imp_available < 0 or need - exp_available > other_max:
                upper_bounds[var] = 0.0
                continue
            if need > 0 or room < other_max:
                entries = [
                    term for earlier, terms in prior.items() if earlier != rank for term in terms
                ]
                if need > 0:
                    slack = [(exp_slack, 1.0)] if exp_slack is not None else []
                    add_row([*entries, *slack, (var, -need)], 0.0, np.inf)
                if room < other_max:
                    slack = [(imp_slack, -1.0)] if imp_slack is not None else []
                    add_row([*entries, *slack, (var, other_max - room)], -np.inf, other_max)
            if energy:
                prior[rank].append((var, energy))
                maximum[rank] = max(maximum.get(rank, 0.0), energy)
