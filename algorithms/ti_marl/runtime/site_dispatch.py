"""Run independent site decisions concurrently and preserve simulator row order."""

from concurrent.futures import ThreadPoolExecutor


def dispatch_sites(sites, decide):
    sites = tuple(sites)
    if len(sites) <= 1:
        return [decide(site) for site in sites]
    # Stable submission order also decouples contended hosts from input table order.
    with ThreadPoolExecutor(max_workers=len(sites), thread_name_prefix="ti-marl-site") as pool:
        pending = {site: pool.submit(decide, site) for site in sorted(sites)}
        return [pending[site].result() for site in sites]
