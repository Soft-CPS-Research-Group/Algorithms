"""Run independent site decisions concurrently and preserve simulator row order."""

from concurrent.futures import ThreadPoolExecutor


def dispatch_sites(sites, decide, *, pool=None, serve=None):
    sites = tuple(sites)
    if len(sites) <= 1:
        return [decide(site) for site in sites]
    # Stable submission order also decouples contended hosts from input table order.
    if pool is None:
        with ThreadPoolExecutor(max_workers=len(sites), thread_name_prefix="ti-marl-site") as pool:
            return _dispatch(pool, sites, decide)
    # The owning actor drains this pool on failure before releasing CUDA plans.
    return _dispatch(pool, sites, decide, serve)


def _dispatch(pool, sites, decide, serve=None):
    pending = {site: pool.submit(decide, site) for site in sorted(sites)}
    if serve is not None:
        serve(pending.values())
    return [pending[site].result() for site in sites]
