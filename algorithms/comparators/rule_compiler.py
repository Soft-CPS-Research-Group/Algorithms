"""Site-local compilation of the reference rules' operating limits."""

from collections import defaultdict
from dataclasses import replace
from itertools import groupby
from operator import attrgetter

from algorithms.comparators.operating_compiler import ComparatorCompiler


def _by_owner(items):
    sites = defaultdict(list)
    for item in items:
        sites[item.owner_agent_id].append(item)
    return sites


class RuleCompiler(ComparatorCompiler):
    """Keep global evidence and the service ledger, index local readings once per pass."""

    def _apply_safety(self, frame, groups, parts, path_health, evidence, assessments):
        readings = _by_owner(parts)
        checked, log = [], []
        # Preserve the incoming order, including for non-contiguous owners.
        for site, batch in groupby(groups, attrgetter("owner_agent_id")):
            local, events = super()._apply_safety(
                frame, tuple(batch), readings[site], path_health, evidence, assessments
            )
            checked.extend(local)
            log.extend(events)
        return tuple(checked), tuple(log)

    def _constraints(self, frame, samples, groups, parts):
        readings = _by_owner(parts)
        actuators = _by_owner(groups)
        limits = []
        for site in frame.active_agent_ids:
            # Only the list of sites being checked changes. Shared readings
            # have already been released to each eligible owner.
            limits.extend(
                super()._constraints(
                    replace(frame, active_agent_ids=(site,)),
                    samples,
                    actuators[site],
                    readings[site],
                )
            )
        return tuple(limits)
