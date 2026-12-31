"""Profile a complete independent V5 audit on each side of the timing pair."""

from collections import Counter
from time import perf_counter

from algorithms.comparators.rule_compiler import RuleCompiler
from algorithms.ti_marl.experiments.direct_observations import DirectObservations
from algorithms.ti_marl.experiments.forecast_grid import AlignedForecastInputs
from algorithms.ti_marl.experiments.observation_fields import _update_reading


class AuditCompiler(DirectObservations):
    # Keep DirectObservations' invalidation on restore, checkpoint and reset.
    _apply_safety = RuleCompiler._apply_safety
    _constraints = RuleCompiler._constraints
    update_reading = staticmethod(_update_reading)


class AuditTimer:
    """Disjoint subsets of audit_before, including failures, outside the digest."""

    def __init__(self):
        self.elapsed = Counter()
        self.calls = Counter()

    def measure(self, key, function, *args, **kwargs):
        start = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            self.elapsed[key] += perf_counter() - start
            self.calls[key] += 1

    def metrics(self):
        return {
            f"Runtime/audit_{key}_{unit}": values[key]
            for key in ("observe", "reservation", "check_request")
            for unit, values in (("seconds", self.elapsed), ("calls", self.calls))
        }


def profiled_audit(view, settings, *, fast):
    class ProfiledAudit(view):
        if fast:
            compiler_type = AuditCompiler
            forecast_type = AlignedForecastInputs

        def on_episode_start(self, **kwargs):
            super().on_episode_start(**kwargs)
            self.audit_timer = AuditTimer()

        def set_entity_observation_context(self, **kwargs):
            return self.audit_timer.measure(
                "observe", super().set_entity_observation_context, **kwargs
            )

        def reservation(self, *args, **kwargs):
            return self.audit_timer.measure("reservation", super().reservation, *args, **kwargs)

    return ProfiledAudit(settings)
