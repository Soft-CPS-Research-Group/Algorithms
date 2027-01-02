"""Profile a complete independent V5 audit on each side of the timing pair."""

from collections import Counter
from time import perf_counter

from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.ti_marl.experiments.direct_observations import DirectObservations
from algorithms.ti_marl.experiments.forecast_grid import AlignedForecastInputs
from algorithms.ti_marl.experiments.integrated import PROOF_ARMS
from algorithms.ti_marl.experiments.observation_compiler import RuleCompiler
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
        self.proofs = Counter()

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
        } | {f"Runtime/audit_{key}": count for key, count in self.proofs.items()}


class RegistryAuditCompiler(AuditCompiler):
    reuse_declarations = True


class AssemblyAuditCompiler(RegistryAuditCompiler):
    # ComparatorCompiler already partitions readings and events by owner.
    # Keep RuleCompiler's per-site order for missing commissioned phases.
    _apply_safety = ComparatorCompiler._apply_safety
    gather_readings = True


def profiled_audit(
    view, settings, *, fast, proof=False, reuse_declarations=False, measure=True, assemble=False
):
    class ProfiledAudit(view):
        if fast:
            compiler_type = RegistryAuditCompiler if reuse_declarations else AuditCompiler
            if assemble:
                compiler_type = AssemblyAuditCompiler
            forecast_type = AlignedForecastInputs

        def on_episode_start(self, **kwargs):
            super().on_episode_start(**kwargs)
            if measure:
                self.audit_timer = AuditTimer()
            self._training = kwargs["training"]

        if proof:

            def take_audit_witnesses(self, model):
                if not self._training or getattr(model, "_integrated_arm", None) not in PROOF_ARMS:
                    return {}
                return (model._pending or {}).pop("audit_witnesses", {})

            def reservation_for_request(self, site, commands, witness):
                from algorithms.ti_marl.experiments.audit_proof import reservation_for_request

                if not measure:
                    return reservation_for_request(self, site, commands, witness)
                timer = self.audit_timer
                timer.proofs["proof_attempts"] += 1
                domain = timer.measure(
                    "reservation", reservation_for_request, self, site, commands, witness
                )
                timer.proofs["proofs_verified"] += int(domain.certified is not None)
                return domain

        if measure:

            def set_entity_observation_context(self, **kwargs):
                return self.audit_timer.measure(
                    "observe", super().set_entity_observation_context, **kwargs
                )

            def reservation(self, *args, **kwargs):
                return self.audit_timer.measure("reservation", super().reservation, *args, **kwargs)

    return ProfiledAudit(settings)
