"""Small, ordered equivalence checks for the matched TI-MARL timing trials."""

import hashlib
import json
import re
import struct

import numpy as np


def audit_view_for(config, view, settings, model=None):
    name = (config.get("metadata") or {}).get("run_name") or ""
    trial = re.fullmatch(
        r"tm312-lab-gpu-(integratedref|integrated|actorcuda|auditproof|rolloutcuda|registrycuda|actioncuda|criticcuda|prefixcuda|actorfitcuda|groupcuda|assemblycuda|solvercuda|typedcuda)-7220[34]",
        name,
    )
    optimized = getattr(model, "_optimized_execution", False) is True
    if trial or optimized:
        from algorithms.ti_marl.experiments.audit_preparation import profiled_audit
        from algorithms.ti_marl.experiments.integrated import (
            ASSEMBLY_ARMS,
            PROOF_ARMS,
            REGISTRY_ARMS,
        )

        return profiled_audit(
            view,
            settings,
            fast=optimized or trial[1] != "integratedref",
            proof=optimized or trial[1] in PROOF_ARMS,
            reuse_declarations=optimized or trial[1] in REGISTRY_ARMS,
            assemble=optimized or trial[1] in ASSEMBLY_ARMS,
            measure=not optimized,
        )
    if re.fullmatch(r"tm312-lab-gpu-tableaudit-7220[34]", name):
        from algorithms.ti_marl.experiments.direct_observations import DirectObservations

        class DirectAuditView(view):
            compiler_type = DirectObservations

        return DirectAuditView(settings)
    if not re.fullmatch(r"tm312-lab-gpu-audit-7220[34]", name):
        return view(settings) if model is None else view.for_audit(settings, model)
    from algorithms.ti_marl.experiments.observation_compiler import RuleCompiler

    class IndexedAuditView(view):
        # Same site-local indexing as the RBC experiment at 47f17f2.
        # Audit keeps its own observations, calibration, solver and ledger.
        compiler_type = RuleCompiler

    return IndexedAuditView(settings)


def _numeric(x):
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    raise TypeError(type(x).__name__)


class EpisodeEvidence:
    """Track ordered decisions without storing the per-site audit a second time."""

    def __init__(self):
        self._digest = hashlib.sha256()
        self._count = 0

    def observe(self, actions, rewards, audit_record, step_info):
        if audit_record["step"] != self._count:
            raise ValueError("Missing or repeated timing-trial decision")
        # The audit is complete at this point. Only its wall clock is excluded.
        audit = {k: v for k, v in audit_record.items() if k != "check_seconds"}
        obj = [actions, rewards, audit, (step_info or {}).get("entity_action_execution")]
        data = json.dumps(
            obj, sort_keys=True, default=_numeric, allow_nan=False, separators=(",", ":")
        ).encode()
        self._digest.update(struct.pack("!Q", len(data)))
        self._digest.update(data)
        self._count += 1

    def metrics(self):
        # 16-bit chunks survive even a float32 metrics pipeline unchanged.
        words = struct.unpack("!16H", self._digest.digest())
        return {
            "Evidence/steps": self._count,
            **{f"Evidence/word_{i:02}": value for i, value in enumerate(words)},
        }
