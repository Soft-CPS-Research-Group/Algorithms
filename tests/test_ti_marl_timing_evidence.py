"""Timing-trial gates must reject incomplete or different action sequences."""

from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.comparators.interface import ComparatorView
from algorithms.comparators.operating_compiler import ComparatorCompiler
from algorithms.runtime.step_evidence import EpisodeEvidence, audit_view_for
from algorithms.ti_marl.experiments.observation_compiler import RuleCompiler
from tests.ti_marl_fixtures import (
    entity_payload,
    entity_specs,
    stuck_sensor_status,
    write_typed_interfaces,
)


def test_audit_has_independent_indexed_compiler(tmp_path):
    sites = ["Building_3", "Building_1", "Building_2"]
    settings = SimpleNamespace(
        typed_interfaces_dir=write_typed_interfaces(tmp_path / "interfaces", sites),
        simulator_bindings_path=None, reservation_error_kw=0.1, metered_export_reserve=True,
    )
    def get(arm):
        return audit_view_for(
            {"metadata": {"run_name": f"tm312-lab-gpu-{arm}-72203"}},
            ComparatorView, settings,
        ).compiler

    baseline, indexed = get("timing"), get("audit")
    assert type(baseline) is ComparatorCompiler and type(indexed) is RuleCompiler
    assert type(get("reuse")) is ComparatorCompiler
    assert type(get("otheraudit")) is ComparatorCompiler
    for compiler in (baseline, indexed):
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    for step in range(4):
        status = stuck_sensor_status(duration=2, age=step) if step else None
        payload = entity_payload(sites, time_step=step, runtime_status=status)
        left = baseline.compile(payload)
        right = indexed.compile(payload)
        assert left is not right and left == right
        assert left.snapshot_hash == right.snapshot_hash
        assert left.action_groups and left.constraints


def digest(**changes):
    evidence = EpisodeEvidence()
    for i in range(3):
        data = dict(action=0.25, reward=0.5, applied=0.1, correction=0, clock=0.02)
        if i == 1:
            data.update(changes)
        record = {"step": i, "check_seconds": data["clock"], "sites": {"A": data["correction"]}}
        info = {"entity_action_execution": {"entries": [{"applied_value": data["applied"]}]}}
        evidence.observe([[data["action"]]], np.asarray([data["reward"]]), record, info)
        assert "check_seconds" in record
    return evidence.metrics()


def test_evidence_tracks_only_results():
    base = digest()
    assert base["Evidence/steps"] == 3 and len(base) == 17
    assert base == digest(clock=0.1234)
    for field in ("reward", "applied", "correction", "action"):
        assert digest(**{field: 0.25000000000001}) != base
    with pytest.raises(ValueError, match="repeated"):
        EpisodeEvidence().observe([], [], {"step": 2}, {})
