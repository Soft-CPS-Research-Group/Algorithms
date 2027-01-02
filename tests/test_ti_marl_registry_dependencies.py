"""Reusing the interface declarations must never suppress live safety checks."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from algorithms.comparators.interface import ComparatorView
from algorithms.runtime.step_evidence import audit_view_for
from algorithms.ti_marl.compiler.compiler import TypedInterfaceCompiler
from algorithms.ti_marl.experiments.observation_fields import DirectFieldCompiler
from tests.test_ti_marl_audit_preparation import _settings
from tests.test_ti_marl_policy_runtime import attach_agent
from tests.test_ti_marl_step_cost import controller
from tests.ti_marl_fixtures import entity_payload, with_series, write_typed_interfaces


def test_registry_reuse_keeps_auditor_independent_and_reloads(tmp_path):
    models = [controller(tmp_path / name, name) for name in ("rolloutcuda", "registrycuda")]
    sites = ("Building_1", "Building_2")
    views = []
    for model in models:
        settings = _settings(model.config["algorithm"]["hyperparameters"]["typed_interfaces_dir"])
        audit = audit_view_for(model.config, ComparatorView, settings)
        views.append(audit)
        for owner in (model, audit):
            attach_agent(owner, sites)
            owner.on_episode_start(episode=0, training=True)
    identities = []
    for i in range(4):
        frame = with_series(
            entity_payload(sites, time_step=i, topology_version=i // 2), sites, step=i
        )
        frame["tables"]["building"][0, 0] = np.nan if i == 1 else float(i)
        frame["tables"]["storage"][1, 0] = i / 10
        for owners in (models, views):
            for owner in owners:
                owner.set_entity_observation_context(observation_payload=frame, info={})
            original, candidate = [owner.compiler for owner in owners]
            assert original._declared is None
            assert original._dependencies() == candidate._dependencies()
            assert original.checkpoint_state() == candidate.checkpoint_state()
        a, b = [m._current_snapshot for m in models]
        assert a == b and a.snapshot_hash == b.snapshot_hash
        first, second = models[1].compiler._declared, views[1].compiler._declared
        assert first is not second and first[1] is not second[1]
        identities.append((first, second))
    assert all(a is identities[0][0] and b is identities[0][1] for a, b in identities)
    for compiler in (models[1].compiler, views[1].compiler):
        expected = compiler._dependencies()
        compiler.restore_state(compiler.snapshot_state())
        assert compiler._declared is None and compiler._dependencies() == expected
        compiler.load_checkpoint_state(compiler.checkpoint_state())
        assert compiler._declared is None and compiler._dependencies() == expected
        compiler.reset_runtime_state()
        assert compiler._declared is None and compiler._dependencies() == expected
    compiler = models[1].compiler
    registry = compiler.interface_registry
    old_key, old_rows = compiler._declared
    write_typed_interfaces(registry.directory, ("Building_4",))
    registry.reload_interfaces()
    assert old_key != registry.registry_hash
    assert compiler._dependencies() == TypedInterfaceCompiler._dependencies(compiler)
    assert compiler._dependencies() != old_rows


def profile_dependencies(sites=40, pairs=40):
    with TemporaryDirectory() as folder:
        interfaces = write_typed_interfaces(
            Path(folder) / "interfaces", tuple(f"Building_{i + 1}" for i in range(sites))
        )
        compiler = DirectFieldCompiler(
            contract_version="ti_marl_v1", typed_interfaces_dir=interfaces
        )
        samples = [[], []]
        expected = compiler._dependencies()
        for i in range(-2, pairs):
            for arm in (i % 2, 1 - i % 2):
                compiler.reuse_declarations = bool(arm)
                start = perf_counter_ns()
                rows = compiler._dependencies()
                elapsed = (perf_counter_ns() - start) / 1e6
                assert rows == expected
                if i >= 0:
                    samples[arm].append(elapsed)
        return len(expected), tuple(map(median, samples))
