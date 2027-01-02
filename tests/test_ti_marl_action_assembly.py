"""V5 collection equivalence, bounded inference resources and independent evidence."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import current_thread
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from algorithms.ti_marl.experiments.audit_preparation import (
    AssemblyAuditCompiler,
    RegistryAuditCompiler,
)
from algorithms.ti_marl.experiments.decision_graphs import DecisionGraphs, _InferenceQueue
from algorithms.ti_marl.runtime.site_dispatch import dispatch_sites
from tests import test_ti_marl_actor_inputs
from tests.test_ti_marl_decision_graphs import _inputs
from tests.test_ti_marl_forty_ppo import profile_many
from tests.test_ti_marl_integrated_profile import _bits
from tests.test_ti_marl_neural_replay import _model
from tests.ti_marl_fixtures import entity_payload, entity_specs, write_typed_interfaces

device = test_ti_marl_actor_inputs.device


def test_inference_runs_on_owner_preserving_site_order_and_failures():
    owner = current_thread()

    def decide(site):
        assert current_thread() is not owner
        assert calls.call(current_thread) is owner
        return calls.call(str.upper, site)

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = _InferenceQueue()
        assert dispatch_sites(("b", "a"), decide, pool=pool, serve=calls.serve) == ["B", "A"]
        assert not calls.waiting
        with pytest.raises(ValueError, match="bad"):
            dispatch_sites(("bad", "2"), lambda s: calls.call(int, s), pool=pool, serve=calls.serve)
        assert not calls.waiting


def test_interrupted_inference_releases_waiting_worker():
    class Interrupted(BaseException):
        pass

    def fail():
        raise Interrupted()

    calls = _InferenceQueue()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(calls.call, fail)
        try:
            with pytest.raises(Interrupted):
                calls.serve([job])
        finally:
            calls.close()
        with pytest.raises(CancelledError):
            job.result(timeout=2)
        assert not calls.waiting


@pytest.mark.parametrize("seed", [72203, 72204])
def test_assembly_checkpoint_identity(tmp_path, seed):
    name = f"tm312-lab-gpu-assemblycuda-{seed}"
    ref = _model(tmp_path / "ref", name.replace("assemblycuda", "groupcuda"), seed)
    assert ref.learner.critic_group_cuda and not ref.actor.assemble_actions
    model = _model(tmp_path / "run", name, seed)
    assert model.actor.assemble_actions and model.compiler.gather_readings
    assert model.learner.critic_group_cuda
    before = model.compiler
    directory = write_typed_interfaces(tmp_path / "next", ["Building_2"])
    paths = dict(typed_interfaces_dir=directory, simulator_bindings_path=None)
    model.compiler = before.for_community({"community_episode": {"interface_paths": paths}})
    assert model.compiler is not before and model.compiler.adapter.plan is None
    assert model.compiler.reuse_declarations and model.compiler.gather_readings
    saved = model.save_checkpoint(tmp_path, 1631)
    payload = torch.load(saved, weights_only=False, map_location="cpu")
    assert payload["lab"] == dict(arm="assemblycuda", run_name=name, seed=seed, version=1)
    model.actor.assemble_actions = False
    with pytest.raises(ValueError, match="identity"):
        model.save_checkpoint(tmp_path, 1631)
    with pytest.raises(ValueError, match="integrated"):
        _model(tmp_path, name, 1)


def test_auditor_rechecks_local_failures_and_global_events(tmp_path):
    sites = ["Building_3", "Building_1", "Building_2"]
    directory = write_typed_interfaces(tmp_path / "interfaces", sites)
    ref, trial = [
        cls(contract_version="ti_marl_v1", typed_interfaces_dir=directory)
        for cls in (RegistryAuditCompiler, AssemblyAuditCompiler)
    ]
    for compiler in (ref, trial):
        compiler.attach_entity_specs(entity_specs(sites), seconds_per_time_step=900)
    first = None
    for i in range(7):
        frame = entity_payload(sites, time_step=i)
        frame["tables"]["building"][1, 0] = -0.0 if i == 1 else 0.0
        frame["tables"]["storage"][0, 0] = 0.25 + 0.05 * i
        status = frame["meta"]["runtime_status"]
        if i == 2:
            status["actuator_channels"] = [
                dict(
                    event_id="storage-dropout",
                    target_type="storage",
                    target_id="Building_1/electrical_storage",
                    target_feature="electrical_storage",
                    availability="UNAVAILABLE",
                    quality="INVALID",
                    fault_mode="dropout",
                )
            ]
        if i == 4:
            status["asset_availability"] = [
                dict(
                    event_id="outage",
                    target_type="district",
                    target_id="*",
                    target_feature="both",
                    availability="UNAVAILABLE",
                    quality="INVALID",
                    fault_mode="grid_outage",
                )
            ]
        expected, actual = ref.compile(frame), trial.compile(frame)
        assert _bits(actual) == _bits(expected)
        assert actual.snapshot_hash == expected.snapshot_hash
        assert _bits(trial.checkpoint_state()) == _bits(ref.checkpoint_state())
        if i == 0:
            first = actual, _bits(actual)
        if i == 1:
            assert trial.adapter.plan.gathered is not None
        if i in (2, 4):
            assert actual.closure_log
    assert _bits(first[0]) == first[1]


@torch.no_grad()
@pytest.mark.parametrize("stage", ["contexts", "worker"])
def test_reused_resources_follow_parameters_and_close_on_failure(tmp_path, device, stage):
    if device != "cuda":
        pytest.skip("CUDA graph ownership")
    actor, _, _, data = _inputs(tmp_path, device)
    actor.assemble_actions = True
    actor.bounded_inference = True
    graphs = actor._decision_graphs = DecisionGraphs(actor)
    frame = SimpleNamespace(agent_ids=("b", "a"))
    contexts = {"b": (data[0], {}), "a": (data[1], {})}
    graphs.prepare()
    pool = graphs.site_pool(2)
    assert graphs.inference is not None
    assert pool is not None and graphs.site_pool(2) is pool
    assert graphs.site_pool(40) is not pool and graphs.capacity == 40
    pool = graphs.site_pool(2)
    assert graphs.inference is not None
    module = actor.connections
    previous = graphs.site_constraints(module)
    assert previous is not None and graphs.site_constraints(module) is previous
    with module.limit_encoder.register_forward_hook(lambda *_: None):
        assert graphs.site_constraints(module) is None
    module.limit_encoder.weight = torch.nn.Parameter(module.limit_encoder.weight.clone())
    current = graphs.site_constraints(module)
    assert current is not None and current is not previous and previous.stream is None
    fault = RuntimeError("interrupted")
    with (
        patch.object(
            actor,
            "_contexts",
            return_value=contexts,
            side_effect=fault if stage == "contexts" else None,
        ),
        patch.object(actor, "_construct_site", side_effect=fault),
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        actor(frame)
    assert actor._decision_graphs is graphs.pool is graphs.constraints is current.stream is None
    assert graphs.inference is None
    with pytest.raises(RuntimeError):
        pool.submit(lambda: None)


@torch.no_grad()
def test_custom_actor_heads_and_partial_gradients_keep_general_path(tmp_path, device):
    if device != "cuda":
        pytest.skip("CUDA graph ownership")
    actor, mode, _, _ = _inputs(tmp_path, device)
    actor.bounded_inference = True
    graphs = DecisionGraphs(actor)
    try:
        graphs.prepare()
        graphs.site_pool(3)
        assert graphs.inference is not None
        with patch.object(actor, "_distribution", wraps=actor._distribution):
            graphs.prepare()
            assert graphs.site_pool(3) is None and graphs.inference is None
        original = actor.mode_heads[mode.group_type]
        actor.mode_heads[mode.group_type] = torch.nn.Sequential(original, torch.nn.Tanh())
        graphs.prepare()
        assert graphs.site_pool(3) is None and graphs.inference is None
        actor.mode_heads[mode.group_type] = original
        actor.memory.token.weight.requires_grad_(False)
        graphs.prepare()
        graphs.site_pool(3)
        assert graphs.inference is None
    finally:
        graphs.close()


def test_collection_and_synthetic_ppo_match_with_variable_site_inputs(device):
    arms = ("groupcuda", "assemblycuda")
    reports = profile_many(
        sites=12,
        frames=4,
        size=5,
        width=32,
        layers=1,
        device=device,
        arms=arms,
        wrapper_arms=arms,
        varied=True,
    )
    assert reports["assemblycuda"]["critic_adam"] == 4
    if device == "cuda":
        assert reports["assemblycuda"]["decision_hits"] > 0
