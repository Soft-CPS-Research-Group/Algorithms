"""Use the public V5 option without a campaign name or a measurement clock."""

import os
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from algorithms.comparators.interface import ComparatorView
from algorithms.configuration.project import validate_config
from algorithms.runtime import action_audit
from algorithms.runtime.randomness import capture_rng, seeded
from algorithms.runtime.step_evidence import EpisodeEvidence, audit_view_for
from algorithms.ti_marl.agent import TIMARL
from tests.test_ti_marl_audit_preparation import _observer, _prepare, _ratings, _settings
from tests.test_ti_marl_community_episodes import _recipe
from tests.test_ti_marl_integrated_profile import _bits, _feedback, _model


def test_optimized_execution_resolved_config():
    template = Path("configs/templates/rl/ti_marl_chapter7_reference.yaml")
    raw = yaml.safe_load(template.read_text())
    original = validate_config(raw).to_dict()
    hyper = raw["pipeline"][0]["hyperparameters"]
    assert "optimized_execution" not in original["pipeline"][0]["hyperparameters"]
    hyper["optimized_execution"] = False
    assert validate_config(raw).to_dict() == original
    hyper["optimized_execution"] = True
    with pytest.raises(ValueError, match="optimized_execution"):
        validate_config(raw)
    hyper["hierarchy"] = {"signal": "learned_per_site"}
    raw["simulator"]["entity_encoding"]["batch_transfer"] = True
    resolved = validate_config(raw).to_dict()
    assert resolved["pipeline"][0]["hyperparameters"]["optimized_execution"]
    assert resolved["simulator"]["entity_encoding"]["batch_transfer"]
    assert "action_audit_scope" not in resolved["tracking"]
    raw["training"]["steps_between_training_updates"] = 2
    with pytest.raises(ValueError, match="update every step"):
        validate_config(raw)
    raw["training"]["steps_between_training_updates"] = 1
    raw["metadata"]["run_name"] = "tm312-lab-gpu-integratedref-72203"
    with pytest.raises(ValueError, match="timing trial"):
        validate_config(raw)


def _exercise(tmp_path, fast):
    interfaces = tmp_path / "interfaces"
    path = tmp_path / ("fast" if fast else "reference")
    ctrl, _ = _observer(path, "unused", ["Site_B", "Site_D"], interfaces)
    ctrl.config["metadata"] = {"run_name": "ordinary"}
    model = ctrl.model = _model(path, interfaces, ctrl, 32, 1, optimized_execution=fast, seed=17)
    view = audit_view_for(ctrl.config, ComparatorView, _settings(interfaces), model)
    audit = action_audit.RequestedActionAudit(ctrl, view, 0, False, folder=path)
    assert audit.scope == "full" and not audit.shared_observation
    assert model.compiler is not view.compiler
    assert not hasattr(view, "audit_timer")
    assert getattr(model.learner, "phase_timer", None) is None
    assert model.learner.actor_fit_cuda == model.learner.critic_cuda == fast
    assert model.learner.critic_group_cuda == fast
    assert model.actor.assemble_actions == fast
    assert model.actor.direct_mode_proofs == fast
    assert model.actor.calendar_checks == model.learner.typed_prefixes == fast
    assert model.actor.bounded_inference == fast
    evidence = EpisodeEvidence()
    _prepare(ctrl, 0)
    for i in range(2):
        frame = ctrl._entity_current_payload
        model.set_entity_observation_context(observation_payload=frame, info={})
        actions = ctrl._last_proposed_actions = model.predict([], deterministic=False)
        if fast:
            assert model._pending["audit_witnesses"]
        record = audit.before(ctrl, actions, i)
        assert not model._pending.get("audit_witnesses")
        assert all(s["checked_continuation"] == "admissible" for s in record["sites"].values())
        assert model.forecasts is not view.forecasts
        info = _feedback(ctrl.env, actions, record, i)
        audit.after(record, info)
        _prepare(ctrl, i + 1)
        rewards = [-row["settled_cost_eur"] for row in info["thesis_market_settlement"].values()]
        model.set_entity_transition_context(
            observation_payload=frame,
            next_observation_payload=ctrl._entity_current_payload,
            info=info,
        )
        model.update(
            [],
            actions,
            rewards,
            [],
            False,
            i == 1,
            update_target_step=False,
            global_learning_step=i + 1,
            update_step=True,
            initial_exploration_done=True,
        )
        evidence.observe(actions, rewards, record, info)
    model.on_episode_end(episode=0, training=True)
    result = {
        "audit": _bits(evidence.metrics()),
        "learner": _bits(model.learner.state_dict()),
        "rng": _bits(capture_rng()),
        "manager_rng": _bits(model.manager.rng.bit_generator.state),
    }
    assert model.learner.actor_optimizer.state and model.learner.critic_optimizer.state
    file = model.save_checkpoint(path, 2)
    payload = torch.load(file, map_location="cpu", weights_only=False)
    assert "lab" not in payload and "lab_runtime" not in payload
    config = deepcopy(model.config)
    config["algorithm"]["hyperparameters"]["optimized_execution"] = not fast
    restored = TIMARL(config)
    restored.load_checkpoint(file)
    assert _bits(restored.actor.state_dict()) == _bits(model.actor.state_dict())
    assert _bits(restored.critic.state_dict()) == _bits(model.critic.state_dict())
    assert _bits(restored.learner.state_dict()) == _bits(model.learner.state_dict())
    if fast:
        config["algorithm"]["hyperparameters"]["optimized_execution"] = True
        config["job"]["profile"] = "evaluate"
        evaluator = TIMARL(config)
        evaluator.load_checkpoint(file)
        assert not evaluator._optimized_execution and not evaluator._integrated_fast
    return result | {f"checkpoint_{key}": _bits(payload[key]) for key in ("actor", "critic", "rng")}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ordinary_v5_parity_and_checkpoint_interchange(tmp_path, device):
    if device == "cuda" and (
        not torch.cuda.is_available()
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":16:8", ":4096:8"}
    ):
        pytest.skip("Strict CUDA workspace required")
    _recipe(tmp_path)
    # Saving even a CPU checkpoint captures all available CUDA generators.
    # Initialize them before both runs so the first capture also includes them.
    if torch.cuda.is_available():
        torch.cuda.init()
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with (
            patch.object(action_audit, "_service_limits_at", _ratings),
            patch(
                "algorithms.ti_marl.agent._select_torch_device", return_value=torch.device(device)
            ),
        ):
            with seeded(17):
                reference = _exercise(tmp_path, False)
            with seeded(17):
                optimized = _exercise(tmp_path, True)
            for key, value in reference.items():
                assert value == optimized[key], key
    finally:
        torch.set_deterministic_debug_mode(previous)
