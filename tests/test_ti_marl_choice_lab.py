from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from algorithms.ti_marl.agent import TIMARL
from algorithms.ti_marl.experiments.choice_lab import install_lab
from tests.test_ti_marl_policy_runtime import agent_config


@pytest.fixture(autouse=True)
def cpu_device(monkeypatch):
    monkeypatch.setattr(
        "algorithms.ti_marl.agent._select_torch_device", lambda **_: torch.device("cpu")
    )


def controller(tmp_path, arm, *, evaluate=False, seed=72203, target="gpu", episode=4):
    cfg = agent_config(tmp_path)
    cfg["algorithm"]["hyperparameters"].update(method_variant="V5-Choice-Critic")
    cfg["training"]["seed"] = seed
    name = f"tm312-lab-{target}-{arm}-{seed}" + (f"-e{episode}" if evaluate else "")
    cfg["metadata"] = {"run_name": name}
    if evaluate or arm in ("bcppo", "bcvalue", "value2", "long"):
        cfg["checkpointing"] = dict(
            resume_training=True,
            resume_mode="weights",
            restore_optimizers=not evaluate and arm in ("long", "value2"),
        )
    return TIMARL(cfg)


@pytest.mark.parametrize("arm", ["base", "critic", "bc", "curves"])
@pytest.mark.parametrize("target, seed", [("gpu", 72203), ("srv", 72204)])
def test_arm(tmp_path, arm, target, seed):
    a = controller(tmp_path / "first", arm, target=target, seed=seed)
    if target == "srv":
        assert a.device.type == "cpu"
        assert all(t.device.type == "cpu" for m in (a.actor, a.critic) for t in m.parameters())
    name = f"tm312-lab-{target}-{arm}-{seed}"
    assert a.lab == dict(arm=arm, seed=seed, run_name=name, version=1)
    assert hasattr(a, "teacher_pretrain") == (arm == "bc")
    assert (type(a.critic.memory).__name__ == "_ChoiceMemory") == (arm == "critic")
    assert (type(a.actor.forecasts.projection).__name__ == "_ForecastBranches") == (arm == "curves")
    path = a.save_checkpoint(str(tmp_path / "saved"), 1631)
    assert Path(path).exists()
    assert torch.load(path, map_location="cpu", weights_only=False)["lab"] == a.lab
    frozen = controller(tmp_path / "second", arm, evaluate=True, target=target, seed=seed)
    assert frozen.lab == {**a.lab, "run_name": name + "-e4"}
    assert not hasattr(frozen, "teacher_pretrain")
    if arm == "bc":
        with pytest.raises(ValueError, match="supervised"):
            frozen.load_checkpoint(path)
        return
    frozen.load_checkpoint(path)
    for k, v in frozen.actor.state_dict().items():
        assert torch.equal(v, a.actor.state_dict()[k])
    wrong = controller(tmp_path / "wrong", arm, evaluate=True, target=target, seed=72202)
    with pytest.raises(ValueError, match="parent"):
        wrong.load_checkpoint(path)


@pytest.mark.parametrize("arm", ["bcppo", "bcvalue"])
@pytest.mark.parametrize("target", ["gpu", "srv"])
def test_joint_requires_untouched_ppo(tmp_path, arm, target):
    agent = controller(tmp_path / "next", arm, target=target)
    assert not hasattr(agent, "teacher_pretrain") and not agent.restore_optimizers
    assert (type(agent.critic.memory).__name__ == "_ChoiceMemory") == (arm == "bcvalue")
    wrong = controller(tmp_path / "first", "base", target=target)
    with pytest.raises(ValueError, match="parent"):
        agent.load_checkpoint(wrong.save_checkpoint(str(tmp_path), 1631))
    empty = controller(tmp_path / "empty", "bc", target=target)
    with pytest.raises(ValueError, match="supervised"):
        agent.load_checkpoint(empty.save_checkpoint(str(tmp_path), 1631))


@pytest.mark.parametrize("source, other", [("gpu", "srv"), ("srv", "gpu")])
@pytest.mark.parametrize(
    "parent, arm, episode, seed",
    [
        ("base", "long", None, 72201),
        ("critic", "value2", None, 72202),
        ("base", "reference", 3, 72203),
        ("critic", "critic", 5, 72204),
    ],
)
def test_parent_must_match_target(tmp_path, source, other, parent, arm, episode, seed):
    model = controller(tmp_path / "first", parent, target=source, seed=seed)
    path = model.save_checkpoint(str(tmp_path / "saved"), 1631)
    kwargs = dict(seed=seed, evaluate=episode is not None, episode=episode)
    wrong = controller(tmp_path / "wrong", arm, target=other, **kwargs)
    with pytest.raises(ValueError, match="parent"):
        wrong.load_checkpoint(path)
    matched = controller(tmp_path / "matched", arm, target=source, **kwargs)
    matched.load_checkpoint(path)
    assert matched.checkpoint_training_step == 1631


def test_server_requires_cpu():
    agent = SimpleNamespace(device=torch.device("cuda"))
    with pytest.raises(ValueError, match="CPU"):
        install_lab(agent, "tm312-lab-srv-base-72204")


@pytest.mark.parametrize("name", ["cpu-base-72204", "srv-bc-72205", "srv-base-72204-e2"])
def test_reject_other_experiments(name):
    with pytest.raises(ValueError, match="Unknown development arm"):
        install_lab(SimpleNamespace(), f"tm312-lab-{name}")
