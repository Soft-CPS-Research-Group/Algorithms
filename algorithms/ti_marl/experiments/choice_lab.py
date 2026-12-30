"""Opt-in development arms. Research checkpoints are tagged and never deployed."""

import re

from algorithms.runtime.randomness import training_job_seed

PARENTS = {"bcppo": "bc", "bcvalue": "bc", "long": "base", "value2": "critic"}
_RUN_NAME = re.compile(
    r"tm312-lab-(gpu|srv)-(base|curves|critic|bc|reference|bcppo|bcvalue|long|value2)"
    r"-(7220[1-4])(?:-e([345]))?"
)


def install_lab(agent, name):
    match = _RUN_NAME.fullmatch(name)
    if not match:
        raise ValueError("Unknown development arm")
    target, arm, seed, episode = match.groups()
    if target == "srv" and agent.device.type != "cpu":
        raise ValueError("Server experiments require a CPU device")
    checkpoint = agent.config.get("checkpointing") or {}
    if (
        agent.method_variant != "V5-Choice-Critic"
        or not agent.thesis_method
        or agent.learner.actor is not agent.actor
        or agent.behavior_cloning is not None
        or training_job_seed(agent.config) != int(seed)
        or bool(checkpoint.get("resume_training")) != bool(episode or arm in PARENTS)
        or (arm == "reference" and not episode)
        or (episode and agent.restore_optimizers)
        or (
            arm in PARENTS
            and not episode
            and agent.restore_optimizers != (arm in ("long", "value2"))
        )
    ):
        raise ValueError("Unexpected V5 experiment settings")
    agent.lab = dict(arm=arm, seed=int(seed), run_name=name, version=1)
    if arm in ("critic", "value2", "bcvalue"):
        from .choice_critic import install_choice_critic

        install_choice_critic(agent.critic)
    if arm == "curves":
        from .forecast_branches import install_forecast_branches

        install_forecast_branches(agent.actor)
    if arm == "bc" and not episode:
        from .teacher_pretrain import install_teacher

        install_teacher(agent)
    if arm == "reference":
        from .teacher_reference import install_reference

        install_reference(agent)
    print("TI_MARL_LAB_V1", name, "evaluate" if episode else "train", flush=True)


def check_parent(agent, payload):
    if not hasattr(agent, "lab"):
        raise ValueError("A research checkpoint requires its matching experiment")
    lab = agent.lab
    match = _RUN_NAME.fullmatch(lab["run_name"])
    if not match or match[2] != lab["arm"] or int(match[3]) != lab["seed"]:
        raise ValueError("Unexpected V5 experiment identity")
    target, arm, seed, evaluating = match.groups()
    parent = ("base" if arm == "reference" else arm) if evaluating else PARENTS.get(arm)
    expected = dict(
        arm=parent, seed=int(seed), run_name=f"tm312-lab-{target}-{parent}-{seed}", version=1
    )
    if not parent or payload.get("lab") != expected or payload.get("step") != 1631:
        raise ValueError("Unexpected V5 experiment parent")
    if parent == "bc":
        state = payload["learner"]
        proof = state["teacher_pretrain"]
        if (
            proof["episodes"] != [577, 574, 480]
            or not proof["updates"]
            or not proof["labelled_steps"]
            or state["actor_optimizer"]["state"]
            or state["critic_optimizer"]["state"]
            or proof["critic_initial_sha256"] != proof["critic_sha256"]
            or proof["actor_initial_sha256"] == proof["actor_sha256"]
        ):
            raise ValueError("Expected supervised actor and untouched PPO")
