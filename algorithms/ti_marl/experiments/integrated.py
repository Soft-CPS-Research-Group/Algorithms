"""Local V5 execution options and matched timing experiments."""

import re

from algorithms.runtime.randomness import training_job_seed

SOLVER_ARMS = ("solvercuda", "typedcuda")
ASSEMBLY_ARMS = ("assemblycuda", *SOLVER_ARMS)
GROUP_ARMS = ("groupcuda", *ASSEMBLY_ARMS)
ACTOR_FIT_ARMS = ("actorfitcuda", *GROUP_ARMS)
PREFIX_ARMS = ("prefixcuda", *ACTOR_FIT_ARMS)
CRITIC_ARMS = ("criticcuda", *PREFIX_ARMS)
ACTION_ARMS = ("actioncuda", *CRITIC_ARMS)
REGISTRY_ARMS = ("registrycuda", *ACTION_ARMS)
ROLLOUT_ARMS = ("rolloutcuda", *REGISTRY_ARMS)
PROOF_ARMS = ("auditproof", *ROLLOUT_ARMS)
ACTOR_ARMS = ("actorcuda", *PROOF_ARMS)
FAST_ARMS = ("integrated", *ACTOR_ARMS)
_NAME = re.compile(r"tm312-lab-gpu-(integratedref|" + "|".join(FAST_ARMS) + r")-(7220[34])")


def optimized_training(config, hyper):
    """Keep normal jobs independent of the lab seed, timers and checkpoint format."""
    if not hyper.get("optimized_execution") or (config.get("job") or {}).get("profile") != "train":
        return False
    if (config.get("algorithm") or {}).get("frozen") or any(
        stage.get("frozen") for stage in config.get("pipeline") or ()
    ):
        return False
    from algorithms.configuration.agents import TIMARLHyperparameters

    # Direct users of the controller can bypass ProjectConfig.
    settings = TIMARLHyperparameters.model_validate(hyper)
    if ((config.get("metadata") or {}).get("run_name") or "").startswith("tm312-lab-gpu-"):
        raise ValueError("optimized_execution cannot override a timing trial")
    if (config.get("training") or {}).get("steps_between_training_updates", 1) != 1:
        raise ValueError("optimized_execution requires an update every step")
    return settings.optimized_execution


def training_arm(config, hyper):
    name = (config.get("metadata") or {}).get("run_name") or ""
    trial = _NAME.fullmatch(name)
    if not trial:
        return None
    hierarchy = hyper.get("hierarchy") or {}
    if (
        hyper.get("method_variant") != "V5-Choice-Critic"
        or hierarchy.get("training_phase") != "local"
        or hierarchy.get("signal") != "learned_per_site"
        or (config.get("training") or {}).get("steps_between_training_updates", 1) != 1
        or training_job_seed(config) != int(trial[2])
        or (config.get("job") or {}).get("profile") != "train"
    ):
        raise ValueError("Unexpected configuration for the integrated V5 timing pair")
    return trial[1]


def configure(model):
    from algorithms.ti_marl.learning.prefix_ppo import PrefixPPO
    from algorithms.ti_marl.policy.joint import JointActor, PrefixCritic, PrefixMemory

    if (
        model.actor_readout != "standard"
        or model.critic_kind != "set"
        or model.backbone_name != "mappo"
        or type(model.learner) is not PrefixPPO
        or type(model.actor) is not JointActor
        or type(model.critic) is not PrefixCritic
        or type(model.actor.memory) is not PrefixMemory
        or type(model.critic.memory) is not PrefixMemory
        or model.actor.fixed_allocation_modes is not None
        or model.actor.charger_only
    ):
        raise ValueError("Unexpected architecture for integrated V5 timing")
    fast = model._integrated_arm in FAST_ARMS
    actor_cuda = model._integrated_arm in ACTOR_ARMS
    model.learner.rollout_cuda = model._integrated_arm in ROLLOUT_ARMS
    if fast:
        model.compiler.reuse_declarations = model._integrated_arm in REGISTRY_ARMS
        model.compiler.gather_readings = model._integrated_arm in ASSEMBLY_ARMS
    model.actor.action_cuda = model.learner.action_cuda = model._integrated_arm in ACTION_ARMS
    model.learner.critic_cuda = model._integrated_arm in CRITIC_ARMS
    model.actor.prefix_cuda = model.learner.prefix_cuda = model._integrated_arm in PREFIX_ARMS
    model.learner.actor_fit_cuda = model._integrated_arm in ACTOR_FIT_ARMS
    model.learner.critic_group_cuda = model._integrated_arm in GROUP_ARMS
    model.actor.assemble_actions = model._integrated_arm in ASSEMBLY_ARMS
    model.actor.direct_mode_proofs = model._integrated_arm in SOLVER_ARMS
    model.actor.calendar_checks = model.learner.typed_prefixes = model._integrated_arm == "typedcuda"
    model.actor.bounded_inference = model._integrated_arm == "typedcuda"
    model.actor.pack_action_draws = actor_cuda
    model.learner.actor_read_graphs = actor_cuda
    model.aligned_forecast_grid = fast
    model.actor.encoder.batch_scalar_features = fast
    model.critic.encoder.batch_scalar_features = fast
    model.actor.skip_unused_replay_prefixes = fast
    model.actor.reuse_action_density = fast
    model.actor.batch_replay_validation = fast
    model.actor.reuse_verification_inputs = fast
    model.learner.critic_sequence_graphs = fast
    model.learner.pack_critic_inputs = fast
    model.learner.pack_actor_inputs = fast
    model.learner.reuse_replay_inputs = fast
    model.learner.vector_actor_loss = fast
    model.learner.defer_reports = fast


def check_identity(model, arm):
    from algorithms.comparators.operating_compiler import ComparatorCompiler
    from algorithms.ti_marl.experiments.observation_fields import DirectFieldCompiler

    fast = arm in FAST_ARMS
    actor_cuda = arm in ACTOR_ARMS
    if (
        arm != model._integrated_arm
        or model.learner.rollout_cuda != (arm in ROLLOUT_ARMS)
        or getattr(model.compiler, "reuse_declarations", False) != (arm in REGISTRY_ARMS)
        or model.learner.action_cuda != (arm in ACTION_ARMS)
        or model.actor.action_cuda != (arm in ACTION_ARMS)
        or model.learner.critic_cuda != (arm in CRITIC_ARMS)
        or model.learner.prefix_cuda != (arm in PREFIX_ARMS)
        or model.actor.prefix_cuda != (arm in PREFIX_ARMS)
        or model.learner.actor_fit_cuda != (arm in ACTOR_FIT_ARMS)
        or model.learner.critic_group_cuda != (arm in GROUP_ARMS)
        or model.actor.assemble_actions != (arm in ASSEMBLY_ARMS)
        or model.actor.direct_mode_proofs != (arm in SOLVER_ARMS)
        or model.actor.calendar_checks != (arm == "typedcuda")
        or model.actor.bounded_inference != (arm == "typedcuda")
        or model.learner.typed_prefixes != (arm == "typedcuda")
        or getattr(model.compiler, "gather_readings", False) != (arm in ASSEMBLY_ARMS)
        or model.actor.pack_action_draws != actor_cuda
        or model.learner.actor_read_graphs != actor_cuda
        or type(model.compiler) is not (DirectFieldCompiler if fast else ComparatorCompiler)
        or any(
            flag != fast
            for flag in (
                model.aligned_forecast_grid,
                model.actor.encoder.batch_scalar_features,
                model.critic.encoder.batch_scalar_features,
                model.actor.reuse_action_density,
                model.actor.batch_replay_validation,
                model.actor.reuse_verification_inputs,
                model.learner.critic_sequence_graphs,
                model.learner.pack_critic_inputs,
                model.learner.pack_actor_inputs,
                model.learner.reuse_replay_inputs,
                model.learner.vector_actor_loss,
                model.learner.defer_reports,
            )
        )
    ):
        raise ValueError("Unexpected integrated timing identity")
