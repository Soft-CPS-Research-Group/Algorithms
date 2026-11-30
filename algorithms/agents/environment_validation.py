"""Agent-owned environment checks called by the common preflight service."""


def validate_transformer_maddpg(stage, wrapper):
    dimensions = list(wrapper.action_dimension)
    if not dimensions or min(dimensions) <= 0 or len(set(dimensions)) != 1:
        raise ValueError("TransformerMADDPG requires uniform, nonzero action dimensions")


def validate_timarl(stage, wrapper):
    from algorithms.ti_marl.compiler.compiler import TypedInterfaceCompiler

    parameters = stage["hyperparameters"]
    compiler = TypedInterfaceCompiler(
        contract_version=parameters.get("contract_version", "ti_marl_v1"),
        typed_interfaces_dir=parameters["typed_interfaces_dir"],
        simulator_bindings_path=parameters.get("simulator_bindings_path"),
    )
    compiler.adapter.attach_entity_specs(
        wrapper.env.entity_specs,
        seconds_per_time_step=wrapper.env.seconds_per_time_step,
    )


def validate_chapter7(stage, wrapper):
    from pathlib import Path

    hp = stage["hyperparameters"]
    if wrapper.env.seconds_per_time_step != 900:
        raise ValueError("Chapter 7 comparisons require 15-minute physical intervals")
    if "typed_interfaces_dir" in hp:
        validate_timarl(stage, wrapper)
    sources = ["issued_forecasts_path"]
    if hp.get("phase") == "fit":
        sources.extend(("archive_path", "validation_archive_path"))
    if hp.get("phase") == "train":
        sources.append("samples_path")
    for key in sources:
        path = hp.get(key)
        if path is not None and not Path(path).is_file():
            raise ValueError(f"{stage['algorithm']} needs an input file at {key}={path!r}")
