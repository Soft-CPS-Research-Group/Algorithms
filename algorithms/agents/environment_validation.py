"""Agent-owned environment checks called by the common preflight service."""


def validate_transformer_maddpg(stage, wrapper):
    dimensions = list(wrapper.action_dimension)
    if not dimensions or min(dimensions) <= 0 or len(set(dimensions)) != 1:
        raise ValueError("TransformerMADDPG requires uniform, nonzero action dimensions")


def validate_coordinator_members(stage, wrapper):
    # The common ensemble gives each replica exactly one member.
    actual = 1 if stage.get("count", 1) > 1 else len(wrapper.action_dimension)
    configured = stage["hyperparameters"]["num_buildings"]
    if configured != actual:
        raise ValueError(
            f"{stage['algorithm']} configures num_buildings={configured}, "
            f"but receives {actual} members. Set num_buildings for this dataset."
        )


def validate_transformer_layout(stage, wrapper):
    from algorithms.transformer_shared.entity_token_layout import EntityTokenLayoutBuilder
    from utils.entity_tokenizer_schema import load_entity_tokenizer_config

    config = load_entity_tokenizer_config(stage["tokenizer_config_path"])
    builder = EntityTokenLayoutBuilder(config)
    member_names = wrapper._resolve_building_names() or []
    for index, (observations, actions) in enumerate(
        zip(wrapper.observation_names, wrapper.action_names, strict=True)
    ):
        member = member_names[index] if index < len(member_names) else f"building_{index}"
        builder.build(member, observations, actions)


def validate_offline_cohort(stage, wrapper):
    from pathlib import Path

    from algorithms.offline_rl.entity_dataset import (
        member_training_groups,
        select_entity_seed_files,
        validate_collection_contract,
    )

    training = stage["hyperparameters"].get("offline_training")
    if training:
        source = Path(training["dataset_path"]).expanduser()
        simulator = getattr(wrapper, "config", {}).get("simulator", {})
        validate_collection_contract(
            source, training.get("collection_contract"), simulator.get("dataset_path")
        )
        files = select_entity_seed_files(
            source,
            training.get("train_data_seeds"),
            training.get("val_seeds"),
        )
        if training.get("policy_scope") == "member":
            from algorithms.runtime.simulator import _resolve_agent_observation_dimensions

            groups = member_training_groups(files)
            available = {
                (group["building_id"], group["obs_dim"], group["action_dim"]) for group in groups
            }
            live = zip(
                wrapper._resolve_building_names() or (),
                _resolve_agent_observation_dimensions(wrapper, stage["algorithm"]),
                wrapper.action_dimension,
                strict=True,
            )
            missing = {key for key in live if key[2] > 0} - available
            # Members without their own records are served by the named rule.
            if missing and not (stage.get("hyperparameters") or {}).get("fallback_policy"):
                raise ValueError(f"No per-member training data for {sorted(missing)}")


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
    if stage["algorithm"] == "TIMARL" and parameters.get("method_variant", "legacy") != "legacy":
        validate_timarl_physical_layout(wrapper.env, wrapper.action_names)
    elif stage["algorithm"] not in {"PaddedMAPPO", "MAPPOLagrangian"}:
        return
    specs = wrapper.env.entity_specs["tables"]["building"]
    required_sites = set(specs["ids"])
    schema = getattr(wrapper.env, "schema", {})
    if isinstance(schema, dict):
        for event in schema.get("topology_events", ()):
            if event.get("operation") == "add_member" and event.get("target_member_id"):
                required_sites.add(event["target_member_id"])
    missing = required_sites - compiler.interface_registry.interfaces.keys()
    if missing:
        raise ValueError(f"Community members without typed interfaces: {sorted(missing)}")
    reference = parameters.get("reference_sites")
    if reference is not None and len(specs["ids"]) != reference:
        raise ValueError("reference_sites must match the initial active population")


def validate_timarl_physical_layout(env, action_names):
    from algorithms.ti_marl.runtime.codec import validate_reservation_action_slots

    validate_reservation_action_slots(action_names)
    for building in getattr(env, "buildings", ()):
        for charger in getattr(building, "electric_vehicle_chargers", ()) or ():
            for name, rating in (
                ("charge_efficiency_curve", "max_charging_power"),
                ("discharge_efficiency_curve", "max_discharging_power"),
            ):
                curve = getattr(charger, name, None)
                if (
                    curve is not None
                    and getattr(charger, rating, 0) > 0
                    and len(set(map(float, curve[1]))) != 1
                ):
                    raise ValueError(
                        f"{building.name}/{charger.charger_id}: TIMARL reservation requires "
                        f"a constant {name} or an explicitly modelled efficiency envelope"
                    )


def validate_chapter7(stage, wrapper):
    from pathlib import Path

    hp = stage["hyperparameters"]
    if wrapper.env.seconds_per_time_step != 900:
        raise ValueError("Chapter 7 comparisons require 15-minute physical intervals")
    if "typed_interfaces_dir" in hp:
        validate_timarl(stage, wrapper)
    if stage["algorithm"] == "LocalMPC":
        from algorithms.comparators.mpc_data import ForecastBoundary
        from algorithms.configuration.comparators import LocalMPCSettings

        ForecastBoundary.from_job(wrapper.config["simulator"], LocalMPCSettings.model_validate(hp))
    sources = ["issued_forecasts_path", "mpc_window_inputs_path"]
    if hp.get("phase") == "fit":
        sources.extend(("archive_path", "validation_archive_path"))
    if hp.get("phase") == "train":
        sources.append("samples_path")
    for key in sources:
        path = hp.get(key)
        community = getattr(wrapper, "community_episode", None)
        if key == "issued_forecasts_path" and community is not None:
            path = community.metadata["issued_forecasts_path"]
        if path is not None and not Path(path).is_file():
            raise ValueError(f"{stage['algorithm']} needs an input file at {key}={path!r}")
