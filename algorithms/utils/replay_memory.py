"""Dense CPU array sizes for MADDPG's joint float32 replay."""

from __future__ import annotations

DEFAULT_COMMUNITY_FEATURES = (
    "community_net_power",
    "community_import_power",
    "community_export_power",
    "community_pv_power",
    "community_ev_power",
    "community_bess_power",
    "community_headroom",
    "community_export_headroom",
    "ev_departure_pressure",
    "storage_soc_mean",
)


def budget_for_stage(stage, encoded_dims, action_dims, action_names):
    params = stage["exploration"]["params"]
    context = (
        len(params.get("actor_community_context_features") or DEFAULT_COMMUNITY_FEATURES)
        if params.get("actor_community_context_enabled", False)
        else 0
    )
    frames = max(1, int(params.get("actor_frame_stack_steps") or 1))
    dims = [(encoded + context) * frames for encoded in encoded_dims]
    buffer = stage["replay_buffer"]
    event_columns = 0
    if buffer.get("behavior_action_stratified_sampling"):
        from algorithms.agents.maddpg_agent import MADDPG

        event_columns = sum(
            MADDPG._is_ev_action_name(name)
            for names, width in zip(action_names, action_dims)
            for name in names[:width]
        )
    return replay_memory_budget(
        dims,
        action_dims,
        buffer["capacity"],
        0,
        weighted=buffer["class"] == "RewardWeightedMultiAgentReplayBuffer",
        cloning=False,
        event_columns=event_columns,
    )


def replay_memory_budget(
    observation_dims, action_dims, capacity, size, *, weighted, cloning, event_columns=0
):
    # Current and next state, submitted action, current and next behaviour
    # actions, optionally a distinct cloning target, one reward per site and
    # one terminal flag per joint transition. Weighted replay adds one priority.
    actions = sum(action_dims)
    floats = 2 * sum(observation_dims) + (3 + int(cloning)) * actions
    row_bytes = 4 * (floats + len(action_dims) + 1 + int(weighted))
    return {
        "capacity": capacity,
        "transitions": size,
        "bytes_per_transition": row_bytes,
        # Weighted replay rebuilds its boolean event index on load.
        "sampling_index_bytes": event_columns * capacity,
        "full_replay_bytes": (row_bytes + event_columns) * capacity,
        "active_checkpoint_payload_bytes": row_bytes * size,
        "full_replay_bytes_with_cloning_targets": (
            row_bytes + event_columns + (0 if cloning else 4 * actions)
        )
        * capacity,
        "additional_replay_array_bytes_during_save": 0,
    }


def chapter7_replay_memory(capacity, sites, inputs, slots):
    """CPU tensor storage in the joint replay, excluding tensor and Python object headers."""
    # A decision holds float32 inputs, three Boolean mode masks and three pairs
    # of float32 bounds per slot. Contiguous decisions reuse the successor.
    frame_bytes = sites * (inputs * 4 + slots * (3 + 6 * 4))
    # Four float32 action values per slot, one float32 community return and a Boolean terminal.
    transition_bytes = sites * slots * 4 * 4 + 4 + 1
    return {
        "capacity": capacity,
        "sites": sites,
        "input_features_per_site": inputs,
        "action_slots_per_site": slots,
        "full_replay_tensor_bytes_min": capacity * (frame_bytes + transition_bytes)
        + sites * inputs * 4,
        "full_replay_tensor_bytes_max": capacity * (2 * frame_bytes + transition_bytes),
        "active_checkpoint_payload_bytes": 0,  # Chapter 7 checkpoints omit replay.
    }
