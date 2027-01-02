"""Move immutable V5 observation preparation once, after the last critic call."""

from algorithms.ti_marl.policy.networks import TypedSnapshotEncoder


def transfer_replay_inputs(critic, actor) -> None:
    # Restricted views create temporary snapshots. Their object IDs may be
    # reused even within a single rollout, so they cannot index this cache.
    if (
        actor.fixed_allocation_modes is not None
        or actor.charger_only
        or critic.fixed_allocation
        or critic.charger_only
    ):
        return
    src, dst = critic.encoder, actor.encoder
    if (
        type(src) is not TypedSnapshotEncoder
        or type(dst) is not TypedSnapshotEncoder
        or not src._replay_preparation_cache_enabled
        or not dst._replay_preparation_cache_enabled
        or dst._replay_preparation_cache
        or src.pool_query.device != dst.pool_query.device
        or src.pool_query.dtype != dst.pool_query.dtype
        or src.observation_encoder[0].in_features != dst.observation_encoder[0].in_features
        or src.semantic_index != dst.semantic_index
        or src.unit_index != dst.unit_index
        or src.use_index != dst.use_index
        or src.scope_index != dst.scope_index
        or src.sensor_index != dst.sensor_index
        or src.channel_index != dst.channel_index
    ):
        return
    # PrefixStep keeps each source snapshot alive until both encoders finish.
    # The actor still looks up the exact ordered (snapshot identity, site) list.
    # Only the per-site policy inputs precede both learned encoders. Neither
    # centralised context nor features with a gradient enter this dictionary.
    src._replay_preparation_cache, dst._replay_preparation_cache = (
        dst._replay_preparation_cache,
        src._replay_preparation_cache,
    )
