"""CQL inference agent for the entity-interface environment.

Functionally identical to :class:`algorithms.offline_rl.iql_entity_agent.IQLEntityAgent`
— the inference contract is the same (load a ``GaussianPolicy`` per group,
dispatch by ``obs_dim``, apply the stored standardiser).  The only difference
is that the underlying policies were trained with a CQL conservative penalty.

See :mod:`algorithms.offline_rl.iql_entity_agent` for full documentation.

Configuration
-------------
Same as ``IQLEntityAgent``:

``model_dir`` *(required)*
    Path to the CQL output root written by ``train_cql_entity.py``.

``device`` *(optional, default ``"cpu"``)*

Loading examples
----------------
Via config dict (runner path)::

    agent = CQLEntityAgent(config={
        "algorithm": {
            "hyperparameters": {
                "model_dir": "runs/offline_cql_entity/run-001",
            }
        }
    })

Direct instantiation::

    agent = CQLEntityAgent.from_model_dir(
        Path("runs/offline_cql_entity/run-001"),
        device="cpu",
    )
"""

from algorithms.offline_rl.iql_entity_agent import IQLEntityAgent


class CQLEntityAgent(IQLEntityAgent):
    """CQL-var uses the shared cohort selection, deterministic inference and export."""

    artifact_type = "cql_entity_agent"
