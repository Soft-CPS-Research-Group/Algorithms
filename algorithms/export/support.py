"""Known consumer limitations; importing this inventory needs no numerical stack.

Absence from this set is not certification: every export must pass execution.
"""

ENTITY_LEARNED = frozenset(
    [
        "ThesisMAPPO",
        "MAT",
        "ThesisMADDPG",
        "ThesisMATD3",
        "PaddedMAPPO",
        "MAPPOLagrangian",
        "GNNDT",
        "PASPO",
    ]
)
ENTITY_POLICIES = ENTITY_LEARNED.union(
    ["ConstructorPriceRule", "ThesisLocalRBC", "ThesisCommunityRBC"]
)

COORDINATORS = frozenset(["CCLevel1", "CCLevel2", "CCLevel2Capacity", "CommunityCoordinator"])

SPECIALISED_ADAPTERS = frozenset(
    {
        "TIMARL",
        "LocalMPC",
        "MILP",
        "GNNDTCollect",
        "PASPOPrepare",
        "FixedServiceOracleReplayPolicy",
        "TotalHomeOracleReplayPolicy",
        "TotalOracleReplayPolicy",
    }
)
