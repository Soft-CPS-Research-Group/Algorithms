"""Known consumer limitations; importing this inventory needs no numerical stack.

Absence from this set is not certification: every export must pass execution.
"""

SPECIALISED_ADAPTERS = frozenset(
    {
        "BCAgent",
        "IQLAgent",
        "TIMARL",
        "ConstructorPriceRule",
        "ThesisLocalRBC",
        "ThesisCommunityRBC",
        "LocalMPC",
        "MILP",
        "ThesisMAPPO",
        "MAT",
        "ThesisMADDPG",
        "ThesisMATD3",
        "PaddedMAPPO",
        "MAPPOLagrangian",
        "GNNDT",
        "GNNDTCollect",
        "PASPO",
        "PASPOPrepare",
        "CCLevel2Capacity",
        "CCLevel1",
        "CCLevel2",
        "CommunityCoordinator",
        "FixedServiceOracleReplayPolicy",
        "TotalHomeOracleReplayPolicy",
        "TotalOracleReplayPolicy",
    }
)
