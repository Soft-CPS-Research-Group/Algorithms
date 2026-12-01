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

OFFLINE_METHODS = frozenset(
    {
        "MILP",
        "FixedServiceOracleReplayPolicy",
        "TotalHomeOracleReplayPolicy",
        "TotalOracleReplayPolicy",
    }
)
PREPARATION_METHODS = {"GNNDTCollect": "GNNDT", "PASPOPrepare": "PASPO"}
SPECIALISED_ADAPTERS = OFFLINE_METHODS.union(PREPARATION_METHODS, {"TIMARL", "LocalMPC"})


def inference_delivery(spec):
    """Describe the configured serving route. The finished job establishes numerical parity."""
    name, cap = spec.name, spec.capabilities
    if name in PREPARATION_METHODS:
        return {"role": "training_data", "controller": PREPARATION_METHODS[name]}
    if name in OFFLINE_METHODS:
        return {"role": "historical_reference", "site_formats": ["recorded_decisions"]}
    if name == "TIMARL":
        return {
            "role": "typed_actor",
            "variant": "V5-Choice-Critic",
            "site_contract": "algorithms.typed_site.v1",
            "scope": "standalone_full_equipment",
        }
    if name == "LocalMPC":
        return {
            "role": "forecast_dependent",
            "demand_and_solar": {
                "issued": "algorithms_entity_policy",
                "perfect": "recorded_decisions",
            },
        }
    if name in ENTITY_POLICIES:
        return {"role": "controller", "site_formats": ["algorithms_entity_policy"]}
    if name in COORDINATORS or cap.output_signal == "price":
        return {
            "role": "controller_or_signal" if name == "CommunityCoordinator" else "pipeline_signal",
            "site_formats": ["algorithms_bundle"],
        }
    if name in {"BCAgent", "IQLAgent"}:
        return {"role": "controller", "site_formats": ["onnx", "algorithms_bundle"]}
    if (
        name == "TransformerMADDPG"
        or cap.learning == "none"
        or "algorithms_policy" in cap.export_formats
    ):
        return {"role": "controller", "site_formats": ["algorithms_bundle"]}
    if "onnx" in cap.export_formats:
        return {"role": "controller", "site_formats": ["onnx", "algorithms_bundle"]}
    raise ValueError(f"No inference delivery declared for {name}")
