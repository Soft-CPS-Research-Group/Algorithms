# Agent catalogue

Declarations and capabilities live in `algorithms/catalogue.py`; inspect them with
`algorithms-job --list-agents` without loading model dependencies.
The registered names returned by `algorithms.registry.supported_algorithms()` include `Smart`, the public name of the
audited `RBCSmartLocalPolicy` implementation. A registered name
means it can enter the common job builder; deployment readiness and model quality
are separate properties.

| Family | Registered names | Usage |
|---|---|---|
| Actor–critic | `MADDPG`, `MATD3`, `MASAC`, `PPO`, `TD3`, `IPPO`, `MAPPO`, `HAPPO` | HAPPO updates actors sequentially using the preceding actors' probability ratios. TD3 and MATD3 count completed critic updates for the actor delay. Retrain these recipes for comparisons using the corrected update rules. |
| Shared entity Transformers | `AgentTransformerPPO`, `AgentTransformerMATD3` | Current main implementations retained, including dynamic topology and BC paths. |
| Typed multi-agent | `TIMARL` | Existing main implementation retained; research export. |
| Hierarchical coordination | `BuildingAgent`, `CommunityCoordinator`, `CCLevel1`, `CCLevel2`, `CausalPriceSignal`, `FixedPriceSignal` | Existing implementations retained. |
| Baselines and signal policies | `RandomPolicy`, `NormalPolicy`, `NormalTargetPolicy`, `NormalNoBatteryPolicy`, `RBCBasicPolicy`, `Smart`, `RBCCommunityPolicy`, `RBCSmartPolicy`, `RBCSmartLocalPolicy`, `SignalAwareRBC`, `SignalAwareRBCSmartLocal` | `NormalTargetPolicy` is the primary BAU; `NormalPolicy` is the BAU 100% variant. `Smart` is the public local baseline; the older names remain compatible. Basic uses current-price/service scheduling and reactive battery self-consumption; Community defaults to a 15 kW battery-support trigger. |
| Community optimization | `MILP` | Reoptimizes each step with measured state and at most 24 h of perfect forecasts. Static entity, one controller, evaluation only; research bundle requiring the live solver. The default physical profile rejects unsupported nonlinear devices. See the [oracle guide](oracles/total_energy_milp.md). |
| Oracle replays | `FixedServiceOracleReplayPolicy`, `TotalHomeOracleReplayPolicy`, `TotalOracleReplayPolicy` | Use `TotalOracleReplayPolicy` with the complete individual/community model for new Core30 references. Fixed-service and total-home implementations remain diagnostic/historical. See the [weekly oracle procedure](oracles/total_energy_milp.md). |
| Historical Transformer | `TransformerMADDPG` | Recovered experimental joint actor. Static topology, uniform nonzero action dimensions. Joint ONNX includes learned tokenizer and actor; deterministic parity checked. Complete research checkpoint retained. |
| Offline policies | `BCAgent`, `IQLAgent`, `BCEntityAgent`, `IQLEntityAgent`, `CQLEntityAgent` | Common offline fitting, evaluation and export. Entity policies can rebind compatible named layouts. |
| Capacity coordinator | `CCLevel2Capacity` | Recovered distinct capacity-aware teacher/network. Does not replace current CCLevel2. Research checkpoint. |
| Recovered signal workers | `SignalAwareRBCCommunity`, `SignalDirectedRBC` | Community price multiplier / directional stationary-battery worker. Common hierarchy; requires manager context for serving. |

`BCAgent` and flat `IQLAgent` retain the historical Building_5 experiment: the
learned policy controls that building and OfflineRBC controls companions. They
expect its original 35-feature/two-action schema. Entity BC, IQL and CQL-var select a trained policy by its named layout. With
`policy_scope=member`, they also require the original building ID.

The [master’s research recipes](../configs/templates/research/README.md) map the three dissertations to runnable configurations. Historical smoke and evaluation recipes live in `configs/templates/experimental/`. The three `*_smoke.yaml`
recipes execute short jobs on the bundled dataset. The offline evaluation recipes
require a trained `model_dir`; see [offline usage](offline_rl/README.md) to train
inside the same job instead.

`EVDataCollectionRBC` and `DistrictDataCollectionRBC` are preserved collection
utilities and are not advertised as ordinary model-training jobs. `SingleAgentRL`
is a schema placeholder and remains rejected. Old GNN/Transformer skeletons and
superseded prototypes are not counted as additional implemented agents.

Origins, validation scope and pending work: [first consolidation](consolidation/README.md).

## Export support

The catalogue uses common finalization, KPI and bundle contracts. The [Chapter 7 recipes](../configs/templates/comparators/README.md) describe the research comparators, preparation jobs and simulator requirements. The original [v2 export matrix](inference_bundle.md#delivery-formats) separates 14 neural names with verified ONNX, 13 rules/signal names with executable JSON, and 10 names requiring specialised research adapters. `NormalTargetPolicy` adds immediate charging with a strict user-requested SOC ceiling. The additional public `Smart` name uses the same executable JSON implementation as `RBCSmartLocalPolicy`. `MILP` adds a research-only receding-horizon controller, not an executable JSON serving policy. Counts describe registered names, not distinct algorithms or model quality. Hierarchical leaves are consumed as part of their declared graph.

`bundle.require_deployable: true` rejects known specialised families during configuration validation and requires actual final-evaluation parity for the others. Ordinary exports retain research artifacts and explicit limitations.

The [BAU/RBC behavior contract](baseline_comparison_core30.md) defines user-target BAU as the primary reference and full-charge BAU as a variant, retires `RuleBasedPolicy`, and preserves the historical `RBCSmartPolicy` teacher for compatibility. The public `Smart` reference is strictly local.
