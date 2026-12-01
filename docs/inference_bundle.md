# Policy bundle contract v2

Algorithms 0.4 produces `algorithms.bundle.v2` manifests through the common job
finalizer. Every registered family uses the same transaction. Training completion,
successful export and deployment eligibility are distinct fields. An ONNX file
alone does not establish that the whole evaluated policy was exported.

The reference consumer and replay command ship with Algorithms:

```sh
pip install '.[training,export]'  # from an Algorithms 0.4 checkout
algorithms-bundle /path/to/job/bundle
```

This validates paths, inventory hashes, composition and compatibility, loads the
actual models with ONNX Runtime CPU (or the registered JSON policy adapter), and
replays chronological samples captured during deterministic evaluation. Missing
files, changed models, unknown versions, incompatible shapes and differing actions
fail. There is no unknown-policy fallback to zero actions.

## Contents and identity

`artifact_manifest.json` describes:

* `manifest_version: 2` and `contract: algorithms.bundle.v2`;
* `pipeline` and an explicit `algorithm` summary; `execution.nodes` identifies each
  stage/member independently of its local `agent_index`;
* `agent.artifacts`, with unique `artifact_id`, `node_id`, portable `path`, format
  and deployment status;
* ordered raw/encoded observation names, encoders, entity layout, action names and
  bounds in `environment`; units absent from the simulator remain undeclared;
* `evaluation`, named seed streams, input identity, final topology and reward;
* `build`: code commit, package/runtime versions and image digest when supplied;
* `provenance`: immutable workspace/community/dataset/site mapping, retaining
  `mapping_status: unmapped` for laboratory data without platform IDs;
* `files`: SHA-256 for every delivered file, including sidecars and reference data;
* `evidence`: initial configuration, resolved pre-run configuration, input-file
  inventory and final KPI scorecard. Final topology is separate from resolved
  configuration so runtime membership changes do not rewrite its meaning;
* `deployment`: eligibility, consumer contract and reasons for restrictions.

Wheels embed the commit; Docker/Union CI injects `ALGORITHMS_COMMIT`. The launcher
may inject `ALGORITHMS_IMAGE_DIGEST` at execution. An image cannot contain its own
final registry digest: absent injection is recorded as `not_provided_by_launcher`,
never inferred from a mutable image tag.

Loadable paths are relative POSIX files inside the bundle. Absolute paths, parent
traversal, symlinks, unknown files and unsealed dependencies are rejected. Training
input paths in provenance are source references, not files the consumer should
open. Hashes provide integrity relative to a trusted manifest, not authenticity.

JSON is strict. Numeric limits use `{"$number":"+inf"}` or `"-inf"` for unbounded
limits, and `"nan"` for unavailable values where needed. They are not converted to
zero. KPI missing values use `value: null` with a reason. Executable JSON state has
a versioned array/mapping/record codec with a fixed allowlist, not arbitrary
imports, expressions or pickle execution.

## Execution and preprocessing

`algorithms.export.consumer.BundleRuntime` consumes **ordered vectors**, in the
raw/encoded form declared for each node. Application adapters use the manifest's
names and preprocessing metadata to construct those vectors. Mixed pipelines may
supply both raw and encoded observations. Ensemble context vectors are routed to
the corresponding member. `episode_step` is explicit for temporal signal policies.
Chapter 7 controllers also require the entity frame and forecast context described below. Final clipping or rejection of equipment actions follows the exported bounds and policy.

Pipelines run every stage in order and pass its signal onward. Ensembles execute
each member on its observation slice. Joint Transformer graphs consume all
members together. Choosing a file using only `agent_index` is not a v2 composition
executor.

References contain policy emissions and, at the root, submitted actions after
common clipping. `verification.json` records count, tolerances, maximum error,
actual opsets and runtime/provider. Defaults: absolute tolerance `1e-5`, relative
`1e-4`, at most 32 evaluation steps per layout. This is bounded regression evidence,
not proof for every possible observation or hardware. Topology changes restart
references for the exported layout; fixed-layout ONNX files do not promise to
adapt to future membership changes.

## Delivery formats

| Family | Export and consumer status |
|---|---|
| MADDPG, MATD3, MASAC, PPO, TD3, IPPO, MAPPO, HAPPO | ONNX; base policies compared with actual evaluation. PPO/TD3 ensembles use explicit composition. |
| TransformerMADDPG | Joint ONNX including learned CA/SRO/NFC tokenizer and actor, static layout; research checkpoint retained for restoration. |
| AgentTransformerPPO / AgentTransformerMATD3 | ONNX per exported building/layout, tokenizer embedded by existing exporter; base policies verified. |
| BCEntityAgent / IQLEntityAgent / CQLEntityAgent | ONNX including learned mean/std and observation/action permutation; restoration sidecars retained. |
| BuildingAgent | ONNX with learned observation normalization and appended scalar context; tested with a signal manager and two members. |
| RBC, BAU/Normal, random and signal-aware variants | `algorithms_policy` executable JSON state, exact registered implementation and Algorithms version. Old generic rule descriptions are not equivalent executable policies. |
| FixedPriceSignal / CausalPriceSignal | Executable JSON state, including schedules/interval state; verified in whole pipelines. |
| CCLevel1, CCLevel2, CCLevel2Capacity, CommunityCoordinator | Frozen coordinator, normalisation and interval state. A price signal requires a downstream worker in the same pipeline. |
| BCAgent / flat IQLAgent | The trained target building receives an independent ONNX actor with embedded standardisation. The other buildings retain the original OfflineRBC in the composition. |
| ThesisLocalRBC, ThesisCommunityRBC, ConstructorPriceRule | CPU entity policy with the declared inventory, forecast adapter and original decision logic. |
| ThesisMAPPO, MAT, ThesisMADDPG, ThesisMATD3, PaddedMAPPO, MAPPOLagrangian, PASPO, GNNDT | CPU entity policy with its learned weights and original action decoder. MAT retains site order. PASPO retains its fixed modes. GNN-DT requires the previous interval's measured charger execution and reward ledger. |
| LocalMPC with issued forecasts | CPU entity policy with the equipment model and solver. Each frame supplies the issued forecast and any announced programme data. |
| Weekly MILP, perfect-forecast MPC and oracle replay variants | Offline reference covering the completed evaluation. Look up submitted actions by site and absolute source interval. |
| GNNDTCollect / PASPOPrepare | Training data for GNN-DT / PASPO. Use the subsequent fitted controller for inference. |
| TIMARL | Typed actor/deployment payload, interface registry and feasibility metadata retained; requires typed runtime/compiler/projector adapter, research status in this consumer. |

Variants may add external residual teachers, price conditioning, local safety or
other runtime state. Existing exporter guards remain active. Such variants must
export their complete semantics or retain explicit restrictions; the core never
drops dependencies to obtain a passing ONNX. `bundle.require_deployable: true`
fails an unverified/research delivery while recording that training completed.

Rules/schedules use executable JSON, neural policies use ONNX where equivalent,
and specialized research formats retain their requirements. All share manifest,
inventory, provenance and status semantics.

## Version compatibility and inference handoff

The [v1 description](inference_bundle_v1.md) remains for historical bundles.
Legacy structural validation remains available with portable path checks. The
new executable consumer rejects v1: re-export from its checkpoint/model directory
using an evaluation job to obtain references and a v2 manifest. Renaming a version
field cannot manufacture missing preprocessing or evaluation evidence.

Unknown major versions fail. Optional descriptive fields may be added within v2;
execution semantics changes require a new version. JSON policies pin the
Algorithms implementation version because behavior lives in that package.

The shared [fixtures](../contracts/bundle/v2/README.md) are the handoff for
[SOF-100](https://linear.app/softcps/issue/SOF-100) and
[SOF-101](https://linear.app/softcps/issue/SOF-101). The site delivery below adapts a verified export to the managed energAIze Inference service.

## Deliver a policy to one site

In a job, set `outputs.model_artifacts` to `bundle` or `both` and configure the site under `bundle`. The job writes the sealed research bundle and a separate `inference/artifact_manifest.json` for the selected installation.

```yaml
bundle:
  inference_site:
    building: Member_001
    site_id: my-installation
    device: cpu
    action_conversions:
      electrical_storage:
        source_unit: fraction
        target_unit: kW
        positive_scale: 3
        negative_scale: 2
```

For SoftCPS 2.2.0, AI Training can bind BESS nominal power or directional EV charger ratings from the selected house. Charger conversions can include `positive_minimum` and `negative_minimum` in target units to reproduce the physical minimum-power deadband. A proposal reports requested power. Applied power requires meter feedback. Without a verified conversion the receipt labels the value `model_unit`.

The power ratings above are examples. Supply the installation's approved ratings. Omit conversions for outputs already expressed in the required units. For a completed job use `algorithms-inference BUNDLE NEW_DIRECTORY --building Member_001 --site-id my-installation`. The optional `--action-conversions FILE.json` takes the same mapping as the YAML. Register the generated manifest hash in the installation configuration and bind the declared channel names, units and directions to the site. Preparation checks the selected runtime before activation.

Independent ONNX policies use the site's graph and declared encoders. The native backend replays the exported examples with the selected CPU or TensorRT provider. Executable BAU and local RBC policies use their original Algorithms implementation with only the selected observation row. Community rules and verified compositions retain their joint inputs. The CPU worker uses a pinned Algorithms environment and records the physical interval as `episode_step`. A repeated interval with identical values returns the previous action. After a restart, restore the sequence by replaying from its exported start. Names prefixed with `encoded/` identify policy-ready coordinates whose training transformation must be supplied upstream. The source bundle retains its reference samples, which can contain observations from all training sites.

TI-MARL exports its actor, the observation and action contracts, the loadable site descriptions, source simulator bindings, decision interval and solver settings. The actor-only `TypedSitePolicy.from_bundle(...)` adapter accepts a standalone V2 policy and a typed installation registry. Its `propose` method takes a `TypedRuntimeFrame`, received forecast records and the PV meter lag, then returns typed commands following site reservation. Use `--typed-bindings site-bindings.json` (or `bundle.inference_site.typed_bindings`) to prepare a single-house V2 actor for managed telemetry replay. Map each trained actuator ID to one equipment ID. An optional `observations` map renames trained `sensor.channel.observation` paths to site channels. The `forecasts` map identifies tariff in EUR/kWh, non-shiftable load and PV in kW. Set `pv_lag_steps` to the declared meter lag or leave it null. The bundle contains the selected house interface and actor, with CPU or CUDA chosen at preparation. The reservation solver stays on CPU. V3 also needs the community coordinator's live state. The weekly oracle and models marked `research` remain identified as such in the source manifest.

AI Training can resolve the physical equipment from the destination site's
inventory. Flat deliveries can seal one equipment ID per action with
`--equipment-by-action` (JSON) and validate the association during managed
preparation. In typed deliveries, `observation_sources` binds a trained
observation path to the equipment ID that the telemetry publisher must supply.
Interval conversions for derived meter readings and the publication time of
forecasts belong to that publisher. Device category alone establishes neither a
writable channel nor a signed kW conversion.


### Chapter 7 entity input

Run the job with `outputs.model_artifacts: bundle` (or `both`) and a deterministic evaluation.
The runnable comparator recipes set `bundle.require_deployable: true`. Before publishing the manifest the job reloads the sealed policy and replays its submitted actions. The receipt is `bundle_verification` in the job result. To retain a research artifact when parity is unavailable, explicitly set this flag to false. The source manifest lists
the input buildings for each destination. A joint controller consumes all those sites at one
decision time and returns the selected site's row. Use the matching Algorithms wheel in Inference. CI makes the tested wheel available as the workflow artifact `algorithms-runtime-<commit SHA>`. The `inference` entry in `algorithms-job --list-agents` describes the delivery role and formats before a job is launched.

```sh
algorithms-inference source-bundle house-bundle --building Building_1 --site-id RH01 --equipment-by-action equipment.json
```

For every projected controller or historical reference, submit a batch to the authenticated
`POST /admin/v1/policy/evaluations`. Send an individual interval to
`POST /admin/v1/policy/sessions/{uuid}/steps` for durable bounded replay. Vector models take
`features` keyed by their exported observation names. For `algorithms.entity_site.v1`, send the buildings listed in `execution.buildings`. Each frame supplies `site_id`, `sequence`,
`observations[building][channel]` and `entity_frame`. The latter contains the current SoftCPS
entity payload (tables, edges and metadata) and `episode_start_time_step`. Put issued curves in
`payload.meta.ti_marl_forecasts`. LocalMPC takes `issued` and `appliance_tables` alongside the
payload. GNN-DT takes `previous_feedback` from the second frame onwards. The source leaf's
`references.json` contains examples with the original dataset layout. Replay from the exported
initial interval. Output values retain their model units unless a signed conversion was supplied.

Local RBC and issued-forecast LocalMPC publish `execution.entity_scope: local`.
Supply the selected house's raw channels and the meter columns and row IDs in
`execution.entity_tables`. Number edges within those local tables. At each
interval, `payload.meta.local_ev_ids` gives the EV row order for connected or
announced vehicles at that house's chargers (an empty list if there are none).
Use local runtime status, equipment feedback and forecast records. For MPC,
key `issued` and `appliance_tables` by that same building ID. Preparation
checks the projected commands against the house's original evaluation row
and records the sample count and maximum error in `execution.site_verification`.
Commands carry `unit: model_unit` or the explicit conversion's target unit.

To inspect a foresight method, pass `--recorded-reference` instead of an equipment mapping.
Submit `{"site_id":"RH01","sequence":672}` for absolute dataset interval 672. The response
contains the commands submitted at that interval in source action units. This route has no
connection to a device command channel.


### Packaging a matched runtime

On a release or a push to main, `runtime-distribution` publishes the tested wheel and its SHA-256 inventory at `calof/opeva_simulator:algorithms-runtime-<commit>`. Its job summary supplies the immutable OCI **index** digest used by the Training and Inference release workflows. Set their shared organisation variable `ALGORITHMS_RUNTIME_DIGEST` to that value before releasing both services. The same wheel is installed in their private Python environments. For an unpublished checkout:

```sh
stage=$(mktemp -d)
python -m pip wheel --no-deps --wheel-dir "$stage" .
docker/runtime/package.sh "$stage"/energaize_algorithms-*.whl "$stage/distribution"
```

Pass `--build-context algorithms_release="$stage/distribution"` to either consumer build.
