# Configuration v1

Set `schema_version: algorithms.config.v1` in reusable configurations.

Common sections are `metadata`, `runtime`, `job`, `outputs`, `tracking`,
`checkpointing`, `simulator`, `training`, `topology`, `execution`, `bundle`, and
`experiment_protocol`. `pipeline` is an ordered, nonempty list of stages. Each
stage's schema is registered alongside its implementation and capabilities.

Unknown common and agent-schema keys are errors. Legacy actor/critic
`exploration.params`, teacher parameters and offline trainer parameters have
explicit validators: a misspelling no longer silently changes an experiment.
Reward kwargs, scenario overlays and artifact metadata remain named extension
maps owned by their respective reward/simulator/export services, not a general
escape hatch for unknown top-level keys.

## Forecast series per agent

With `simulator.interface: entity`, put `forecast_observations` on a pipeline stage.
SoftCPS REC Simulator 3.2.1 exposes these arrays in the entity observation
returned by `reset` and `step`.

```yaml
pipeline:
  - algorithm: RBCBasicPolicy
    forecast_observations:
      signals: [solar_kw, price_per_kwh]
      hours: 6
```

Omit the setting to receive no additional arrays. Omit `hours` to request 24 hours.
A shorter window must contain a whole number of steps. A stage with `count: 3`
can broadcast one request or specify one per member in the same order as its
building observations. For example, the middle member below receives no series.

```yaml
forecast_observations:
  - {signals: [price_per_kwh], hours: 2}
  - null
  - {signals: [non_shiftable_kw, solar_kw]}
```

The simulator computes the union of requested signals for the longest window.
Each subscribing agent receives its own selection in `self.forecast_observations`
before prediction. The entity hook sees the same mapping at
`observation_payload["forecasts"]`. During a transition, the successor is also
available in `self.next_forecast_observations` and `next_observation_payload`.
Rows follow the active building order, with just the member's row in an ensemble.
Columns start at the current step. Read `valid[signal]` before using a value.
Price requests include `published_price`. Scalar inputs retain their original layout.

[TI-MARL](../../algorithms/ti_marl/README.md) and the [Chapter 7 comparators](../../configs/templates/comparators/README.md)
request all three series for 24 hours in nominal runs. Typed controllers keep
their existing policy permissions. LocalMPC needs the complete window and
its compact history and calibration file. BAU and the MILP references use
the series only in their action audit.

The default method is `daily_persistence`. Use `method: actual_future` only for
perfect demand and solar benchmarks. Both methods respect tariff publication.
All requests in one simulation must share a method. During development with
known faults, the simulator applies disturbances to the causal window. The
adapter provides the publication calendar before reset and respects received
values and availability masks. Confirmation still requires the received
Predictor archive. Hidden faults and perfect forecasts under disturbances
are outside the entity window contract.

## Resolution and nulls

1. Read YAML. Reject unsupported versions and ambiguous `algorithm` + `pipeline`.
2. Apply explicit `--set path=value` overrides in their command-line order;
   `--profile` overrides `job.profile`.
3. Migrate versionless syntax/known ignored legacy values, resolve the selected
   profile, validate all schemas and capability combinations.
4. Construct the environment and fill omitted topology dimensions.
5. Record the resolved configuration used by the job.

`--set pipeline.0.hyperparameters.gamma=0.98` addresses a list member.
Values use YAML syntax, including `null`, `false`, integers and lists. An override
is validated by exactly the same schema as the source document. `null` is accepted
only on optional fields. It is not a blanket request to disable a service.
An omitted profile means `train`. An omitted/null model artifact request retains
legacy behavior; select `none` explicitly to disable model artifacts.

Environment overrides retain the existing boundaries: `OPEVA_JOB_NAME` overrides
the recorded run name; the output root comes from `--base-dir`, then
`OPEVA_BASE_DIR`, then `./runs`; `MLFLOW_TRACKING_URI` overrides the configured
tracking URI. Relative dataset/model/checkpoint paths remain relative to the
working directory, preserving existing jobs. Use absolute paths in external
jobs. Missing relative `configs/...` tokenizer assets may resolve to packaged
resources, while an existing local file takes precedence.

## Torch CPU threads

Set `runtime.torch_num_threads` to a positive integer to select Torch's CPU
intra-operation thread count for the job process. The runtime applies it before
agent construction and offline preparation. Omit it or use `null` to preserve
the existing Torch setting. Configuration validation does not load Torch.

The requested value remains in the resolved configuration; the observed value
is recorded as `runtime.randomness.torch_num_threads` alongside the runtime's
Torch and device provenance. This process-wide setting does not change inter-op
threads, other libraries' thread pools, GPU allocation or worker concurrency.
Use separate processes for jobs requiring independent thread settings.

## Profiles

- `train`: retain the configured training schedule and episode/export policy.
- `evaluate`: one deterministic episode, frozen stages, no offline optimization
  and no periodic/episode checkpoints. Every trainable stage needs an explicit
  trained source: `checkpointing.resume_training: true` with a checkpoint source,
  or an offline `model_dir`. Freezing a freshly initialized network is not a
  model evaluation.
- `smoke`: two episodes with a deterministic finish and at most five state
  points per episode; MLflow disabled; offline optimization capped at two
  epochs (BC) or two gradient steps (IQL/CQL). It checks integration, not quality.

Profiles override the relevant file settings intentionally. They do not override
an incompatible experiment protocol: use a separate smoke configuration when a
research protocol requires a longer or differently partitioned experiment.

## Migration

```bash
algorithms-job --config old.yaml --migrate-config migrated.yaml
algorithms-job --config migrated.yaml --validate
```

Top-level legacy `algorithm.name` is accepted only by the explicit migration
command. Versionless `pipeline` documents remain supported with migration
warnings. Some old RBC fields were discarded by the previous schema; migration
retains their previous *effective* defaults and reports their removal. To activate
such a parameter deliberately, set it in a v1 document. Known unused PPO/MADDPG
copy-paste parameters and unused CommunityCoordinator weights are also reported
and removed from legacy documents. Unknown keys outside this documented migration
set fail validation; they are never silently deleted.

The new schemas preserve numerical defaults used by existing agents. This is
not an audit of seed propagation, episode boundary algorithms, or benchmark
fairness; those remain the next contract-validation stage.
