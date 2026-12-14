# Offline policies in the common job

BC, IQL and CQL are recovered from `69316e5` with their original trainers and
research utilities. The current normal entry point is `run_experiment.py`, shared
with online and hierarchical agents.

An offline stage chooses one source. To evaluate an existing policy:

```yaml
pipeline:
  - algorithm: IQLEntityAgent
    hyperparameters:
      model_dir: ./runs/offline/model
      device: cpu
```

To optimize from transition parquets before the same job evaluates and exports:

```yaml
pipeline:
  - algorithm: IQLEntityAgent
    hyperparameters:
      device: cpu
      offline_training:
        dataset_path: ./datasets/offline_rl/collected_entity_transitions
        parameters:
          hidden_layers: [256, 256]
          gradient_steps: 5000
          batch_size: 256
          eval_every_n_steps: 1000
```

Use that stage inside a complete normal config with `metadata`, `simulator` and
`training`. The simulator dataset must match the collection dataset's feature and
action semantics. The transition dataset is distinct from the simulator schema.
Entity groups are inferred from the job topology or explicitly supplied as
`groups: [{obs_dim: 4, action_dim: 2}]`. By default training uses `training.seed` and writes
under the job's `offline_training/` directory; evaluation and final exports use
the standard wrapper, results directory and manifest. `CQLEntityAgent` selects the
CQL trainer. Flat `BCAgent`/`IQLAgent` take one parquet file and retain the original
Building_5 schema. BC uses `epochs` rather than `gradient_steps`.

`frozen: true` prevents online updates during simulation; explicit offline
preparation still trains before simulation. Supplying both `model_dir` and
`offline_training` is rejected. Training options are the corresponding
BCTrainingConfig/IQLTrainingConfig/CQLTrainingConfig dataclass fields.

For the cohort study, set `train_data_seeds` and `val_seeds` to disjoint lists
inside `offline_training`. Only those parquets enter fitting and validation.
`optimizer_seeds` trains independently on that same split and selects the best
validation checkpoint per cohort. [Ready-to-use study recipes](../../configs/templates/research/README.md).

Entity IQL and CQL-var retain reloadable PyTorch policies and, once attached to
a named layout, export one deterministic ONNX per member including feature
ordering and standardisation. Passive members have empty actions. The older
flat BC/IQL policies export research PyTorch artifacts. Job-level serving
compatibility depends on bundle verification.

Historical collectors, benchmarks, analysis and standalone trainer CLIs remain in
`scripts/` for reproducing prior work. Their old full-year timing and KPI claims
are not revalidated by this consolidation. Original reports and plans remain
recoverable from the source commit's archive tag; the current integration evidence
is the common-job and synthetic training test suite.

## Learning from a deployed controller's logs

Record a rule controller with one deterministic episode per window:

```yaml
tracking:
  offline_transitions: {data_seed: 1, episode_id: train-seg-01, split: train}
simulator:
  entity_encoding: {enabled: false}
training: {episodes: 0}
evaluation: {episodes: 1}
```

The job writes `results/offline-transitions/seed_<data_seed>_<episode_id>.parquet` and a
manifest. Rows hold the raw entity vectors an offline entity policy receives at inference,
the submitted actions, the job reward and the community ramp of the executed interval. The
last transition of the window is a truncation, so training bootstraps across the cut. Use
the same `entity_encoding` when the fitted policy is evaluated.

For a common update budget, give BC `gradient_steps` (minibatches drawn with replacement,
as IQL does). `checkpoint: final` keeps the last update for BC, IQL and CQL; validation
MSE is then only logged, and one optimizer seed runs per job.

Members without a fitted policy, such as members that join after a per-member fit, can be
served by a named rule:

```yaml
hyperparameters:
  model_dir: ./runs/offline/model
  fallback_policy: {algorithm: RBCCommunityPolicy}
```

The rule sees every member and its actions are used only for those members. The export
then stays a research artifact and lists the rule-served members.

`storage_soc_envelope: {min_soc: 0.2, max_soc: 0.9, interval_hours: 0.25}` limits each
learned stationary-battery command so that the next state of charge stays inside the
range kept by the controller that produced the records. A command is a fraction of the
nominal power held for one interval, so the limit uses the observed state of charge,
capacity and nominal power. Without it a policy can push the battery past the recorded
range into states that are absent from the records. The limit runs outside the network,
so the export stays a research artifact; it records the range and how many commands it
limited.

`masked_observation_features` (IQL and CQL training parameter) lists observation features
the policy must not see. Their standardised value is 0 in every training row, and the
saved standardiser applies the same mask at inference. Use it for features that repeat
the controller's own previous command, such as
`storage::slot_000::last_requested_action_normalized`. In records of a rule controller
the next command is usually close to the previous one, so a cloned policy can learn to
repeat it: it matches the records offline, but in closed loop it repeats its own
command and stays idle or keeps charging. Names a group does not observe are ignored.
The mask runs outside the network, so the export stays a research artifact; the manifest
lists the masked features per group.

`reward_normalisation: daily_return_range` (IQL and CQL) multiplies rewards by
`H / (max R - min R)`, where `R` are the undiscounted returns of complete member-days of
the cohort's training partition and `H` the intervals per day; validation rows use the
same factor. `beta_advantage: 0` gives every logged action a unit weight, so the IQL
actor becomes a likelihood cloner with the same network, loss and budget. Each seed
summary reports the share of advantage weights at `advantage_clip` and within 0.1 of 1,
over all updates and over the last tenth. `rule_members` keeps named members on the
`fallback_policy` even when a policy of their type exists.

`ramp_weight` (IQL and CQL) relabels the recorded reward with a ramping penalty using
training-only scales: `r = b - w * s_r * (|dP| / s_d + |dp_i| / s_p)`. `s_r` is the
cohort's median absolute base reward, `s_d` the median positive community net-power
change and `s_p` the cohort's median positive change of a member's own net power.
`ramp_terms: community` keeps only the community term. Normalisation then applies to
the relabelled reward. The scales are reported with the seed summary.
