# Agent extension contract

Add numerical logic in an agent package, a lightweight parameter schema, and one
`AgentSpec` in `algorithms/catalogue.py`. No change to the job runner, simulator
factory or project-wide stage union is needed. Programmatic extensions can call
`register_agent(spec)` before validation/execution; the CLI loads the built-in
catalogue, not arbitrary Python paths supplied in YAML.

A schema imports configuration dependencies only. Use `StrictModel` and declare
parameters rather than enabling `extra="allow"`. The registered configuration
symbol must validate the complete stage, including `algorithm`, `count`,
`frozen`, and its agent-owned parameters.

```python
# my_agent_config.py: deliberately independent of the model implementation
from typing import Literal
from pydantic import Field
from algorithms.configuration.model import StrictModel

class Parameters(StrictModel):
    learning_rate: float = Field(gt=0)

class Stage(StrictModel):
    algorithm: Literal['MyAgent']
    count: Literal[1] = 1
    frozen: bool = False
    hyperparameters: Parameters
```

The declaration uses `module:Symbol` references for the schema and implementation.
`AgentCapabilities` records replay/rollout/offline/no learning, raw/encoded inputs,
flat/entity support, dynamic topology, composition restrictions, persistence,
artifact formats, signal kind and dependency extras. An optional registered
`environment_validator(stage, controller)` checks agent-specific dataset/layout
requirements during preflight and before construction in a real job. Do not
advertise a capability solely because a base class has a no-op hook.

## Numerical implementation

Extend `BaseAgent`, which implements the `ExecutionUnit` boundary. Existing agents
continue to implement `predict`, `update`, `export_artifacts` and optional
`attach_environment`, `prepare_training`, checkpoint and episode hooks. The
constructor receives the existing per-stage compatibility view under
`config['algorithm']`; jobs and templates use the canonical `pipeline` format.

The preferred typed entry points are:

- `decide(observations, deterministic, context: StageContext | None)`.
- `learn_transition(transition: Transition, schedule: UpdateSchedule)`.

Default adapters call the existing numerical methods without changing their
update mathematics. `StageContext` carries the manager value, source stage,
signal kind and member IDs. `Transition` carries current/next inputs, reward,
termination and truncation separately, member IDs and simulator step duration.
It distinguishes the action proposed by the runtime-facing policy, the action
submitted after runtime clipping, and an optional physically executed action.
If the simulator does not report the latter, it remains `None`.

`Pipeline` routes stage contexts and observation profiles; `Ensemble` slices
observations, rewards, actions and IDs consistently per member. Typed transitions
retain their duration/info through both composites. Legacy numerical `update`
methods continue to receive submitted actions, matching their prior contract.
An agent may have additional internal safety projections; this boundary does
not rename those internal values or claim they equal physical execution.

Replay buffers, rollout buffers, target-network updates and offline optimizers
remain agent-owned. The core supplies scheduling flags and lifecycle hooks.
Offline `prepare_training` runs once before environment attachment, within the
job's output tree. The four offline agents share validated trainer settings with
their research CLIs. Frozen/evaluation jobs must not request offline optimization.

## Compact comparator measurements

With `tracking.action_audit` configured, use `tracking.action_audit_step_export: summary` for
a single summary per episode. The options below default to false.

- `tracking.action_audit_decision_timing` times each evaluation decision from delivery
  of observations to `predict` until the community's commands are ready for the
  environment. The elapsed time includes observation encoding, prediction, intervening
  runtime work and preparation of the commands. It excludes the independent action
  audit and simulator step. Each period's `decision_timing` summary records the count,
  fraction on time, number strictly over 10 seconds, median, 95th and 99th percentiles
  (linear interpolation) and maximum. The timer uses nanoseconds before conversion to
  milliseconds. It does not sample steps or write a trace. Check command coverage and
  service separately, and compare measurements on the same hardware.

- `tracking.action_audit_post_device` records `post_device_pre_site_excess_kwh` after
  equipment feasibility limits and before site and phase allocation. It checks the raw
  excess against the same simulator step and suppresses each excess at or below
  0.00001 kW. An unavailable or inconsistent measurement leaves the period total null.
  `requested_exceedance_kwh` retains the controller intent used by the existing reward.
  `import_limit_changes` records the first change per site and the limit in the
  controller snapshot at that decision, if available.
- `tracking.action_audit_first_commands` records one row per site, equipment owner and
  action during evaluation of the direct thesis RBCs and fixed or padded inventory
  policies. It matches requests to the simulator execution ledger. An explicit idle
  command counts as an output. The first nonzero command and BAU fallback are tracked
  separately. Check the first and last steps and interval counts against each unit's
  lifetime. Missing bindings, gaps or unverified intervals prevent a claim of full
  coverage. An absent row alone cannot establish that the unit stayed under BAU.

## Training with several simulators

Use `training.simulators: N` with the fixed-layout `MADDPG` stage. The default
is one. Each additional simulator runs in a CPU process with its own seed,
exploration stream, observation history and n-step queue. One learner owns the
actors, critics, optimizer and CPU replay. It sends at most one action per
worker, steps the primary simulator and ingests the replies in simulator order.
The actors and optimizer execute in the learner process on its selected device.
Independent seeds can still select the same weather or tariff window.

`training.episodes` counts episodes per simulator. With fixed-length episodes,
eight episodes on one simulator, four each on two and two each on four supply
the same number of joint transitions. The update schedule follows this total.
The final deterministic evaluation and its KPI exports run once, on the primary
simulator. Compare the records in `results/result.json` under `training_collectors`
for one and N. Each episode records the per-simulator counts, total transitions
per second and the times spent waiting for workers and learning from their replies.
The update-duration guard checks each completed learner update. For a stalled collection step, `tracking.stall_watchdog_enabled` and `tracking.stall_watchdog_timeout_seconds` enable the separate runtime watchdog. A worker whose episode lasts
longer than the primary retains a separate step-duration budget for each remaining round.
With `tracking.action_audit` configured, the primary writes to `results/action-audit/`
and worker N to `results/action-audit/collector-N/`. The collector report lists the
directories in seed order. Timing starts after reset and includes
learning and periodic checkpoints. Account separately for process startup and
the host memory used by each additional simulator.

This option uses the standard MADDPG stage and its dense replay. The Chapter 7
recipe uses a different stage, `ThesisMADDPG`, whose typed observations, proposed
actions and reward evidence run through its own one-simulator adapter.
Multi-simulator MADDPG supports weight initialization. Exact continuation of
all trajectories and external teacher or base policies need additional support.

Other algorithms retain their usual runner. Extending PPO or TI-MARL would
require rollout buffers tied to each policy version and returns computed per
trajectory. Transformer MATD3 would need independent action histories.

### Budgeting CPU memory for a checkpoint

Run `algorithms-job --config job.yaml --dry-run` to see
`stages[].replay_memory` for the configured encoder, action layout, frame stack
and capacity. Each replay row represents one joint community decision. A
full checkpoint writes occupied rows directly from the CPU replay. Collection
and optimization wait for this synchronous write. A second simulator fills the
same capacity faster when it produces additional transitions.

`full_replay_bytes` estimates the dense replay arrays at capacity.
`active_checkpoint_payload_bytes` counts occupied replay data written to disk.
The checkpoint index records the actual occupancy and array budget at save time.
A distinct cloning target adds one float per action. Allow separate RAM for the
simulators, networks, optimizer, minibatches, serializer and OS file cache.
Loading a full checkpoint also needs room for the incoming replay while the
destination buffer is populated.

For `ThesisMADDPG` and `ThesisMATD3`, dry-run reports a range for CPU replay
tensor storage at the configured capacity, using the typed inventory of the
mounted community. The lower estimate shares adjacent states in one uninterrupted
trajectory ending in a terminal state that reuses its action masks and bounds.
The upper estimate allows a separate successor at every boundary.
Allow additional memory for Python entries and tensor headers. These checkpoints
save networks and optimizers; their replay payload is zero.

## Verification before registration

Add an agent-specific numerical test and use the common contract suite to check
registration, valid configuration, supported environment, prediction/update,
checkpoint round trip where supported, and truthful artifact metadata. Choose a
small real job fixture when introducing a new family. Research quality and
serving compatibility are separate acceptance gates.

For entity models, keep the [shared entity contract](../transformer_entity_controller.md)
and the agent-specific [TPPO](../transformer_ppo_spec.md),
[Transformer MATD3](../transformer_matd3_spec.md) or TI-MARL contracts.
Update `configs/tokenizers/fixtures/entity_obs_sample.json` only when the simulator
schema changes, using `scripts/dump_entity_obs_sample.py`, then validate tokenizer
coverage. TI-MARL interfaces are generated against the actual dataset with
`scripts/generate_typed_interfaces.py`; do not reuse an unrelated unit-test fixture.

Evaluation must not change learned normalizers, exploration clocks or replay. Implement `select_evaluation_policy()` only when selecting a validated alternative to the final policy, and return its selection evidence. New exact-episode resume support requires an audited full serializer and the independent-process continuation test before extending the allowlist.
