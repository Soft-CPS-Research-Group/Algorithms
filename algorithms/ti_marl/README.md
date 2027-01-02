# TI-MARL

## Thesis controllers

The Core-30 recipe exercises the thesis controller with one short training episode and one deterministic evaluation. Make the dataset in the recipe available locally, or change its path in a copy of the recipe. Generate the interfaces from that same schema. From the Algorithms root:

```bash
recipe=configs/templates/rl/ti_marl_core30.yaml
mkdir -p runs/ti-marl-inputs
python scripts/generate_typed_interfaces.py --config "$recipe" --output runs/ti-marl-inputs/interfaces
algorithms-job --config "$recipe" --job_id ti-marl-core30
```

The nominal recipes receive the next 24 hours of price, non-shiftable demand and solar generation in `observation["forecasts"]`, starting at the current step. The controller reads the validity and price publication masks at both the decision and the successor. Each site keeps its existing policy permissions, meter history and reservation margins. Set `native_forecast_calibration_path` on the policy and audit to use a frozen calibration for the campaign. Ordinary runs use daily persistence and require no issued JSONL.

For a frozen household policy, use [the evaluation recipe](../../configs/templates/rl/ti_marl_v5_choice_critic_evaluate.yaml). It loads a width-128 checkpoint through the standard job runner, runs one deterministic evaluation and exports final KPIs and time series. Match the actor settings, site bindings, reward coefficients and forecast interval to the checkpoint and study. In AI Training, place the checkpoint, bindings and any required calibration in the versioned dataset and set their paths under its mounted directory. Select the Algorithms image version produced by CI for the merged commit.

| Configuration | Control and learning |
|---|---|
| `V1-Independent` | Entity-MAPPO with independent proposals, minimum-change reconciliation and site credit from the return. |
| `V2-Site-Return` | Joint construction. Each choice gets the return minus the empty-prefix value. |
| `V3-Site-Critic` | Joint construction. Each choice gets the complete-action value minus the empty-prefix value. |
| `V4-Choice-Return` | Joint construction. Each choice gets the return minus the value of its preceding prefix. |
| `V5-Choice-Critic` | Joint construction. Each choice gets the difference between the values of the prefixes after and before it. |

Select a row with `--set pipeline.0.hyperparameters.method_variant=NAME`. The [Chapter 7 reference recipe](../../configs/templates/rl/ti_marl_chapter7_reference.yaml) records the Appendix C network and PPO settings. Configure the eligible calendar and inputs for the campaign. In evaluation, `evaluation_order_seed` defaults to 0 and can be set to 1 or 2 to repeat a decision with the same weights. The reduced PASPO panel always uses lexicographic slot order. Earlier recipe and checkpoint identifiers `v0`, `v1`, `v1c` and `v2` are accepted as aliases for V1, V2, V3 and V5 respectively. Use `checkpointing.resume_mode=weights` to start from a checkpoint made before these PPO and reward changes. The exact episode-resume signature covers those settings.

Thesis variants start checkpoint initialisation with an empty on-policy rollout. A weights resume can also restore optimiser state with `restore_optimizers: true`.

### Optional V5 execution optimizations

For local `learned_per_site` training with the standard V5 actor, MAPPO and the set critic, set `pipeline.0.hyperparameters.optimized_execution=true`. Keep `training.steps_between_training_updates=1`. The option enables batched inputs, prefix replay and CUDA graph reuse where supported. The independent auditor checks proposed witnesses against its own observations and falls back to the full solver. Ordinary jobs retain their checkpoint format and do not collect experiment timings. Evaluation jobs and frozen stages use the ordinary path.

During a CUDA critic update, repeated action-group layouts with disjoint observation rows can reuse the same forward and backward operations. Each pass reads the current observations and weights. Within a single snapshot, identical ordered connection coefficients can share normalized matrices. Each site's limit values stay separate. The critic releases its graphs and prepared inputs before the actor update.

The optimized loss consumes the per-site gradients directly. The fixed-credit pass replays eligible group operations with the updated weights. It forms adjacent prefix pairs within each site before packing the differences, preserving the recorded order, skipped decisions and sites with no choices.

After an update that used site graphs, the single-GPU native PyTorch allocator can retain idle graph segments. If its reservation grew and at least 256 MiB are idle outside split blocks, the optimized path calls `empty_cache()` once after the update. This releases unused cache throughout the process. It leaves live tensors and optimizer state intact. The policy does not run during a capture, with multiple visible GPUs or with the asynchronous allocator.

For a synthetic memory check use `tests.test_ti_marl_forty_ppo.profile_many(arms=("typedcuda",), wrapper_arms={"typedcuda"}, repeats=3)` with strict CUDA determinism. The default 40 battery sites and 256 transitions use eight audited frames with adjusted clocks. Repetitions restore the same initial weights, empty Adam state and random streams on the same modules. Compare active and reserved peaks and end values separately. This isolates repeated updates from simulator time and long-run learning.

The critic can replay different permutations of the same prefix layout in one CUDA graph. The mapping comes from the current site's group IDs and the recorded decision order. Electrical messages use the original incidence order. The critic then gathers the rows in decision order and applies the inverse permutation to their gradients. Partial orders and duplicate IDs retain the original path. No site count or equipment list is required in the configuration.

During collection, the actor also reuses matching connection matrices within each snapshot. CUDA inference can retain the constraint graphs and site workers between decisions. Each site keeps its own random draw sequence, solver and time budget. The worker pool retains capacity for all active sites so a slow solver cannot delay the start of another site.

On the standard CUDA path, site workers send choice and prefix-extension calls to the thread that dispatched the decision. It uses the existing cuBLAS workspace on the default stream while workers continue solving physical constraints. Each site waits for its own result before proceeding. Custom heads, overridden distributions, partially frozen actors and nondefault streams keep the general dispatch path. For memory comparisons, separate the live allocation at PPO entry from the extra peak during the update. The allocator can retain workspaces after model teardown.

For a single stationary battery with no future service, the actor may prove each available mode by changing just the switch bits of an initial zero-power solution. All candidates must pass strict checks against the complete model. Any failure returns the whole mask to the ordinary solver. The initial solution, idle verification, continuous power extrema, final setpoint and independent audit keep their original checks. Fewer solver calls change the diagnostic count of solves.

For longer vehicle and appliance calendars the actor fixes solved switch columns in blocks between consecutive objectives. It updates the integer model, its continuous relaxation and the private checker together. The mapping from switches to continuous powers comes from each loaded model. Free columns are selected again from the current bounds on every probe. The checker reuses a successful row and integrality check only for a byte-identical solution of the same private problem. Column bounds are checked every time. Changing the equations or the solution requires a fresh proof. No such proof crosses sites, decisions or the audit boundary.

The actor and auditor gather validated table columns separately. Each keeps its own readings, permissions, history and calibration. The auditor groups safety events once and checks the actual command against its own reservation. Its contract checks can invalidate the evidence needed to calculate the reward, so training retains the full audit.

Set `simulator.entity_encoding.batch_transfer=true` separately to group wrapper transfers. Both options default to false. Keep `require_cuda=true` when the job must fail if CUDA is unavailable.

The site encoder uses the typed links from chargers to vehicle sessions and includes equipment counts and rated powers by type. When a scenario exposes the SoftCPS demand-response bundle, regenerate its interfaces to include the active request in the authorised community view. The simulator's monetary settlement for the request enters the interval reward.

For confirmation, disturbances or an external Predictor, remove `forecast_observations` from the stage and configure the received archive for both the policy and audit. For archive-based experiments, `scripts/prepare_ti_marl_forecasts.py` uses each site's previous-day non-shiftable demand and absolute PV by default. To fit a separate ridge forecast for each site's two meters, pass `--meter-fit-end STEP` using an exclusive cutoff at or before the first issue. The model uses seven days of historical readings and fits its 24-hour targets strictly before the cutoff. When using `--calibration-end` with fitted forecasts, leave a separate interval after fitting for one-step forecast errors. Use the same cutoffs and initial margins for all controllers in a comparison.

Both meter modes take the current observed tariff as published. For datasets with a publication-aware market tariff and daily persistence, the preparation script applies the same per-delivery release times and estimates as the runtime. When using the declared sparse price horizons, a delivery is marked published when its source issue falls at or after the release time. Other sources use persistence from prices observed by the issue time. Regenerate archives from older versions of the script to recover the per-delivery publication flags.

For Core-30, `--weather-fit-end STEP` uses the current non-shiftable load and a weather-based PV forecast for the next quarter. For leads 2–12 it averages the weather and baseline solar forecasts. The weather model uses the preceding 48 days of eligible labels at most and requires timely local irradiance or an equivalent upstream feed in deployment. Original tariff inputs and the rest of the 24-hour outlook are preserved.

At a 15-minute decision cadence, `metered_export_reserve: true` can also calibrate passive export (PV minus non-shiftable demand) for leads 1–12. Each lead requires 96 consecutive, aligned pairs of forecasts and complete local meter readings. Its margin retains the largest historical export underprediction for that lead and the sum of both declared channel-error floors. If the independent channel bounds predict overload while the paired reading certifies the site or a phase with known wiring, the supervisor reserves zero additional export headroom. Consuming programmes can then proceed without granting extra capacity for discharge. Missing inputs revert to the independent channel bounds. This is an empirical forecast margin. Current electrical ratings and irrevocable appliance commitments still apply.

Use `--passive-export-history` when preparing an issued forecast archive to add an independent upper estimate for the supervisor. For each delivery quarter, it takes the highest metered passive export (PV minus non-shiftable demand) over the preceding 28 days at that quarter, plus the largest earlier positive error of this estimate. Publication requires 28 earlier error observations. At runtime the supervisor also requires 96 consecutive paired local readings at that forecast lead and adds the larger of the measured underprediction and the declared error floor. When this estimate alone covers the electrical rating, it admits consuming commitments with zero additional export headroom. Unknown phase wiring, stale data and missing evidence retain the existing bounds. The actor continues to receive the ordinary price, demand and solar forecasts.

A live Predictor can supply the same records in `entity_v1.meta.ti_marl_forecasts`, keyed by site. Each record carries issue, receipt, first delivery and interval times in seconds on the dataset clock, with arrays `price_eur_per_kwh`, `non_shiftable_kw` and `solar_kw`. A per-slot boolean `published_price` distinguishes confirmed prices. Late or missing inputs retain their quality flags. Each decision uses the newest received value covering each delivery interval and channel. For a known tariff, the newest published price applies until a subsequent publication revises it. Missing entries in a revision can use an earlier received forecast that still covers that interval. Live deliveries remain eligible in later observations of the same episode. If the source changes within a decision quarter, the actor receives the duration-weighted mean over the covered delivery interval. The reservation uses the peaks of demand and PV and their lowest available offsets. A partly covered interval with no covering revision is marked unavailable. An aggregated price is marked published when each segment has a published price. A quarter composed of several issues carries their oldest issue and receipt times and their coarsest cadence. The full actor and its critic receive the effective issue age, receipt age and source cadence of each available issued value. A slot using a native fallback carries its native quality and an unknown issued-source clock. Weights from earlier forecast encoders load with zero coefficients for these added inputs. If restoring Adam, their initial moments are zero as well.

The SoftCPS adapter admits native derived forecasts from daily persistence and tariff inputs with publication times. It excludes realised future values and fields with unknown provenance. The actor, critic and coordinator read the permitted forecast series. The reservation can also use its declared safety inputs.

On the Chapter 7 datasets, the native tariff covers the current quarter and the next 95. At each decision, the Portuguese market delivery day and the issue time on the dataset calendar determine which prices have already been published. Other quarters use the declared daily-persistence estimate, falling back to the current price when prior history is unavailable. The live interface also accepts hourly prices with their issue and receipt times. One hourly value applies to its four delivery quarters. Each actor receives its own current household demand, solar production and grid exchange, equipment and service status, and authorised community signals. Its rolling 96-quarter outlook contains the purchase tariff, its own non-shiftable demand in kW and its own PV production in kW. The native outlook uses past meter readings from the same delivery quarter on the previous day, or the latest available reading during cold start. Causal PV points and received forecasts take precedence for the delivery intervals they cover. Each value carries its quality. The supervisor uses its electrical bounds and calibration margins. A separate experiment can supply an explicitly issued forecast archive. Confirmation replays use their recorded deliveries.

The local encoder retains interval energy in kWh and derives the current non-shiftable demand in kW using the actual interval duration. It keeps declared fractions, binary states and calendar sine/cosine values on their original scale. Other scalar meter readings use their declared transform, normally signed log1p. The 96-point forecast encoder receives tariffs in EUR/kWh, log1p of non-negative demand and PV in kW, and separate quality flags. These transforms require no evaluation statistics. SoftCPS numbers local hours from 1 to 24 and weekdays from 1 (Monday) to 7 (Sunday). Code 8 identifies a public holiday on a weekday and shares the Sunday cyclical encoding. Each installation exposes the EV, appliance and demand-response readings available at decision time, including the validity of the reported DR baseline. UTC orders decision instants and forecast deliveries. The actor sees the Lisbon civil calendar, including the daylight-saving flag that distinguishes the repeated autumn hour. The daily sine and cosine already include fractional minutes.

For a matched Core-30 transfer diagnostic, select the local V5 `household_start` readout at width 128. Run `python -m scripts.prepare_timarl_ev_initialisation --config TRAIN.yaml --output fresh.pth`. Repeat with `--source CORE30.pth --output transfer.pth` to initialise only the EV mode and continuous power heads. Train both outputs through the normal weights-mode checkpoint loader with the same seed. The new checkpoints and validation records carry the historical source digest. The official pilot protocol selects the standard readout trained from scratch.

The five Chapter 7 variants and the typed comparators compile the same local and authorised community observations, including quality, age and the declared equipment and service bounds. A simulated vehicle's future session is private. A charger can receive a member request or arrival forecast from a gateway using sample provenance `member_request` or `received_ev_forecast` with measurement/issue and receipt times on the decision clock. Checkpoints for this observation view carry `chapter7_v5`. Existing standalone deployment bundles retain their original observation contract.


With SoftCPS forecast disturbances enabled, the controller checks receipt times, selects the forecast and applies the active events in calendar order. Building events can target the site's tariff, demand and PV, while district price events apply to the corresponding tariff horizons at every site. The same cause applies once per effective horizon when listed under several native fields. A stuck value persists across changes between native and archive forecasts. A missing forecast remains unavailable through source selection. Bias, noise, stuck and clipping events change values without adding a fault flag to the controller input. The issued archive stays unchanged.

Once a metered quarter closes, each site compares its average non-shiftable demand and PV with the last estimate seen before the quarter began. A complete quarter of fresh meter readings is required for each channel. The SoftCPS PV meter is assigned to its reported endogenous interval, which usually ends at the decision time. The trace includes the signed deviation, the delivery time, and when the controller last saw the forecast. The Chapter 7 recipes retain the calibration issued before the episode. `adaptive_reservation_error: true` enables live widening for operational use, also used by default in the experimental metered export mode. Without an initial calibration the future physical margin stays unknown.

If the available equipment cannot absorb a forecast solar surplus across one or more intervals under the site and phase limits, the reservation records a `forecast_export_alert`. It certifies the current action and any appliance cycle it starts up to the first affected interval. The next decision uses fresh measurements and repeats the full check. Site, phase and circuit bounds keep their declared values. If the peak of an already-running appliance prevents certification, fresh readings of its remaining and current-interval energy can bound the power of each later slot. The supervisor retries the complete programme with that bound and the original electrical limits. An infeasible current command or an uncertifiable running cycle stops dispatch. The appliance deadline in SoftCPS includes the final occupied interval. The reservation also respects the last permitted start.

With the SoftCPS decision and settlement clocks, the first interval uses the simulator's decision-time passive power at the site and on each declared phase. This includes running appliance cycles. The settled net meter and applied setpoints remain available as feedback. Missing decision-time evidence or unavailable local meter channels prevent certification for the affected site.

For the complete method, add `hierarchy: {signal: learned_per_site, training_phase: local}` to the V5-Choice-Critic hyperparameters. This stage prepares the site actor with independently varied 96-point curves at 15-minute decisions. The checkpoint records preparation after a sampled policy update involving those curves. Start a second job with `training_phase: coordinator`, `checkpointing.resume_training: true`, `checkpointing.resume_mode: weights` and the prepared site-policy checkpoint. The site actor and critic stay frozen while PPO fits the coordinator to the realised reward. Set each stage's episode and transition budget for the intended experiment.

`python -m scripts.prepare_timarl_chapter7` writes the two training configs from prepared calendars. Provide `--site-calendar`, `--coordinator-calendar`, `--interfaces`, `--site-checkpoint`, `--budget`, `--seed` and `--output`. Each episode supplies a schema and may specify frozen calibration or a received forecast archive. An explicit archive takes precedence for that episode. For a Training workspace, register the assembled episode datasets and use `/data/datasets/<name>/schema.json` in the calendar. The registry, prepared site checkpoint and any named forecast inputs must be accessible at their configured paths on the worker. The site policy uses the common budget `B`. The coordinator adds `B/5` transitions, for `6B/5` overall. Use the same prepared site checkpoint for the learned common-curve control. Validate the saved checkpoints on the reserved validation blocks before testing.

### Chapter 7 budget pilot

Prepare the pilot from the versioned dataset generator with the Algorithms training dependencies and the generator's build dependencies installed. The protocol in `configs/templates/rl/ti_marl_pilot_protocol.json` pins the inputs and seeds. Each directory under `$PLAN/datasets` is one Training workspace dataset, with `schema.json` at its root. Register it under the directory name. The training YAML uses those names on every worker.

```sh
python -m scripts.timarl_pilot prepare --generator "$GENERATOR" --output "$PLAN" --mount /data/datasets --assemble
python -m scripts.timarl_pilot evaluate --plan "$PLAN" --index "$CHECKPOINTS/index.json" --step 2880 --checkpoint-mount "$WORKER_CHECKPOINTS" --output "$EVALUATIONS"
python -m scripts.timarl_pilot score --index "$CHECKPOINTS/index.json" --output "$BUDGET" "$RESULTS"/*/results/validation-return/episode-*.json
```

Preparation samples 5–7 day episodes using calendar seed 73201, preserving a community boundary every 2,880 transitions. The initial plan covers five checkpoints (14,400 transitions), with policy seed 72201. A larger `--checkpoints` preserves the previously sampled prefix. Use one uninterrupted training trajectory for budget selection. The pilot uses settlement-aligned local measurements and causal native forecasts, with 96 quarter-hour slots. Its per-site demand and PV reservation margins use 1.1 times the largest daily-persistence residual in eligible training segments strictly before the episode. The policy and action audit use the same calibration. Prepared `cap7-pilot-v2` inputs also supply the supervisor and the action audit with the preceding 96 settled quarter-hour readings of each initial site's non-shiftable demand in kW. The entire window must lie in an eligible training segment before the dataset origin. Sites with no complete admissible day, including later entrants, start with the live meter fallback and accumulate their own measurements. The policy's meter history starts with its first observations. Legacy v1 datasets retain their original cold start. Each prepared community carries its interfaces, bindings and margins.

Evaluate each scheduled site checkpoint with learning disabled on all eight official seasonal blocks. Score complete consecutive checkpoints from one training index. At each checkpoint, compare the cumulative best mean return against the best observed at or before 80% of its transition count. Divide the improvement by the absolute earlier best. A zero baseline counts as a plateau only if the best remains zero. The first improvement strictly below 1% fixes the site budget and the coordinator receives one fifth. A plan with no observed plateau yields an unresolved budget.

For the learned common-curve control, start a separate coordinator job with `signal: learned_common` from the same prepared site policy. Both learned controllers receive the same site forecasts, use the same attention network and output 96 adjustments per curve. The common controller pools the site representations before broadcasting one curve. This architecture requires newly fitted weights for former `learned_common` jobs. Use `signal: neutral` or `signal: rule` with `training_phase: local` to reuse the prepared site policy. The coordinator receives the purchase tariff and the demand and PV forecasts that sites are authorised to share. `hierarchy.forecast_sharing_sites` restricts demand and PV sharing. A reachable site with sharing disabled can receive an incentive while its demand and PV are marked unknown in the coordinator input. A site loses its incentive when its community link becomes unavailable, even within the same quarter. It continues to decide locally. The native market ledger supplies the charged tariff and each site's settled import when available.

The coordinator PPO uses one likelihood ratio per sampled curve, with the shared return advantage. The per-site variant clips the ratios separately and averages the site losses.

For a width comparison change `actor.d_model` from 32 to 64, keeping the seed, dates, heads, layers and optimiser fixed. To inspect a specific vehicle decision after training, enable the TI-MARL trace and run `python scripts/probe_ti_marl_flexibility.py --help`; the probe replays independently shifted price, solar and incentive curves against a trusted checkpoint.

The `household_start` readout enables `rolling_service_reserve` by default. It certifies complete programmes up to the first unavoidable forecast overload and protects a share of the connected EV's battery-side deficit by the next clock hour. While below the contractual floor, this hourly share uses the announced SOC request. The floor for each actual departure retains priority over hourly progress. The share uses the announced time remaining with a 45-minute early-departure allowance. When the remaining window has room, the actor can still schedule charging within it. A connected EV with an elapsed departure estimate is reconsidered for the current command. Deadlines beyond the forecast retain their actual time. Set `rolling_service_reserve: false` to replay the previous settings.

For native quarter-hour forecasts the rolling reserve checks paired passive load and PV against each site's meter at leads 1–12. For each lead and direction it requires 96 complete pairs followed by 96 successful checks against 110% of the largest prior directional error plus the declared meter floor. A miss suspends that direction until it qualifies again. Known phase weights distribute the net bound. A tighter export estimate can admit consumption without granting additional export capacity. Episode metrics count the issued bounds checked against later readings and their misses.

The optional `departure_margin_seconds` asks the constructor to protect EV charge earlier when feasible. A value of 900 reserves against loss of the final 15 minutes. Contractual service for every declared commitment has priority. The trace records any margin that could not be secured separately from missed service. The default is zero.

The strict Chapter 7 reward uses the reconciled request at the simulator boundary for electrical exceedance and post-action evidence for settlement and service. Its default EV overcharge weight is 0.05 EUR/kWh. `reward_penalties` permits explicit overrides. `reference_sites` defaults to the initial active population and stays fixed through the job. The discounted common reward appears in `episode_execution` in the job result. The partial `settlement_smoke` profile exercises cost and stationary battery throughput.

The constructor protects accepted service across missing readings. The site actor still chooses among the modes and powers that can meet those commitments. A measured transfer of the same EV session carries its service account to the new connector. A distinct session has its own settlement.

After encoding the sites together, the actor constructs their decisions concurrently. Each site owns its reservation solver with one HiGHS thread and a five-second construction budget. The reference controller also checks the ten-second community deadline. Stochastic site choices draw from separate streams derived from the checkpointed Torch RNG. Results return in the simulator's site order.

The simulator recipes record a failed construction as a site decision without an action. The SoftCPS adapter fills the absent slots with zeros. An operational integration with supervision can explicitly select `reservation_failure: verified_fallback` to use a certified command when the initial reservation was available. Decision traces distinguish those commands from decisions supplied by the actor.

### Replaying the Chapter 7 household policy

The [household evaluation recipe](../../configs/templates/rl/ti_marl_chapter7_household_evaluate.yaml) runs one frozen, 1,344-transition block at 15-minute resolution. Replace `seasonal-block` with the registered block name in the simulator, audit and policy settings. Replace `site-checkpoint` and `checkpoints/site.pth` with the registered weight resource and file. Match both seeds, the calendar, the schema hash and the checkpoint hash to the comparison. The extra entry in `simulator.dataset_paths` stages the checkpoint on workers. It does not select another episode.

The recipe selects the V5 choice critic and the local phase of the per-site hierarchy. The learned coordinator needs its own training and evaluation. The household actor uses only the consecutive admitted forecasts for each EV. It can prefer stationary charging near a metered export limit or a confirmed solar peak. The recipe uses a solar gain of 0.1. The gain changes the mode preference and leaves the physical reservation solver in charge of feasibility. The recipe contains no fitted weights. A change to a checkpoint tensor requires its own recorded hash.

Keep the following actor options at their defaults for this comparison. They reproduce separate research variants and do not add trainable parameters.

| Actor setting | Default | Effect when enabled |
| --- | --- | --- |
| `ev_phase_headroom_ratio` | 0 | Leaves phase capacity for an idle programme when the EV dose permits it. |
| `shared_ev_charge_margin` | false | Tests a 2% allowance for simultaneous charging on a shared phase after securing both departure optima. Requires rolling reserve. |
| `ev_tariff_delay_gain`, `ev_tariff_buffer_quarters` | 0, 0 | Prefers a cheaper published charging window with spare time before departure. |
| `ev_minimum_charge_gain` | 0 | Reduces the preference for a minimum charge that would increase target error. |
| `stationary_outlook` | `complete` | With rolling reserve, `six_hours` accepts 24 complete quarters. `available` also accepts an earlier tariff expiry with at least two consecutive published prices. |
| `stationary_community_surplus` | false | Uses admitted community export as a fallback for the solar incentive. |
| `stationary_export_feedback` | false | Reduces discharge after measured battery discharge and simultaneous site and community exports. Use `no_pv` to require zero community production. |
| `stationary_no_pv_idle_bias` | 0 | Favours idle storage when local and community PV are both zero and no immediate surplus is expected. |

### Chapter 7 charging comparisons

The [fixed-allocation recipe](../../configs/templates/rl/ti_marl_chapter7_fixed_allocation.yaml) shares PASPO's declared modes, observations, lexicographic slot order and reservation model. Select `V2-Site-Return` or `V5-Choice-Critic` with `pipeline.0.hyperparameters.method_variant`. Both learn charging power. Fixed modes and singleton power intervals contribute zero policy likelihood. The reservation protects the service attainable under the declared modes. An idle stationary battery cannot supply charging power in the continuation. PASPO preparation archives for the shared domain use schema `paspo-debias-v4`.

The [charger-only recipe](../../configs/templates/rl/ti_marl_chapter7_charger_only.yaml) uses the same EV-first Local RBC dispatch and typed port limits as GNN-DT. TI-MARL constructs the EV proposal with the rule evaluated at zero EV power, then verifies any changed combined dispatch after the rule processes the learned EV proposal. The continuation cannot use future discharge or programme starts controlled by the rule to increase protected EV service. It accounts for already committed cycles and reserves against future discretionary rule commands within their declared bounds. If the combined request cannot be verified, the admitted Local RBC commands at zero EV power are submitted and the learned charger decisions are excluded from PPO. The common action audit checks the combined request against its unrestricted service reference.

The matched panels carry observation age, estimation and quality, supported fault indicators and the original forecast quality codes. The policy outlook uses permitted site-meter data and causally delivered forecasts assigned to that site. The reservation can also use its declared safety inputs. The expanded inputs require new restricted-policy checkpoints and GNN-DT graph archives. PASPO preparation archives retain their existing format.

An EV commitment can outlive a removed connector. While the owner site is active, the compiler carries the unresolved commitment as an idle-only group with no command or electrical capacity. The reward ledger carries the last measured shortfall until the same service resumes or the scheduled interval is due, when it accounts for the protected shortfall and tolerance band once. SoftCPS supplies the current session ID where available. Legacy handovers require the same vehicle, scheduled deadline and requested charge target. Clone declarations include configured charger rating overrides, and a declared power bound that disagrees with the observed hardware bound disables the affected port.

The two recipes are development configurations. They have unit and synthetic coverage. The campaign calendar, selected validation recipes and SoftCPS deployment results remain to be verified.

### Training one policy across communities

For Chapter 7, pass an ordered `training.community_episodes` calendar of assembled schemas. Each row selects one community, one inclusive window and one exogenous seed. Keep the union of the active and joining sites' typed interfaces and bindings in the stage's usual registry. The base `simulator` settings describe the optional deterministic evaluation episode. `training.episodes` is inferred from the calendar when omitted.

```yaml
training:
  community_episodes:
    - community_id: training-01
      dataset_path: datasets/chapter7/training-01/schema.json
      simulation_start_time_step: 0
      simulation_end_time_step: 480
      random_seed: 41
      topology_mode: dynamic
      bootstrap_on_end: true
    - community_id: training-02
      dataset_path: datasets/chapter7/training-02/schema.json
      simulation_start_time_step: 0
      simulation_end_time_step: 672
      random_seed: 42
```

Use the community builder to choose eligible windows, members, initial state and events before starting the job. A 480-transition episode needs 481 state points. Set `bootstrap_on_end` for an artificial cut that has a valid last observation inside the same clean segment. Leave it at `false` at a genuine terminal or clean-segment boundary. A per-episode forecast archive uses that schema's own clock. Each case records its input digest and the job records a digest over the ordered cases.

The actor, critic and optimizers live across episodes. The simulator, typed bindings, health, forecast history, service state and PPO rollout follow their own episode. Omit `reference_sites` to use each community's initial population throughout its episode. A checkpoint can initialize weights in a new calendar. Exact episode resume requires a verified continuation of the calendar and is unavailable for this mode.

Chapter 7 uses stationary storage, charging and deferrable programmes. The current SoftCPS adapter requires a declared profile to certify each controllable asset. Active HVAC, thermal-storage slots and variable-efficiency charging profiles without a supported envelope are rejected before use.

### Two EVs sharing a household connection

The experimental V5-Choice-Critic household readout takes each EV's state, target and departure from its own charger. The two EVs share a continuous power policy. The stationary battery and appliance have separate readouts under the same electrical reservation. The appliance sees surplus solar at the proposed start as well as the mean over its cycle. The quarter-hour study transfers the width-128 EV policy and fits the household readouts from realised episode returns, without demonstrations. The short-episode objective prices newly stored energy above each EV target at €0.05/kWh. Valuing end-of-episode stationary battery deficit at its agreed refill cost is an optional reward term.

To evaluate a saved household checkpoint, generate the test inputs from the Core-30 Normal 2023 schema. The generator writes to the output directory and keeps the source dataset intact.

```bash
python -m scripts.ti_marl_household.fixture /tmp/ti-marl-house \
  --schema /path/to/core_30_normal.json --checkpoint /path/to/latest_checkpoint.pth \
  --case 284 --service-tolerance 0.001 --departure-margin 900
algorithms-job --config /tmp/ti-marl-house/job.yaml --job_id household-evaluation --base-dir /tmp/ti-marl-jobs
```

## Legacy controller

The remaining sections document the original controller and its optional training extensions. Existing jobs select it through `method_variant: legacy` or by omitting the variant.

`TIMARL` is a first-class Algorithms agent that compiles deployment-neutral
typed runtime frames into a health-aware local control interface.
Its first learning family is PPO with a shared decentralised actor. Two
explicit training variants isolate the value of centralised training:

- `backbone.name: ppo` with `critic.kind: local` (TI-PPO);
- `backbone.name: mappo` with `critic.kind: set` (TI-MAPPO).

Both deploy exactly the same local actor contract. The critic is training-only.

## Runtime boundary

The Simulator owns runtime facts and actual execution:

- `entity_v1` observations;
- additive `runtime_status_v1` evidence;
- additive `entity_action_execution_v1` feedback;
- applied topology events.

The typed interface compiler (TIC) owns control meaning:

- discovery and owner/session binding;
- health derivation and recovery hysteresis;
- dependency closure and valid ports;
- dynamic bound contraction and local degraded modes;
- local feasibility projection and fallback.

The TIC is deliberately **not** a neural network and contains no learned
weights.  It deterministically converts the registered typed interfaces and
runtime facts into an immutable `InterfaceSnapshot`.  The learned boundary
starts only after that snapshot:

```text
typed_agent_interface_v1 + TypedRuntimeFrame
                    ↓
       deterministic TIC compilation
  (health, validity, bounds and constraints)
                    ↓
       neural hierarchical encoder
 (observation → channel → sensor → local latent)
                    ↓
        neural grouped action actor
       (categorical mode + Beta fraction)
                    ↓
     deterministic local feasibility
                    ↓
          adapter action command
```

The actor and encoder are trained jointly and share parameters across
compatible agents and asset instances. The critic is either a shared local
critic or a centralised variable-set critic. It is a separate neural component
used only during training; neither it nor privileged training context belongs
to the deployment bundle.

The learned encoder does not infer signal identity from numeric values alone.
Each observation carries an explicit instance-free semantic family (for
example local load, local PV, price, EV SoC or grid constraint), sensor type,
channel type, unit, scope, use, health and an exact deterministic observation
fingerprint.  Sensor and asset instance IDs are deliberately absent. Thus an
equal-valued load and PV sample remain distinguishable, while adding
`charger_2` reuses the parameters of the known charger type instead of growing
the model. Unknown semantic families fail before action selection and require
an explicit contract/model migration.

`fault_mode` is retained as evidence. It is never treated as a Simulator
health label and there is deliberately no universal `fault_mode → HealthState`
mapping.

## Package map

```text
contracts/   immutable object model, enums and compatibility signatures
compiler/    discovery, binding, health derivation, closure and snapshots
policy/      type-shared relational actor plus local and set critics
learning/    stable-ID rollout/GAE and hybrid-action PPO optimisation
runtime/     local projection, CityLearn codec and buffered typed traces
agent.py     BaseAgent, checkpoint and artifact integration
```

The public algorithm name is `TIMARL`. It requires one standalone pipeline
stage with `simulator.interface: entity`, `central_agent: false` and a static
or dynamic topology. `TIMARL.supports_dynamic_topology` and
`TIMARL.handles_cross_topology_transitions` are both true.

The public registry is a directory containing one
`typed_agent_interface_v1` YAML per formally registered member. Each file is
technology-neutral and declares agent role/type, nested sensor → channel →
observation contracts, actuator ports with exact dependencies, constraints
and fallback. Community data is an ordinary `scope: community` sensor.

There is no runtime support for the retired global document or split contract.
Runs use only:

```yaml
hyperparameters:
  contract_version: ti_marl_v1
  typed_interfaces_dir: /local/path/generated_interfaces
  interface_polling: false
  simulator_bindings_path: /local/path/generated_interfaces/technology_bindings/simulator.yaml
  backbone: {name: mappo}  # or ppo
  actor:
    group_context_kind: action_conditioned  # or local
    deterministic_mode_strategy: expected_signed
    deterministic_expected_signed_gain_by_group_type:
      stationary_storage: 2.0  # optional deterministic calibration; default 1.0
  critic: {kind: set}      # local when backbone.name is ppo
  policy_credit_assignment: typed_group  # or joint_agent
  # Optional strict fine-tuning boundary:
  actor_update_scope: selected_group_heads
  actor_update_group_types: [ev_session]
```

Every observation is classified as policy input, safety dependency, runtime
bound, trace-only or excluded with a reason. Profiles fill compact defaults;
the resolved registry expands every default for review and checkpoints.
Trace-only samples remain in snapshots/traces but are filtered before the
actor. Runtime unit, shape and finite-value mismatches invalidate the sample
and trigger declared local safety instead of being coerced silently.

To pin the observations/actions exposed by a saved or live Simulator contract
into a reviewable copy of the same file:

```bash
python scripts/generate_typed_interfaces.py \
  --config /path/to/entity_run.yaml \
  --output /local/path/generated_interfaces
```

Generation writes one file per member, `observation_coverage.csv` and
`interface_manifest.json`; every YAML is reloaded and validated. The optional
`technology_bindings/simulator.yaml` is generated separately and is never part
of an agent's public interface. Simulator
bindings are confined to `SimulatorAdapter`; logical observation names may
deliberately coincide when no translation is necessary. MQTT, Modbus or API gateways map to
the same `TypedRuntimeFrame`, `TypedActionCommand` and execution feedback
contracts.

The generator obtains physical charger/storage bounds and electrical-service
constraints from the selected dataset when they are declared. It never fills
unknown site or phase limits with invented defaults. The resolved registry
expands the compact profile-based YAML for audit.

For a deliberately synthetic development scenario, `simulator.building_ids`
may select a dataset subset and `simulator.electrical_service_overrides_path`
may supply an external `electrical_service_overrides_v1` contract.  The runner
applies that contract only to an in-memory schema copy, refuses to replace a
different electrical-service fact already present in the dataset, and never
modifies `schema.json`.  Such overlays and the interfaces generated from them
are experimental inputs and remain under ignored local run paths.

Experiment configurations are intentionally not stored here. Campaign YAML,
checkpoints, traces and scorecards remain under ignored local experiment/run
paths.

## Action semantics

The action groups are stationary storage, charger/EV session and
deferrable start. The actor selects one valid categorical port and, where
applicable, a Beta-distributed fraction in `[0, 1]`. The fraction is relative
to the currently compiled port; its dynamic bound is applied exactly once by
the CityLearn codec.

Before action encoding, the analytic projector enforces compiled validity,
causal EV service, deferrable must-start and joint local import/export
headroom.  Total and per-phase constraints are kept separate and projected
using each action group's declared phase incidence.  A deferrable `START` is
treated as a binary first-step demand rather than a fractionally scalable
action.  Optional headroom reserve absorbs explicitly configured uncertainty;
it is zero by default. A deployment-neutral
`deferrable_service_margin_seconds` can force a mandatory cycle to start before
its last admissible instant, leaving time to survive a later headroom conflict;
it is also zero by default and every early start is recorded as a safety
intervention. Mandatory EV charging and indivisible deferrable starts share
the same headroom reservation queue ordered by their physical time-to-service
deadline. A binary start is admitted only in full; it cannot consume a partial
reservation that the actuator cannot execute. The projector performs no
community optimisation. Raw and final bundles plus interventions remain in
the typed trace.

Deterministic evaluation also forwards read-only transitions to TI-MARL, so
tracing never requires a policy or critic update. Every transition is buffered;
complete value-bearing snapshots are stored only at the configured interval or
on health/topology events. This keeps deterministic auditability available
without turning `snapshot_interval` into an accidental per-step export.

Both PPO variants support normalized value targets and a Huber critic loss so large
service penalties remain visible without numerically dominating every critic
update. PPO ratio clipping, approximate KL, clip fraction, explained variance
and finite-gradient guards are reported explicitly. These options stabilize
learning; they do not change reward or feasibility semantics.

Shared policies may use `advantage_normalization: per_agent` so a building with
many EV service terms does not set the scale of every other building's policy
gradient. Exploration can likewise be assigned by typed action family through
`entropy_coeff_by_group_type`: for example, stationary storage can retain more
entropy while EV and deferrable decisions remain conservative. The default is
the original global normalization and one shared entropy coefficient.

`policy_credit_assignment: typed_group` uses the interface dependency graph
for actor credit. PPO clipping is applied to each stored action-group
log-probability instead of one joint agent ratio, and a penalty is routed only
to the typed family that can cause it: EV service evidence does not directly
update storage or deferrable choices, for example. Every group still receives
the complete economic and shared-grid reward. A parameter-shared typed group
critic supplies the matching baseline while the centralized set critic still
learns the authoritative total member return. Both critics accept variable
populations and asset counts. Typed routing changes the actor estimator and is
reported as a separate experimental ablation.
`joint_agent` remains the backward-compatible default.

For a selective fine-tuning stage, `ppo_policy_group_types` restricts the PPO
surrogate and entropy objectives to the listed typed action families. For
example, `[ev_session]` lets the EV policy respond to new economic evidence
without also rewarding stationary-storage or deferrable decisions from that
rollout. Both critics continue to learn from every transition, and explicitly
configured planner/anchor objectives remain active. Because the encoder is
shared, this is an objective-level restriction rather than a claim that the
other neural outputs cannot move; pair it with per-group policy anchors when
those outputs must be retained. The option requires typed-group credit and is
unset by default, preserving the previous behavior.

When exact preservation is required, use
`actor_update_scope: selected_group_heads` together with
`actor_update_group_types`. The actor optimizer then owns only the categorical
and Beta heads of those typed action families; the shared typed encoder,
cross-group interaction and every other action head remain bit-for-bit frozen.
Training reports the authorized parameter count and stores the scope in the
checkpoint. Optimizer state cannot be restored across different scopes, so a
selective stage resumed from a general checkpoint must set
`restore_optimizers: false`. The default scope is `all`.

With typed-group credit, the optional
`exclude_intervened_actions_from_policy_loss: true` makes PPO aware of the
local safety shield. If feasibility changes a sampled mode or fraction, the
resulting transition still trains both critics, but that action group is
excluded from the PPO ratio because the sampled action was not the action that
produced the observed return. Raw and final actions remain available in traces,
and training reports intervened and eligible policy-sample counts. The option
is false by default and requires `policy_credit_assignment: typed_group` so an
intervention in one asset does not unnecessarily mask every action of its
building.

`intervention_distillation_coeff` optionally adds a typed auxiliary loss only
for those masked groups. The target is the final locally feasible decision,
so the shared actor can internalize recurring shield corrections without
claiming that the raw action earned the transition reward. A zero coefficient
is the default. A positive value requires intervention-aware masking; the
projector remains authoritative and the distillation target never performs
community optimization.

For explicit fine-tuning stages, `policy_anchor_reset_on_resume: true` resets
the frozen anchor after loading the actor so the regularizer protects the
resumed checkpoint rather than an older anchor stored inside it. It is false
by default and does not affect ordinary checkpoint restoration.

With typed-group credit, `policy_anchor_coeff_by_group_type` can protect only
selected action families while another family is fine-tuned. Entries override
the scalar `policy_anchor_coeff`; omitted families inherit that scalar, so a
zero scalar plus `{ev_session: 0.1, deferrable: 0.1}` leaves stationary storage
free to learn while resisting collateral drift in EV and deferrable actions.
The anchor also covers locally intervened groups: those actions remain excluded
from the PPO ratio, but their policy distribution must not drift merely because
the safety projector was authoritative. Metrics report the coefficient and
anchor loss per configured group type.

Deterministic replay can use `actor.deterministic_mode_strategy: expected_signed`
to preserve the signed mean of a charge/idle/discharge policy instead of reducing
it to a hard categorical argmax.  The optional
`deterministic_mode_strategy_by_group_type` mapping overrides that choice for a
typed action family.  This permits, for example, smooth stationary-battery
dispatch while EV sessions retain categorical decisions, without changing the
learned weights or the stochastic policy used during training.
`deterministic_expected_signed_gain_by_group_type` can calibrate the magnitude
of that signed mean for a declared action family; `1.0` preserves the exact
policy mean and the result is always clipped to the port fraction range before
the feasibility layer applies physical and safety constraints.
`deterministic_expected_signed_deadband_by_group_type` can then map a
small signed fraction back to `IDLE`, suppressing low-confidence chatter and
avoidable cycling without changing stochastic training. Both mappings are
typed, deterministic-replay parameters and default to no alteration.
For an `argmax` family,
`deterministic_non_idle_logit_margin_by_group_type` can additionally require a
configured logit advantage over `IDLE` before accepting a learned non-idle
action.  Safety and service feasibility remain authoritative and can still
introduce the minimum necessary action afterwards.

Runtime diagnostics report cumulative per-episode `raw_mode_*_rate` and
`final_mode_*_rate` values for every typed action family. These distinguish
decisions made by the actor from charge/start actions introduced by safety and
feasibility, preventing a shield-only controller from being misreported as a
learned policy improvement.

For sub-hourly datasets, `discount_timebase_seconds` interprets `gamma` and
`gae_lambda` against a physical reference period instead of silently applying
hourly-looking values at every 15-minute transition.  The resolved effective
discounts and runtime step duration are exported in checkpoints and training
diagnostics.  Omitting the option preserves the historical step-based
semantics exactly.

`ev_planning` is an optional deployment-causal auxiliary objective for the EV
actor.  It derives auditable targets only from typed observations available to
the deployed policy: confirmed connection, service deficit, time to departure,
charger capability, the current tariff and explicitly declared price
forecasts before departure.  It never consumes future Simulator state and
never emits a runtime action.  The categorical loss teaches when to choose
`CHARGE_EV` or `IDLE`; a separate continuous loss teaches the requested charge
fraction.  Targets are balanced first by action mode and then by causal reason
so abundant idle instants cannot erase cheap or urgent charging examples.

A small bounded reservoir, configured with
`replay_capacity_per_reason` and `replay_samples_per_reason`, retains auxiliary
examples independently for cheap charging, urgent charging and deliberate
waiting.  This prevents rare EV decisions from being forgotten after an early
charge changes the subsequent on-policy state distribution.  Only the causal
auxiliary loss uses this reservoir: PPO ratios, advantages, critics and rewards
remain strictly on-policy.  Reservoir snapshots retain only policy-visible
typed observations, action groups and agent metadata; compiler evidence and
constraints that the actor never reads are not duplicated. Reservoir contents
and seen counts round-trip in a training checkpoint and are omitted when replay
restoration is disabled.
`ev_actor_charge_ownership_rate`, `ev_projector_charge_takeover_rate`, target
coverage and per-mode recall make the division between learned control and the
safety shield measurable.

`ev_planning.opportunity_value_kind` keeps tariff comparison as the default.
The opt-in `community_marginal_import` mode instead pairs typed tariff and
community-net forecasts at the same horizons and values only the incremental
positive grid import created by charging. A charge fully absorbed by existing
community export therefore has zero marginal grid cost; a charge that crosses
from export into import pays only for the importing fraction. Missing current
or paired forecast community evidence produces no auxiliary target, leaving
PPO and the local safety shield in control. This is a training signal, not a
community optimization rule inside feasibility.

V2G targets use the same settlement-aware avoided-import value, round-trip
replacement cost and inflexible-demand cap as the feasibility shield. Thus the
auxiliary learner is not rewarded for an action that the runtime guard must
reject, nor for discharging one flexible asset merely to feed another.

The local feasibility shield independently protects EV service and V2G value.
`enforce_ev_discharge_reserve` contracts a discharge so the *post-action* SoC,
including charger efficiency and physical step duration, cannot cross the
declared departure reserve. This closes the one-step overshoot that a
pre-action SoC check cannot detect. `ev_service_strategy` remains an explicit
ablation: `minimum_average` spreads unavoidable service energy, while
`just_in_time` leaves scheduling to the actor until delaying further would make
the target infeasible. `ev_service_jit_buffer_seconds` reserves a physical-time
delivery buffer before that mathematical deadline, protecting service and
smoothing against late grid/phase headroom scarcity without depending on the
dataset time-step size. `ev_service_jit_minimum_average_fraction` optionally
keeps a small fraction of the minimum-average service rate active before the
JIT deadline. This spreads correlated EV risk while preserving most of the
actor's freedom to select cheap charging periods; zero preserves pure JIT.

When `protect_ev_service_target` is enabled, the projector also caps each
charging step at the energy still required to reach the declared departure
SoC. The bound uses typed battery-side energy, charger efficiency and physical
step duration, never reduces a mandatory service floor, and records every
intervention. This prevents the actor from buying energy beyond the user's
requested service while leaving V2G and later charging decisions explicit.

When `enforce_ev_economic_guard` is enabled, V2G requires a current typed
tariff, a declared tariff forecast before departure and a causal net margin
after round-trip efficiency. The minimum margin and optional degradation cost
are configured separately. The avoided-import value ratio defaults to the
configured community-settlement ratio when that market is enabled, so locally
traded energy is not silently valued at the full grid tariff. V2G is capped by
the inflexible local demand derived from non-shiftable load minus PV; flexible
charging cannot create demand that justifies simultaneous EV discharge. The
guard can be disabled explicitly for paired legacy ablations, but unknown
price, reserve or capability data fail safely.

`storage_planning` is the corresponding optional causal auxiliary for
stationary batteries. It uses only typed storage SoC/capability, local net
exchange, the current tariff, and explicitly declared tariff forecasts. It
labels local-PV capture, materially cheap charging, materially expensive
import-offset discharge, and deliberate idle decisions. The labels train the
shared neural actor but never issue runtime commands; compiled bounds and the
local feasibility projector remain authoritative. As with EV planning, rare
storage modes use a reason-stratified bounded reservoir that is isolated from
the on-policy PPO rollout and round-trips in training checkpoints. Keeping the
block disabled gives the exact pure TI-MAPPO ablation.

The default `price_regime_kind: strict_extrema` preserves the original
conservative rule, which acts only when the current tariff is at the edge of
all declared forecasts. `relative_forecast` is a broader but still causal
alternative: it classifies the current tariff relative to the mean, minimum,
maximum and spread of those forecasts, then retains a separate absolute
`minimum_price_spread` gate. Optional opportunity scaling changes only the
supervised fraction target. Neither regime reads realized future prices or
bypasses the actor, typed bounds, health closure or feasibility projection.

An optional typed behavior-cloning warm start can execute deterministic
`RBCSmartPolicy` actions for complete demonstration episodes and decode those
actions back into the same valid typed action groups used by the actor.  It
pretrains only the shared actor before PPO begins: demonstration transitions
never enter the PPO rollout, the central critic is not trained by the teacher,
and the teacher never mixes actions into an on-policy episode.  After
pretraining, full demonstration snapshots are discarded; checkpoints retain
only the learned actor and an auditable summary of the warm start.  This is an
initialisation strategy, not evidence that TI-MARL outperforms its teacher.

The default `actor.group_context_kind: local` decodes every local action group
from the shared agent latent plus its group type.  The optional
`action_conditioned` variant lets each group query the same typed observation
tokens again before the groups interact.  Four instance-free structural
relations distinguish observations owned by that module, other observations,
local observations and community observations.  It does not embed concrete
building or asset IDs, so adding agents or another instance of a known asset
type still does not resize the actor.  The selected context kind is part of the
checkpoint architecture contract and cannot be changed silently on restore.

SMART demonstrations are strongly mode-imbalanced because `IDLE` is normally
far more common than charge, discharge or start.  The warm start may therefore
apply bounded inverse-frequency weights independently within each action-group
type using `balance_action_modes`, `mode_balance_exponent` and
`max_mode_weight`.  Counts and effective weights are exported as diagnostics.
`balanced_loss_kind: hierarchical_mode_mean` is the stronger alternative: it
averages examples within each mode, modes within each typed action family, and
then the families. This prevents frequent `IDLE` labels from erasing rare but
important charge, discharge and start decisions while keeping each typed
family equally represented.
An optional final `calibration_epochs` phase then optimises the original,
unweighted demonstration likelihood (at `calibration_learning_rate`) to restore
the observed action prior after rare-mode representation learning. Balanced and
calibration losses/batches are reported separately. These settings alter only
actor initialisation; they do not reweight PPO rewards or the subsequent
on-policy objective.

During PPO updates, observation, channel, sensor, agent and action-group sets
from the rollout are packed by stable indices and evaluated in batches. This
preserves the same typed set reductions and hybrid-action densities while
avoiding per-observation device transfers and discarded runtime bundles.
Runtime actor inference also encodes every active agent in one packed call;
static typed identity features are cached without caching values or health.
Update duration and evaluated samples per second are exported with the training
diagnostics.

Initial fail-safe closure also isolates invalid site meters and actuator
channels, blocks charge/EV-V2G/deferrable start during a grid outage, preserves
reliable stationary discharge, prioritises safe EV service under uncertain
SoC/schedule, and falls back to local-only control when community telemetry is
lost.

## Population and topology semantics

- Stable Simulator building order is preserved for actions and rewards.
- A new agent has no predecessor in GAE.
- A removed agent receives an individual terminal transition.
- Surviving agents bootstrap across a topology change.
- A topology change does not resize actor or critic parameters or clear the
  rollout.
- Charger session replacement rebinds the EV identity without retaining a
  stale session entity.

## Persistence

`ti_marl_checkpoint_v1` stores model/optimizer state, the rollout, RNG state,
normalisers/compiler state, resolved configuration, versions and compatibility
hashes. It also pins the backbone and critic kind, so a TI-PPO checkpoint cannot
be loaded accidentally into TI-MAPPO or vice versa. A checkpoint may be
restored into another composition when its composition-independent
compatibility signature matches.

A compiler-version change is rejected by default.  A diagnostic or migration
run must opt in explicitly with `allow_checkpoint_compiler_migration: true`,
and all contract, schema, type-registry and health-rule hashes must still
match.  The option is not an implicit compatibility bypass.

Traces use buffered gzip JSONL chunks and content-addressed snapshot
deduplication. Every transition references complete current/next snapshots
and records Simulator-reported execution. Exported bundles use
`format: ti_marl_torch` and remain `deployable: false` in the first cut. A
separate actor-only deployment handoff contains the TIC contracts, health,
feasibility, normalisation and compatibility signature, never the critic.

## Verification

Focused tests live in:

- `tests/test_ti_marl_compiler.py`;
- `tests/test_ti_marl_policy_runtime.py`;
- `tests/test_ti_marl_runtime_contracts.py`;
- `tests/e2e/test_ti_marl_high_frequency_stress.py`;
- `tests/e2e/test_ti_marl_vertical_slice.py`.

The real-Simulator vertical slice combines multiple buildings and local asset
types, member join/leave, sensor/actuator/asset/community failures, a long
`stuck` event, recovery hysteresis, fixed parameter count, training across
topology changes and command-to-execution trace reconciliation.

Dataset bindings can be replayed without training:

```bash
python scripts/validate_ti_marl_interfaces.py \
  --config /path/to/entity_run.yaml \
  --interfaces-dir /local/path/generated_interfaces \
  --simulator-bindings /local/path/generated_interfaces/technology_bindings/simulator.yaml
```

Algorithms loads the installed SoftCPS Simulator. The release pins 3.0.1. The earlier Core-30 weekly evaluations used 2.1.1. Record the package version alongside each comparison.

For experiment design, see the [lessons from long runs](../../docs/learning-experience.md). The protocol tools separate simulator and neural seeds and fingerprint paired evaluation inputs.
