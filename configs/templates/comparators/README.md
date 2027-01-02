# Chapter 7 comparators

The recipes use the common Algorithms job and the SoftCPS entity interface. Each YAML contains one controller. The Core-30 paths and episode dates are development examples. The campaign supplies the final dataset, typed bindings, calibration, episode calendar and selected settings. The seasonal comparison reconstructs its common initial state from the BAU history.

The nominal recipes request price, non-shiftable demand and solar generation in `observation["forecasts"]`. The current step is the first of 96 quarter-hour slots. The typed comparators and TI-MARL share the same validity masks, tariff publication rules and observation permissions. BAU and the weekly and annual MILP references use this window for independent action auditing only. BAU keeps its original rules and each MILP retains its full planning horizon.

For Smart and Community validation under known faults, keep the causal window. SoftCPS 3.2.1 applies the relevant faults before delivery, so no additional Predictor files are needed. For confirmation, remove `forecast_observations` from the stage and supply the received Predictor archive to the policy and audit as required by the protocol. Earlier archive-based configurations also work without the stage setting.

For a nominal evaluation with a comparator that uses the shared typed view, `issued_forecasts_path` can name a `*.nominal-forecasts.json` preparation file in the registered dataset root. It contains `version: algorithms.nominal-forecast-preparation.v1`, the inclusive `first_step` and `last_step`, and the `archive_sha256` of the original JSONL. Include the dataset `schema.json`, `forecast-history/schema.json` and its warm-up meter and price files, and `forecast-calibration.json`. The worker writes the forecasts in its temporary storage and checks the expected hash before starting evaluation. Disturbed confirmation still uses the publisher's received archive.

For nominal LocalMPC with `forecast_candidate: previous_day`, `issued_forecasts_path` can name a `*.nominal-mpc-forecasts.json` file in the registered dataset root. Set `version` to `algorithms.nominal-mpc-preparation.v1`, `forecast_candidate` to `previous_day`, `reference_preparation` to the filename of the common preparation in the same directory, and `archive_sha256` to the SHA-256 of the prepared MPC JSONL. The worker reconstructs and checks both archives. For the perfect forecast use the same preparation and supply the measured continuation when the evaluation reaches the end of the dataset.

For a sensitivity analysis, set `reserve_slack_eur_per_kwh` to price relaxation of the forecast margins while retaining the electrical ratings. Use the same penalty in the issued and perfect forecast variants. An operating profile already defines its own reserve penalty.

| Recipe | Controller and inputs |
| --- | --- |
| `bau.yaml`, `bau-week.yaml` | BAU with the user's EV departure target, immediate programme starts and local battery self-consumption. The weekly recipe produces the common starting-state reference. |
| `local-rbc.yaml`, `community-rbc.yaml` | The same local price, service and battery rules, including reduction requests. Community RBC also observes the published community consumption, generation and shared-energy measurements. Each site sizes its actions using these aggregates, its own issued forecasts and its earlier selections. |
| `constructor-price-rule.yaml` | Local RBC preferences applied in the reservation constructor's order. Each mode is chosen within its admissible set and each power is restricted to the verified interval. |
| `local-mpc.yaml`, `local-mpc-perfect-forecast.yaml` | Each site replans over 24 hours on every step. For a later departure it reserves the energy that could no longer be delivered after the horizon, using the declared maximum charging rate and efficiency. The perfect-forecast variant sees realised future demand and PV. |
| `weekly-oracle.yaml` | Community MILP over a week and one follow-up day. The first objective minimises missing EV and mandatory programme energy in kWh. The economic phase preserves that service and the terminal battery inventory. Its decision record distinguishes a proven optimum, a solution within tolerance and a time-limited incumbent for the eight-day model. The seven-day, stock-adjusted bill has no lower-bound certificate. |
| `annual-site-service.yaml` | Stage 4 service-only MILP for each restricted site over the continuous 2025 record. It checks the site’s declared phase and total ratings, including its time-dependent import rating. A certified physical replay requires a measured BAU handover. |
| `mappo.yaml`, `mat.yaml` | MAPPO uses 256-unit local networks. MAT uses a 128-unit Transformer and conditions each site's decision on its own observations and the proposals from preceding sites. Both have a central value function. |
| `maddpg.yaml`, `matd3.yaml` | Per-site actors, central critics and joint replay of the original proposals. MATD3 adds twin critics, target smoothing and delayed updates. Train on a fixed inventory. For a changed-inventory panel, load the checkpoint with `job.profile: evaluate` and `simulator.topology_mode: dynamic`. New sites and equipment receive BAU proposals. The action log identifies them. |
| `padded-mappo.yaml` | Shared two-layer actor (256 units, GELU and layer normalisation) and a central critic that mean-pools present equipment within each site, then averages site embeddings. The critic pairs each slot with its grid, phase and subgroup limits. Select `critic_pooling: legacy_site` to load a checkpoint from the earlier critic that processed each flattened site row. Presence indicators cover one PV installation, one stationary battery, 18 chargers and three appliances. PV is observation-only. Sites exceeding the capacities use BAU. Checkpoints from the earlier layout require retraining. |
| `mappo-lagrangian.yaml` | Entity-MAPPO representation with independent proposals, a separate cost critic and a learned multiplier on requested exceedance. |
| `gnn-dt-collect.yaml`, `gnn-dt.yaml` | Collect graphs from BAU, Local RBC or ideal optimisation in separate jobs, then fit the charging-only Decision Transformer. Local RBC controls the other equipment during evaluation. |
| `paspo-gather.yaml`, `paspo.yaml` | Gather de-biasing samples in a chronological BAU replay. Train a sequential Beta policy on a single site with explicitly fixed modes and linear power intervals. |

The mixed-action integrations reuse the published training mechanisms with a SoftCPS device adapter. The external references are the authors' [MAPPO](https://github.com/marlbenchmark/on-policy), [MAT](https://github.com/PKU-MARL/Multi-Agent-Transformer), [MADDPG and MATD3](https://github.com/marlbenchmark/off-policy) and [MAPPO-Lagrangian paper](https://doi.org/10.1016/j.artint.2023.103905).

GNN-DT combines graph encoders for state and action, causal return/state/action tokens and a per-EV dot-product output. The SoftCPS version uses local equipment graphs and unidirectional charging. PASPO applies conditional Beta distributions to the fixed-mode site's power intervals using the shared reservation solver. Both need their own Algorithms checkpoints for evaluation. [GNN-DT authors' implementation](https://github.com/StavrosOrf/DT4EVs/blob/8b327d122efe13678df1dc74c42c673ce33541d9/DT/models/gnn_emb_decision_transformer.py) · [PASPO authors' implementation](https://github.com/niklasdbs/paspo/blob/81c65cd6046edd1507753819c1184169aa641d29/src/action_distributions/generic_autoregressive_distribution.py)

## Run a recipe

Use the image tag built from the same Algorithms revision. Check the configuration before mounting any data.

```sh
recipe=configs/templates/comparators/mappo.yaml
docker run --rm "$IMAGE" --config "$recipe" --validate
docker run --rm -v "$PWD/datasets:/app/datasets:ro" -v "$PWD/runs:/data" \
  "$IMAGE" --config "$recipe" --job_id chapter7-mappo
```

The Chapter 7 MADDPG recipe selects `ThesisMADDPG` and uses one simulator per learner to preserve its typed proposal and reward records. The separate `MADDPG` recipe supports [parallel collection](../../../docs/runtime/agents.md#training-with-several-simulators).

The second command requires the selected dataset, its typed inventory and the input archives named by the recipe. Use `--set pipeline.0.hyperparameters.actor_lr=0.0001` to select another MAPPO learning rate. The examples fix `simulator.random_seed` at 22 so changing `training.seed` alone preserves the exogenous seed. Padded MAPPO and MAPPO-Lagrangian count the active sites at the first observation of each episode and retain that denominator through membership changes. An explicit `reference_sites` asserts the expected count. Other learned methods that require this field take the initial population as an integer. The resolved job configuration records the effective settings. Checkpoints resume training. For serving, export the evaluated controller with its decision inputs and action decoder. [Inference bundle contract](../../../docs/inference_bundle.md#chapter-7-entity-input).

Every recipe enables `tracking.action_audit`. Keep the audit bindings, forecast information, service tolerance and margins common across paired runs. The audit writes measurement counts and coverage to `results/action-audit/`. An inconclusive continuation check is reported as `unknown`. The seasonal run reports the week and its follow-up separately. Audit time is recorded separately from controller inference.

Standalone Local RBC (Smart) and Community RBC use `tracking.action_audit_scope: electrical` by default. They measure requested and applied electrical excess and corrections, counting future service checks as `not_checked`. Use `tracking.action_audit_scope: full` to assess future feasibility or reproduce older full-audit runs. This choice is independent of the export setting.

The Local RBC, Community RBC, constructor and Local MPC templates set `tracking.action_audit_step_export` to `summary` for aggregate reporting. For disturbance recovery, use `corrections` on both the Normal and disturbed runs to retain the per-site correction status and execution coverage read by the recovery scorer. Use `full` when the analysis needs the individual commands.

The Local MPC templates also set `decision_log: summary` in the controller hyperparameters. The solver export records outcome counts and failed solves per site. In `mpc-decision-summary.json`, each site's `mip_gap` gives the count, mean and maximum of reported relative economic gaps as fractions (0.01 means 1%). It includes feasible plans returned at the time limit. Feasible plans without a finite nonnegative gap count as `unavailable`. Failed solves and steps without a solve are excluded. The mean and maximum are null when no gap is available. To combine sites, weight their means by `count`.

For controllers using the reservation model, inspect each site's `controller_interventions`. A fallback with `verified: true` used a complete command checked against the site's constraints. A fallback with `verified: false` issued idle commands because the controller could not certify a feasible action. The service and meter records show what happened after dispatch.

The standard and Union builds use SoftCPS 3.2.1 and validate the bundled recipes and their stage implementations. The legacy Jetson image uses an older simulator. Mount the dataset and any preparation archives, calibration files or learned weights named by the recipe. Preparation writes `gnn-dt-trajectories.jsonl` or `paspo-bau-domains.json` in the job's `offline_training/` directory. Add `--set outputs.model_artifacts=bundle` when the worker only returns declared artifacts, then mount the archive in the subsequent job.

## Deterministic actor evaluation

ThesisMADDPG, ThesisMATD3 and ThesisMAPPO automatically try CUDA for their per-site FP32 actor networks. The first call compiles the Triton kernel and checks every layer against the CPU using a private probe and the first observation. Weight or CPU thread-count changes trigger fresh checks. If CUDA or Triton is unavailable, the checks fail or the kernel cannot run, the controller uses the CPU. Sampling, critics, learning and replay stay on their original devices.

Set `actor_cuda: false` under the stage's `hyperparameters` to force CPU evaluation, including on machines with CUDA. The default `true` is omitted from resolved recipes. No checkpoint conversion is required.

## LocalMPC on the simulator grid

For undisturbed quarter-hour datasets with a shared day-ahead tariff, the
two development recipes use `mpc_window_inputs_path`. Prepare one small
file per schema outside the source tree.

```sh
python -m scripts.prepare_mpc_windows SCHEMA LIBRARY_SCHEMA MARGINS.json mpc-window-inputs.json
```

The input contains the schema digest, UTC origin, frozen site margins and
one previous day of metered demand, PV and public prices. No issued JSONL
file is created. The input integrity report hashes this file alongside the
dataset. Use a history library that reaches the scenario origin on the same
15-minute UTC grid. The calibration format is shown below.

At every decision the simulator returns a 96-slot window and validity masks.
The previous day fills the initial gaps until settled history is available. The issued arm uses only settled readings. New members
have no private history at admission. Their first reading becomes available
on the following step. Prices follow the release clock, with previous-day
persistence for unpublished deliveries, including beyond the dataset end.
The perfect arm keeps the same tariff and calibration. It requests
`actual_future` for demand and PV. Only this benchmark fills the part of
the horizon beyond the episode with the measured continuation. The
simulator projects the currently installed equipment at each decision.

For a disturbed scenario, confirmation or a different candidate, remove
`forecast_observations` and replace
`mpc_window_inputs_path` with `issued_forecasts_path` and supply the
corresponding received archive. Keep independent audit inputs aligned
with the protocol. A saved policy still expects issued records in its
serving frame and does not embed any private history.

## Prepare the recipes for the campaign

Run the preparation commands from the source checkout or the standard Docker image (`--entrypoint python` for `-m scripts.…`). The installed Python package also supplies `algorithms-select-checkpoint`.

- Generate typed interfaces and bindings for the final dataset with `scripts/generate_typed_interfaces.py`. Use the same forecast method and frozen calibration across the controllers being compared. Keep the training blocks separate from validation and from the final test year. Set the number of episodes from the transition budget established by the pilot.
- Use the Local and Community RBC settings together. The thresholds in the example YAMLs are development values. Record the three candidate sets and the selected values before the test year.
- For controllers requiring an archive on an undisturbed 2025 release, prepare the common tariff archive with `python -m scripts.prepare_ti_marl_forecasts SCHEMA TARIFFS --first 0 --last 35039 --history-schema LIBRARY_SCHEMA --frozen-calibration MARGINS.json`. The library must include the same sites and reach the start of the community release on the UTC grid. The margins file maps each site to its frozen reservation calibration, for example `{"A":{"calibration_error_kw":[0.3,0.2],"calibration_end_utc":"2025-01-01T00:00:00Z"}}`. Supply measured calibration values for the campaign. Load and PV errors are in kW, and the timestamp marks the exclusive end of calibration. The publisher reads previously issued tariff estimates for the first and last 24-hour windows.
- For archive-based MPC, build the site forecasts with `python -m scripts.prepare_local_mpc_forecasts SCHEMA TARIFFS OUTPUT CANDIDATE --history-schema LIBRARY_SCHEMA`. Use `previous_day`, `four_matching_days` or `four_matching_days_with_ev`. The matched-day candidates require `--irradiance` with 96 issued values per site and quarter. The last candidate also requires `--arrivals`, a JSON mapping each site to `training_days` and `sessions`. Day offsets start at the supplied `first_day` (ISO date, UTC), or at the historical release origin by default. Each session contains its start step, exclusive end step, requested AC kWh and maximum kW. Eligible training dates are in 2023–2024 and exclude days 1–15 of February, May, August and November. Both archive-based MPC variants use the selected `forecast_candidate`, the same `issued_forecasts_path`, tariff and site margins. The EV-augmented publisher writes passive demand in `non_shiftable_kw` and anticipated EV demand in `expected_arrivals_kw`. Reissue older combined forecasts before evaluating the perfect-forecast contrast.
- The default `horizon_boundary: full_24h` uses 96 quarters even at the last scored decision. For a full 2025 release, the perfect contrast needs the next 95 measured intervals for sites still active. Set `perfect_continuation_path` to a Parquet file with `site_id`, timezone-aware `timestamp_utc`, `non_shiftable_load_kwh` and `solar_generation_kwh` per quarter. Environment preflight checks coverage. If those observations are unavailable, set `horizon_boundary: shorten_at_dataset_end` in **both** recipes for a paired sensitivity and report it separately from the 24-hour comparator.
- For a seasonal week, run `bau-week.yaml` first. Mount its `results/comparison-week.json` at the oracle's `evaluation.comparison_week.bau_result_path`. Copy the same simulator window and evaluation block to each comparator's evaluation recipe. All jobs replay the user-target BAU from dataset step zero until `start_time_step`, then switch controller in the live environment. The BAU result verifies the boundary before the first decision. The example switches on day two. For another week starting at step S, set the simulator end to S + 768 and episode length to S + 769. For the thesis campaign the dataset prefix must include the common BAU history through 2024.
- The weekly result (`comparison-week-v2`) prices 672 intervals and reports the stationary inventory adjustment separately. Supply the full 2023–2024 quarter-hour `electricity_pricing` Parquet for the mean positive training tariff. EVs already connected start from their physical SoC at handover. The next 96 intervals track the same EV sessions and programmes through departure or completion. Compare service on the matched BAU cohort, inspect pending and missing counts, and use the equal-service bill when available. Regenerate the BAU weekly reference after a schema change. The native exports also contain the BAU prefix.
- For each Stage 4 level, point `annual-site-service.yaml` to the generated community's `schema.json`. Its manifest and restricted-site registry identify the cohort. `results/annual-site-service.json` reports a certified model minimum, feasible incumbent and lower bound separately, in kWh. A failed solve leaves the minimum empty. BAU runs outside the cohort and at sites without a replayable plan. The start preview checks each programme's full profile against passive demand, PV and previously committed programmes, in the simulator's appliance order. The operating limits also check the EV power requested before charger and battery clipping, while the energy balance counts the power delivered. The recipe pads one terminal observation after the 35,040 source intervals, so the model and replay cover the same year. The audit compares each modelled site and phase rating with the simulator rating at dispatch, including both dynamic step-downs. At episode end, `replay_evidence` sums measured departure deficits against user targets and the final unserved energy of mandatory programmes. Sessions still open at year end are excluded. `replay_status` is `verified` when this sum matches the certified minimum within 0.0001 kWh and the observed site and phase powers satisfy the limits over all 35,040 intervals. `mismatch` reports an observed difference. `indeterminate` records missing evidence, including absent post-execution phase meters or unconfirmed dynamic ratings.
- For learnt controllers, save checkpoints during development. Evaluate the selection with `job.profile: evaluate`, zero training episodes, and `checkpointing.resume_training: true` plus the selected checkpoint. MAT needs a checkpoint from the encoder–decoder actor. The MADDPG and MATD3 examples allow 5376 transitions, including 5000 for warm-up. Their checkpoints save weights, targets and optimiser state. Resuming starts with a fresh replay buffer.
- The two reduced panels use the bundled `stage1-preparation-sources.json`. It binds the 30 Stage 1 site IDs, the generator's community manifest and the SHA-256 digests of the selected training data. Mount the full `pt_sites_v1` library beginning on 1 January 2023 for preparation. The published `stage1_normal` community slice begins in the 2025 test year. To register another release, run `python -m algorithms.comparators.archive_source --stage1 /data/stage1_normal/manifest.json --dataset /data/pt_sites_v1/schema.json --reduced-site PT-S0330 --output stage1-preparation-sources.json`, then set `archive_sources_path` on both preparation and training.
- **GNN-DT.** Run `gnn-dt-collect.yaml` once per teacher and eligible episode. Set `archive_teacher` to `bau`, `local_rbc` or `ideal_optimisation`, and set the simulator window, `eligible_start` and `eligible_end_exclusive` in UTC quarter-hours from the library origin. The ideal teacher uses `teacher_solver.forecast=perfect_week` and `continuation_hours=24`. It can archive up to seven days from an eight-day solve. When the remaining quota for a teacher is shorter, set `collect_transitions` to that prefix length. The teacher still receives the full physical continuation, and the budget is split exactly into thirds. Join the one-line episode files separately for `archive_split=train` and `archive_split=validation`. Training needs one third of the common community-transition budget per teacher. Seasonal validation uses days 1–14 of February, May, August and November. Day 15 can serve as validation continuation only. Fitting streams the source files and builds a temporary compressed graph index. For a full campaign, put `TMPDIR` on a writable disk volume large enough for both archives. For a single release, the teachers and fit job must share frozen operating inputs. For separate annual releases, freeze each release’s forecasts and interfaces with `--operating-inputs-report /data/inputs.json` when building the source manifest (repeat per release).
- Fit `gnn-dt.yaml` on the two `charging-graph-v4` archives. Every fifth pass produces a checkpoint and a held-out imitation diagnostic. Evaluate each candidate with `phase=evaluate` and `return_percentile` set to 50, 75 or 90. The decision-time target at each position in a block is the corresponding percentile of the residual returns in complete training blocks. Only the block position and the site's metered charging history update its sequence during operation. Keep `return_horizon_steps` fixed (96 in the recipe). Compare the eight-block validation returns of the candidate weights and return profiles across the two development seeds. Run the selector separately per seed and percentile. Record the selected percentile with the weights. For transfer, set `reference_sites` to the evaluation community’s initial site count.
- **PASPO.** The example uses Stage 1 site PT-S0330, with two three-phase chargers in `CHARGE_EV` when available. The battery and washer stay in `IDLE`. Set `coordinator_condition=neutral` for zero adjustments or `issued` for a causal 96-quarter-hour `coordinator_curve` in the site's issued-forecast record. Use that same condition, the `AllocationView` observations and the `fixed_allocation_domain` bounds, reservations and slot order for the two matched policies. Choose an eligible preparation window with enough feasible charging domains before starting the matched learned runs.
- Gather `paspo-debias-v4` with `paspo-gather.yaml` and supply the resulting `paspo-bau-domains.json` as `samples_path` in `paspo.yaml`. The first 256 full-dimensional BAU domains each require 256 accepted simplex proposals, with caps of 100,000 per domain and one million overall. A singleton has deterministic power and contributes zero log likelihood. Set `preparation_seed` or use the shared training seed. The short budget counts every BAU interval plus every PPO interval. The example allocates 672 to each. The job records the replay length, proposal count and remaining PPO allowance in `paspo-training-budget.json`. Insufficient domains or a failed fit make initialisation unavailable. For evaluation load the selected checkpoint with `phase=evaluate` and the same fixed site, modes and coordinator condition.

### Forecasts during disturbances

Stage 5 and the disturbed Stage 6 releases store physical meters and three day-ahead price estimates per issue. SoftCPS applies sensor faults and price bias when it publishes observations. The entity interface exposes five price leads. The OMIE source files describe market prices. None of these files records the 96 values and receipt time delivered to each site.

For **confirmation**, obtain the reference and selected MPC JSONL deliveries from the scenario's Predictor publisher. Each line contains `site`, `issued_at_seconds`, `received_at_seconds`, `valid_from_seconds`, `interval_seconds`, 96 values for each of `price_eur_per_kwh`, `non_shiftable_kw` and `solar_kw`, and the two frozen `calibration_error_kw` values with `calibration_end_seconds`. Missing values are JSON null. An MPC delivery also names its `mpc_candidate`. Keep the common and candidate files in the same row order, with increasing issues per site. Import them with

```sh
python -m scripts.prepare_ti_marl_forecasts SCHEMA COMMON --first 0 --last 35039 \
  --published-release RECEIVED.jsonl
python -m scripts.prepare_local_mpc_forecasts SCHEMA COMMON MPC previous_day \
  --published-release RECEIVED-MPC.jsonl
```

The supplier places `RECEIVED.jsonl.publication.json` beside its archive. Its fields are `version: algorithms.received-predictor.v1`, `publisher`, `publication_boundary: site_received_after_disturbances`, `method` (`reference` or the MPC candidate), `coverage_steps` (inclusive), and SHA-256 digests `archive_sha256`, `schema_sha256` and `events_sha256`. The MPC manifest also supplies `reference_archive_sha256`. List intervals without issues per site in `no_issue_ranges`, e.g. `{"A":[[201,204]]}`. The last delivered curve retains its original timestamps. Mount the output manifests beside the archives. The confirmation preflight checks their hashes, coverage, frozen margins, known perturbed price points, and the MPC's agreement with the common tariff and receipt history. During confirmation, policies, reservations and the action audit replay the configured reference deliveries, including gaps and delays.

For **development**, both preparation commands accept `--development-meters OBSERVED.parquet` in place of a received release. Use site-observed `site`, `step`, `non_shiftable_kw` and `solar_kw` with one row per quarter and nulls for missing readings. The matched-day MPC candidates also use observed `irradiance` (direct plus diffuse, W/m²). Supply the historical schema and frozen margins as above. The development publisher reconstructs the native district prices at their observation time. For other leads it reuses earlier issued scalar values with the same delivery time. Only the supplier's capture establishes the full curve used in confirmation.

For dynamic LocalMPC runs, set `simulator.topology_mode: dynamic` and point `simulator.dataset_path` to the topology or combined schema. Use the window inputs above or an issued archive covering every admitted site. The MPC binds active controls by site and equipment ID. Applied topology notifications identify the registered equipment model. Each decision uses the connected EV, the announced programme and the mounted site and phase ratings. A variable import contract requires a current published `available_grid_power` reading in kW. The MPC caps it at the contract ceiling and holds that value over the planning horizon. Missing PV telemetry gives a current generation interval from zero to the commissioned PV rating. The decision log records the ratings, their sources and the PV interval. Both forecast variants use the same execution rules.

An explicitly unavailable battery or charger receives zero charging and discharging power in the current decision. Other equipment remains eligible. An announced fault with unresolved measurement or actuation uncertainty, a grid outage, a missing required model or an infeasible solve produces a neutral request for that site. Stuck or clipped sensors, noise, forecast bias and schedule errors reach the controller through their observed values. The MPC retries at the next decision and reconciles running appliances from their reported phase. A stuck actuator may keep executing an earlier request. Inspect `site-*/milp_decisions.json` alongside the simulator's applied actions, service and power. Final simulator checks include event timing at reset and mid-episode, signed headroom timestamps, outages, and actuator recovery.

SoftCPS 2.2.0 supplies the executed site's net energy. On a three-phase connection its per-phase histories describe the allocation before equipment execution. An applied exceedance that needs those phase meters remains unknown. An EV removed below target before departure also needs an identified transfer, cancellation or departure outcome to settle its reward.

With the final simulator, first verify the common BAU handover, an EV and a running programme across the weekly boundary, and one electrical correction against physical meters. Reconcile the weekly oracle's decision log with the replay using `scripts/audit_weekly_oracle.py`. Reopen each learned checkpoint and compare its deterministic decisions. Measure memory with the full offline archive before fixing the GNN-DT campaign size.

## Select a Chapter 7 checkpoint

For each MAPPO, MAT, MADDPG, MATD3, Padded MAPPO or MAPPO-Lagrangian checkpoint, run one frozen evaluation job per block. Use days 1–14 of February, May, August and November in 2023 and 2024 on the UTC dataset clock. For a first step `S`, set `simulator.simulation_start_time_step=S`, `simulator.simulation_end_time_step=S+1344` and `simulator.episode_time_steps=1345` (including the terminal observation). Use `job.profile=evaluate`, `training.episodes=0`, `checkpointing.resume_training=true` and `checkpointing.checkpoint_local_path` pointing to the weights file. Keep the scenario seed, inputs, settlement and action audit matched across candidates. Fixed policies use their original static inventory. Padded MAPPO and MAPPO-Lagrangian use the 24-site validation community. The six recipes require checkpoints trained with their current observation and update schemas.

Run the selector separately for each algorithm and training seed. With the evaluation jobs for one seed under `runs/mappo-seed22/`, use

```sh
python -m algorithms.runtime.chapter7_selection --output mappo-seed22-selection.json \
  runs/mappo-seed22/*/results/validation-return/episode-*.json
```

The selector ranks the mean discounted return across the eight equally weighted blocks and reports all exact ties. The first SHA-256 in lexical order resolves a tie. Use `selected_checkpoint_sha256` as `experiment_protocol.selected_checkpoint_sha256` when loading the selected weights for the final test. Set `selection_record_path` to the mounted selection JSON and `selection_record_sha256` to its file digest. Confirmation checks the restored policy, training seed and GNN-DT return percentile against the selection. PASPO uses the conditional Beta mode for deterministic decisions in the Chapter 7 recipe.


To verify the annual origin, run the standard user-target BAU from the historical dataset origin, with `evaluation.bau_handover_time_step` set to the quarter-hour index of 2025-01-01 00:00 UTC and the episode ending after it. Mount its `results/bau-handover.json` in the annual job and set `bau_handover_path` and `bau_handover_sha256` in the MILP hyperparameters. Storage energy, connected sessions and outstanding programme state must match the measured annual reset. Without this artifact, output describes the dataset reset and physical verification remains indeterminate. SoftCPS 2.2.0 does not supply post-actuation three-phase meter readings or apply the generator’s varying `available_grid_power` column. A physical Stage 4 certificate additionally requires those readings and matching applied ratings.

### One modular policy across training communities

From the Algorithms checkout, use the dataset generator's Python environment to
prepare both Padded MAPPO and MAPPO-Lagrangian jobs from the official 280-site
split. Set the transition budget selected by the pilot and a declared training
seed. With the example path below, mount the output at `/datasets/calendar`
inside Docker.

```sh
"$GENERATOR/.venv/bin/python" -m scripts.prepare_comparator_calendar \
  --generator "$GENERATOR" --output "$CALENDAR" --mount /datasets/calendar \
  --budget "$BUDGET" --seed "$SEED" --assemble
```

Omit `--assemble` to inspect the site draws, sampled events, dates, source
hashes and total in `calendar.json` before materialising the inputs. Each
case has 12–48 initial sites and 480–672 training transitions. Its successor
stays inside the same eligible segment. The two jobs reuse the same draws.
The nominal calendar uses the series on each assembly's clock. A legacy
archive must use that same clock for issue, receipt and validity.
Supply the typed interfaces for the pool, including
future joiners. Use `--recipes DIR` to select the mounted inputs and final
diagnostic window in your two template files. Run `algorithms-job --validate`
and `--dry-run` with each generated YAML after mounting the inputs. During
training one learner keeps its parameters across communities. Each episode's
inputs, population and seed are recorded in the job.
