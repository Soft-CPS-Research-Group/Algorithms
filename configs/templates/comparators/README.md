# Chapter 7 comparators

The recipes use the common Algorithms job and the SoftCPS entity interface. Each YAML contains one controller. The Core-30 paths and the seven-day episode illustrate configuration. The campaign supplies the final dataset, typed bindings, issued forecasts, episode calendar, common initial state and selected settings.

| Recipe | Controller and inputs |
| --- | --- |
| `bau.yaml` | BAU with the user's EV departure target, immediate programme starts and local battery self-consumption. |
| `local-rbc.yaml`, `community-rbc.yaml` | The same local price, service and battery rules, including reduction requests. The community variant also receives aggregate forecasts and uses a shared budget. |
| `constructor-price-rule.yaml` | Local RBC preferences applied in the reservation constructor's order. Each mode is chosen within its admissible set and each power is restricted to the verified interval. |
| `local-mpc.yaml`, `local-mpc-perfect-forecast.yaml` | Independent 24-hour service-first MILPs, solved on every step. Both use received tariffs and current observed commitments. The perfect-forecast variant reads realised demand and PV inside its 24-hour horizon. |
| `weekly-oracle.yaml` | Community MILP for a week and its 24-hour continuation. The final battery inventory must cover the starting inventory. The decision record contains the solver gap and the model bill for the scored week. |
| `mappo.yaml`, `mat.yaml` | Fixed inputs, independent mixed equipment heads and a central value function. MAT conditions each site's action on earlier sites' proposals with causal attention. |
| `maddpg.yaml`, `matd3.yaml` | Per-site actors, central critics and joint replay of the original proposals. MATD3 adds twin critics, target smoothing and delayed updates. Train on a fixed inventory. For a changed-inventory panel, load the checkpoint with `job.profile: evaluate` and `simulator.topology_mode: dynamic`. New sites and equipment receive BAU proposals. The action log identifies them. |
| `padded-mappo.yaml` | Shared actor and a central value function over the active sites. Presence indicators mark empty per-type positions. Sites exceeding the declared capacities use BAU and appear in the diagnostic record. |
| `mappo-lagrangian.yaml` | Entity-MAPPO representation with independent proposals, a separate cost critic and a learned multiplier on requested exceedance. |
| `gnn-dt-collect.yaml`, `gnn-dt.yaml` | Collect graphs from BAU, Local RBC or ideal optimisation in separate jobs, then fit the charging-only Decision Transformer. Local RBC controls the other equipment during evaluation. |
| `paspo-gather.yaml`, `paspo.yaml` | Gather de-biasing samples in a chronological BAU replay. Train a sequential Beta policy on a single site with explicitly fixed modes and linear power intervals. |

The mixed-action integrations reuse the published training mechanisms with a SoftCPS device adapter. The external references are the authors' [MAPPO](https://github.com/marlbenchmark/on-policy), [MAT](https://github.com/PKU-MARL/Multi-Agent-Transformer), [MADDPG and MATD3](https://github.com/marlbenchmark/off-policy), [MAPPO-Lagrangian paper](https://doi.org/10.1016/j.artint.2023.103905), [GNN-DT](https://github.com/StavrosOrf/DT4EVs) and [PASPO](https://github.com/niklasdbs/paspo).

## Run a recipe

Use the image tag built from the same Algorithms revision. Check the configuration before mounting any data.

```sh
recipe=configs/templates/comparators/mappo.yaml
docker run --rm "$IMAGE" --config "$recipe" --validate
docker run --rm -v "$PWD/datasets:/app/datasets:ro" -v "$PWD/runs:/data" \
  "$IMAGE" --config "$recipe" --job_id chapter7-mappo
```

The second command requires the selected dataset, its typed inventory and the input archives named by the recipe. Use `--set pipeline.0.hyperparameters.actor_lr=0.0001` to select another MAPPO learning rate. The examples fix `simulator.random_seed` at 22 so changing `training.seed` alone preserves the exogenous seed. Set `reference_sites` to the initial active population for learned methods that take this parameter. The resolved job configuration records the effective settings. Learned checkpoints are for the Algorithms research runtime.

## Prepare the recipes for the campaign

- Generate typed interfaces and bindings for the final dataset with `scripts/generate_typed_interfaces.py`. Point all controllers using the shared observation contract to the same issued forecasts. Keep the training blocks separate from validation and from the final test year. Set the number of episodes from the transition budget established by the pilot.
- Use the Local and Community RBC settings together. The thresholds in the example YAMLs are development values. Record the three candidate sets and the selected values before the test year.
- The MPC preparation command is `python -m scripts.prepare_local_mpc_forecasts SCHEMA TARIFFS OUTPUT CANDIDATE`. The candidates are `previous_day`, `four_matching_days` and `four_matching_days_with_ev`. The second and third take an issued irradiance JSONL with the same timestamp fields and an `irradiance` vector of 96 values. The third also requires a JSON mapping site IDs to `training_days` and `sessions`. Days are zero-based offsets from the dataset start. Each session is a four-element array with start step, exclusive end step, AC energy requested in kWh and maximum charging power in kW. Set `forecast_candidate` and `issued_forecasts_path` in both MPC recipes to identify the prepared archive. Supply the full 24-hour horizon at the end of a scored week as well. Calibrate the forecast margin from the selected candidate's historical errors. The perfect-forecast contrast uses the same margin and tariffs.
- For the oracle, supply the BAU state at the start of each scored week. Use an eight-day job for each week. The service and cost phases share the solver time limit. Score the first seven days, retain the service information from the continuation and apply the thesis's adjustment for the change in energy stored at the end of the scored week.
- For learnt controllers, save checkpoints during development. Evaluate the selection with `job.profile: evaluate`, zero training episodes, and `checkpointing.resume_training: true` plus the selected checkpoint. The current off-policy checkpoint contains weights, targets and optimiser state. Resuming starts with a fresh replay buffer.
- For GNN-DT, put equal numbers of eligible community intervals from the three `GNNDTCollect` teachers in the training JSONL. For the ideal teacher set `teacher_solver.forecast: perfect_week` and `continuation_hours: 24`. The archive records one day less than that teacher's execution window. Supply an independent validation JSONL. The fit saves checkpoints and imitation error every five passes. Choose the checkpoint and return percentile on the validation rollouts. Use `phase: evaluate` to reopen it. The archive counts every community interval once, even when it contains graphs for several sites.
- For PASPO, replace the example equipment IDs with the IDs in the reduced inventory. Assign every action group its fixed mode. Pass the completed `paspo-bau-domains.json` from the preparation job to the training recipe. A capped or incomplete fit remains unavailable. Singleton controls keep their policy positions and contribute zero likelihood.

For dynamic LocalMPC runs, set `simulator.topology_mode: dynamic` and point `simulator.dataset_path` to the topology or combined schema. Use an issued forecast archive covering every admitted site. The MPC binds active controls by site and equipment ID. Applied topology notifications identify the registered equipment model. Each decision uses the connected EV, the observed programme, and measured import/export limits for the site and its phases. It holds the current service rating within the planning horizon and applies device availability to the first interval. The declared connection rating caps any recovery. Both forecast variants use the same execution rules.

An explicitly unavailable battery or charger receives zero charging and discharging power in the current decision. Other equipment remains eligible. A fault with uncertain measurements or actuation, a grid outage, a missing required measurement or model, or an infeasible solve produces a neutral request for that site. The MPC retries at the next decision and reconciles running appliances from their reported phase. A stuck actuator may keep executing an earlier request. Inspect `site-*/milp_decisions.json` alongside the simulator's applied actions, service and power. Final simulator checks include event timing at reset and mid-episode, signed headroom timestamps, outages, and actuator recovery.

With the final simulator, first verify the common BAU initial state, the action-execution ledger, measured service and the week/continuation boundary. Reopen each learned checkpoint and compare its deterministic decisions. Measure memory with the full offline archive before fixing the GNN-DT campaign size.
