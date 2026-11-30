# Master's research controllers

Choose a YAML from this directory as the job config. Every recipe uses the shared SoftCPS runner and exports KPIs and time series from the final evaluation episode. The input mounts below refer to paths **inside** the worker container.

| Author and source | Recipes | Inputs and policy |
|---|---|---|
| Pedro Monteiro, *Hierarchical Multi-Agent Control with Reinforcement Learning in Energy Communities*, §§3.4 and 4.4 | `monteiro_direct`, `monteiro_standalone_*`, `monteiro_l1_*`, `monteiro_l2_*` | L1 broadcasts an hourly price multiplier. L2 sends one per building. Smart and Community run the historical price-responsive rules. Local PPO conditions its residual base and MATD3 conditions its actor observations. The market settles at the real tariff. |
| Gustavo Jorge, *Structural Scalability in Multi-Agent Reinforcement Learning for Renewable Energy Communities*, §§4.2 and 4.4 | `jorge_transformer_ppo_dynamic`, `jorge_transformer_matd3_static`, `jorge_transformer_matd3_dynamic` | TransformerPPO uses one demonstration, six learning episodes and one evaluation. TransformerMATD3 uses two learning episodes and one evaluation with EV and appliance safety applied after the actor. Dynamic events change assets within the existing buildings. |
| Guilherme Sousa, *Offline Reinforcement Learning and Zero-Shot Generalisation in Energy Communities*, Tables 3.8 and 4.3 | `sousa_iql`, `sousa_cql_var` | Both fit one policy per observation/action cohort. CQL-var adds a conservative critic penalty to IQL. BC and single-building IQL from the earlier experiments are available in [experimental](../experimental/). |

Monteiro's continuous direct controller controls the stationary batteries and leaves other assets idle. The four standalone workers provide the neutral-price comparison for the eight coordinated variants. Compare a learned worker with the same frozen weights in both cases. The earlier discrete prototype has no runnable source in the dissertation. Its historical no-control reference also leaves flexible assets idle, whereas the Algorithms BAU serves the EVs.

Mount the 15-minute schema and its data under `/data/datasets/<dataset_name>/`. For Monteiro's coordinated PPO and MATD3 variants, mount a compatible distilled coordinator at the stage 0 path and a frozen worker at stage 1. The standalone variants load just the worker. PPO takes an ensemble directory with one checkpoint per building. MATD3 takes a joint checkpoint. For a fresh coordinator over a pretrained worker, supply only stage 1 and select the desired warm-start settings. The rule-based worker recipes require only the dataset.

Jorge's recipes reconstruct the published schedules. For TransformerMATD3, the dissertation specifies a deterministic demonstrator without naming the class. The recipe selects `RBCSmartPolicy` and inherits the remaining unpublished settings from the archived cost4 implementation. The catalogue also includes the [conventional MATD3 comparator](../comparators/matd3.yaml). The historical MATD3 actor depends on the runtime safety projection for the reported behaviour. To reproduce a particular result, match the original dataset, event schedule, checkpoint and resolved job config.

For Sousa, mount the V46 transitions in `/data/offline/transitions/`. To generate the dissertation's inputs, run the following collector command once from the checkout with the dataset mounted. Use a separate output directory for each collection protocol. Each seed covers one year at 15-minute resolution.

```bash
python scripts/collect_rbcsmart_dataset.py \
  --schema /data/datasets/citylearn_three_phase_electrical_service_demo_15min_parquet/schema.json \
  --seeds 22 23 24 25 26 27 28 29 30 31 --episodes 1 --episode-steps 35040 \
  --output-dir /data/offline/transitions
```

Both recipes pool data seeds 22–30, hold out 31, fit nine initialisations and choose the lowest validation MSE per cohort. The in-job evaluation uses seed 200. To evaluate on the remaining scenarios, load the prepared model, use the matching evaluation inputs and set `simulator.random_seed` to 201–209 in separate jobs. A random seed alone cannot change a fixed input time series. See [offline inputs and exports](../../../docs/offline_rl/README.md).

Validate a job locally or in the worker image before mounting the training inputs.

```bash
algorithms-job --config configs/templates/research/monteiro_l1_smart.yaml --validate
docker run --rm "$ALGORITHMS_IMAGE" --config configs/templates/research/jorge_transformer_matd3_dynamic.yaml --validate
```
