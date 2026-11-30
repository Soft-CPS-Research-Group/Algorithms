# Master's research controllers

Choose a YAML from this directory as the job config. Every recipe uses the shared SoftCPS runner and exports KPIs and time series from the final evaluation episode. The input mounts below refer to paths **inside** the worker container.

| Author and source | Recipes | Inputs and policy |
|---|---|---|
| Pedro Monteiro, *Hierarchical Multi-Agent Control with Reinforcement Learning in Energy Communities*, §§3.4 and 4.4 | `monteiro_direct`, `monteiro_standalone_*`, `monteiro_l1_*`, `monteiro_l2_*` | L1 broadcasts an hourly price multiplier. L2 sends one per building. Smart and Community run the historical price-responsive rules. Local PPO conditions its residual base and MATD3 conditions its actor observations. The market settles at the real tariff. |
| Gustavo Jorge, *Structural Scalability in Multi-Agent Reinforcement Learning for Renewable Energy Communities*, §§4.2 and 4.4 | `jorge_transformer_ppo_dynamic`, `jorge_transformer_matd3_static`, `jorge_transformer_matd3_dynamic` | TransformerPPO uses one demonstration, six learning episodes and one evaluation. TransformerMATD3 uses two learning episodes and one evaluation with EV and appliance safety applied after the actor. Dynamic events change assets within the existing buildings. |
| Guilherme Sousa, *Offline Reinforcement Learning and Zero-Shot Generalisation in Energy Communities*, Tables 3.8 and 4.3 | `sousa_iql`, `sousa_cql_var` | Both fit one policy per observation/action cohort. CQL-var adds a conservative critic penalty to IQL. BC and single-building IQL from the earlier experiments are available in [experimental](../experimental/). |

Monteiro's continuous direct controller controls the stationary batteries and leaves other assets idle. The four standalone workers provide the neutral-price comparison for the eight coordinated variants. Compare a learned worker with the same frozen weights in both cases. The earlier discrete prototype has no runnable source in the dissertation. Its historical no-control reference also leaves flexible assets idle, whereas the Algorithms BAU serves the EVs.

Mount the 15-minute schema and its data under `/data/datasets/<dataset_name>/`. For Monteiro's coordinated PPO and MATD3 variants, mount a compatible distilled coordinator at the stage 0 path and a frozen worker at stage 1. The standalone variants load just the worker. PPO takes an ensemble directory with one checkpoint per building. MATD3 takes a joint checkpoint. Its frozen worker uses the trained weights and its residual rule at inference. The oracle demonstration used to train the historical worker is a training-only input. For a fresh coordinator over a pretrained worker, supply only stage 1 and select the desired warm-start settings. The rule-based worker recipes require only the dataset. On a different community, match the ensemble count and the direct or L2 coordinator’s `num_buildings` to the new member layout. L2 also needs matching feature dimensions and any configured per-member multipliers. Learned weights must be compatible with that layout.

Jorge's recipes reconstruct the published schedules. For TransformerMATD3, the dissertation specifies a deterministic demonstrator without naming the class. The recipe selects `RBCSmartPolicy` and inherits the remaining unpublished settings from the archived cost4 implementation. The catalogue also includes the [conventional MATD3 comparator](../comparators/matd3.yaml). The historical MATD3 actor depends on the runtime safety projection for the reported behaviour. To reproduce a particular result, match the original dataset, event schedule, checkpoint and resolved job config.

For Sousa, mount the V46 transitions in `/data/offline/transitions/`. To generate the dissertation's inputs, run the following collector command once from the checkout with the dataset mounted. Use a separate output directory for each collection protocol. Each seed covers one year at 15-minute resolution.

```bash
python scripts/collect_rbcsmart_dataset.py \
  --schema /data/datasets/citylearn_three_phase_electrical_service_demo_15min_parquet/schema.json \
  --seeds 22 23 24 25 26 27 28 29 30 31 --episodes 1 --episode-steps 35040 \
  --output-dir /data/offline/transitions
```

Both recipes pool data seeds 22–30, hold out 31, fit nine initialisations and choose the lowest validation MSE per cohort. The in-job evaluation uses seed 200. To evaluate on the remaining scenarios, load the prepared model, use the matching evaluation inputs and set `simulator.random_seed` to 201–209 in separate jobs. A random seed alone cannot change a fixed input time series. See [offline inputs and exports](../../../docs/offline_rl/README.md).

## Run a recipe

Start with `monteiro_l1_smart` for a price coordinator and a rule-based worker, or `jorge_transformer_matd3_static` for a Transformer. Both train from the dataset. The static Transformer uses the electrical-service tokenizer because its dishwasher has its own action. The dynamic recipes use the tokenizer for their charger and battery actions.

From the checkout, set the dataset path to your copy. The first command checks the YAML, the second checks inputs and the initial simulator layout, and the third launches the job.

```bash
recipe=configs/templates/research/jorge_transformer_matd3_static.yaml
schema="$PWD/datasets/citylearn_three_phase_electrical_service_demo_15min_parquet/schema.json"
algorithms-job --config "$recipe" --validate
algorithms-job --config "$recipe" --set "simulator.dataset_path=$schema" --dry-run
algorithms-job --config "$recipe" --set "simulator.dataset_path=$schema" --job_id jorge-static
```

With Docker, use the same recipe inside the image. Mount the directory containing the dataset folders and a writable output directory. Set `ALGORITHMS_IMAGE` to the image tag for the worker. The job writes its resolved config, results and model artifacts under `runs/jobs/jorge-static/` on the host.

```bash
mkdir -p runs
docker run --rm -v "$PWD/datasets:/data/datasets:ro" -v "$PWD/runs:/outputs" \
  "$ALGORITHMS_IMAGE" --config "$recipe" --base-dir /outputs --job_id jorge-static
```

For Monteiro's learned workers, also mount the model directory at `/data/models`. Each entry of `checkpointing.stage_checkpoint_local_paths` accepts a weight file or a previous standalone job directory with its checkpoint index. To train a **new standalone worker** before using it in a hierarchy, use its standalone recipe, select a training budget, and request a checkpoint. For example, with the dataset mounted:

```bash
algorithms-job --config configs/templates/research/monteiro_standalone_ppo.yaml \
  --set checkpointing.checkpoint_local_path=null --set checkpointing.resume_training=false \
  --set pipeline.0.frozen=false --set training.episodes=7 --set outputs.model_artifacts=checkpoint \
  --job_id monteiro-ppo-worker
```

For Sousa, mount the transitions at `/data/offline/transitions` and run the training recipe with `--job_id sousa-fit` for the first job. To evaluate its selected policies on another scenario, point the same recipe at the previous job's `offline_training/` directory and the appropriate schema. The command below uses the local dataset path from above. For Docker, mount the previous job's model directory at a path visible inside the container.

```bash
algorithms-job --config configs/templates/research/sousa_iql.yaml --profile evaluate \
  --set "simulator.dataset_path=$schema" --set simulator.random_seed=201 \
  --set pipeline.0.hyperparameters.offline_training=null \
  --set "pipeline.0.hyperparameters.model_dir=$PWD/runs/jobs/sousa-fit/offline_training" \
  --job_id sousa-eval-201
```
