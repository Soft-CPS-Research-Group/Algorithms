# Controllers from the three master's dissertations

These recipes run through the Algorithms job entry point. The dissertation methods and the planned papers have different input requirements.

| Study | Recipes | Inputs for a new job |
|---|---|---|
| P18 · Guilherme Sousa, offline RL and policy reuse | `sousa_iql`, `sousa_cql_var`, `sousa_bc`, `sousa_core30_iql` | Simulation schema and recorded transitions for fitting. A fitted policy directory and a compatible schema suffice for evaluation. |
| P19 · Gustavo Jorge, control with changing equipment | `jorge_transformer_ppo_dynamic`, `jorge_transformer_matd3_{static,dynamic}`, `jorge_matd3_static_paired`, `jorge_basic_reference` | The electrical-service and dynamic-assets 15-minute datasets in `datasets/`. Training starts from the dataset and an in-process rule demonstrator. Frozen evaluations require a checkpoint. |
| P20 · Pedro Monteiro, hierarchical coordination | `monteiro_no_control`, `monteiro_direct`, `monteiro_standalone_*`, `monteiro_l1_*`, `monteiro_l2_*`, `monteiro_train_matd3_worker` | The 17-building electrical-service dataset. The rules train or run with the dataset alone. Learned workers and warm-start coordinators have additional inputs below. |

## Run through the common wrapper

From the checkout, `--validate` checks the recipe. `--dry-run` opens the schema and checks the initial layout. Neither runs an episode. For a Docker job, mount the datasets and outputs and select an image containing the recipe.

```bash
recipe=configs/templates/research/jorge_transformer_matd3_static.yaml
schema="$PWD/datasets/citylearn_three_phase_electrical_service_demo_15min_parquet/schema.json"
algorithms-job --config "$recipe" --validate
algorithms-job --config "$recipe" --set "simulator.dataset_path=$schema" --dry-run

docker run --rm -v "$PWD/datasets:/data/datasets:ro" -v "$PWD/runs:/outputs" \
  "$ALGORITHMS_IMAGE" --config "$recipe" --base-dir /outputs --job_id jorge-static
```

## P18 · Sousa

In the dissertation, IQL and CQL-var share one policy per named observation/action layout. CQL-var adds the conservative critic term in equations 3.6–3.7 to IQL. The annual recipes use data seeds 22–30 for fitting and 31 for validation. They pick the lowest validation action MSE among nine initialisations per cohort. To rebuild the transitions with the installed simulator, collect into a separate directory and mount it at `/data/offline/transitions`.

```bash
python -m scripts.collect_rbcsmart_dataset --schema "$schema" \
  --seeds 22 23 24 25 26 27 28 29 30 31 --episodes 1 --episode-steps 35040 \
  --output-dir /data/offline/transitions
```

The annual recipes check the collection manifest for 35,040 samples at 900 seconds, RBCSmartPolicy and reward V46. The older ten Parquets in Git's `archive/2026-10-26/feature/entity-iql-pipeline` use a 15-second scenario. The absolute feature dimensions also change with the simulator. The original annual corpus and selected weights are still needed to replay the reported results exactly.

For the P18 Core-30 pilot, mount the frozen raw input bundle under `/data/datasets/<name>`. The supplied recipe uses the first 2023 validation window, seed 123, 30,000 updates per active group, and a single final validation check. All files for train seed 22 and diagnostic seed 23 are used. Select `lambda_000`, `lambda_010`, `lambda_030` or `lambda_100` by changing **all three** settings together:

```bash
variant=lambda_010
name=indin_core30_iql_20261113_raw1_$variant
algorithms-job --config configs/templates/research/sousa_core30_iql.yaml \
  --set "simulator.dataset_name=$name" --set "simulator.dataset_path=/data/datasets/$name/schema.json" \
  --set "pipeline.0.hyperparameters.offline_training.dataset_path=/data/datasets/$name/offline/$variant" \
  --set pipeline.0.hyperparameters.offline_training.policy_scope=member --validate
```

Use `policy_scope=cohort` for sharing and `member` for one model per building ID. Both use the same transitions and disjoint folds. For BC on the same split, set `pipeline.0.algorithm=BCEntityAgent` and replace `pipeline.0.hyperparameters.offline_training.parameters` with `{epochs: 50}`. For inference, use `--profile evaluate`, set `pipeline.0.hyperparameters.offline_training=null` and point `pipeline.0.hyperparameters.model_dir` at the fit job's `offline_training/`. Match the simulator schema and encoder to the fit.

The loader uses the recorded next observation at a scheduled cutoff. The legacy Core-30 Parquets mark this as terminal, so the recipe declares the exact window lengths by data seed (672 or 96 transitions). Earlier terminals retain their mask. Use fresh fit directories after updating the Bellman mask or CQL loss.

The paper plan compares BAU with user target, Basic, Smart and Community on four 2023 windows, then freezes the chosen ramp weight for 2024. Keep seeds 123, 456 and 789 in separate jobs for confirmation. A new member can reuse a shared policy if its named interface matches a trained layout. An unseen layout needs a compatible trained policy. [Core-30 baselines](../baselines/core30/) · [Offline inputs and exports](../../../docs/offline_rl/README.md)

## P19 · Jorge

The selected TransformerPPO schedule is one demonstration, six learning episodes and one evaluation. Both TransformerMATD3 recipes use two learning episodes and one evaluation over 23,040 samples. Their reward is V51. The deterministic MATD3 demonstrator is named only by role in the dissertation. These recipes select the archived `RBCSmartPolicy` implementation.

| Paper comparison | How to configure it |
|---|---|
| A/B · TransformerMATD3, dynamic and static | Run the corresponding recipes with three paired `training.seed` values. Fix the same `simulator.random_seed` for all methods on a scenario. Use `--set outputs.model_artifacts=checkpoint --set checkpointing.checkpoint_mode=inference` to preserve the actors for D/E. |
| C · conventional MATD3, static | `jorge_matd3_static_paired` matches V51, the two training episodes, replay cloning with the same demonstrator, and the EV/appliance projection. Its fixed actor and critic use 128 × 128 MLPs, a design choice for P19. The dissertation's selected conventional run used one training episode. Its exact resolved config and weights have not been identified. |
| D · safety ablation | Run the frozen Transformer with `--profile evaluate --set checkpointing.resume_training=true --set checkpointing.checkpoint_local_path=<checkpoint> --set pipeline.0.hyperparameters.local_action_safety_enabled=false`. If the dynamic episode ended with a different layout, use the transfer command in E with the dynamic recipe and the dynamic schema as both inputs. It restores the initial layout only when its complete contract was recorded in the checkpoint. |
| E · static training, dynamic evaluation | Transfer the static checkpoint with the command below. Evaluate it as in D, keeping safety enabled, using the dynamic schema, `simulator.topology_mode=dynamic` and the **source** tokenizer `configs/tokenizers/entity_electrical_service.json`. |
| F · deterministic references | `jorge_basic_reference` runs the archived Basic price and urgency settings for the same window and exports the simulator's passive BAU. For the dynamic scenario set the same dataset name, schema and topology as A. |

```bash
python -m scripts.transfer_transformer_matd3_checkpoint --config "$recipe" \
  --source-schema "$schema" --checkpoint "$STATIC_CHECKPOINT" \
  --target-schema "$DYNAMIC_SCHEMA" --output-dir "$TRANSFER_DIR"
```

The transfer loads the source checkpoint before rebinding the frozen actors through the runtime's layout checks. It requires the same named buildings in the same order. No optimiser or replay buffer is required for the resulting inference checkpoint. The separate H7 deployment bundle is evidence from the simulator paper. The original checkpoints of the selected dissertation runs have not been identified. Masked fixed-width MATD3 on changing layouts, Perceiver and GNN remain optional journal extensions.

## P20 · Monteiro

The continuous PPO implementations used for the house and community controllers
mask returns at the transition that ended the episode. Older training runs
could propagate a later episode's rewards across this boundary when episodes
shared a rollout. The correction affects retraining. A frozen policy still
uses the recorded weights for inference.

The no-control reference outputs zero. The continuous direct controller controls stationary batteries. L1 broadcasts an hourly multiplier and L2 sends one per building. The local Smart, Community, PPO and MATD3 workers respond to the signalled price. Settlement uses the real tariff. Compare each hierarchy with the standalone worker at neutral price. The earlier discrete coordination prototype has no verified runnable recipe.

- **PPO.** The 17 original seed-789 residual-battery checkpoints and their manifest ship in `artifacts/frozen_ppo/annual_v1/seed789`. The standalone recipe loads them directly. In the hierarchy stage 1 loads the same ensemble. The local rule and runtime safety layer are part of that worker.
- **MATD3.** The standalone and coordinated recipes require the original joint worker checkpoint for exact replay. To train a replacement, use `monteiro_train_matd3_worker`. Its annual V5 teacher schedule is archived at `0bb4a10:configs/demonstrations/community_fixed_service_battery_global_scorecard_teacher_annual_v5.json.gz`. Mount the file at the recipe's `/data/demonstrations/` path. Evaluation uses the frozen worker without the training schedule.
- **Learned coordinators.** The four published-style L1/L2 recipes over PPO/MATD3 expect their distilled stage 0 checkpoints under `/data/models/monteiro/`. Those four inputs have not been verified. For a new coordinator over the packaged PPO, replace the whole map with `--set 'checkpointing.stage_checkpoint_local_paths={1: ./artifacts/frozen_ppo/annual_v1/seed789}'`. This trains a fresh stage 0. For a different community, check worker identities and dimensions and set L2's member-specific parameters to the new layout.
