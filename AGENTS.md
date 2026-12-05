# Working on Algorithms

## Runtime and integration boundaries

- `algorithms-job` is the shared entry point for rule-based, learning and offline controllers. The shared runtime owns configuration, simulator lifecycle, stage composition, scheduling, results and bundle finalization. Each controller owns its decisions, learning, offline preparation and serialization. Use the [runtime map](docs/runtime/README.md) to locate the owning module.
- [SoftCPS REC Simulator](https://github.com/Soft-CPS-Research-Group/Simulator) provides the environment, observation/action spaces and physical behaviour. Use the `softcpsrecsimulator` pin in `pyproject.toml`. When upgrading it, align the dependency locks, test requirements and release source ref in CI.
- The [dataset generator](https://github.com/Soft-CPS-Research-Group/citylearn-dataset-generator) builds community schemas and time series upstream. Before using a generated snapshot in a job, validate it with the pinned simulator and verify entity layout, action bindings and units. Retain the snapshot identity for comparisons.
- AI Training in `bounded-context-be` owns workspaces, dataset versions and saved configurations. The Orchestrator owns job execution state. The Worker Agent runs the same Algorithms entry point and reports its attempt. Use the [platform guide](docs/platform_guide.md) for remote execution and uncommitted-source trials.
- `energAIze_inference` consumes verified bundles prepared for the target installation. Preserve the [bundle and site delivery contract](docs/inference_bundle.md), including preprocessing, temporal state, file hashes, action units and deployment eligibility. Training completion, export success and deployment eligibility are separate.

## Controllers and configurations

- Extend `BaseAgent` and register one `AgentSpec` in `algorithms/catalogue.py` with its implementation, lazy parameter schema and actual capabilities. Keep numerical imports out of configuration validation. Use the shared stage context and update schedule. Keep controller-specific behaviour out of the shared runner. [Extension contract](docs/runtime/agents.md)
- Put reusable recipes in `configs/templates/` with `schema_version: algorithms.config.v1` and an ordered `pipeline`. Preserve existing stage composition, ensemble, raw observation and checkpoint contracts. Use explicit migration for legacy `algorithm.name` configs. [Configuration and migration](docs/runtime/configuration.md)
- Preserve ordered observations and actions, asset identity and checkpoint bindings when changing entity or Transformer code. Validate topology compatibility before restoring model state. [Entity contract](docs/transformer_entity_controller.md)
- Export every dependency needed to reproduce the evaluated policy, including preprocessing, scaling, signal or teacher inputs and temporal state. Declare specialized research adapters and unsupported deployment cases explicitly. [Output lifecycle](docs/runtime/exports.md)

## Generate and verify

Run these commands from the repository root. For changes to local Python code, use the editable development install in the [installation guide](docs/runtime/installation.md) so `algorithms-job` exercises the working tree.

```sh
config=configs/templates/experimental/transformer_maddpg_smoke.yaml
algorithms-job --config "$config" --profile smoke --validate
algorithms-job --config "$config" --profile smoke --dry-run
algorithms-job --config "$config" --profile smoke --job_id first-job
```

- Validate the affected recipe and selected profile with `--validate`. When the change affects simulator or controller bindings, use `--dry-run` with the actual dataset. For runtime changes, run an affected representative job through the public entry point and check the resolved configuration, result status and requested outputs. For dynamic behaviour, choose a short window that actually crosses the affected event. A smoke run checks integration. Match the dataset, simulator revision, seed, evaluation window and baseline when comparing controller performance.
- Run the [export contract tests](tests/test_export_contract.py) for bundle changes. Replay a generic executable v2 bundle with `algorithms-bundle <bundle-dir>`. Prepare site delivery with `algorithms-inference <bundle-dir> <new-directory> --building <building> --site-id <site>` and the target's approved mappings and units. Follow the [site delivery contract](docs/inference_bundle.md#deliver-a-policy-to-one-site) for specialized TI-MARL `--typed-bindings` and offline `--recorded-reference` modes. Recorded actions are for replay and inspection.
- When the simulator schema or entity emission changes, generate the sample with `python scripts/dump_entity_obs_sample.py --config configs/templates/dynamic/rbc_basic_entity_dynamic_assets_only_local.yaml --output <sample-path>`. Use this RBC recipe so validation does not depend on the old Transformer tokenizer sample. Review the diff before replacing `configs/tokenizers/fixtures/entity_obs_sample.json` and run the [tokenizer and entity tests](docs/transformer_entity_controller.md#9-evidence-and-change-control). For the static variant, use the [electrical-service sample procedure](docs/transformer_entity_controller.md#electrical-service-sample).
- Generate TI-MARL interfaces from the actual dataset specified by the recipe with `python scripts/generate_typed_interfaces.py --config <recipe> --output <directory>`. Follow the [TI-MARL guide](algorithms/ti_marl/README.md) for generated bindings. Avoid reusing fixtures from an unrelated topology.
- Regenerate shared bundle fixtures with `python -m scripts.generate_bundle_contract_fixtures`. Use the [fixture contract](contracts/bundle/v2/README.md) to verify valid replay and rejection of invalid cases. Regenerate artefacts through their producer.
- For controller registration or shared runtime changes, run `python -m pytest -q tests/test_common_runtime_contract.py` and the affected tests. For explicit end-to-end checks, clear the default pytest exclusions, for example `python -m pytest -q -o addopts='' tests/e2e/test_common_job_profiles.py`. For tests that read external Simulator fixtures such as `pt_rec_4`, set `SIMULATOR_REPO` to a checkout at the simulator source revision pinned in [CI](.github/workflows/ci.yml).
- For documentation-only changes, check the affected links and examples. Use the platform workflow for requested remote trials and the [packaging guide](docs/inference_bundle.md#packaging-a-matched-runtime) for coordinated runtime releases.
- Keep job outputs in `runs/` and campaign drafts outside reusable templates. Preserve the source history of recovered research implementations. [Provenance](docs/runtime/ownership.md)
