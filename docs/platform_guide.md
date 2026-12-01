# Run a job on the platform

The worker runs the same configuration and job entry point used locally. Mount the job volume at `/data`, set `OPEVA_BASE_DIR=/data`, and pass `--config /data/config.yaml --job_id <id>`. Dataset paths in the configuration must exist on the worker. Choose an image built for its architecture and record the image revision.

From the Algorithms checkout, `python scripts/manage_remote_experiment.py --help` lists the operations. Set `OPEVA_SERVER` to the configured orchestrator.

1. Validate the YAML locally with `algorithms-job --config <config> --validate`. A dry run also checks that the dataset opens and the agent binds to its observation and action spaces.
2. Use `prepare` to generate a payload for the selected worker, image and submitter. Run `preflight` for the worker before submitting.
3. Submit the reviewed payload with `submit --confirm-submit`. Keep the returned job ID for monitoring and collection.
4. Use `watch` for status and `scripts/collect_remote_results.py` for the completed exports. Check the effective settings, final episode and seed before comparing KPIs across jobs.

For an input or topology error, reproduce the dry run on the same dataset and image. For a failed job, inspect `progress/progress.json`, the job log and finalization status. For an export error, check the requested artifact type and whether the selected agent supports deployment. See the [runtime guide](runtime/README.md) and [exports](runtime/exports.md).

## Run local Python changes through AI Training

From the checkout, install the client dependencies with `python -m pip install '.[platform]'`.
Set `ENERGAIZE_URL` to the HTTPS gateway (HTTP is supported for a loopback tunnel).
Use your Training session or set `ENERGAIZE_EMAIL` for the interactive password prompt.

1. Run `source-pack --checkout . --output trial.zip` with the management script above. Include each required runtime JSON or YAML with `--resource`. Review the reported files outside the bundle. Keep the ZIP for retries.
2. Run `source-submit --workspace WORKSPACE --payload job.json --bundle trial.zip --idempotency-key REQUEST_KEY --confirm-submit`. Use a payload prepared for the registered dataset, target host and compatible published image. Retrying the identical request with the same key returns the original job ID.
3. After editing the checkout, `source-replay --workspace WORKSPACE --job-id ORIGINAL_JOB --idempotency-key NEW_KEY --confirm-submit` runs the original frozen inputs again. To run edited code, create a second ZIP and submit with a fresh key.
4. Use `source-provenance --workspace WORKSPACE --job-id JOB --expect-bundle-id BUNDLE_ID --expect-host HOST` to check the code and image the worker used. Check the job status and its result separately to confirm the experiment finished.
