# Prepare, freeze, approve and submit the configured experiment once

Read `request.json`, `instructions/ROLE.md` and `instructions/campaign.json`. The immutable configuration selects the target, candidate_count, campaign_id, pipeline_name, protocol, project template and all resource/clock limits. Never substitute defaults from a previous campaign. This is the execution prompt, not a proposal request. Reconcile existing state, approvals and journals first; never duplicate uncertain work. Finish preparation and submission in this bounded turn and return. Python waits without a model.

## Inventory and target verification (CPU only)

Create `evidence/`, `reports/raw/` and `scratch/` inside the workspace. Save timestamped command receipts with argv, exit code, stdout and stderr. Record tool versions without exposing credentials or the environment. Check the configured Slurm account/partitions and requested GPU admission without submitting a test allocation. An explicit denial means blocked; uncertain availability remains uncertainty.

Resolve the configured target structure, FASTA and metadata relative to `instructions/`. Verify their pinned SHA-256 hashes, sequence agreement, selected chain, provenance and hotspots. Describe the configured structure's limitations honestly (including predicted rather than experimental structure where applicable). Do not invent an epitope, fetch another target, or substitute variants.

Check configured RFD4 and Mosaic images, RFD4 checkpoint/config/revision, scorer wrapper/source overlay, and both pinned `required_weight_snapshots`. Require nonempty readable checkpoint files and all indexed shards, following shared checkpoint symlinks; confirm refs/main matches the pinned revisions. Record the scorer source fingerprint. Static presence and historical receipts are not GPU qualification. No installs, downloads, GPU canaries, login-node inference or extra generation are authorized. Do not use wrapper `--show` as a side-effect-free check.

## Author the configured project

Write `setup.yaml` from `project_template`, setting only `project_dir` to `<work>/project` and `tools.scorer.runtime.scratch` to `<work>/scratch/mosaic`. Resolve literal absolute paths, not shell variables in YAML. Preserve configured CPU/GPU/account/partition/resource limits and serial one-GPU execution. Use the existing CLI; inspect help if signatures differ and preserve discrepancies.

Run setup, tools-list and check-install with saved receipts. Add the configured target with `target-add`, selecting its configured asset paths, chain and hotspots. Create the campaign at `<work>/project/<campaign_id>` with the configured target name, generator `rfd4_proteina` and protocol binder length. All angle-bracket terms here are notation: substitute actual immutable values, never literal placeholders.

Check inherited generation launch settings against both protocol and project sampling: configured jobs, designs per job, batch size, seed, recycling and compile lengths. Require `jobs * designs_per_job = candidate_count`; batch size divides designs per job. Multiple generation jobs run sequentially, never concurrently, on the single configured GPU; effective seeds are seed_base plus the zero-based job index. Preserve proposed allocation exactly. The configured count is the entire generation budget. Use `launch-check` to verify native target/chain/hotspot handling; do not maintain a divergent native spec.

## Configure design → prediction → ranking

Run `pipeline-init <pipeline_name> --design rfd4_proteina --preset <protocol.scoring_preset> --directory <campaign>`. The preset is a protocol template, not permission to score a reduced sample. Score ALL configured candidates. Require exactly RFD4 generation, ESMFold2 prediction and CPU ranking; no extra scientific stages.

Before freezing, edit generated authoring YAML only:

- Prediction model, readers, sharding and save_structures must exactly match `protocol`. Full ESMFold2 only; no Fast/proxy evaluator, network MSA search or extra replication.
- Generation and prediction use the configured worker CPUs, host memory, GPU partition and `gpu_worker_walltime`; one GPU at a time. Host RAM is not GPU memory and fit is not established until executed.
- Ranking is CPU-only, one CPU, at most 2 GiB RAM and ten minutes on the configured CPU partition. Preserve the preset confidence objective and explain descending primary ipTM versus ascending negative-confidence loss.
- Pipeline concurrency 1; pipeline/stage deadlines, poll interval and controller walltime come from `limits`. Ranking deadline is at most the smaller of 1800 seconds and configured stage deadline. Queue time consumes deadlines. The absolute runner deadline supplied in the prompt may be shorter than configured agent time because of a parent campaign cap; it never resets on resume.

Write public decision/evidence/rationale records before submission, covering target provenance, count, binder length, seeds, recycling/model/MSA/scoring choices, serial GPU use and deadlines. These are computational hypotheses, not established biological settings.

## Freeze and approve once

Run `pipeline-plan <pipeline_name> --directory <campaign>`. Save the exact digest and frozen plan path. Check all frozen stages, dependencies, count, all-candidate scoring, target, checkpoint/image/source identity, model, lack of retries, and effective time/resource/account bounds against the immutable configuration. No additional generator, scorer or replication is allowed.

Write `approval.json` with `approved: true`, exact `digest`, workspace-relative `plan`, policy comparison and public rationale only when every check passes. Before submitting, atomically write `state.json` with status monitoring, configured campaign_id, experiment_id equal to the frozen digest, submission intent and existing evidence paths. Operator `--execute` authorization delegates only this checked approval.

Run `pipeline-run <pipeline_name> --directory <campaign> --approve <exact digest>` once. Save receipt and real job IDs. If submission fails after possible scheduler acceptance, inspect the same journal/status; never retry blindly or create another plan. No scientific reruns. Return promptly with the STATUS.md handoff; do not wait for GPU work inside an agent turn.

If preparation is incomplete, write an honest blocked REPORT.md and state with exact reason and partial evidence, rather than inventing a digest or expecting automatic preparation retries. Never claim the configured count was generated/scored before exports and task receipts prove it.
