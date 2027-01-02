# Open-weight agent development plan

Status: planned; no inference server or scientific campaign is launched by this plan.
Current usage: [agent run guide](docs/agent-runs.md).

The [library and harness simplification plan](docs/library-harness-simplification-plan.md)
owns the proposed shared scientific interface, native compute policy, configuration
migration and direct agent tools. Its milestones supply the library prerequisites
for the orchestration work below; this checklist retains inference deployment and
model qualification.

## Library onboarding feedback

Fresh-install feedback from `/n/netscratch/kempner_bsabatini_lab/Lab/tbush/testing_api`.
Keep that installation, its local `.cache`, the user's configuration and installed CLI unchanged.
Develop and verify in isolated environments; publish repository changes only.

- [x] Batch acquisition: select several tools/model downloads before launch, choose the number of concurrent independent jobs, and show per-job progress, failures and cancellation without blocking the whole manager. Preserve every successful registration when jobs finish concurrently.
- [x] Storage overview: show estimated download/storage requirements for each selection and the selected batch, alongside available cache space. Distinguish known sizes from unknown image, extraction and build requirements; do not present missing estimates as zero.
- [x] Installed inventory: make `bindocracy tools list` a readable view of configured, installed, file-validated tools, rather than the full plugin catalog. Keep discovery in `tools catalog` and distinguish file validation from GPU/model qualification.
- [x] Verify the three changes through focused tests and the actual terminal interface without upgrading the installation under evaluation.
- [x] Provide the current commands for target preparation, campaign creation and run authoring using the user's installed tools.
- [x] Installed-list follow-up: compact green INSTALLED labels, only the selected project's installed tools, and locally available scorer weights/variants; keep catalog discovery separate.
- [x] Target predictors/configuration: offer installed scorers, retain an editable target-generation YAML before launch, and propagate recycling/sampling settings to prediction.
- [x] Pasted target input: accept long/wrapped sequences and single-record FASTA text without treating them as filenames; publish matching FASTA, YAML, searched MSA, PDB and CIF.
- [x] Target monitoring: use the live Slurm queue when accounting lags, tolerate temporary unknown status with a bounded wait, and resume the recorded job without duplicate submission or premature publication.
- [x] Run authoring: make `new-run --tui` an actual terminal form with multi-select tools, binder length, editable errors and cancellation; retain text prompts as `--interactive`.
- [x] Run scorer selection: show only installed models and exact weight variants, including campaign scorer overrides; keep built-in CPU metrics separately identifiable.
- [x] Generated target compatibility: publish complete monomer entity/polymer metadata for PXDesign, preserve author numbering and coordinates, and safely repair previously generated targets without another prediction.
- [x] Per-tool run budgets: expose walltime, GPUs, CPUs, RAM and native design-count/attempt settings separately; explain accepted-design goals versus requested samples without estimating counts from walltime.
- [x] Full run editing: configure each generator/scorer and orchestration before creation; reopen unsubmitted drafts through `edit-run --tui` or `--config`, preserving submitted runs and concurrent edits.
- [x] Verify configuration editing through saved YAML, native tool inputs and actual terminal interaction; keep the installation under evaluation unchanged.
- [x] Parallel execution: expose campaign worker/GPU ceilings, run-stage concurrency, generator jobs and scorer shards; show effective capacity and preserve active executions.
- [x] Automatic deadlines: budget for worker durations, serial task waves and queue allowance instead of inheriting a controller shorter than the work.
- [x] Sampling budgets: replace the default BindCraft2 one-attempt cap, retain explicit overrides, and explain accepted-design goals versus PXDesign requested sample counts.
- [x] Verify parallel generators/scorers, intra-tool workers, deadline reconciliation and the terminal budget editors without changing the installation under evaluation.

## Branch and environment

- [ ] Create `feature/agentic-open-models` from the integrated default branch (`master`). Keep ongoing campaign environments unchanged; use a separate editable installation and fresh test campaign.
- [ ] Record OMP, Bindocracy, serving-engine and model/checkpoint revisions. Keep credentials, endpoint runtime state and downloaded weights outside Git.

## Local inference through OMP

- [ ] Select a tool-capable single-GPU open-weight model from [Kempner HPC Agentic Recipes](https://github.com/KempnerInstitute/hpc-agentic-recipes). Check license, shared-weight access, account/partition access and context-memory requirements before choosing hardware.
- [ ] Build/serve on a compute allocation, never the login node. Use an authenticated endpoint, restricted network exposure, finite walltime and explicit shutdown. Account inference GPU-hours separately from scientific GPU-hours.
- [ ] Configure OMP's supported custom/OpenAI-compatible provider route using a dedicated profile. Verify model discovery, streaming, tool arguments, structured final decisions, cancellation and usage receipts. Do not assume API compatibility implies harness compatibility.
- [ ] Prevent auxiliary models/search/judging from silently using paid providers. Document any external network dependencies.
- [ ] Make endpoint/model selection portable in reviewed configuration without embedding credentials. Preserve existing hosted-model configurations.

## Context and budget experiments

- [ ] Compare fresh activations with explicitly resumed per-role OMP sessions on identical tasks. Measure correctness, repeated reads, uncached input, cache reads, output, latency and provider requests. Session persistence is not provider-side prompt caching.
- [ ] Keep stable instructions before changing observations; provide concise durable role findings and evidence paths. Verify cache reuse from receipts rather than assuming it.
- [ ] Define local-inference budget policy: retain token telemetry, finite context/output limits, activation/time/GPU-hour caps and runaway-loop protection. A subscription quota disappearing does not make compute unlimited. Missing usage must remain unknown, not zero.
- [ ] Reserve capacity for final reporting. Do not increase existing run allowances automatically.

## Reduce orchestration overhead

- [ ] Let an approved experiment drive deterministic validation, frozen planning, budget admission, submission, waiting and ingestion. Retain ownership checks and ambiguous-submission blocking; avoid one model activation per mechanical step.
- [ ] Return a compact batch-results packet with actual metrics, failures, coverage and configuration differences; link full evidence on demand.
- [ ] Bound reviewer scope to changed configuration and unresolved scientific assumptions. Supply deterministic validation results; avoid repeated implementation audits.
- [ ] Provide clearly distinguished model-config and launch-config examples, with native schema validation before submission.

## Acceptance sequence

- [ ] Run the existing document-relay information-transfer test with local inference and zero scientific jobs; retain public history and deterministic grading.
- [ ] Exercise configuration authoring, explicit empty hotspots, invalid schema correction, provider failure, unknown usage, restart reconciliation and parallel specialist handoffs. No duplicate calls/submissions on recovery.
- [ ] Compare a fixed small task set with the hosted baseline. Report completion rate, invalid actions, repeated reads, requests, separated token categories, latency and inference GPU-hours. Local model failures must not be confused with controller bugs.
- [ ] Only after review, qualify one small scientific batch, then a bounded multi-cycle campaign. Require terminal job reconciliation, campaign DB, HTML/Markdown report, public history and complete accounting even on early stop.
- [ ] Document exact startup, shutdown, recovery and reproduction commands; record limitations and the chosen default model before recommending unattended use.

## Baseline motivating this work

The December 22 overnight run produced four generated/scored designs in two batches, with 30 activations and 203 provider requests. It accounted 3,953,186 tokens (3,269,145 cache-read; 634,565 input; 49,476 output). Two reviews consumed 1,091,975 tokens. The token admission ceiling stopped the run before final agent synthesis. These are campaign-native accounting figures, not subscription billing or total engineering cost. Improve completed experiment cycles per unit of time/compute, not merely the number of tokens permitted.
