# Manual job contract (P0)

[Run the one-worker CPU example](../examples/manual_cpu/README.md) before installing images or allocating GPUs. It checks that a worker can read a specific file and that its measured result reaches the campaign database. The fixture is not a design workload. Use the same example with an externally supplied read-only file to check a shared mount.

## What goes where

| Owner | Inputs and state |
|---|---|
| Installation (P1) | Use the [Slurm wheel guide](install-slurm.md) or a locked source checkout (`uv sync --locked`). Keep the environment visible to workers; the installed example, harness helpers and Snakefile need no checkout. Do not put experiment state in the installation. |
| Site (P2) | An operator-owned `Site` YAML: controller account, partition, CPU, RAM, time and GPU request; worker concurrency and total GPU ceiling. Worker resource requests are in the tool config. Keep local account names, image roots and download credentials out of distributed defaults. |
| Experiment (P1/P3) | An execution index (`WorkflowIndex`): database, run root, general config, and named tool configs. Each launch needs a writable experiment; Slurm must see the same absolute paths on submit, controller and worker nodes. Never share a plan or run directory between two experiments. |
| Read-only assets (P2) | `target.structure_cif` names a structure file, not a container. An image-valued tool config field names a SIF, not a structure or a weights directory. Resolve to an explicit file for the current executor; don't copy large shared images into experiments. A path visible only to the submit host is insufficient. |

`bindocracy --json config schema --kind site` and `--kind index` export the actual request schemas. Use `--kind general` or `--tool NAME` for their referenced configs. There is no second P0 request format. A future resolver should return a worker-visible path and verified artifact identity, or fail before submission. An image pathname or matching size is **not** verification of the publisher's digest, redistribution rights, runtime/device compatibility or availability of external weights. Today's frozen plans SHA-256 small declared inputs and record filesystem identity for large runtime assets; do not treat the latter as a cryptographic image lock.

## Launch and evidence

Local checkout execution uses Snakemake's local executor and the common Snakefile. Slurm execution uses `campaign plan` → `campaign show` → `campaign submit --approve <reviewed digest>` → `campaign status`. Planning is not submission. A scheduler ID is not a result. Don't automate approval by passing whatever digest planning most recently printed. For deployment testing, `campaign qualify` can observe a *fresh* bounded plan; this is not another executor.

Machine clients request `--json` at the CLI root. On success read `result`; on a CLI refusal read `error.code`, `error.message` and `error.details` on stderr. A successful **status query** can legitimately describe a failed or cancelled workload.

| What happened | Evidence and action |
|---|---|
| Accepted / pending | `campaign status` returns plan `digest`, `attempts` and their tagged `jobs`. `planned` means no attempt; `active` is not terminal. |
| Uncertain submission | `unknown`: reconcile the existing journal against the scheduler. Do not blindly submit again or mark failed. |
| Finished and verified | Require workflow completion, task `succeeded`, an ingested result **and** the example's expected value. The example verifier exits zero only for the matching result. |
| Tool failure | A failed/partial task may still be collected and ingested; even campaign `completed` is possible. Read the task status, exit code, log and stored run. Do not report success. |
| Workflow or scheduler failure | `stopped` means the terminal allocations or required artifacts did not satisfy campaign completion. Inspect controller/worker logs and accounting; missing or invalid task status is not a measured zero. |
| Cancellation | `campaign cancel` closes the submission gate. `cancelling` or `unknown` is not yet `cancelled`. Only cancel jobs confirmed as belonging to that attempt. `resume` requires a reviewed digest and terminal previous jobs. Local Snakemake does not yet provide this durable lifecycle (P3). |

The durable Slurm receipt is the frozen `plan.json` plus its `control/journal.json`, run manifests and task/ingestion artifacts, not an invented universal job ID. For exact lifecycle commands see [the workflow guide](../workflow/README.md#plan-review-and-launch).

## Integration decision and handoff

Keep **one Bindocracy distribution, command and execution engine**. Donor inspection used the colleague checkout at `ffc1e8f` and its cached `origin/main` at `dc01f99` (not a claim about the current remote).

| Donor component | Decision |
|---|---|
| `scripts/setup_experiment.sh`, `scripts/render_experiment.py`, `configs/_template/` | Port the standalone experiment layout and non-clobbering behavior into P1. Do not require the donor shell or a nested Git checkout. |
| `stack-env.sh`, hardware-specific image layout and benchmark setup | Port layout knowledge into P2 as selectable site configuration. Do not source a script that rewrites users' environment. Do not fall back silently between hardware variants. |
| Recovery/quota helpers and operational examples | Retain as candidate recovery scenarios for P3/P4. Do not import campaign data, mutable quotas or another submission mechanism into the core. |
| Nested `bindocracy`, dependency pins and historical runs | Keep mainline authoritative. Don't vendor a second engine, change the Slurm executor pin on donor authority, or publish another lab's paths and outputs as defaults. |

P1 owns installation and initialization; P2 owns resolution; P3 owns lifecycle parity; P4 independently qualifies the same released artifact on two environments. P0 owns changes crossing the shared schemas, root CLI or lockfile. No agent, document store or model API key is needed for these checks.
