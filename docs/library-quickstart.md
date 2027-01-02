# Library-first walkthrough

This guide describes the `feature/library-first-api` branch, not the previously published alpha wheel. The implementation and acceptance checklist are in [the API plan](library-first-api.md). Agent orchestration is deliberately not part of this walkthrough.

For a worked example with observed outputs, follow the [netscratch tools tutorial](netscratch-tools-tutorial.md), derived from an actual initialization and linking attempt.

## 1. Install once

From this branch's checkout, install into a new Python environment:

```bash
uv venv --python 3.12 bindocracy-env
uv pip install --python bindocracy-env/bin/python .
source bindocracy-env/bin/activate
bindocracy version
```

A release wheel can replace `.` when this branch is packaged. Do not install an older wheel or assume these new commands are already on PyPI. The installed CLI does not need the source checkout for its drivers or templates.

If the uv cache and environment are on different filesystems, add `--link-mode copy` to the install command. Let installation finish before using the CLI; repair an interrupted installation with `uv pip install --reinstall --link-mode copy --python bindocracy-env/bin/python .`.

## 2. Select user storage and tools

```bash
bindocracy
```

In a terminal, `bindocracy` with no command opens the app (`bindocracy tui` and `bindocracy tools --tui` open the same one; in a script or with `--json` the bare command still prints help). The first time, a welcome page lists the three sections and a getting-started checklist: storage, Slurm, tools, target, campaign. `enter` opens the settings for the asset cache and your Slurm accounts; `esc` keeps the defaults so you can look around first. `?` shows the page again at any time, with each step ticked once it is done.

The tools section opens on your inventory: every tool, model-weight bundle and the MSA setup, each marked `✓` ready (GPU test passed), `●` installed, `▲` needs fix or `○` not installed. The right-hand pane explains the selected item and names the key for its next step; running work is always visible in the jobs strip at the bottom.

| Key | Action |
| --- | --- |
| `enter` | The obvious next step for the selected item (install, fix, GPU test, download) |
| `l` | Link existing files: type a `.sif`, a folder or a previous Bindocracy directory; the checklist re-checks as you type |
| `i` | Install (download/build) or download weights, after one review of what is fetched, where it goes and what it costs. In the review, `e` edits the tool library, build CPUs/RAM/walltime, builder and fakeroot; `o` switches the build between Slurm and this machine |
| `space` | Select several tools and weight bundles; `i` then shows one combined review and starts them all (`esc` clears the selection) |
| `t` | Review and submit the one-GPU runtime test |
| `m` | MSA setup from existing files |
| `j` | Jobs: log, error and reviewed command of each job; `x` cancels one, `X` all; `+`/`-` change how many run at once (default 4) |
| `T` | Theme picker: moving through forest, ocean, amber, mono and paper previews each one; `enter` keeps it, `esc` restores the previous theme (remembered; `BINDOCRACY_THEME` overrides) |
| `,` | Settings: asset cache and optional Slurm accounts |
| `/` `o` `r` `q` | Search · open a reviewed recipe file · refresh · quit |

Anything that downloads, builds, registers or submits shows one review first. Approve each listed item (`a`, `b`, …), then press `enter`; the job starts immediately and up to four run at once while you keep browsing. A Slurm build shows its job ID, whether it is still queued (with the scheduler's reason) or the node it runs on, and its downloads and build log as they happen. Quitting asks before cancelling unfinished jobs; completed assets remain. If `BINDOCRACY_CACHE` is set, the cache field in Settings is read-only. Changing the cache does not move existing assets or modify campaigns.

### Targets, campaigns and runs in the same app

`bindocracy tui targets` or `bindocracy tui campaigns` opens the app on that section. Press `1`, `2` or `3` to switch between **tools**, **targets** and **campaigns**; the list, the detail pane and the jobs strip work the same way in each. Every action below runs the command named beside it, so the later sections of this guide describe the same steps.

| Section | Key | Action |
| --- | --- | --- |
| targets | `n` | Predict a target from a pasted sequence or a FASTA file: choose an installed predictor, steps and resources, review, then submit (`create-target NAME --config … --wait`). The jobs strip shows the stage and the Slurm job |
| targets | `a` | Register existing target files (`target-add`) |
| targets | `c` / `enter` | New campaign for the selected target (`new-campaign`) |
| campaigns | `n` / `enter` on a campaign | New run: name, binder length, generators and scorers chosen with `space` (`new-run`). A run starts as a draft; nothing is submitted |
| campaigns | `e` / `enter` on a draft | Edit each tool's walltime, GPUs, sampling and native settings (the `edit-run --tui` editor) |
| campaigns | `s` | Review, then submit the selected run, or every enabled run when a campaign is selected (`run NAME`); on a submitted run it attaches or resumes |
| campaigns | `v` | Results of the campaign (`results`) |

Run states are `○ draft`, `◷ queued`, `⟳ running`, `✓ done`, `✗` failed or blocked (with the reason) and `– disabled`; they refresh every 30 seconds while something is active. Predicting a target needs an installed scorer with weights, MSA setup and Slurm settings; the app says which one is missing. Closing the app does not cancel submitted Slurm jobs.

The review shows estimated download bytes and cache-filesystem free space. Unknown image/build/extraction sizes stay explicitly unknown; overlapping model bundles may show only a lower bound. Free space is not a user-quota or peak-storage guarantee.

For scripts, the equivalent initialization is `bindocracy tools init --cache /path/to/shared-or-private/cache`. `bindocracy tools list` shows the installed tools with their status (`✓ ready`, `● installed`, `▲ needs fix`), including MSA and, under the scorer, the models/Protenix variants whose required weight files are present; `--all` adds the tools you could install and `--paths` the configured locations. It uses the nearest project's configuration, falling back to your user configuration; the selected config is shown on the first line. Broken entries are listed as `▲ needs fix` with the reason. These are file checks, not proof of successful GPU inference.

Configuration lives at `$HOME/.bindocracy/config.yaml`; installations are independent of campaigns. `BINDOCRACY_CONFIG` selects a different user config. `BINDOCRACY_CACHE` overrides the asset-cache location without changing registered external paths. A shared cache is storage, not a shared user identity: other users' configuration and campaigns must not be modified.

Choose **one** acquisition route:

```bash
# Reuse registered tools from an existing Bindocracy directory, without copying assets.
bindocracy tools link /path/to/previous-bindocracy-directory

# Or inspect a supported recipe, then install it into the selected cache.
bindocracy tools catalog boltzgen-source --definition
bindocracy tools install boltzgen-source --allow-build --fakeroot
```

The source cache directory need not still exist when the registered assets are elsewhere; those asset paths must remain readable.

Individual installations can also be linked using their recipe, for example:

```bash
bindocracy tools link scorer-local --directory /path/to/scorer --accept-license
bindocracy tools list
bindocracy tools validate
```

Recipe linking also accepts an existing user environment directory (`config.yaml` or `.bindocracy/config.yaml`), a legacy project (`bindocracy.yaml`), or its exact YAML path via `--directory`. When several configurations coexist, pass the exact YAML rather than relying on an arbitrary choice.

Only pass `--accept-license` after reviewing the recipe's license. Builds require a supported container builder and the appropriate site permissions. `tools validate` checks assets, not scientific execution or GPU compatibility. It is an optional diagnostic; do not put it before every run.

`bindocracy tools` lists what is installed; `bindocracy tools --tui` opens the full-screen manager. `tools install TOOL` and `tools link TOOL --directory DIR` accept a tool ID (or a recipe ID when a tool has several), and `--dry-run` shows the plan without changing anything. `tools weights MODEL` and `tools msa` are the same commands as `weights-install` and `msa-setup`. Subcommands and `--config` inputs work without terminal prompts. Put `--json` before the command for machine-readable results and errors.

### Scheduler defaults

Listing/linking tools, importing a target and creating an empty campaign need no Slurm configuration. Before remote builds or model execution, supply real scheduler settings in the user config. They become defaults for new campaigns:

```yaml
cluster:
  executor: slurm
  account: YOUR_ACCOUNT
  default_partition: YOUR_GPU_PARTITION
site:
  controller:
    account: YOUR_ACCOUNT
    partition: YOUR_CPU_PARTITION
    cpus: 1
    memory_gb: 2
    walltime: '01:00:00'
    gpus: 0
  max_workers: 2
  max_total_gpus: 2
resources:
  gpus: 1
  cpus: 8
  memory_gb: 64
  walltime: '01:00:00'
```

These are field examples, not approved resource requests. Replace the account/partition names and choose your site's limits. For noninteractive initialization, put the settings in `environment.yaml` and use `bindocracy tools init --config environment.yaml --cache PATH`. A controller uses CPUs; workers use the GPUs in each tool's configuration. Configured installation paths must be accessible from compute nodes.

## 3. Register or create a monomer target

Import prepared files:

```bash
bindocracy target-add monomer --directory /path/to/target-files --chain A
```

The directory must contain actual target inputs, not renamed placeholders. FASTA can be derived from a supplied structure. Imports currently require a standard amino-acid chain; chemically capped or nonstandard-residue structures need a suitable prepared protein target. Use `target-add --help` to select explicit files when multiple candidates exist.

To generate a new target from your sequence:

```bash
bindocracy create-target monomer --tui --configure
```

Paste the sequence or a single-record FASTA, including wrapped lines, then press Enter on a blank line to finish. A FASTA file path is also accepted. Choose from the scorer models installed in the selected configuration, then enter recycling steps, sampling settings and prediction resources. Protenix offers only installed variants.

This writes **`monomer.creation.yaml`** without submitting jobs. Edit it to adjust `predictor.recycling_steps`, `predictor.sampling_steps`, the seed, or resources. Runtime, MSA and scheduler settings inherit from the current project/user configuration. Then launch:

```bash
bindocracy create-target monomer --config monomer.creation.yaml --wait
```

Alternatively, `bindocracy create-target monomer --tui --wait` prompts and launches immediately. `--predictor esmfold2` preselects that installed model; it does not replace its scientific settings.

Generation needs configured MSA assets and scheduler settings. If they are missing, use **MSA setup** and **General configuration** in `bindocracy tools --tui` once. The MSA image must provide GPU-capable `colabfold_search`; its database must contain prepared UniRef/environmental components. Bindocracy does not download these databases or call a public MSA server. See [MSA asset requirements](install-slurm.md#optional-generate-or-reuse-the-target-msa). Backends that do not consume an MSA still generate and retain one for analysis.

Without `--wait`, repeat the same command to resume the recorded job state. When Slurm accounting lags, Bindocracy also checks the live queue. `--wait` tolerates up to 60 seconds of continuously unconfirmed scheduler status before returning `unknown`; rerunning resumes the same job, never submits a replacement. A disappearing queue entry alone is not proof of success.

Successful creation publishes **`monomer.fasta`, `monomer.a3m` (MSA), `monomer.pdb`, `monomer.cif`, `monomer.yaml`** and a creation receipt, then registers the target in the selected environment. The output directory appears only after successful collection; intermediate files remain in `.monomer.creation/`. No alignment or structure is fabricated when prerequisites are missing. A fully standalone configuration can instead publish files for subsequent `target-add`.

Generated CIFs include the polymer/entity metadata needed by PXDesign, while retaining the prediction's coordinates and author residue numbering. For a target generated by an older version that reports an invalid `label_entity_id`, repeat its original `create-target` command with the same configuration after updating Bindocracy. This repairs only receipt-verified generated metadata; it does not rerun prediction or change the FASTA, MSA or PDB. Keep the `.monomer.creation/` directory for recovery. Edited artifacts are not overwritten.

## 4. Create the campaign

```bash
bindocracy new-campaign campaign --target monomer
cd campaign
bindocracy results
```

Creation immediately initializes `campaign.yaml`, `campaign.duckdb` and `runs/`. The empty database is valid. The campaign has one target; importing another target means creating another campaign. A YAML input can select the target and override defaults: `bindocracy new-campaign campaign --config campaign-input.yaml` with `target: monomer`.

## 5. Author a run

```bash
bindocracy new-run screen --generator boltzgen --scorer sequence --binder-length 80
# Or choose installed tools in the terminal:
# bindocracy new-run screen --tui
```

`--tui` opens a terminal form: select generators and scorers with Space and enter the initial binder length. Open the configuration editor before creating the run to set **each tool's** walltime, GPUs, CPUs, RAM and scientific parameters. Tools keep separate settings; changing one does not change the others. Advanced YAML exposes the complete per-tool configuration, including nested model options, cluster settings and hotspots. Run-level configuration controls enablement and orchestration. Configuration errors stay in the editor for correction; cancelling does not save or submit anything. For sequential tool-selection prompts instead, use `--interactive`.

**Walltime does not determine the number of binders.** It limits each worker's execution time; actual throughput and acceptance depend on the tool, target and protocol. Set the tool's native sampling budget separately:

| Tool | Count settings | Meaning |
| --- | --- | --- |
| BindCraft2 | `sampling.jobs`, `sampling.designs_per_job`, `sampling.max_trajectories` | Independent jobs, accepted-design goal per job, and trajectory-attempt cap per job. Filters, the attempt cap or walltime can prevent reaching the goal; concurrent workers can overshoot it. |
| PXDesign | `sampling.jobs`, `sampling.designs_per_job` | Independent jobs and requested samples per job. Its result table can include failed samples, so requested count is not successful-binder count. |

Other native controls, such as PXDesign diffusion steps/preset and scorer recycling steps, remain independent of walltime and count.

Scorer choices reflect installed model weights and their exact variants, not every backend supported by the scorer runtime. Named campaign scorers use their own effective runtime paths. `sequence`, `epitope` and `weighted-objective` are bundled CPU metrics, not downloaded prediction models. `sequence` is not a binding-quality score; smoke presets are lightweight test protocols, not scientific recommendations.

The equivalent configuration route is `bindocracy new-run screen --config run-input.yaml`:

```yaml
generators:
  design:
    tool: boltzgen
    binder_length: 80
scorers:
  sequence: sequence
orchestration:
  concurrency: 2
```

Paths inside a referenced tool YAML resolve beside that YAML. The generated files contain the complete editable configuration, including inherited resources.

To reopen a saved **unsubmitted** run:

```bash
bindocracy edit-run screen --tui
```

For the same operation from a complete authored run-input YAML, use `bindocracy edit-run screen --config run-input.yaml`. You can also edit `runs/screen/run.yaml` and the per-tool YAML files beside it directly. Paths entered in the terminal editor resolve relative to the campaign directory; paths in imported YAML resolve relative to their source document.

The orchestration document lists at least one generator and one scorer. Each tool owns its settings and resources. Use `enabled: false` in `run.yaml` to skip a draft when dispatching all runs. Keep each stage's YAML separate, even when two stages use the same plugin. The editor refuses to overwrite a submitted run or a draft changed since it was opened; use a new run name for changes to an already submitted experiment.

## 6. Run, inspect and revise

```bash
bindocracy run screen
# Or dispatch all enabled drafts:
bindocracy run all
bindocracy status
bindocracy results
```

The command handles native planning and submission internally. There is no manual SHA-copying or separate approval command in this path. Multiple runs share `campaign.yaml`'s worker/GPU ceilings; each tool still has its own job resources.

Repeating a run command attaches to the existing execution rather than generating a duplicate. The authored name identifies the workflow; native generation/scoring attempts have their own database IDs, exposed with the stage results. Completion requires all relevant outputs to be parsed and committed. `DONE` is library-owned evidence, not a user-controlled skip flag.

`status` shows unsubmitted named runs as `EDITABLE` or `DISABLED`, separately from native execution records. Disabling a draft prevents dispatch; it does not cancel jobs already submitted.

Inspect the DuckDB data with your preferred read-only analysis tool, or use `results` and the existing selection commands. There is no mandated ranking metric. Fix invalid draft YAML and rerun the same command. Once submitted inputs have been frozen, create a new named run for a changed scientific protocol rather than mutating execution history.

## 7. Score existing candidates

```bash
bindocracy add-scorer review --preset boltz2-smoke
# Edit scorers/review/config.yaml if needed before execution.
bindocracy score all --scorer review
bindocracy results
```

Install or link the Boltz2 scorer runtime before using this example. `boltz2-smoke` is an explicit lightweight prediction protocol, not a binding recommendation. `add-scorer --config FILE` accepts an explicit scorer configuration; the command can also prompt in a terminal. Scoring requires a nonempty candidate database and evaluates missing measurements for the exact protocol/metric/replica, not merely a missing display name. It does not regenerate candidates. Repeating the command must not submit duplicate work or duplicate committed measurements.

## What still counts as an error

Malformed configuration, missing model assets, incompatible target inputs, unavailable scheduler accounts, exceeded budgets and ambiguous submission ownership are errors. Their diagnostics belong to the command that needs the information. Internal locks, content identities and ingestion transactions remain necessary even though users no longer copy hashes or run a checklist of validation commands.

For advanced single-stage native commands, frozen plans and scheduler diagnostics, see the [Slurm reference](install-slurm.md). Those interfaces are not prerequisites for this workflow.
