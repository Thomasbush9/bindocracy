# Bindocracy roadmap: install, run jobs, then add agents

**First milestone:** someone outside the lab can install Bindocracy on a clean Linux machine, point it at existing containers or fetch permitted ones, run a job manually within their resources, and retrieve its result. The same release must also run through Slurm on a separately configured cluster. A successful install, dry-run, scheduler job ID, or generated report alone does not pass this milestone.

**Second milestone:** the user chooses a single agent or a named team to operate the same approved job workflow, with a deadline, resource limits, and durable status. **Third milestone:** add literature and retrospective results analysis as optional agent capabilities. Neither documents nor agents are dependencies of the manual library.

## Current implementation priorities — parallel generation, then parallel scoring

This checklist is the next manual-workflow milestone, ahead of agents. The
initial supported deployment is **Slurm**; standalone GPU execution remains a
later portability milestone. Existing installer recipes do not establish GPU
qualification for every tool/hardware combination.

**Current implementation:** the parallel round uses `generate-all` for generation
only, or `pipeline-init --all-generators` / repeated `--design` with scorers.
Each launch retains its own job count and resources; the campaign owns the total
worker/GPU budget. Database ingestion is the phase barrier. Different hotspot
contexts receive separate scoring branches, never a silently mixed objective.
The checklist below separates implementation from full model qualification.

### Execution contract

One campaign owns one target and one database. A round selects named generator
launches and scorer configurations. Each launch retains its own scientific
settings, job count and per-job resources. Campaign-wide limits cap aggregate
workers and GPUs; they must not impose an artificial tool-by-tool dependency.

For example, a round with N RFD4 jobs and M FreeBindCraft jobs makes all N+M
generation tasks eligible for scheduling. Slurm availability and approved
resource limits determine how many actually run together. A controller is not
counted as a requested generation job.

The phase order is:

1. Freeze and approve the selected generators, scorers and resource limits.
2. Submit independent generator jobs without waiting for another tool to finish.
3. Collect each completed run and commit its designs/provenance to the campaign
   database through coordinated writes.
4. After every selected generation run has completed successfully and ingestion
   is committed, freeze the exact database candidate selection for this round.
5. Make independent scorers eligible together against that same frozen selection.
   Collect their scores into the same database; run dependent geometry/ranking
   stages only when their required upstream measurements are committed.

“Parallel scorers” means independent scorer configurations and their shards;
it does not remove real dependencies between prediction, geometry and ranking.
The round selection must preserve origins and must not accidentally include
older campaign designs, overlapping rounds or subsequent database arrivals.

A failed, cancelled, partial or uncertain generator blocks the scoring barrier
by default. Keep successful results and report the blocking runs. Scoring a
successful subset requires an explicitly reviewed selection and approval, not
a silent fallback. An empty candidate set is reported explicitly without
launching model scoring jobs. A scorer failure must not discard successful
siblings' scores or mark dependent stages complete.

### Next implementation checklist and independent session boundaries

- [x] **W1 — Non-AF3 scoring weight acquisition.** Public `weights-list` /
  `weights-install` and TUI **Model weights** cover Boltz1/2, AF2, ESMFold2 with
  ESMC-6B, Protenix mini/base, Promera with TinyProt data, and upstream OpenFold3.
  Chai-1 already embeds its public model data during source installation.
  Downloads are pinned, additive and independently receipted; changed existing
  files are refused. This is acquisition coverage, not all-backend image
  installation or GPU qualification. The shipped Mosaic source image remains
  Boltz2-only; other Mosaic backends need a compatible linked image. AF3 remains
  user-supplied. Real structural scoring qualification stays under G4.


- [x] **G1 — Parallel generation admission.** Replace the sequential all-generators
  path with one durable scheduling authority for the approved round. Reuse the
  existing Slurm/Snakemake execution and frozen-plan contracts. Expose a clear
  generation-only entry point, provisionally `bindocracy generate-all`, and
  migrate the existing `run --all` behavior to the same implementation. Preserve
  launch-local settings and enforce aggregate worker/GPU limits across active
  campaign work. Acceptance: multiple jobs from two generator tools overlap when
  capacity permits, queue without loss when capacity is smaller, and never count
  controllers as design jobs. Reconnection or a lost submission reply cannot
  duplicate tasks.

- [x] **G2 — Database barrier and round selection.** Own round/run membership,
  coordinated idempotent ingestion, committed-completion state, and the frozen
  union of candidates produced by the selected generation runs. Do not let
  independent workers race to write the database. Preserve candidate identities,
  source runs, configurations, hotspots and native artifacts. Acceptance: early
  completion of one generator never releases scoring; failure, cancellation,
  empty results and interrupted ingestion have explicit outcomes; replay does
  not duplicate designs; unrelated campaign results never enter the round.

- [x] **G3 — Parallel scoring and combined pipeline.** Extend the existing
  `pipeline-init` / `pipeline-run` interface to select multiple generator launches
  and scorer configurations. A single reviewed plan runs parallel generation,
  waits for G2's committed barrier, then runs independent scorers in parallel.
  Reuse G1's admission authority and shared budget rather than introducing a
  second scheduler. Each scorer records protocol, candidate selection and
  exact source provenance, including selections spanning several source runs.
  Acceptance: scorers cannot start before the barrier, independent scorers
  overlap within limits, scores appear in the same DB, dependent stages wait,
  and resume/cancellation do not duplicate submissions or lose completed work.

- [x] **G4 — Fresh-user end-to-end qualification.** Own public-command acceptance,
  not execution implementation. Install/link tools, register one target, author
  two generator launches with multiple tasks, select structural scorers, approve
  one combined round, disconnect/reconnect, inspect results, then add a launch
  at a different hotspot on the same target. Verify actual GPU outputs, job
  counts, overlap where capacity permits, candidate/score DB contents, provenance
  and resource ceilings. Cover limited capacity, generator/scorer failure,
  partial and empty results, and restart recovery with deterministic small
  fixtures; qualify real model execution separately. Manual source edits or
  external scheduler scripts are not acceptable installation/workflow fixes.
  Qualified Slurm scope: fresh uv/pip environments, linked RFD4/FreeBindCraft
  installations, two tasks per generator, then Boltz2 complex prediction,
  geometry and ranking in the same campaign DB. Source builds, other model
  combinations and standalone GPU machines require separate qualification.

- [x] **U1 — Readable campaign results and selection.** Show generation and scoring
  coverage, missing/failed measurements, origin, hotspot, structures and lineage
  without asking users to read raw JSON or write SQL. Let users freeze a reviewed
  candidate selection for further work. Make status distinguish queued workers,
  active workers, controllers, ingestion and the phase barrier.
  Read-only filtered `results`, explicit execution phases and the CLI
  browse → review → freeze-selection workflow are implemented. Named immutable
  selections feed `score-run --selection` through the existing scorer/launch
  path; installation remains the setup TUI's responsibility.

- [ ] **O1 — First-class optimization rounds.** Build on the existing optimizer
  contract: selected database candidates → Mosaic refinement → child designs
  with parent lineage → independent rescoring. Expose editable scientific and
  compute settings through the same launch/pipeline experience. Do not equate
  another de novo generator run with refinement of selected parents.

- [ ] **T1 — Shared target preparation.** Prepare and validate the PDB/CIF
  representations required by selected tools from one target registration,
  preserving sequence, chain and hotspot mappings. Explicit paired PDB/CIF
  registration is supported; managed conversion remains open. MSA-only
  preparation is available through `msa-setup` / `target-msa`, adapting
  ProtForge's local GPU ColabFold search to project settings, Slurm resources,
  query validation, provenance and sequence/settings-based cache reuse.
  Container, GPU-prepared databases and cache must be supplied explicitly;
  no database download or downstream model rerun is included. The setup TUI
  provides an MSA page for linking, validating and saving these settings.
  A catalog installer and a container build recipe remain separate work.

- [x] **I1 — Installer defaults and opt-in GPU runtime readiness.** Tool-specific
  build recommendations are shared by CLI and TUI and remain separate from
  acquisition identity. Failures surface the worker/log cause, not just an
  allocation banner. `tools-test` and the TUI offer a separately approved,
  bounded Slurm GPU arithmetic check after linking or building. The inventory
  separates registration/file validation from current, failed and stale GPU
  receipts. This checks runtime arithmetic only, not model inference, weights
  compatibility, custom kernels or end-to-end scientific qualification.

**Integration ownership:** settle the round state, admission and frozen-selection
contracts before parallel implementation. G1 owns shared execution changes;
G2 owns DB/barrier changes; G3 consumes both contracts and owns pipeline/CLI
composition. G4 develops acceptance coverage independently. Keep one integration
owner for shared schemas and root CLI changes. U1, O1 and T1 consume the same
provenance and selection contracts rather than introducing another workflow
engine. This plan does not authorize submitting GPU jobs.

## M1 — Ship a portable library that actually runs jobs

**Product shape:** one Bindocracy distribution and CLI. Selectively port the colleague's experiment initializer, profiles, and recovery tests; don't vendor a second engine or ask users to initialize a submodule. Inspect the donor default branch and unique feature-branch changes before porting. Preserve mainline's Slurm executor pin unless a replacement passes deployment qualification.

**User journey:** install from a wheel or locked clone → create an experiment outside the installation → select `local` or `slurm` and specify resource limits → resolve and check assets → inspect plan → run → inspect status, logs, exit reason, and output. No source edits, lab paths, agent provider, or personal account defaults. Expose the same validated inputs, job IDs and statuses to Python callers and machine-readable CLI clients. A user should not need to write a Snakefile or submit script.

**Deployment sequence:** first qualify a Linux Slurm cluster with a shared filesystem and the current manual workflow above. Then qualify a standalone Linux host with local execution. Local CPU execution must work without a GPU or Slurm binaries. GPU tools need a compatible runtime/device and their own qualification; a CPU smoke is not workstation GPU support. The original P0–P4 matrix below describes the broader portability target, not a claim that both deployments are already supported. Do not claim native macOS, Windows, or other schedulers until tested.

| Session | Owns | Acceptance / handoff |
|---|---|---|
| **P0 — Integration and release contract** | Inventory donor features; define the site profile, asset reference, job request, status/receipt, and failure vocabulary using existing models where possible. Own top-level CLI wiring, shared model changes and lockfile. Provide a tiny redistributable CPU job with a known output. | Publish one manual job example, expected output and exit states, including failed and cancelled. Define where install, site, and experiment state live. No report schema or agent protocol is needed to start M1. |
| **P1 — Install and experiment setup** | Wheel resources, checkout-independent lookup for drivers and Snakefile, non-clobbering experiment initializer, and quickstart. Own distribution notices and a release audit for private emails, paths, logs, and history. | From an unrelated working directory with neither repo on the import path, install the wheel and initialize a writable experiment. The packaged workflow and drivers resolve. Repeating init preserves user edits. Exercise the documented clone path independently. |
| **P2 — Site profiles and containers** | Resolve explicit file mappings, shared directories, and per-user cache; separate offline checks from explicit downloads. Lock image digest, external assets, hardware, and rights per tool. Support licensed user-supplied files. Keep machine-specific profiles out of portable defaults. | Cover flat and nested layouts, override precedence, missing weights, wrong digest, interrupted download and offline reuse. Check and worker use the same resolved assets. Check performs no download or submission. For the existing cluster use the qualified hardware-specific root (`images_h100` or `images_rtx`), not an assumption that generic `images/` contains generators. |
| **P3 — Manual execution and lifecycle** | Extend the existing campaign/Snakemake path to a first-class local executor alongside Slurm. Keep resource limits, status, cancellation, failure propagation and ingestion consistent. Own execution code, not provider integrations. | The example completes through the public interface on local CPU and on Slurm. Verify the expected output and terminal receipt, not just exit code. An unsuitable resource request fails before launch; cancellation stops owned work; a lost submission reply does not duplicate a job. |
| **P4 — Independent install-to-result qualification** | Black-box acceptance from public instructions. Own the two-environment test matrix and qualification records; build the harness against P0's contract while P1–P3 work. | On a clean standalone host and a separately configured cluster, install the same wheel, run the manual example, and inspect the result. On the cluster also run a small benign example through an actual supported container adapter, verifying its output and recording image/runtime/hardware identity. Exercise the download path with a redistributable artifact and the no-download path with a shared image. Publish exactly which combinations passed. |

**Gate before starting agent implementation:** a second person can complete both documented manual journeys, with actual job outputs and no maintainer edits. A missing cluster allocation or untested adapter remains an explicit qualification gap, not a simulated pass.

## M2 — Let the user select an agent or a team

The manual interface remains authoritative. Proposed UX: `bindocracy agents list` shows installed adapters, availability and capabilities; `--agent NAME` selects one operator and `--team NAME` selects a reviewed role assignment. These are proposed interfaces, not existing commands. Manual mode remains the default and requires no provider packages or keys. An agent selection is executable configuration, not a display label: the current benchmark runner's `--agent-name` labels an externally supplied command.

| Session | Owns | Acceptance / handoff |
|---|---|---|
| **A1 — Agent selection and adapters** | A provider-neutral adapter contract and registry for approved external executables or optional provider integrations. Resolve a user's selected adapter/model, capabilities, and credential reference before allocating resources. Record identity/version but never credential values. No framework dependency in core. | Selecting between two configured adapters actually invokes the selected one on the same benign operator task. Unknown, unavailable, and unauthorized selections fail before submission; no silent fallback. Manual jobs still work with all adapters disabled. |
| **A2 — Durable single-agent operator** | Use the existing frozen-plan, broker, and budget machinery. Persist task IDs, approved plan digest, job receipts, deadline, and stop reason outside the model session. Sleep while the scheduler works; invoke the agent on meaningful events, not every poll. | Run an approved example while the client is disconnected. Stop on completion of the declared objective, deadline, budget, user cancellation, or a review requirement; distinguish these outcomes. After interruption reconcile uncertain effects before issuing new work. Preserve the benchmark runner's existing close-and-clean-up semantics; never blindly replay an external command. |
| **A3 — Multi-agent teams** | Build on A1/A2, not a second controller. A team maps named roles to selected adapters, with explicit permissions, task ownership, and one shared campaign budget. Only the trusted controller admits jobs. Start with an operator and a read-only reviewer. | The user can choose one agent or a team without changing the manual campaign file. A crashed reviewer does not lose a running job; concurrent agents cannot double-submit or multiply the budget. A proposed change outside the approved plan pauses for user review. |

**Gate:** first demonstrate a single selected agent completing a bounded, preapproved workload. Then demonstrate team mode using the same plan, executor, limits and receipts. Keep same-user CPU development distinct from production isolation and scheduler authorization; qualify those separately before advertising unattended cluster support.

## M3 — Add document-aware analysis as a late capability

| Session | Owns | Acceptance / handoff |
|---|---|---|
| **R1 — Documents and literature** | Private uploads, optional literature retrieval, document revisions, page/section citations, and review of extracted claims. Distinguish campaign-specific references from general methods papers. | Conflicting site descriptions stay unresolved until reviewed; a passage is recoverable from its citation. No private document leaves the machine without explicit permission. |
| **R2 — Retrospective measurements** | Extend existing read-only campaign reporting. On a fixed snapshot, describe distance to a confirmed site on an identified structure, exact-sequence diversity, run/generator/parent provenance, and score coverage by evaluator/version/condition. | A synthetic geometry has the known distance and units; an ambiguous mapping has no distance. A duplicate counts once for uniqueness but retains both origins. Missing measurements are not zero and incompatible scores are not pooled. |
| **R3 — Analyst role and review queue** | Join R1 citations to R2 observations. Produce a reproducible factual report without an LLM; offer the analyst as an optional member of a team. Preserve contradicting evidence and reviewer decisions. | Every substantive interpretation refers to a measurement or passage. A user can accept a correction or request a new plan revision without mutating the current run. Predicted geometry and scores are not presented as experimental confirmation. |

## Launching separate development sessions

1. **Use the [P0 manual contract](manual-job-contract.md) and [CPU example](../examples/manual_cpu/README.md) as the integration baseline.** Keep P0 as the integration owner throughout. The example exercises a checkout; it does not establish wheel portability.
2. **Once P0 publishes that contract, launch P1, P2, P3 and P4 in separate worktrees.** P4 writes acceptance tests independently; its final qualification waits for P1–P3 to merge. End this phase with two install-to-result receipts.
3. **After M1 passes, launch A1 and A2 against the agreed adapter interface; then A3.** Demonstrate single-agent operation before team operation. Do not make a model session the owner of a job.
4. **After M2 passes, launch R1 and R2 independently, then R3 to join them.** Analysis consumes job outputs; it is never required to install, submit, or recover a job.

Give each session this document, its row ID, the accepted contract revision, and its own worktree. Ask for owned changes, focused acceptance checks with outcomes, and any shared-interface request. Only P0 merges changes to shared schemas, the root CLI, and the lockfile. No implementation is authorized by this plan alone.
