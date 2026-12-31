# Library-first API: features and acceptance checklist

## Scope and order

Branch: `feature/library-first-api`.

Make the library usable by a human following [the new-user guide](library-quickstart.md) before redesigning the agentic workflow. YAML, flags and terminal interaction call the same library services. Existing research-harness work is preserved; harness changes here only follow the renamed tool commands.

Checked feature items below mean implemented API behavior with focused regression coverage. They do **not** mean every tool, model or cluster has been scientifically qualified. Live scientific acceptance remains an explicit gate at the end of this document.

## F1. Persistent user environment

- [x] `bindocracy tools` initializes or opens the user's tool manager without a campaign. `tools --tui` opens the full-screen manager.
- [x] Save user settings at `$HOME/.bindocracy/config.yaml`; allow `BINDOCRACY_CONFIG` to select another user configuration.
- [x] Cache precedence: `BINDOCRACY_CACHE` → explicit `--cache` → saved setting → `$HOME/.cache/bindocracy`. Do not rewrite registered external model paths.
- [x] `tools init` creates a cache; `tools link` can reuse a previous installation directory/configuration without copying its assets or modifying another user's configuration.
- [x] Select generators, scorers and other registered plugins; install supported recipes with `tools install` and the existing acquisition/build infrastructure.
- [x] List and describe tooling with `tools list`, `tools describe` and `tools catalog`. Static validation is an explicit `tools validate` operation; GPU runtime testing remains distinct.
- [x] Keep caches, model assets and user configuration independent of campaign scientific settings. Coordinate configuration publication with tool registration.
- [x] Persist `msa-setup` in that same user configuration rather than creating a second project file. Storage-only MSA setup needs no scheduler; searches require configured or explicitly supplied account/partition settings.
- [x] Allow initialization, browsing and linking without a Slurm account. Builds and execution require actual configured resources, not invented accounts.
- [x] Support terminal interaction and noninteractive YAML/flags through the same services.

**Acceptance cases:** clean home; second invocation outside the original directory; shared installation reuse; download/build registration; environment-variable precedence; missing assets; malformed configuration; concurrent registration; refusal to overwrite foreign assets. Static paths/SIF headers must never be described as executed-model qualification.

## F2. Campaign scaffold and target import

- [x] `bindocracy new-campaign DIRECTORY` creates `campaign.yaml`, an initialized `campaign.duckdb`, and `runs/`.
- [x] A campaign owns one target and its results. Tool installations remain outside it.
- [x] Select an existing target or import inputs with `target-add`. Resolve paths relative to their declaring document.
- [x] Support YAML input and terminal selection without requiring generators, scorers or scheduler settings at campaign creation.
- [x] Publish a coherent scaffold and refuse an occupied destination without altering it.
- [x] Inspect an empty campaign through `results` without mutating its database.

**Acceptance cases:** empty campaign; imported target; sequence/structure/chain mismatch; ambiguous input; occupied destination; failed database initialization; reuse of the user environment by another campaign. Creation must not submit scientific jobs.

## F3. Create a monomer target

- [x] `bindocracy create-target NAME` accepts a sequence or single-record FASTA through YAML/flags/terminal settings.
- [x] Select a supported installed structure predictor and consume real configured resources.
- [x] Implement native MSA preparation followed by monomer prediction, rather than fabricating structures or substituting a single sequence for requested MSA generation.
- [x] Validate and publish matching `.fasta`, target `.yaml`, MSA `.a3m`, `.pdb` and `.cif` outputs.
- [x] Preserve provenance, failed execution and restart identity. Repeating delivery must not duplicate scientific work; uncertain submission is not an invitation to resubmit.
- [x] Register a completed target for campaign creation when using a user/project environment; explain explicit registration for a fully standalone configuration.

**Acceptance cases:** sequence parsing; absent predictor/MSA settings; failed prediction; incomplete output; sequence/chain disagreement; interrupted publication; repeated delivery; conflicting registration. These cases have controlled regressions. A real MSA → predictor acceptance run still requires installed predictor assets, MSA access and authorized compute.

## F4. Author runs

- [x] `bindocracy new-run NAME` creates `runs/NAME/run.yaml` plus one configuration per selected tool.
- [x] Choose installed tools using terminal prompts, flags or YAML. Require at least one generator and one scorer.
- [x] Preserve tool-specific settings and independently specified computational resources.
- [x] Express dependencies, parallelism and enablement in orchestration YAML.
- [x] Keep a stable authored name and expose native generation/evaluation database IDs separately. A workflow name is not falsely presented as a single database execution ID.
- [x] Allow editing unsubmitted drafts without handling digests or running a separate checker. Freeze submitted science; revised science uses a new authored name.

**Acceptance cases:** single and multiple generators; absent generator/scorer; unavailable tools; per-tool resource overrides; nested relative paths; occupied run directory; malformed editable YAML; edits after dispatch. A bundled sequence scorer is a measurement plugin, not evidence of binding quality.

## F5. Launch, inspect and collect

- [x] `bindocracy run NAME` and `bindocracy run all` operate at campaign scope.
- [x] Use native persistent controllers and shared campaign capacity for parallel execution.
- [x] Perform necessary preparation/admission inside execution. Do not require the user to copy a SHA or perform a separate check → plan → approve sequence.
- [x] Attach repeated execution requests to existing identities rather than duplicate jobs.
- [x] Use existing tool parsers and commit outputs to the campaign DuckDB.
- [x] Derive `DONE` only after all required stages have completed and their results have been ingested.
- [x] Use `enabled: false` for author-controlled skipping. A manually created DONE file is not completion evidence and cannot bypass ingestion.
- [x] Keep editable/disabled authored workflows distinct from native execution records in `status`. Show the authored name without interpreting its directory as a broken execution manifest.
- [x] Keep capacity waiting, active execution, failure, partial ingestion and uncertain submission distinguishable. Filtered status views cannot establish whole-workflow completion from only a subset of stages.

**Acceptance cases:** named/all execution; parallel admission; disabled and completed workflows; no authored runs; malformed drafts; failed stages; lost scheduler replies; restart; native database membership; editable and malformed status records; partial completion under a tool filter. Controller/ingestion regressions use an injected scheduler, not an asserted live GPU success.

## F6. Add scorers to existing evidence

- [x] `bindocracy add-scorer NAME` creates a campaign-local scorer configuration from a preset or tool YAML, including terminal selection.
- [x] `bindocracy score all` evaluates existing candidates missing the requested measurements, without generating new designs.
- [x] Reject an empty candidate database or absent scorer configuration with a repairable message.
- [x] Determine missingness from exact protocol, metric, replica and finite successful results—not a matching metric name or any existing row.
- [x] Deduplicate active scoring work and skip already complete measurements on replay.
- [x] Preserve measurements from old protocols; changed settings create separately attributed results.

**Acceptance cases:** empty database; unconfigured scorer; fully/partially scored populations; failed or nonfinite measurements; changed protocol; replay; incomplete coverage split across executions. Do not silently pool partial executions into an apparently complete result.

## Checks removed from the ordinary journey

- Mandatory standalone installation checks before browsing or authoring.
- Repeated manual check/plan/approve steps after an explicit execution request within configured limits.
- User copying SHA values between commands.
- Revalidating unrelated installed tools when only a subset is selected.
- Treating every temporarily invalid scientific draft as controller corruption.
- Agent/reviewer ceremony for ordinary library operations.

Advanced native commands remain available, but are not prerequisites in the new-user guide.

## Checks retained inside the relevant operation

| Boundary | Check | Reason |
|---|---|---|
| Acquisition | License/access authorization, download integrity, declared paths and explicit trusted-build permission | Do not execute untrusted code or bypass access restrictions. |
| Configuration consumption | Parse/schema errors, unknown fields, valid resources and selected-tool availability | Fail locally before costly work; drafts may be invalid between edits. |
| Target consumption | Sequence/structure/chain/MSA agreement and selected-tool requirements | Prevent plausible but scientifically incorrect results. |
| Submission | Identity, ownership, shared capacity and durable submission intent | Prevent duplicate jobs, overspending and unsafe retries. |
| Ingestion | Parser contract, candidate membership, terminal state and provenance | Scheduler success is not proof of complete scientific evidence. |
| Incremental scoring | Exact protocol/metric/replica coverage and finite successful measurements | Avoid skipped evidence and silent pooling across protocols. |
| Publication | Existing-destination protection and coordinated configuration/database writes | Preserve user data and concurrent updates. |

## Verification and remaining qualification gates

- [x] Install the changed package into an isolated environment using `uv pip install`.
- [x] Exercise public environment initialization, shared-asset linking, listing and static validation without internal state-repair calls.
- [x] Exercise public target import, two campaigns sharing the user environment, empty results, run/scorer authoring, named/all disabled dispatch and status.
- [x] Exercise public error paths for occupied destinations, empty scoring and missing target-prediction prerequisites.
- [x] Drive first-use tool initialization, the tools menu, full-screen tools manager and run-authoring prompts in actual PTYs.
- [x] Run focused regressions for environment, target creation, run execution/ingestion, incremental scoring, status and affected native/harness callers. Scientific outputs and scheduler behavior in these regressions are controlled test inputs.
- [x] Provide exact commands and editable YAML in the new-user guide.
- [ ] Qualify real MSA → monomer prediction with the site's installed predictor and MSA service.
- [ ] Qualify a live generator → scorer → DuckDB workflow and incremental rescoring on authorized Slurm/GPU resources.
- [ ] Qualify each selected tool's real download/build and scientific execution; catalog availability and static validation are insufficient.
- [ ] Have the user follow the guide without maintainer guidance and resolve unclear steps before redesigning the harness.

The isolated public walkthrough had a linked generator, but no registered structure-scorer runtime or MSA configuration. Target creation correctly stopped with a missing-runtime error. No live GPU job was submitted. These scientific qualification gates remain open; unit tests and terminal smoke tests do not close them.
