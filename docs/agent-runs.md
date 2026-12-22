# Reviewed agent runs

The installed `bindocracy agent` commands add a reviewed agent bundle to an
**existing campaign**. A checkout is not required. Install Bindocracy normally
with pip/uv, or activate its existing environment. Nothing starts on installation
or initialization; `run` and `resume` are previews unless you add `--execute`.

## Initialize and review

Your native project must already contain a target, an RFD4 design launch and an
ESMFold2 scorer configuration. Use the existing setup/TUI and launch/scorer
commands to prepare those. Enter the campaign directory:

```sh
bindocracy agent init
bindocracy agent run --config agent/run.yaml
```

Both commands are offline: no OMP process, executable probe, scheduler request or
GPU job. `init` validates existing configuration and creates `agent/` atomically;
it refuses to overwrite any existing destination. Preview does not create a run.

To select explicitly, or create another reviewed variant:

```sh
bindocracy agent init --campaign /shared/project/campaign \
  --design rfd4_proteina --scorer esmfold2 --output agents/alternative
```

The `--output` parent must already exist. `--project` can identify a project
outside the current directory; an explicit campaign can locate its own project.
Without `--campaign`, the command uses the current campaign or the project's sole
registered campaign. Ambiguous supported launches/scorers require `--design` or
`--scorer`; it never silently chooses between them.

| Editable input | Purpose |
|---|---|
| `agent/run.yaml` | Workflow, named role bindings, models/tools, document assignments, global call/time caps |
| `agent/GOAL.md` | Scientific task and required public decision summaries |
| `agent/roles/scientist.md` | Planner responsibilities and evidence requirements |
| `agent/roles/operator.md` | Execution responsibilities and Bindocracy handoff requirements |
| `agent/policy.json` | Numeric objective/filters, permitted parameter rules, round/candidate/resource limits |
| `agent/project.json` | References to the existing project, campaign, selected launch/scorer and campaign database |
| Existing launch/scorer YAML | Scientific configuration and installed runtime settings—the source of truth |
| `agent/documents/` | User-supplied reference documents; explicitly assign them in `run.yaml` |

References resolve relative to the file containing them. Scientific settings are
not copied into another editable agent configuration. Edits to the referenced
native YAML are picked up by the next preview/new run; each executed run freezes
its effective inputs and their source provenance.

The initial policy permits three additional rounds, uses the selected launch's
candidate count, targets strict `esmfold2_iptm > 0.8`, and starts without a previous
baseline. It conservatively allows length/seed variation; recycling strategy,
job count and batch allocation initially remain at their reviewed values.
Review these bounds, scoring setup, partitions, worker times and total budgets
before execution. `GOAL.md` prose does not override the numeric policy.

A fresh campaign records `initial-context.json` as **unmeasured configuration**,
not a fabricated baseline score. To use previous results, set `baseline_work` in
the policy to a compatible completed execution workspace (for example a prior
run's `rounds/001`), then preview again. The target/scoring identity and evidence
must pass validation.

## Execute only after approval

```sh
bindocracy agent run --config agent/run.yaml --execute
```

Execution requires authenticated `omp` and the installed `bindocracy` CLI on PATH.
The foreground controller prints its run directory and creates a unique private
`agent/runs/<timestamp>-<id>/`. The path displayed by a preview is tentative;
execution chooses a fresh ID. Use shared storage accessible to the cluster.
No tmux session or persistent server is created automatically.

The scientist proposes a complete allowed parameter map, cites evidence, and
provides an observation, hypothesis, expected outcome and concise public
justification. Code validates the proposal and reserves its candidate/GPU-hour
budget before execution. The operator receives the accepted frozen configuration
and uses native Bindocracy planning/submission. Python monitors jobs; models are
activated at decision, completion or failure boundaries, not for status polling.

The execution profile is deliberately bounded: RFD4 generation, full-complex
ESMFold2 scoring with one sample, one scoring shard and one GPU worker at a time.
Unsupported custom specs, drivers, candidate selection, extra readers and other
scientific configurations fail explicitly instead of being silently discarded.
Before activating the executor, execution and resume create or restore the
round-local scorer scratch parent and check the configured scorer container,
weights directory, wrapper and optional source overlay. Missing paths stop the
round before generation can start; this does not verify model loading or weight
completeness. Existing plans, generated designs and scratch contents are preserved.
`init` and preview remain read-only and do not qualify GPU readiness.

Each round materializes isolated native authoring files from the frozen inputs.
It does not rewrite the original project/campaign/launch/scorer files. Independently
validated, completed generation/scoring/ranking bundles are then published into
the **original `campaign.duckdb`**. Published run display names are namespaced as
`agent-<UUID>` to avoid collisions with native `r0001` names; UUIDs, candidate IDs,
configs and metrics retain their identity. `project-publication.json` records the
source bundles and publication mapping. Publication is idempotent: an interrupted
publication retries ingestion, not generation or scoring.

## Inspect, resume and report

```sh
RUN=agent/runs/<timestamp>-<id>

bindocracy agent status --run "$RUN"
bindocracy agent report --run "$RUN"

# Adaptive campaigns only; first inspect the continuation preview.
bindocracy agent resume --run "$RUN"
bindocracy agent resume --run "$RUN" --execute
```

`status` reads saved state, call reservations, candidate/GPU-hour reservations and
report locations without taking an execution lock, invoking a model or probing
the scheduler. Its timestamp describes saved evidence, **not a live scheduler
observation**. It works while an activation is running.

`report` regenerates HTML and public conversation exports from saved evidence.
It takes the run lock and refuses to race an active controller. No model or job is
launched. Reports distinguish measured results from initial configuration and
retain per-round proposals, outcomes, score plots and evidence links.

`resume` uses only immutable run snapshots, even if the editable bundle/native
configuration has changed or disappeared. It preserves the original deadline,
accepted proposals, candidate reservations and global call budget. Failed or
interrupted activations remain charged. Changed snapshots or inconsistent
reservations stop continuation rather than refunding resources or silently
starting another run. A completed run is not reactivated. Stopping the controller
does not cancel already submitted jobs; reconcile saved job evidence before
resuming.

Inspect `REPORT.html`, `REPORT.md`, `conversation.md` / `conversation.jsonl`,
accepted proposals, round configurations/results and publication receipts.
Public exports contain public messages/tool history and decision summaries, not
private chain-of-thought. Raw native sessions remain private run artifacts.

Add root `--json` for machine-readable command results, for example:

```sh
bindocracy --json agent status --run "$RUN"
```

Execution progress is written to stderr; stdout contains one JSON result envelope.

## Roles and documents

`workflow.bindings` maps fixed workflow slots to your role names. Adaptive runs
have `planner` and `executor`; the CPU document relay has `main` and `literature`.
All declared roles must be bound exactly once. Arbitrary role graphs, automatic
spawning and additional roles are not part of this version.

For each role, edit `prompt`, `model`, `tools`, `documents` and
`turn_timeout_seconds`. `model: null` uses the authenticated OMP default. Tools
cannot exceed the workflow slot's supported profile. A role timeout must fit the
campaign turn cap. Global YAML elapsed/call caps apply in addition to per-round
and planner limits; resume never resets them.

For a reference file, add a name/path under `documents` and include that name in
the appropriate role's `documents` list. Every declared document must be assigned.
Only assigned documents are included in each role's context. This is **not an
operating-system sandbox**: the executor has shell access. Use trusted inputs,
review permissions, and run under an appropriately restricted account.

Scientific permissions currently cover binder length, RFD4 recycling strategy,
seed, generation jobs, designs per job and batch size. Rules require consistent
mirrored configuration fields, fixed `jobs × designs_per_job` candidate count,
and a batch size dividing designs per job. They do not grant arbitrary changes
to targets, scoring protocols, paths, commands or budgets.

## Runtime layout and examples

The installed runtime lives under `bindocracy.agentic`:

- `cli.py` / `service.py`: commands, explicit admission, status, resume and reporting.
- `scaffold.py` / `project.py`: project discovery, editable references, frozen native
  configuration materialization and result publication.
- `bundle/`: input validation, role contexts and durable global call reservations.
- `campaign/`: proposals, evidence, iteration budgets, round admission and campaign reports.
- `execution/`: OMP invocation, native Bindocracy job monitoring and public histories.
- `document/`: CPU-only document-transfer acceptance workflow.
- `templates/`: installed prompt resources, independent of checkout locations.

The repository's explicit-input example scripts remain available, using the
installed runtime rather than their own implementation. The reviewed CPU relay
is `instructions/document-test/run.yaml`; the older GFP example is
`instructions/adaptive/run.yaml`. Preview either with `bindocracy agent run
--config PATH`. The document relay has exactly three read-only model activations,
no scientific jobs, deterministic information-transfer grading, and no resume.

Older pre-packaging execution workspaces are not upgraded in place. Keep their
existing reports/history; use their original runner version for continuation or
start a newly reviewed run. Do not edit frozen metadata to force compatibility.
