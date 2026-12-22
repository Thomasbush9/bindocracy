# Autonomous GFP campaign — prepared, not launched

This scientific example uses the installed Bindocracy agent runtime and tool-enabled `omp -p` to operate Bindocracy. It does not run on import/install. The existing CPU smoke loop is unchanged.

## Scope

- Fresh project in an absolute private run directory chosen by the operator.
- Exactly 100 requested RFD4-Proteina candidates; 80-residue binders; seed 42; no invented hotspot.
- ESMFold-2 scores the complete generated cohort, followed by confidence-only CPU ranking.
- At most one H100 at a time; generation and scoring are sequential. Each GPU stage has a 12-hour worker limit; pipeline deadline 28h; CPU controller 29h; agent monitoring 30h including queue time.
- No package/model installation, shared-asset changes, extra candidates, scientific retries, Slack or Google Docs. Missing/incompatible assets produce an honest blocked report, not an unattended question.

Review [campaign.json](campaign.json) for this example's model/runtime paths and resource caps. Fixed execution prompts ship with the installed package; [ROLE.md](ROLE.md), [PLAN.md](PLAN.md), and [STATUS.md](STATUS.md) illustrate the authority, decisions, handoff and deliverables. The example role remains an explicit input to the adaptive example bundle.

For evidence-driven iteration over several bounded rounds, see [the adaptive campaign](../adaptive/README.md). It imports a completed baseline, validates proposals against a fixed goal/filter policy, and produces a cross-round report.

The default settings above are now a preset, not hardcoded target/count requirements. A separate experiment JSON can be selected with `--config /absolute/path/to/campaign.json`. It must include consistent candidate/sampling counts, target asset paths relative to that file with matching SHA-256 pins, fixed scoring configuration, and explicit runtime limits. Preview validates this custom configuration without launching anything. Resume always uses the original snapshots.

The bundled GFP target is [AlphaFold DB AF-P42212-F1 v6](https://alphafold.ebi.ac.uk/entry/P42212), chain A. Its 238-residue sequence matches the repository's avGFP FASTA. The mmCIF, original API metadata and FASTA are saved under `assets/` and pinned by SHA-256. Attribution: AlphaFold Protein Structure Database, Google DeepMind and EMBL-EBI, UniProt P42212, CC BY 4.0. It is a **predicted canonical polypeptide**, not an experimental or mature-chromophore model. Scores are computational hypotheses, not proof of binding.

The configured shared model assets are reused read-only. The Mosaic source overlay and complete ESMFold2/ESMC-6B snapshots are explicit inputs. Static path/configuration checks do not establish CUDA compatibility, current-image qualification, H100 memory fit, or campaign success; those require the later real jobs.

## Preview now (no model call or submission)

From this checkout, use the existing Python environment:

```sh
WORK="$PWD/runs/gfp-100-first"
.venv/bin/python instructions/gfp/run.py --work "$WORK"
```

Preview prints the resolved invocation and paths. It does not create the workspace, contact OMP, or submit anything. Choose a new workspace name for a different experiment. Keep the installed environment and shared assets stable once execution begins. Run paths cannot contain symlinks; checkout-bound workspaces from older runtimes require a new run.

## Launch later, explicitly

Only when ready to spend the bounded H100 allocation:

```sh
.venv/bin/python instructions/gfp/run.py --work "$WORK" --execute
```

This is the delegated approval: the agent may review and approve the exact in-scope frozen pipeline without further human intervention. The runner uses OMP's authenticated default model; add `--model PROVIDER/MODEL` only to select another available model. No tmux is used. The foreground launcher activates OMP for preparation/submission, then polls Bindocracy in Python every 60 seconds with a 30-second command timeout. Pending GPU work costs no model turns. OMP wakes once when the pipeline completes (including controller/workers and ingestion), fails, or three consecutive status observations cannot be trusted. Each activation is bounded to 15 minutes. Bindocracy's durable CPU Slurm controller owns the pipeline and can outlive OMP or a disconnected launcher.

A normal successful run therefore uses two OMP sessions: preparation and final review. The final review exports/audits results and writes the detailed Markdown report; Python builds the HTML report. No scientific retries are added. An incomplete preparation or terminal review stops with a resumable outcome rather than repeatedly calling a model. Status latency is up to the polling interval plus command time; this is deterministic polling, not a scheduler callback.

**Trust boundary:** OMP runs with `--approval-mode yolo` and explicit filesystem/shell tools. Workspace scope and scientific/resource limits are instructions plus Bindocracy's plan/admission checks, **not an OS sandbox or a hard spending guarantee**. Run only in the trusted account/environment intended for this campaign.

The launcher refuses an existing workspace unless explicitly resumed:

```sh
.venv/bin/python instructions/gfp/run.py --work "$WORK" --execute --resume
```

Resume uses the original snapshotted instructions, request, explicit model selection and deadline; it does not authorize a new campaign or reset the budget. A waiting run resumes Python observation without calling OMP. Explicit resume can authorize reconciliation of a previously failed preparation/review, but never a scientific resubmission. A completed run revalidates pipeline status and local deliverables without another model call. If `--model` was omitted, OMP's configured default is used on each activation. A lock prevents concurrent launchers. OMP errors/timeouts stop automation without blindly retrying uncertain submissions. Inspect the recorded failure before explicitly resuming. Stopping the launcher does **not** cancel Slurm jobs. For an expired campaign, inspect existing jobs/results; don't remove the journal or restart the budget.

Use a fresh workspace for the new event-driven prompts. Existing workspaces keep their original immutable prompts.

## Inspect the results and conversation

Within `$WORK`:

- `REPORT.html`: self-contained local dashboard, including outcome, decision/public-conversation summary, agent activation timeline, score distribution/rank plots, coverage and artifact links. Generated on successful, blocked and interrupted closeout; missing data is labelled, not invented.
- `REPORT.md`: detailed protocol/decision rationale, target/model provenance, resource/job evidence, count/coverage/score summaries, ranked candidates, limitations and failures.
- `candidates.csv`, `scores.csv`: original candidate IDs, sequences/structure links and joined scoring observations. Completion requires the configured number of distinct matching IDs and finite successful primary scores, not just an agent saying “done”.
- `decisions.jsonl`, `approval.json`, `artifacts.json`: decisions, exact frozen approval and artifact index.
- `project/gfp-100/`: native campaign database, configurations, frozen plans, run results, structures and engine journals.
- `evidence/`, `reports/raw/`: command receipts, status snapshots, audits and unmodified database exports.
- `conversation.md`, `conversation.jsonl`: inspectable public agent messages, tool calls and tool results. Hidden reasoning is excluded.
- `history/turns/`: exact prompts, invocations and process output per turn; private native OMP sessions in `history/sessions/` retain harness diagnostics. Keep this directory private: tools can emit sensitive operational information.
- `history/observations/`: complete deterministic status command receipts, separate from agent turns.
- `state.json`: agent handoff; `supervisor.json`: latest observation and activation causes; `runner-result.json`: launcher outcome. A nonzero result is not proof that queued/running jobs stopped.

The runner validates artifact shape, matching IDs and primary score values; the agent must additionally verify the actual pipeline receipts, database run identities, task artifacts and scientific provenance. No result files or conversation are claimed before an actual execution. A blocked/partial run preserves its evidence and must not be presented as a completed 100-candidate campaign.

Rebuild the HTML for an existing run without OMP, status queries, or GPU work:

```sh
.venv/bin/python instructions/gfp/run.py --work "$WORK" --report-only
```

## Code boundaries

- `run.py`: argument handling, preview, workspace lock and explicit launch.
- `bindocracy.agentic.execution.state`: immutable snapshots, paths and deliverable validation.
- `bindocracy.agentic.execution.harness`: one bounded OMP invocation with its activation cause.
- `bindocracy.agentic.execution.monitor`: read-only Bindocracy status observation and terminal classification.
- `bindocracy.agentic.execution.supervisor`: wait/wake policy, deadline, bounded observation errors and closeout.
- `bindocracy.agentic.execution.transcript`: ordered public history export.
- `bindocracy.agentic.execution.report`: deterministic HTML rendering; no model needed.

Change scheduling policy in the supervisor, harness flags in the adapter, and role/task instructions in the Markdown files. Bindocracy still owns jobs, dependencies and ingestion. The separate adaptive entry point adds experiment planning/review around this executor; arbitrary role creation and external integrations remain out of scope.

## Offline runner tests

```sh
.venv/bin/python -m pytest -q instructions/gfp/test_run.py instructions/gfp/test_monitor.py instructions/gfp/test_report.py
```

These use mocked harness calls and temporary workspaces. They do not start OMP or Slurm/GPU work.
