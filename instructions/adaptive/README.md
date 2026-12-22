# Bounded adaptive campaign — review before launching

This example uses the installed Bindocracy agent runtime to add a planner/reviewer above the single-round executor. It does not start anything on install or preview. No Slack, Drive, Google Docs, autonomous role creation or scientific retries are enabled.

## Review `campaign.json`

The supplied configuration imports `gfp-100-event-loop` as a **read-only baseline**, then permits up to **three new rounds of 20 candidates**, sequentially on one H100. Success means at least one candidate with **replicate-zero ESMFold2 ipTM strictly greater than 0.8**, also passing the fixed filters. Exactly 0.8 does not pass.

The filters require a canonical amino-acid sequence, the configured binder length, a unique sequence within the evaluated cohort, and a valid score in [0, 1]. Every member of a duplicate-sequence group is excluded conservatively. These are data-validity filters, not biological validation, affinity measurement or experimental evidence. ESMFold2 confidence can be misleading; adaptive selection can overfit it.

The planner may choose binder length 70/80/90, a new generation seed, `thinking_low`/`thinking_medium`/`thinking_high` recycling, one or two serial generation jobs, 10 or 20 designs per job, and batch size 1 or 2. Jobs times designs per job must equal 20; batch size must divide designs per job. These fields are consumed by Bindocracy's RFD4 generator, not arbitrary protocol labels. Larger batches are not a promise of GPU memory fit. Target, hotspots, scorer settings/seed, candidate count and resources stay fixed within the campaign. An exact previously tried full parameter map is rejected. Public proposals record observations, hypotheses, rationale, expected outcomes and evidence references. No private chain-of-thought is requested or published.

Limits are reviewed configuration, snapshotted at launch:

- 60 new candidates; baseline candidates do not consume this new-work budget.
- One GPU and one worker, no scientific retries. Every GPU worker has a 2-hour walltime. One or two serial generation jobs plus one all-candidate scoring job reserve **4 or 6 GPU-hours per admitted round**, up to **12 reserved GPU-hours**. Reservations are conservative admission accounting, **not measured GPU use**; failed/partial work keeps its charge.
- 4-hour stage deadline, 8-hour pipeline deadline, 8.5-hour CPU controller, 9-hour round supervisor, 24-hour overall campaign including queue time. Admission requires enough remaining elapsed time for a whole round; candidate/round maxima are ceilings, not guaranteed work.
- At most four planner activations: initial plan, reviews after rounds 1 and 2, and final review. Each activation is capped at 15 minutes. Normal executor runs use preparation and terminal review sessions; pending status polling uses Python, not a model.

Edit schema-2 `campaign.json` before launch to review the objective threshold (within [0, 1]), generation bounds, counts and budgets. The metric, replicate and validity filters remain fixed. `parameter_rules` replaces the old `allowed_parameters`; schema 1 is not accepted. Each named rule has `paths` (explicit JSON pointers, including required mirrors), `type`, and either finite `choices` or numeric `min`/`max`. This profile accepts only the six supported generation fields above; paths into target assets, scorer, resource limits, runtime commands or budgets are rejected. Proposal `parameters` must contain every named rule, even unchanged values. Historical baseline values may lie outside the new search bounds and are still recorded in full.

The reusable rule engine also supports bounded numbers, booleans and flat scalar lists; strings/booleans/lists require explicit choices. It rejects unknown fields, nonfinite numbers, boolean-as-integer values, missing paths, root replacement and overlapping pointers. Applying rules returns a copy and checks mirrored values. Workflow-specific admission restricts which scientific paths may be changed.

The schema rejects inconsistent budgets and unknown proposal fields. `experiment_config` points to the underlying target/runtime/scoring template; paths are resolved relative to the file containing them. For another target, supply a separate experiment config with pinned target assets and either a compatible completed baseline or `baseline_work: null`. Without a baseline, the first planner sees reviewed configuration context, not invented measurements. Cross-target or changed-scorer comparisons are refused rather than presented as improvement.

## Preview — no workspace, model, scheduler or GPU activity

From the checkout:

```sh
WORK="$PWD/runs/gfp-adaptive-001"
.venv/bin/python instructions/adaptive/run.py --work "$WORK"
```

Preview reads and validates configuration and baseline evidence, then prints the objective, baseline summary, limits and output paths. It does not prove installed tools' CUDA compatibility or guarantee scientific improvement. Use `--config /absolute/path/to/adaptive-policy.json` for another reviewed policy.

## Launch only after review

```sh
.venv/bin/python instructions/adaptive/run.py --work "$WORK" --execute
```

The foreground runner uses authenticated `omp -p`; optionally add `--model PROVIDER/MODEL`. No tmux is created. The existing Bindocracy Slurm controller owns each round's durable jobs. Python waits for completion, ingestion or failure before waking the model. It does not repeatedly ask agents whether GPU jobs are done.

The planner has read/write/search tools but no shell. The executor retains filesystem/shell tools to operate Bindocracy. This is a **trusted account workflow, not an OS sandbox or a hard spending guarantee**: policies, hashes and admission checks detect inconsistency, but cannot constrain a malicious unrestricted executor. Keep the installed environment and shared assets stable for the run. Run paths must be absolute, private and free of symlinks.

## Inspect, resume and report

The root `REPORT.html` and `REPORT.md` compare baseline and rounds, score distributions, filter outcomes, public experiment rationale, reservations and the stop reason. Individual round directories retain their own reports, CSVs, structures, exact configuration and Bindocracy job evidence.

- `campaign.json`, `experiment.json`, `campaign-metadata.json`: immutable reviewed inputs and original deadline.
- `baseline/`: copied public baseline evidence and source hash manifest when supplied; source run is untouched. With no baseline, `initial-context.json` records the reviewed configuration without measurements.
- `analyses/NNN/`: planner context, validated proposal and public conversation.
- `rounds/NNN/`: independent single-round workspaces, immutable configs, execution receipts and evaluated cohort.
- `campaign-state.json`, `campaign-result.json`: durable reservations, progress and actual stop reason.
- `conversation.md`, `conversation.jsonl`: combined **public** planner/executor history, with activation scope. Native harness journals are not included in this public export; keep private history directories private.

Rebuild local reports/history without models or scheduler calls:

```sh
.venv/bin/python instructions/adaptive/run.py --work "$WORK" --report-only
```

An interrupted or failed round stops admission of new rounds. Inspect the evidence, then explicitly resume the **same** workspace:

```sh
.venv/bin/python instructions/adaptive/run.py --work "$WORK" --execute --resume
```

Resume preserves the original deadline, accepted proposals and every reservation. It reconciles the existing round instead of admitting a replacement. A fully recorded planner proposal can be adopted without another activation; an interrupted planner may consume another remaining call only on explicit resume. Completed campaigns regenerate reports without launching a model. Modified snapshots, uncertain initialization or exhausted deadlines stop safely. Stopping the launcher does not cancel Slurm jobs. Use a new workspace for a new policy; `--config` cannot replace resumed inputs.

## Code boundaries

- `run.py`: explicit authorization, preview and workspace locking.
- `bindocracy.agentic.campaign.workspace`: immutable inputs, provenance and durable state.
- `bindocracy.agentic.campaign.policy`: baseline compatibility, proposal validation, fixed filters and per-round configuration.
- `bindocracy.agentic.campaign.planner`: bounded, evidence-driven planning/review activations.
- `bindocracy.agentic.campaign.orchestrator`: sequential admission, stop conditions, reservations and resume.
- `bindocracy.agentic.campaign.history`: ordered public conversation aggregation.
- `bindocracy.agentic.campaign.report`: deterministic cross-round HTML/Markdown; no model required.
- `bindocracy.agentic.execution`: unchanged ownership of single-round harness, monitoring and Bindocracy execution.

Adding another execution backend belongs in the harness adapter; adding admission rules belongs in policy/orchestration; report layout does not affect jobs. Additional dynamically created roles are deliberately not part of this first adaptive test.

## Offline checks

```sh
.venv/bin/python -m pytest -q instructions/gfp/test_run.py instructions/gfp/test_monitor.py instructions/gfp/test_report.py instructions/adaptive/test_campaign_policy.py instructions/adaptive/test_campaign_report.py instructions/adaptive/test_campaign_run.py
```

Tests use local synthetic evidence and mocked external execution. They do not launch OMP, Slurm or GPU work.
