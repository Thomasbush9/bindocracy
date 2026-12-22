# Review a pipeline event and publish deliverables

Read `request.json`, `instructions/campaign.json`, `state.json` (if present), `decisions.jsonl`, and existing evidence. If no submission exists, resume the uncompleted PLAN.md step; do not recreate a project or plan that already exists. If a submission intent has no receipt, inspect the SAME pipeline/journal before considering any action; do not resubmit blindly.

## Respond to the supervisor event

Read the activation appended to this prompt, `supervisor.json` and the referenced `history/observations/` receipt. Python has already polled `bindocracy --json pipeline-status` against the saved approved digest. You are not a periodic status checker. Completion includes terminal controller/workers, expected stages and ingestion; review the observed event and finish the report in this turn.

For failure diagnosis or explicit recovery only, a bounded `bindocracy --json pipeline-status <pipeline_name> --directory <work>/project/<campaign_id> --digest <saved digest>` or `bindocracy --json status --directory <campaign>` may clarify the exact jobs. Substitute immutable configured identifiers for angle-bracket notation. Save its full receipt under `evidence/`. Never create a replacement plan or inspect unrelated scheduler jobs.

- Pending/running stages encountered during explicit recovery: save `status: monitoring`, the exact approved campaign/digest, current evidence and known job IDs. Return promptly; Python resumes waiting without a model.
- Persistent observation errors/UNKNOWN: retain the same IDs, diagnose using existing receipts/logs and write a blocked report if status remains uncertain. Never submit a replacement or claim cancellation. A terminal activation that returns `monitoring` stops automation for explicit recovery rather than spawning repeated model calls.
- FAILED/BLOCKED/DEADLINE/PREPARATION_FAILED/partial stages: read the exact task/controller errors, preserve partial data, and write the blocked report. Don't rerun scientific jobs.
- COMPLETED: verify every frozen stage and artifact; then export and audit results below. Completion is not established until collection/ingestion, exactly `candidate_count` generation candidate IDs from the immutable config, and scores on exactly that cohort agree.

## Required deliverables (workspace root)

1. `REPORT.md`: detailed human-readable report, with:
   - Objective, final verdict, requested/generated/scored/failed/unique-sequence counts.
   - Target identity, source, selected chain, resolved sequence, structure identity and hotspot decision. Explain no-hotspot scope and known target limitations.
   - RFD4 image/checkpoint provenance and ESMFold-2 image/source/weight identities; separate static checks from actual GPU execution evidence.
   - Exact generation/scoring protocols, seeds, binder length, score direction, replicate, MSA policy and why those choices were made. Alternatives are concise audit explanations, not private reasoning.
   - Resource limits, actual Slurm job IDs/states, elapsed/queued time if observed, environment/package identities, plan digest, approvals and all errors/recovery actions. Label unavailable accounting explicitly.
   - Score coverage, nonfinite/missing/failed rows and sequence duplicates; measured min/median/max and top candidates with IDs, sequences and structure links. Explain ranking is a computational hypothesis, not demonstrated binding or calibrated affinity.
   - A chronological decision table, reproducibility commands, limitations, and links to every evidence file and exported artifact. Report deviations honestly; never describe blocked output as full completion.
2. `decisions.jsonl`: append-only concise decision/evidence/rationale records.
3. `artifacts.json`: actual paths and descriptions of the campaign database, plans, configurations, approval, logs, task receipts, generation/scoring structures, raw exports and public history. Do not list nonexistent files as delivered. Use workspace-relative paths for local artifacts and explicitly label read-only shared inputs.
4. `candidates.csv`: one row per generated candidate, including `candidate_id` (the original Bindocracy `design_id`), `sequence`, `source_run_id`, and generated structure path. Do not invent IDs or discard duplicate sequences.
5. `scores.csv`: one row per same candidate ID, including `candidate_id`, `scoring_run_id`, exact `metric`, `replicate`, `value`, and `status`; include all available companion metrics in separate columns or keep their full long-form export. Do not lose failed/missing observations. A complete result requires exactly the configured candidate_count distinct IDs with finite primary ESMFold-2 scores, each status `ok` and replicate 0.
6. `state.json`: the handoff/terminal state below. The runner additionally retains prompt/argv/output records and native harness sessions privately under `history/`, writes public `conversation.md` and `conversation.jsonl`, and builds `REPORT.html` with the outcome, public conversation/decision summary, activity timeline and score plots. Do not generate these runner-owned files yourself.

Use Bindocracy read-only exports, never modify the database:

- `bindocracy --json campaign report <campaign>/campaign.duckdb --output <new evidence report.json>`
- `bindocracy --json campaign export <database> --table designs --output <new raw designs.csv>`
- `bindocracy --json campaign export <database> --table metrics --output <new raw metrics.csv>`
- `bindocracy --json campaign audit <each stage's frozen plan.json>`
- `bindocracy --json pipeline-results <configured pipeline_name> --directory <campaign> --digest <digest> --stage <actual prediction stage from status> --metric esmfold2_iptm --replicate 0 --output <new ranked.csv>`

Preserve raw exports before normalizing column names. Scope candidates to the generation stage database run UUID, and metrics to the scoring stage UUID and its frozen candidate set. Inspect returned `rows`, `excluded`, `missing_count`, status and direction. Don't confuse scheduler job IDs, campaign run IDs such as r0001, database UUIDs, and the pipeline digest. Unmeasured interface metrics must not be called binding affinity. Use safe read-only SQL only if the CLI export cannot supply a required field, recording the exact query.

## Atomic handoff examples

Active (actual values, not these descriptions):

```json
{"status":"monitoring","campaign_id":"configured-campaign-id","experiment_id":"sha256:actual-frozen-pipeline-digest","evidence":["evidence/latest-status.json"],"reason":"generation pending"}
```

Complete only after the above checks:

```json
{"status":"completed","campaign_id":"configured-campaign-id","experiment_id":"sha256:actual-frozen-pipeline-digest","evidence":["evidence/final-status.json","evidence/campaign-report.json","evidence/prediction-results.json"]}
```

Blocked can occur before a plan or IDs exist:

```json
{"status":"blocked","reason":"Exact observed failure and remaining work","evidence":["evidence/error.txt"]}
```

Examples describe the schema, not prewritten measurements. Never copy their values into a claimed result. Write terminal artifacts first, state last. On a turn timeout/runner failure, do not infer jobs stopped; a later explicit runner resume reads the same workspace and original deadline.
