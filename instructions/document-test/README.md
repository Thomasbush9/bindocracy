# Synthetic document-relay test

A separate, CPU-only test of **finding an instruction → communicating evidence → applying configuration**. It does not submit a campaign, generate binders, score structures, or validate scientific reasoning. It does not require Bindocracy, RFD4, ESMFold or cluster access. It requires an authenticated `omp` only when explicitly executed.

## Review before launching

1. [`config.json`](config.json): public goal, fixture, allowed parameter range, per-role model, and budgets. A null model uses OMP's configured default.
2. [`docs/GENERAL_GUIDE.md`](docs/GENERAL_GUIDE.md): clearly labelled synthetic reference with illustrative length **80** and seed **42**.
3. [`docs/BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md): authoritative synthetic requirements for **LUMINA-7: length 90, seed 173**, plus a distractor fixture and an explicit precedence rule.
4. [`template.json`](template.json): configuration fragment to modify. It deliberately has no target, runtime or submission settings.
5. [`expectations.json`](expectations.json): operator grading oracle. It is snapshotted but never supplied to either role. Accessing it fails the read audit.
6. [`roles/main.md`](roles/main.md), [`roles/literature.md`](roles/literature.md), and [`prompts/`](prompts/): reviewable roles and exact public response schemas.

The values are invented; they are not RFD4 best practices. To change the fixture, update the public config, template, source documents and oracle together. Preview rejects stale quotations and out-of-range expectations. The main role never receives source documents; only literature does.

## Fixed, bounded relay

1. **Main / main-request:** reads its goal and template, returns targeted questions for literature.
2. **Literature / literature:** reads that request and both source documents, returns two findings with exact quotes, section names and an authority explanation.
3. **Main / main-config:** receives the original request and literature brief in a fresh session, returns two parameter values, finding references and a concise public rationale.
4. **Python controller:** writes the length and both seed locations, checks the evidence chain, and renders the report. No model-based grading or correction.

All three sessions use `omp -p`, with **only `read` enabled**. Models return JSON; the controller writes files and delivers messages. No model polls, waits for another agent, launches jobs, or edits arbitrary files. The controller requests the next phase only after the previous phase exits and its message/access audit passes.

A shape-valid but incorrect brief proceeds to the main role, so grading can distinguish retrieval errors from handoff/application errors. Invalid envelopes, unauthorized reads, incomplete history, process errors and timeouts stop immediately. There are exactly three possible activations; the default budgets are 180 seconds each and a 600-second original deadline. No retry or resume hides failures. Re-run in a fresh directory after inspecting a failure.

**Boundary:** tool restrictions disable shell, writes and submission tools. File access is an audited allowlist, not an OS filesystem sandbox. An unauthorized read attempt fails the test even if the read fails. Do not use this benchmark as a hostile-code isolation boundary.

## Commands

From the repository root, preview only (creates no workspace, invokes no model):

```bash
WORK="$PWD/runs/document-relay-01"
.venv/bin/python instructions/document-test/run.py --work "$WORK"
```

After reviewing and approving the inputs, the explicit launch command is:

```bash
.venv/bin/python instructions/document-test/run.py --work "$WORK" --execute
```

No tmux or GPU allocation is needed. The workspace must be a fresh absolute directory with no symlink components; creation uses private permissions. A directory lock also prevents report regeneration while a harness process is still active. Source documents, prompts, handoffs and role inputs are hashed and checked between activations.

Regenerate reports from existing evidence without launching agents or accessing OMP:

```bash
.venv/bin/python instructions/document-test/run.py --work "$WORK" --report-only
```

This does not re-run grading or repair an incomplete run. Exit zero from `--execute` means all deterministic checks passed; exit one means inspection is required. Preview/report-only exit codes describe those operations, not the experiment outcome.

## Deliverables

- `REPORT.html` and `REPORT.md`: outcome, phase timings, calls, quoted findings, public rationales, expected versus observed values, configuration delta, audit issues and artifact links.
- `evaluation.json`: individual deterministic pass/fail checks.
- `messages/{request,brief,proposal}.json`: accepted, correlated handoffs.
- `generation-config.json`: non-submittable RFD4 fragment; only length and the two seed leaves may differ from the template.
- `read-audit.json`: successful input reads and violations for each activation.
- `conversation.md` / `conversation.jsonl`: ordered public cross-role history; per-phase exports remain under `phases/`.
- `run-state.json`, `run-result.json`, `run-metadata.json`: phase state, stop reason, original deadline and immutable input hashes.
- `inputs/`, `roles/`, `prompts/`: reviewed input snapshot, including the operator-only oracle.
- `phases/*/history/`: invocation records, raw stdout and native OMP journals for local debugging. Native journals/stdout can contain private harness material; only filtered public exports are linked from reports. Do not publish raw journals.

A failure can leave later artifacts absent; the report says so. Private reasoning is excluded from public exports. Tool results may be truncated by harness persistence. Conclusions and cited decision rationales are public deliverables, not hidden chain-of-thought.

## Code layout

- `run.py`: CLI, side-effect-free preview, workspace lock and explicit execute/report-only selection.
- `bindocracy.agentic.document.settings`: config validation, source snapshots, integrity and budgets.
- `bindocracy.agentic.document.workflow`: bounded role activation, input boundaries and JSON handoffs.
- `bindocracy.agentic.document.evaluation`: schema checks, read audit, exact evidence checks and deterministic materialization.
- `bindocracy.agentic.document.history`: ordered public history aggregation.
- `bindocracy.agentic.document.report`: offline escaped HTML and Markdown rendering.

The existing GFP harness and public transcript exporter are reused; the scientific supervisor and executors are not called. This is deliberately not an N-role framework: the fixed relay makes failures attributable before introducing role creation or more complicated execution graphs.

## Offline verification

```bash
.venv/bin/python -m pytest -q instructions/document-test/test_document_evaluation.py instructions/document-test/test_document_report.py instructions/document-test/test_document_run.py instructions/gfp/test_run.py instructions/adaptive/test_campaign_run.py
```

These use synthetic persisted harness events and mocked processes. They do not launch OMP or GPU jobs. A green offline test suite establishes controller behavior, not whether a real agent will pass this benchmark.
