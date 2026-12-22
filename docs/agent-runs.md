# Reviewed autonomous research runs

`bindocracy agent` adds an editable agent bundle to an **existing native campaign**. Install/activate Bindocracy, create a project and campaign with the native CLI/TUI, then configure the agent before choosing scientific tools. Initialization does not require an installed RFD4 runtime, a selected scorer, a numeric score cutoff or existing launch templates.

## Initialize, review, preview

```sh
cd /shared/project/campaign
bindocracy agent init
# Edit agent/GOAL.md, agent/run.yaml, roles and documents.
bindocracy agent run --config agent/run.yaml
```

Both commands are offline: no model process, scheduler submission or tool installation. Preview does not create a run directory. Initialization publishes a new bundle atomically and refuses to overwrite an existing destination. An explicit campaign can locate its project; otherwise discovery uses the current campaign or the project's sole registered campaign. Ambiguity requires `--campaign`.

```sh
bindocracy agent init --campaign /shared/project/campaign \
  --goal /shared/prompts/reviewed-goal.md --output /shared/project/campaign/research-agent
```

The output parent must exist. `--goal` copies the supplied UTF-8 text; it does not modify the original. The checkout includes an adapted GFP example at `instructions/research/GFP.md`. It removes the source prompt's other targets, Modal-specific lifecycle, assumed external corpus, mandatory scorers, fixed sample/order quotas and unavailable external integrations. Review its site-path hints and permissions before use.

| Input | Purpose |
|---|---|
| `run.yaml` | Project/campaign references, coordinator, arbitrary roles, model/tool selection, document assignments, global budgets and permissions |
| `GOAL.md` | Scientific question, constraints, controls, evidence expectations and stopping judgment |
| `roles/*.md` | Role responsibilities; names and count are editable |
| `documents/*.md` | Explicitly assigned local reference documents |
| Native project/campaign/launch/scorer YAML | Full scientific tool settings; native schemas and preflight remain authoritative |

The default roles are lead, literature and reviewer, not required workflow slots. Change the names, add/remove roles and choose `workflow.coordinator`. References resolve beside `run.yaml`; registered documents are UTF-8 text/Markdown. Agents receive the shared goal, their role prompt and assigned documents, plus the document/role assignment catalog for deliberate delegation. Initial goal/prompts/documents are snapshotted on execution. Native scientific authoring remains editable until native plans freeze each admitted experiment.

Native preflight rejection returns an explicit error to the requesting role so it can correct its scientific configuration without human intervention. It submits no jobs and consumes no compute reservation. Integrity failures and ambiguous submissions remain blocked rather than retried blindly. Prior decisions/results are indexed by artifact path; large new events are stored intact instead of repeatedly filling model context.

## Decision space and managed actions

The coordinator decides what experiments answer the goal, which supported tools/configurations to use, how many jobs/candidates to allocate and when further experimentation is unjustified. There is no built-in success metric or mandatory RFD4/ESMFold2 pair. Confidence predictions are not proof of binding.

Each activation returns one structured decision with a concise **public rationale** and evidence references:

- `delegate`: give a named role a focused task; its `finish` returns findings to the requester.
- `create_role`: create a scoped collaborator if permitted, within `max_roles`; no new budget is created.
- `native`: request a managed Bindocracy command. Discovery/schema/authoring/inspection, pipelines, source-run/selection-based scoring, tool install/link and target MSA use native services and provenance.
- `finish`: conclude a delegated task or, for the coordinator, the campaign.

Full valid native tool settings are available; there is no agent-specific whitelist of binder length/seed fields. Native plugin validation, input identities, dependencies, licensing and site policies still apply. A native action is not an unrestricted shell: the adapter validates command families and derives reservations from actual frozen native resources. Harness tools exclude shell/eval/subagent launching, so scientific execution goes through the adapter. Local document/file access is **not an operating-system sandbox**; use trusted inputs and a suitably restricted account.

Tool installation uses registered recipes. `install_tools` permits requests, `allow_build` separately permits source builds, and `accepted_licenses` contains explicitly reviewed recipe/license identifiers. Agents cannot grant themselves legal access. Reuse registered assets before downloading or rebuilding; GPU qualification is scientific work, not an implicit initialization side effect. Native submissions disable automatic Slurm requeue so repeated allocations cannot silently evade a reservation.

## Shared budgets

The default editable limits are a starting example, not a recommendation for every target:

```yaml
limits:
  max_elapsed_seconds: 43200
  max_agent_calls: 30
  max_tokens: 500000
  tokens_per_call: 16000
  max_gpu_hours: 12.0
  max_cpu_hours: 48.0
  max_roles: 8
permissions:
  create_roles: true
  install_tools: true
  allow_build: false
  accepted_licenses: []
```

All roles and delegated work share durable ledgers. Calls and compute are reserved before side effects; failed/uncertain work remains charged conservatively. CPU/GPU-hours are worst-case allocation reservations, not measured utilization or billing. Native walltimes/controller deadlines also bound owned work. Queuing, inspection and models consume the original elapsed deadline; resume does not restart it.

**Token limits are admission limits, not hard provider caps.** The supported OMP harness exposes time limits but no token cap. The runner reserves `tokens_per_call`, accounts actual native session usage when available, charges overshoot, and retains the reservation when usage cannot be established. Missing usage blocks further model admission rather than being counted as zero. A running call can exceed its token reservation; review this limitation before a long unattended run.

## Execute after review

```sh
bindocracy agent run --config agent/run.yaml --execute
```

Requires authenticated OMP and Bindocracy in the selected environment. The foreground controller prints a unique private `agent/runs/<timestamp>-<id>/` directory. No tmux/server is created automatically. Use shared storage accessible to the cluster and keep this environment stable for the run.

Python submits/reconciles native operations and polls their persisted scheduler state. **No model activation occurs for each poll.** A terminal scientific success/failure returns evidence to the requesting role. Uncertain submissions block rather than trigger speculative replacement. MSA preparation and CPU installation expose durable nonblocking state, so restart does not intentionally resubmit the same owned operation.

Stopping the controller does not cancel submitted jobs. An exhausted elapsed budget can leave outstanding jobs; reports distinguish them from completed work. Keep ownership receipts and inspect/reconcile them before starting replacements. Concurrent autonomous writers to the same campaign/project are not supported; use a fresh campaign for an independent run.

## Inspect, resume, report

```sh
RUN=/shared/project/campaign/agent/runs/<timestamp>-<id>
bindocracy agent status --run "$RUN"
bindocracy agent report --run "$RUN"
bindocracy agent resume --run "$RUN"             # preview
bindocracy agent resume --run "$RUN" --execute   # original snapshots and budgets
```

`status` reads saved state only: no live scheduler probe and no model. `report` rebuilds HTML/Markdown and public history offline under the run lock. `resume` preserves the frozen instructions, role registry, original deadline and spent/reserved resources. If token accounting was blocked, it rereads the same native session and successful invocation receipt; recovered usage can unblock the saved decision without repeating the model call. Missing usage and failed receipts still block. Changed snapshots or ambiguous submissions are not silently repaired by new scientific jobs.

An operator can explicitly increase a research run's **total** token allowance, including spending already recorded:

```sh
bindocracy agent resume --run "$RUN" --max-tokens 5000000            # preview only
bindocracy agent resume --run "$RUN" --max-tokens 5000000 --execute  # authorize and continue
```

The increase is recorded atomically with the ledger in `state.json` under `budget_amendments`. Original input snapshots, elapsed deadline, compute limits, reservations, role decisions and token charges are retained. The effective allowance appears in status and reports. Repeating the same allowance is idempotent; decreases, expired deadlines and increases for completed campaigns are rejected. This is an operator command, not an agent-native action.

### Time-bounded token-only supervision

An operator can authorize automatic token allowance increases for a limited window:

```sh
UNTIL=$(date -d '+8 hours' +%s)
python -m bindocracy.agentic.research.supervision \
  --run "$RUN" --until-epoch "$UNTIL" --token-increment 5000000
```

Keep the supervisor in a persistent terminal such as tmux. It waits for the current controller without model polling, then evaluates the saved stop. Only verified token exhaustion or insufficient tokens for the next reservation can trigger an audited allowance increase and continuation. Unknown usage, ambiguous work, failed activations and other limits require review; the supervisor does not blindly retry them. A genuine completed campaign is not restarted just to fill the time window.

The original deadline, compute limits, activation limit and spent usage remain unchanged. The window bounds automatic continuation authorization, not already-running work: expiry does not kill the controller or cancel cluster jobs. A window-end checkpoint is not a claim that the campaign finished. Supervision events and state are saved separately from the campaign ledger. Non-token failures need an operator or attached assistant to evaluate them; this is not an autonomous code-repair service.

### Reports and estimation

Inspect:

- `REPORT.html` / `REPORT.md`: public rationales/citations, role handoffs, native actions, failures, budgets, outstanding work and links to evidence. Metric plots appear only for explicit measured rows and keep evaluator/run/replicate/protocol identities separate.
- `TOKEN-USAGE.json` / `TOKEN-USAGE.md`: campaign-native usage by activation and role, cached versus uncached tokens, provider request counts, reported costs and ledger reconciliation. Missing usage/cost is not zero. These totals exclude external operator/engineering/repair-assistant usage and monetary GPU/CPU billing; native provider costs are estimates, not invoices.
- `conversation.md` / `conversation.jsonl`: ordered public messages and tool events, excluding private reasoning.
- `state.json`, `events.jsonl`, `history/turns/`, `actions/`: decisions, activation records, native identities and recovery evidence.
- The original campaign database and native plan/result directories: authoritative scientific outputs, not a parallel agent-only result store.

Native `history/sessions/` files can contain provider-private metadata. Share filtered public exports, not raw sessions, when that distinction matters. Quantitative reports distinguish reservations from utilization and missing checks from negative results. No Slack or Google Drive integration is enabled.

Add root `--json` for machine-readable envelopes; progress is stderr:

```sh
bindocracy --json agent status --run "$RUN"
```

## Existing bounded workflows

Existing schema-v1 `adaptive-campaign` and `document-relay` bundles retain their original engines; they are not silently migrated. For an explicit RFD4 + ESMFold2 regression scaffold:

```sh
bindocracy agent init --workflow adaptive-campaign \
  --design rfd4_proteina --scorer esmfold2 --output bounded-agent
```

That profile still requires its existing native launches/assets, numeric policy and bounded parameter rules. It retains three-stage RFD4/ESMFold2/confidence orchestration, immutable round snapshots and idempotent publication into the original DB. The CPU document-relay example remains `instructions/document-test/run.yaml`: three activations, no scientific jobs, deterministic information-transfer grading and no resume. Keep an old run's original checkout/environment for continuation; do not edit its frozen metadata to force an upgrade.

## Code organization

- `cli.py`, `service.py`: public lifecycle and workflow dispatch.
- `scaffold.py`, `templates/research/`: agent-first configuration/prompts.
- `research/config.py`: strict reviewed configuration.
- `research/runtime.py`: durable role delegation and event-driven action loop.
- `research/budget.py`, `research/harness.py`: shared admission/accounting and bounded OMP activation.
- `research/actions.py`: native Bindocracy planning, cost extraction, execution and reconciliation.
- `research/report.py`, `research/spending.py`: offline evidence and campaign-native spending reports.
- `research/supervision.py`: time-bounded operator-authorized continuation for token-only stops.
- Native `runs/msa.py`, `onboarding/msa.py`, `provisioning/compute.py`: reusable durable scientific/setup operations.
- `bundle/`, `campaign/`, `execution/`, `document/`: existing bounded workflows and shared persistence/history helpers.

New scientific tools belong in native Bindocracy plugins and provisioning recipes, not another hardcoded agent scorer list. Role prompts and run configuration are user data, not Python workflow branches.
