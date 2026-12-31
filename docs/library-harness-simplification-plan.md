# Library and harness simplification plan

Status: proposed architecture and implementation sequence, not implemented behavior.

## 1. Product decision

Bindocracy should be usable without an agent explaining Bindocracy. An agent should operate the same small scientific interface as a human, not compensate for a fragmented library API.

The ordinary workflow is:

1. An operator registers a target, available installations, a campaign database and resource policy once.
2. A human or model edits scientific YAML: tools, model settings, sampling, resources and optional downstream stages.
3. One run request resolves inputs, freezes the experiment, admits resources, submits, monitors and ingests results.
4. The user inspects evidence, changes analysis or configuration, and repeats. Invalid drafts return actionable errors and remain repairable.

The library owns execution mechanics. The harness owns model invocation, research context and scientific decision-making. Neither should require the model to copy digests, reconstruct execution ownership, poll jobs or perform routine implementation audits.

**Do not replace Slurm/Snakemake, DuckDB, the plugin registry or the existing pipeline executor. Consolidate their public interfaces and remove duplicated responsibilities.**

### Scope and relationship to existing plans

This plan covers the human-facing library and research-campaign harness together. It builds on the implemented parallel generation/scoring and ingestion work in [the portability roadmap](portable-campaign-plan.md), rather than proposing those features again. It supplies the native-interface work underlying the orchestration items in [the open-weight plan](../todo.md). Local inference provisioning remains a separate workstream.

The [manual contract](manual-job-contract.md) and [agent guide](agent-runs.md) describe current behavior. Automatic execution under a preauthorized policy, configuration migration, and direct agent tools below are proposals. Their documentation must change with implementation, not before it.

Review method: static inspection of source, documentation and existing tests. No architecture skill file was found in the scoped checkout search. No runtime defect was reproduced, and no tests, model calls or scientific jobs were executed for this review. Behavioral consequences inferred from source are marked below. No measured speedup is claimed.

## 2. What exists, and what actually needs changing

| Area | Evidence in current implementation | Decision |
|---|---|---|
| Editable scientific configuration | `src/bindocracy/launches/models.py`, `src/bindocracy/launches/authoring.py` support tool-specific settings, resources and hotspots. | Retain plugin schemas and scientific freedom. Simplify ownership and discoverability, not the settings themselves. |
| Experiment composition | `src/bindocracy/pipelines/models.py`, `src/bindocracy/pipelines/execution.py` already compose stages, parallel work and ingestion barriers. | Use this executor for multi-stage experiments; no second experiment DAG. |
| Configuration inheritance | `src/bindocracy/onboarding/campaign.py:130` copies project settings; `src/bindocracy/launches/authoring.py:70` merges project/campaign/launch settings, while authoring expands defaults. | Replace accidental shadowing with documented override semantics and an effective-config view. Preserve old effective behavior during migration. |
| Manual versus agent execution | `src/bindocracy/launches/cli.py` prompts or requires reviewed submission; `src/bindocracy/agentic/research/actions.py` already freezes and automatically admits some run requests. | One native run service and explicit authorization policy for both clients. |
| Gateway transport | `src/bindocracy/agentic/research/actions.py` duplicates command inventories, reparses Click commands and captures CLI output for many operations. | Call typed services directly; CLI printing is presentation, not an application API. |
| Scientific context | `src/bindocracy/agentic/research/harness.py:203` builds decision/action indexes; activations get new session identities in `src/bindocracy/agentic/research/runtime.py:462`. | Keep durable evidence; make working context compact and directly queryable. |
| Analysis primitives | `src/bindocracy/store/query.py`, `src/bindocracy/functions/`, `src/bindocracy/filters/`, `src/bindocracy/ranking/` already support recorded metrics, custom functions and selection policies. | Expose and compose these; do not build an alternative scoring framework. |
| Budget split | `src/bindocracy/agentic/research/budget.py` reserves scientific compute in research state; `src/bindocracy/benchmark/budget.py` has allocation-level accounting; launches share concurrent capacity. | One native scientific-compute authority across human and agent entry points; separate inference accounting. |

### Priority correctness findings

These need targeted regression coverage before broader interface cutover:

1. **Editable YAML is coupled to protected-state verification.** `_project_identity()` loads and validates project configuration inside the research integrity guard. [INFERENCE] A malformed scientific edit can block continuation and label model usage unknown before repair feedback is recorded. Separate draft validity from registered identity and immutable controller integrity. Sources: `src/bindocracy/agentic/research/runtime.py:126`, `src/bindocracy/agentic/research/runtime.py:136`, `src/bindocracy/agentic/research/runtime.py:475`.
2. **Relative paths have two bases.** Activations write in their artifact directory; native arguments resolve relative to the research work root. [INFERENCE] A relative model-config filename can refer to a different file when consumed. Sources: `src/bindocracy/agentic/research/runtime.py:462`, `src/bindocracy/agentic/research/actions.py:145`.
3. **Known capacity waiting is conflated with submission uncertainty.** `submit_launch()` raises `AdmissionUnavailable` before submission; the research gateway catches it as unknown, and monitoring also maps `WAITING` to unknown. [INFERENCE] An ordinary occupied campaign can block a direct research launch instead of waiting safely. Sources: `src/bindocracy/launches/execution.py:528`, `src/bindocracy/agentic/research/actions.py:517`.
4. **Optimizer metric inputs pool evaluator evidence.** `_resolve_metrics()` uses `avg(value)` grouped only by design and metric name, without evaluator-run or replicate binding or a finite-value predicate. Thus its SQL combines same-named measurements across runs, unlike the exact-source function contract. Actual scientific impact depends on stored data; no affected campaign was examined. Sources: `src/bindocracy/tools/optimize/preflight.py:259`, `src/bindocracy/tools/optimize/config.py:87`.

## 3. Small public model, explicit ownership

Expose four concepts: **campaign, experiment, execution, evidence**.

- A campaign owns one registered target, one database and an operator resource policy.
- An experiment is an editable scientific specification. It may be one launch or a composition of existing launches.
- An execution is an immutable attempt at a particular experiment revision, with native run/stage identities.
- Evidence is committed measurements, artifacts, failures and provenance, plus separately attributed literature and research notes.

Do not use “run” interchangeably for a reusable configuration, scheduler allocation, pipeline stage and completed scientific result in user output.

### Configuration layout

Keep existing launch and pipeline files; do not introduce a competing experiment directory/schema simply to rename them.

| Surface | Owner | Proposed responsibility |
|---|---|---|
| Project/install configuration | Operator | Installations, available assets, site/account configuration and default profiles. Ordinary experimentation should not edit this shared file. |
| `campaign.yaml` | Operator for identity; researcher for scientific defaults and experiment references | Campaign entry point: target/database identity, campaign-local defaults and named references to existing launch or pipeline documents. A single-launch experiment is a shorthand, not another persisted DAG. |
| Campaign execution policy, separate from scientific drafts | Operator | Allowed tools/operations, resource ceilings, cumulative allowances, expiry and optional explicit-review mode. Freeze the effective grant independently of editable YAML. |
| `launches/<name>/config.yaml` | Human or agent | Tool, scientific settings, sampling, per-worker resources and experiment-specific hotspot choices. |
| `pipelines/<name>/pipeline.yaml` | Human or agent | Stage membership, dependencies, exact metric/structure bindings and deliberate partial-result policy. Derive routine controller/polling defaults rather than requiring edits. |
| `agent/run.yaml` | Operator | Model/provider configuration, optional roles, context sources and inference limits; reference the native compute policy rather than owning a second scientific budget. |
| Existing execution archives | Library | Frozen resolved inputs, policy identity, exact selections, plans, journal and results. Never rewrite these when drafts change. |

Target identity must remain stable for a campaign. Hotspot changes within that target are legitimate new scientific requests; silently replacing the underlying target is not. Old executions retain their original contexts.

### Resolution rules

1. Publish one precedence rule: installed profile defaults → campaign-local overrides → launch overrides. Pipeline stages reference those launches and bind inputs; they must not introduce another undocumented copy of settings.
2. Paths inside a configuration resolve beside the file that owns them, before merge. Tool-call path arguments resolve against an explicit caller base directory. Receipts retain normalized paths and the base used.
3. An effective-config response returns resolved values and field origins, plus a diff from a selected execution. No GPU work, target-native rendering or installation probing is needed merely to explain an override.
4. Use the existing Pydantic/plugin definitions for schema discovery, including campaign, launch and pipeline wrappers. Standardize YAML loading, including duplicate-key diagnostics; do not maintain a second agent-only scientific schema.
5. Authoring stores explicit overrides; freezing materializes resolved values. Omitted, null and empty values retain their defined semantics, especially omitted hotspots versus `hotspots: []`.
6. New minimal drafts use documented default/profile versions. Migration materializes old effective values as explicit overrides when needed, so removing copied defaults cannot silently change an experiment.
7. Do not silently narrow arbitrary plugin settings to a hand-maintained model-knob list. Tool-native target geometry remains generated from canonical target/launch inputs, avoiding conflicting copies.

## 4. One native service boundary

Introduce a small service facade in the existing campaign domain, backed by current launch, pipeline and store functions. This is replacement orchestration for callers, not another engine or journal.

The following are **proposed service capabilities**, not currently callable commands:

| Capability | Contract |
|---|---|
| Describe | Available tools, authoring schemas, effective settings, policy/capacity and context catalog. Cheap local discovery does not imply GPU qualification. |
| Run | Accept an experiment reference and caller request identity; resolve, validate, freeze, admit and submit under policy. Return an execution receipt or structured rejection/waiting state. |
| Inspect | Return status, logs, configuration differences, metric catalog and bounded evidence for explicit executions/candidates. |
| Analyze | Compare exact measurements, export a snapshot, or apply existing filter/rank policies. Persisting decisions is distinct from read-only inspection. |
| Reconcile/resume/cancel | Operate on an existing execution and its native identities; never invent a replacement execution on reconnect. |

“Rescore” and “refine” use Run with existing scoring/function/optimizer specifications and frozen candidate inputs, rather than separate execution systems.

### Run semantics

- One user action performs preparation and admission. A preauthorized operator policy is the consent boundary; an agent's edited resources are requests within it, not permission changes.
- Human users without such authorization get one clear resource/experiment confirmation. Explicit reviewed-plan mode remains available for deployments and benchmarks that require it. Never auto-copy arbitrary approval digests as a substitute for authorization.
- Resolve and freeze the complete experiment revision before execution. For data-dependent scoring stages, freeze the stage specification first and exact candidate/measurement membership when the upstream ingestion barrier commits; reserve a conservative bound before admitting that work.
- A request identity is bound to its accepted inputs. Repeating it observes the same execution; changed inputs cannot silently reuse it. New scientific reruns, even with identical settings, receive new execution identities.
- Invalid drafts produce no scientific submission or compute charge. Preserve diagnostics and known model usage; the caller can repair and submit a new request.
- Native execution journals remain the submission authority. Agent history references their receipts rather than maintaining a conflicting second scheduler state machine.
- Long execution is asynchronous. CLI can return immediately or wait; the harness suspends model work and uses code-owned observation until meaningful evidence arrives.

### Validation: retain invariants, remove ceremony and duplicate computation

Cheap draft diagnostics are optional conveniences. Actual Run always checks its own frozen inputs; callers do not need to run a separate validation command first.

Retain target/alignment/hotspot compatibility, exact source membership, required assets, resource admissibility, immutable-input identity and ingestion checks. For example, `src/bindocracy/config/preflight.py` prevents an alignment or residue numbering mismatch from producing a confident but wrong scientific result. These checks must not be removed to shorten the interface.

Consolidate repeated work within one preparation: parse once, resolve once, generate native inputs once where possible, and pass validated objects through the service. Current preparation renders temporary inputs, renders archived inputs and builds a plan again (`src/bindocracy/launches/execution.py:448`). Do not reuse objects that still point at discarded temporary paths.

Recheck mutable policy/capacity immediately before side effects, and verify frozen identities at worker boundaries. Those are different trust/time boundaries, not redundant validation. Runtime/GPU qualification remains an explicit operator-approved action; discovery never launches a readiness smoke implicitly.

## 5. Lifecycle, retries and shared compute policy

### Error and state contract

Service failures should carry a stable code/category, file/field diagnostics where available, request/execution identity, whether submission is known to have occurred, and the permitted next action. Human and machine clients render the same underlying result.

| Situation | Library behavior | Agent behavior |
|---|---|---|
| Invalid YAML or scientific setting | Reject before submission; identify location and allowed shape. | Edit and retry, bounded by repair allowance and inference budget. |
| Valid request, capacity occupied | Persist known-unsubmitted waiting state; retry admission of that same request until cancellation or deadline. | No polling or extra reasoning turn required. |
| Budget/permission insufficient | Reject or wait only where the policy explicitly permits it; never increase limits automatically. | Propose a smaller experiment or stop with evidence. |
| Tool failure after execution | Preserve logs, partial evidence and allocation charges; mark scientific outcome accurately. | Diagnose and choose a new request or an eligible explicit resume. |
| Lost submission reply | Reconcile exact native tags/journal; retain reservations until resolved. | Never blindly resubmit. |
| Interrupted driver | Reattach to owned work; resume controller separately from rerunning science. | Continue from authoritative evidence. |
| Cancellation | Close downstream admission first, then cancel confirmed owned work and reconcile. | Distinguish cancelling, cancelled and uncertain. |
| Invalid editable draft on restart | Allow draft repair and inspection of earlier executions. | Do not require manual controller-state surgery. |
| Protected policy/state changed | Block execution with an integrity error. | Cannot self-authorize a repair that widens permissions. |

Use a configurable small repair allowance per logical experiment, not an unlimited loop. A proposed default is three corrective attempts for pre-submission authoring errors; inference calls/time still count. Runtime reruns consume scientific budget. Transport failures, unknown usage and uncertain submission are not configuration retries.

Reuse the existing pipeline waiting/admission mechanism for simple experiments rather than adding a new queue daemon. Explicitly separate admission retry, controller restart and scientific attempt resume.

Stopping the agent does not inherently cancel science. On inference exhaustion, leave native monitoring/reconciliation available and report outstanding work deterministically. Policy expiry prevents new admission; any requested cancellation behavior must be explicit. Reserve inference capacity for a final scientific summary, without extending the budget automatically.

### One scientific budget authority

Move cumulative scientific accounting below human/agent adapters, reusing or extracting the allocation accounting already in `src/bindocracy/benchmark/budget.py`. Keep benchmark-specific isolation and task policy in the benchmark adapter.

The authority must cover generator/scorer workers, pipeline controllers, allowed preparation jobs and authorized provisioning jobs. If local inference shares a physical allocation budget, attribute it separately rather than charging it as scientific inference; provider token accounting remains a harness concern.

Distinguish:

- Concurrent capacity: worker slots and allocated GPUs/CPUs.
- Cumulative reservation: conservative resource-time allowance for admitted work.
- Settled charge: authoritative terminal allocation accounting, not sampled GPU utilization.

A plan envelope can hold an allowance for its children, but must not be charged again in addition to every child allocation. Known-unsubmitted waiting must not be reported as consumed GPU-hours. Unknown outcomes retain reservations. Settlements must be idempotent, and later accounting corrections must not create extra spending capacity incorrectly.

Two agents and a human in the same campaign must see one remaining scientific allowance. Admission policy is not an operating-system sandbox or cluster account quota; do not claim it prevents external scheduler use under the same Unix account.

## 6. Free scientific analysis without automatic reruns

The agent must be free to choose metrics and hypotheses. The interface should constrain evidence identity and resource use, not impose a fixed scientific ranking.

### Shared analysis request

Extend existing store/inspection/reporting APIs with:

- An explicit candidate population: frozen selection or a query resolved to exact IDs.
- Named measurement axes bound to exact evaluator run, metric and replica(s).
- Optional explicit reductions, coverage requirements, units and comparison cohorts.
- Stable ordering, pagination, requested columns and artifact references.
- Optional existing filter/ranking policy, plus citations and public scientific rationale.

Return population/eligible/excluded counts, values and missingness, protocol/configuration identities, replica coverage, query/snapshot identity and links to full evidence. Literature supports a choice of analysis; a citation is not machine-verified evidence that a threshold transfers to this assay.

Comparison can retain incompatible protocols as separate labeled axes. Never silently average them, including disjoint replica indices from different protocols. Replica zero does not by itself establish whether a value is raw or an aggregate. Missing, failed and nonfinite measurements must not become zero or favorable tail candidates.

Reuse an exact measurement-binding type/resolver across functions, inspection, ranking/filter resolution and optimizer inputs. Replace the optimizer's current name-only average before exposing refinement through the simple workflow. Migrate affected kits/configurations; ambiguous old sources require an explicit choice, not an invented binding.

### Cost-aware iteration

| Scientific change | Work that should occur |
|---|---|
| Inspect a different metric or compare cohorts | Query existing evidence; no scheduler submission. |
| Change threshold, ranking or literature rationale | Recompute analysis/decisions; no new model prediction. |
| Add a metric derivable from saved sequences, structures or measurements | Run only the existing function/custom-metric path against frozen inputs. |
| Change a prediction protocol or request missing measurements | Schedule the explicitly required scoring work, preserving prior evidence. |
| Refine selected candidates | Use the existing optimizer contract; emit children with exact parent lineage, then optionally rescore them. |
| Generate more candidates | New generator execution with its own sampling/configuration provenance. |

“Evaluate missing” must check required metric × condition × replica coverage under a compatible pinned protocol. The existing `exclude_scored_by_run` predicate excludes candidates with any metric row, including failed/partial evidence (`src/bindocracy/store/query.py:352`); it is not a completeness test.

Do not introduce an automatic scientific result cache that mistakes identical YAML for an identical stochastic experiment. Reuse existing measurements explicitly; new sampling and repeated measurements remain deliberate new executions.

Named selections should be resolved and frozen atomically at the run boundary when the actor is authorized to choose them. Preserve the explicit review/freeze interface for operators who want a reviewed shortlist, without making every autonomous iteration manually shuttle its digest. A supplied review identity must still reject changed evidence. Scoring subsets after failed generation must be a deliberate selection, never a silent fallback.

### Arbitrary SQL and custom metrics

Offer a bounded native comparison interface for routine use, and an authorized SQL path for questions it cannot express. Do not force every statistic into an expanding query DSL.

- Short live reads use the existing shared-lock connection and close before presentation work.
- Long or ad hoc analysis uses a consistent detached snapshot/export captured under the supported lock. Reuse it for an analysis session and refresh explicitly after ingestion.
- Record snapshot freshness and included run/config identities. Never copy only the live DuckDB main file without accounting for its active state/WAL.
- Agent SQL runs against the snapshot with bounded resources and explicit capability controls. Disable database mutation, external file/network access and extension loading where supported; use process/filesystem isolation for actual containment. A read-only DuckDB connection alone is not a sandbox.
- Custom scientific code uses the existing managed function/optimizer execution contracts, frozen scripts and resource policy—not execution inside the controller or arbitrary shell access.
- Preserve streaming CSV/Parquet exports. Do not load an entire campaign or structures into the model context simply because SQL can return them.

## 7. Thin harness with real tools and useful context

### Direct tools require a transport change

Adding Python functions alone will not let the model call them. Current OMP invocation disables extensions and provides a fixed built-in tool set; actions travel through a decision file.

Implement one scoped tool transport to the shared services. First establish which supported OMP registration mechanism can supply structured tool calls/results, cancellation and usage receipts. Choose one supported extension or local RPC/MCP integration after that compatibility check; do not ship multiple fallbacks or enable arbitrary extensions.

Bind campaign, actor permissions and base directory outside model-controlled arguments. The transport generates durable request IDs and records service receipts. Read-only tools may be used repeatedly in one activation, including by parallel specialists. Mutations and submissions retain explicit role/policy restrictions.

The default activation can inspect schemas/results, edit YAML, inspect validation errors, repair and submit without ending its session for each lookup. Once long-running compute is accepted, suspend model work; reactivate on useful terminal evidence or an actionable failure. Native waiting does not burn model polling calls.

### Defaults and memory

- One lead by default; optional specialists/reviewer, not mandatory five-role initialization.
- Keep explicit multi-round/reviewer requirements as opt-in research or benchmark policy, not a prerequisite for ordinary iteration.
- Derive completion evidence from execution receipts. The model chooses scientific conclusions; it should not assemble controller IDs manually merely to prove execution happened.
- Provide a bounded current-state packet: active hypotheses, recent configuration differences, current/best candidate references, coverage/failures, remaining budget and next unresolved question.
- Keep full immutable history outside the prompt, searchable by run, experiment, metric and time. Add a prior-research-run catalog for the same campaign and explicit read-only imports from other authorized campaigns.
- List document paths, provenance and availability, not just names. Distinguish operator instructions from literature, tool output and untrusted research notes.
- Research notes remain editable and attributed; original grants/goals used to authorize a run stay frozen. New authorized documents/feedback are appended rather than rewriting historical inputs.
- Compare bounded fresh-session context with resumed per-role sessions after the service/tool cutover. Session reuse is not automatically prompt caching, lower cost or better scientific continuity.
- Keep LLM/provider choices separate from the scientific tools being configured; default to operator-approved models and charge all their usage.

Remove native argv inventories, CLI-output capture and scientific decision-file plumbing after all current clients migrate. Keep only the minimal orchestration protocol needed for delegation, operator feedback and completion.

## 8. Performance plan: measure costs, not number of checks

Do not claim that Pydantic validation is the bottleneck without measurement. Likely avoidable work includes repeated rendering/planning, repeated campaign reads, per-run scheduler queries and large repeated prompts; these are investigation targets, not measured timings.

| Boundary | Proposed optimization | Qualification measure |
|---|---|---|
| Preparation | Resolve/materialize once within a request; publish final-path inputs atomically. | Count native renders/plugin plans and file reads; compare a tiny multi-stage preparation with unchanged outputs. |
| Status/admission | Pass request-scoped loaded campaign/completion results; obtain a shared scheduler observation per tick where supported. | Scheduler calls and latency versus active run count; no stale capacity used for admission. |
| Database analysis | Filter/project in SQL, paginate, stream exports, reuse an explicit detached snapshot. | Returned bytes, peak memory and live-lock hold time on a small fixture. |
| Agent tools | Execute inspection/repair within an activation; eliminate mechanical role turns and CLI parsing. | Completed scientific cycles, invalid requests, repeated reads, provider requests and activation count. |
| Context | Bounded state packet and on-demand history/documents. | Uncached input, cache reads/writes, output, latency and evidence retrieval accuracy. |

Start with second-scale CPU fixtures: a few launches, a fake scheduler, and a small multi-run database with missing/conflicting measurements. Use existing historical run accounting as background, not a reason to rerun an expensive failed baseline. Keep real GPU qualification to one deliberately bounded final scenario after CPU acceptance and operator authorization.

No persistent caches of mutable configuration or live DB state without explicit identities/invalidation. Never use a cached readiness result to waive worker-side checks of changed inputs.

## 9. Implementation sequence and ownership

One integration owner controls service contracts, campaign schemas, policy/accounting, root CLI and migration. Independent analysis and harness work can proceed after those contracts are settled. Milestones are implementation boundaries, not additional steps imposed on users.

### M0 — Correct the existing error boundaries

**Owns:** research runtime/actions, native admission translation, optimizer metric binding.

- Separate editable-draft validation from protected identity verification; preserve known model usage when a draft is invalid.
- Pass/persist an explicit caller path base.
- Distinguish known-unsubmitted waiting from uncertain submission and use native evidence to reconcile outer intent gaps.
- Replace optimizer name-only pooling with explicit source bindings and migrate direct consumers.

**Acceptance:** repair invalid YAML without restarting the campaign; consume the file written in the issuing activation; wait for occupied capacity and submit exactly once when free; keep genuine unknown submissions blocked; same-named metrics from different runs are not implicitly averaged.

**Existing test anchors:** `tests/test_research_runtime.py`, `tests/test_research_actions.py`, `tests/test_launch_execution.py`, `tests/test_optimize.py`.

### M1 — Deliver the shared human/agent run service and compute authority

**Depends on:** M0 lifecycle/error decisions.

**Owns:** `src/bindocracy/campaign/`, `src/bindocracy/launches/execution.py`, `src/bindocracy/pipelines/execution.py`, shared accounting extracted from benchmark code, direct consumers in research actions and CLI.

- Expose Run/Inspect/Reconcile/Resume/Cancel over the existing native executor.
- Establish preauthorized campaign policy and one compute ledger; retain inference accounting in the harness.
- Route all supported compute submission paths, including pipeline controllers and permitted preparation/provisioning, through that authority.
- Reduce harness action state to request/result references; preserve crash-safe native ownership.
- Make one-command human execution possible without an agent or manual digest choreography.

**First vertical slice:** using current scientific YAML schemas, a human edits one launch, submits it under policy, sees an actionable error, repairs it, runs and retrieves results. The same typed request through the agent adapter produces equivalent execution evidence. Do this before a broad YAML migration.

**Acceptance:** human and agent race for the last capacity unit without oversubscription; duplicate request submits once; changed inputs under the same request reject; terminal usage settles once; unknown usage remains reserved; cancellation closes downstream admission before cancelling owned jobs.

**Existing test anchors:** `tests/test_campaign_control.py`, `tests/test_launch_execution.py`, `tests/test_parallel_pipeline_execution.py`, `tests/test_benchmark_budget.py`, `tests/test_research_spending.py`.

### M2 — Simplify editable configuration and discovery

**Depends on:** M1 policy ownership; can overlap M3 after shared contracts settle.

**Owns:** onboarding, launch/pipeline authoring models, discovery, examples and explicit document migration.

- Make campaign YAML the entry point for named experiment references to current launch/pipeline documents.
- Separate scientific defaults from installation/policy settings; stop requiring shared project edits for ordinary model tuning.
- Implement consistent precedence, path ownership, minimal overrides and origin-aware effective-config/diff.
- Derive mechanical controller defaults and expose every editable schema through the same models.
- Provide an explicit migration that preserves old effective settings and does not rewrite historical plans.

**Acceptance:** editing a campaign default has documented effects; a launch override stays authoritative; explicit empty hotspots survive; nested relative paths resolve beside their owning file; old effective configurations are preserved by migration; unknown/duplicate keys yield field-specific diagnostics; no GPU probes during authoring discovery.

**Existing test anchors:** `tests/test_project_setup.py`, `tests/test_onboarding_cli.py`, `tests/test_pipeline_authoring.py`, `tests/test_config_loading.py`, `tests/test_interactive_launch.py` and directly affected tool launch tests.

### M3 — Unify evidence analysis and iteration

**Depends on:** M0 exact metric bindings and M1 service/policy contracts.

**Owns:** store inspection/query/reporting, selection resolution, functions/filter/rank integration, high-level optimizer input route.

- Expose metric catalog, exact multi-axis comparison, reports, configuration recovery and exports through shared services.
- Connect existing filter/rank/function/optimizer capabilities without new engines.
- Add snapshot-backed arbitrary analysis with explicit resource/capability policy.
- Implement coverage-aware evaluate-missing and selected-parent refinement.
- Distinguish analysis, new measurement and new design in previews/receipts.

**Acceptance:** changing a ranking policy launches no prediction; a geometry function reuses saved poses; partial/failed measurements are not considered complete; mixed protocols never merge silently; selected-parent refinement preserves exact lineage; snapshot analysis cannot stall ingestion for its entire duration.

**Existing test anchors:** `tests/test_result_inspection.py`, `tests/test_selection_scoring.py`, `tests/test_ranking.py`, `tests/test_selection.py`, `tests/test_scoring_functions.py`, `tests/test_campaign_report.py`, `tests/test_store_locking.py`, `tests/test_optimize.py`.

### M4 — Replace model-facing command choreography

**Depends on:** stable M1 services, M2 discovery and finalized M3 analysis contracts; transport compatibility must be established before promising in-activation tools.

**Owns:** research harness/config/runtime/scaffold, inference capability checks, scoped tool adapter and agent instructions.

- Implement the single supported direct-tool transport and capability map.
- Permit read-only inspection in parallel roles, but keep shared authoring/submission serialized and authorized.
- Default to one lead; make specialists/review opt-in.
- Add compact working state, document/prior-run catalogs and bounded draft repair.
- Remove CLI capture, duplicated argument grammar and native decision-file ceremony from the new path.

**Acceptance:** one activation can discover a schema, author/fix a config and request execution; no model polling; concurrent read tools have isolated results; parallel roles cannot mutate or submit; restart preserves execution ownership; exhaustion still yields an honest report of outstanding work.

**Existing test anchors:** `tests/test_research_actions.py`, `tests/test_research_runtime.py`, `tests/test_research_parallel.py`, `tests/test_research_scaffold.py`, `tests/test_research_rounds.py`, `tests/test_research_supervision.py`.

### M5 — Optimize, migrate and qualify the public workflow

**Depends on:** completed behavioral slices; optimize measured hot spots rather than postponing correctness to a performance phase.

- Consolidate repeated preparation and observation work using request-scoped data.
- Complete client/doc migration and remove obsolete production paths.
- Measure the small CPU journey and bounded agent scenario; compare context strategies separately from interface changes.
- Have a human unfamiliar with internals complete the documented edit/run/inspect/revise loop without maintainer guidance or an agent.
- After authorization, qualify a small real generation → score → inspect → revise cycle. Verify committed measurements and accounting, not just scheduler acceptance.

**Acceptance:** the ordinary workflow requires no separate validation/planning/approval commands under an existing grant; no model activation exists solely to forward a native inspection result; no default specialist fan-out; all execution outcomes retain lineage, accounting and recoverability.

Run only tests for changed behavior and direct callers during each implementation slice. New tests should exercise consumer-visible errors and boundaries, not assert internal wiring or incidental invocation counts. Performance counters belong in the measurement fixture, not brittle correctness tests.

## 10. Migration and deletion strategy

1. Version changed authoring/service contracts explicitly. Keep existing DB/run/config IDs and immutable artifacts intact; do not reinterpret old scientific evidence under new semantics.
2. Migrate editable documents with an explicit command that previews changes, refuses accidental overwrite, preserves original files, and records effective-config equivalence. Do not perform silent migration during Run.
3. Migrate all active first-party callers in each cutover: CLI, TUI where it owns that operation, research gateway, benchmark adapters and documented Python consumers. Use symbol references before changing exported interfaces.
4. Keep advanced native plan/submit operations only where they provide an intentional explicit-review interface. They must use the same policy/accounting authority, not bypass the simplified route.
5. Remove duplicate implementations rather than maintaining two new production protocols. Preserve read-only historical reporting. Finish or explicitly stop/reconcile active old workspaces with their matching released runtime before moving to the new runtime; never silently reset their journal or budgets.
6. Old optimizer name-only inputs with ambiguous sources cannot be migrated automatically. Report concrete choices; leave original artifacts unchanged until an explicit binding is supplied.
7. Update the quickstart, manual contract, agent guide, database analysis examples and affected API examples together. Explain user decisions, not internal receipt choreography. Mark historical SQL examples that pool evaluator runs as unsuitable for reproducible comparison.
8. Keep installation/local-executor qualification and benchmark-specific review rules in their own plans. Simplifying ordinary iteration does not claim new hardware support or loosen an external evaluation protocol.

Deletion/consolidation targets after caller migration:

- CLI stdout capture and duplicated CLI-option inventories in the research gateway.
- Harness-owned scientific admission/accounting duplicated by the native authority.
- Project scientific-validity checks embedded in protected-state identity checks.
- Mandatory default discovery/review roles and procedural receipt assembly for ordinary runs.
- Expanded authoring defaults that only obscure ownership; retain explicit legacy overrides needed for equivalence.
- Name-only optimizer metric pooling and any migrated metric-binding duplicates.
- Documentation that presents mechanical internal steps as the default user workflow.

Do not delete native journals, provenance, source compatibility checks, coordinated DB writes, licensing restrictions, existing general analysis capabilities or expert review modes merely to reduce file/command counts.

## 11. Definition of done

### Scientific journey

A user with a registered campaign can select tools/resources, edit YAML, run, inspect arbitrary recorded metrics, apply a literature-informed analysis, repair a configuration error and rerun without editing library code or navigating controller internals. An agent can perform the same journey through typed tools.

### Required edge-case matrix

| Case | Observable result |
|---|---|
| Invalid YAML/type/unknown or duplicate key | Structured repair feedback; no submission; known model usage retained. |
| Explicit empty hotspots | No unintended default hotspots restored. |
| Relative file written in an activation | Run consumes that exact file; configuration-contained paths keep their own base. |
| Same request delivered twice, including after restart | One execution/submission; changed accepted inputs are rejected. |
| Human/agent capacity contention | One shared authority; known-unsubmitted work waits, not unknown. |
| Lost scheduler reply or accounting uncertainty | Exact reconciliation and retained reservation; no blind replay. |
| Cancel racing admission or sibling completion | No new downstream work; only owned jobs cancelled; successful evidence retained. |
| Malformed draft during resume | Prior results inspectable and draft repairable without changing protected state. |
| Missing, partial, failed, nonfinite or empty results | Honest counts/status; no fabricated zero or automatic successful-subset continuation. |
| Same metric name from multiple protocols/replicas | Explicit separate bindings or explicit compatible reduction; no implicit pooling. |
| Threshold-only change | New analysis/decisions, zero prediction submissions. |
| New function on existing poses | Only function work scheduled; exact source artifacts attributed. |
| Refinement | Only selected parents used; accepted children retain parent IDs and loss-model provenance. |
| Snapshot capture during ingestion | One consistent committed view; later analysis does not hold the live writer lock. |
| Budget exhaustion, policy expiry or model usage unknown | No unauthorized new work; existing jobs remain observable and accurately reported. |
| Unauthorized policy/controller edit or SQL external access | Denied by the appropriate capability/isolation boundary; no claimed sandbox based only on prompts. |

### Usability and performance targets

Targets, not measured results:

- One execution request per experiment revision under preauthorization; no separate check/plan/approve ritual.
- Zero model calls used solely for scheduler polling, digest transcription or forwarding routine inspection.
- One lead by default. A successful simple cycle needs scientific reasoning before execution and after evidence, not mechanical activations between native steps.
- Bounded prompt/history payloads and query result sizes; full evidence remains accessible on demand.
- No unnecessary prediction when existing measurements/poses suffice.
- No regression in provenance, cancellation ownership, ingestion completeness or budget enforcement.

Report completion rate, completed experiment cycles, provider requests, tokens by category, wall time, scientific allocation-hours and failure categories. Faster incomplete or scientifically ambiguous runs do not count as an improvement.

**Recommended starting point:** M0 plus the M1 vertical slice. Prove that a human and the agent adapter can both edit one current YAML, run, receive a repairable error and get committed results through the same service. Then simplify document ownership and expose the richer analysis loop; do not begin by adding more roles, prompts or a replacement workflow engine.
