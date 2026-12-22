# Execute the frozen project configuration, never a replacement experiment

Read request.json, instructions/ROLE.md, instructions/campaign.json and the existing handoff and approval. All commands below run only under the user's explicit execute authorization. Source project/campaign/launch files and shared target/model assets are read-only. No setup, target-add, campaign creation in the original project, installations, downloads, canaries, exploratory inference or additional scientific jobs.

## Reconcile and verify

Reconcile state.json and existing plans before any action. An uncertain submission is not permission to resubmit. Save command receipts (argv, exit code, stdout/stderr, timestamp) under evidence/. Verify frozen target hashes, chain, sequence and hotspots. Inspect installation inputs named by the frozen native runtime settings, including checkpoint revision, container, scorer wrapper, weights and optional source overlay. Do not invent checkpoint snapshots, claim GPU qualification from file presence, or run wrapper --show. Describe unknown structure provenance honestly.

## Isolated authoring, not independent science defaults

If project/ does not exist, invoke the installed Python helper with this workspace's absolute path:

```python
from pathlib import Path
from bindocracy.agentic.project import materialize_round
materialize_round(Path.cwd())
```

This helper writes only this round's isolated authoring tree and does not submit. It preserves the selected source campaign target and the complete effective native RFD4/ESMFold2 configuration frozen in project_context; it overlays only the admitted proposal and resource limits. It also authors CPU-only confidence ranking with confidence=-1.0, not a custom biological objective. Do not run setup or replace these documents with a preset. If project/ already exists, inspect and reconcile it; never recreate, delete or overwrite a frozen plan. A partial authoring failure is blocked, not permission for an independent replacement campaign.

The local campaign is <work>/project/<campaign_id>; pipeline_name comes from campaign.json. The local launches are rfd4_proteina, <pipeline_name>-prediction and <pipeline_name>-ranking. Require exactly these three stages, serial one-GPU workers, configured jobs*designs_per_job=candidate_count, exact batch size and seeds, native scorer model/readers/sharding/save_structures, no extra replicates and all-candidate scoring. Preserve configured accounts, partitions, CPUs, memory, checkpoint/recycling/compilation settings and controller clocks. Ranking is CPU-only; descending ipTM equals ascending negative-confidence loss. Hotspots remain part of the target, not authorization for an additional geometry stage.

Run native `bindocracy --json launch-check rfd4_proteina --directory <campaign>` and save its receipt. Do not call a scorer check before its real generated candidate set exists. Write concise public decisions and evidence explaining the configuration and bounded computational hypothesis.

## Freeze, approve, submit once

Run `bindocracy --json pipeline-plan <pipeline_name> --directory <campaign>` and retain the exact frozen digest/path. Compare every native frozen stage against immutable instructions, all selected scientific settings, counts, resources, target and runtime identities. Paths must remain inside this round, except explicitly read-only shared runtime inputs. No scientific retries.

Only after successful comparison write approval.json with approved=true, exact digest, workspace-relative plan, and public policy comparison. Atomically write state.json with status=monitoring, campaign_id, experiment_id equal to the digest, evidence and submission intent BEFORE submission. Run `bindocracy --json pipeline-run <pipeline_name> --directory <campaign> --approve <digest>` once, save real scheduler IDs and return promptly. Python monitors; do not wait in a model turn.

On uncertainty reconcile the same journal; on preparation failure write blocked state and REPORT.md with exact evidence. Follow instructions/STATUS.md for exports, terminal handoff, and reports. Never write to the original campaign database yourself: after independent evaluation the supervisor publishes validated native results idempotently and records the original-database linkage. No previous measurements exist unless actual evaluation evidence says so.
