# Reviewable GFP parallel-research bundle

This directory is a reusable instruction bundle, **not a launched campaign**. It contains no binder outputs and does not import the previous run. The complete original `example_prompt.md` is retained in `documents/`; GOAL and `documents/adaptation.md` control how it applies to GFP.

## Review first

Read GOAL, run.yaml, all five role prompts, protocol, adaptation, the complete reference index and the preserved original. Check the proposed limits: eight elapsed hours, 160 shared model calls, 20 million inclusive accounted tokens, 64k reservation per call, 12 GPU-hours, 192 CPU-hours, eight total roles. `model: null` uses the installed OMP default; inspect that default/account before any launch. Token reservation is not a hard provider cap, and compute reservations are not monetary billing. Review installation permissions, no-build policy and empty accepted-license list.

Three initial independent research briefs run before the lead: target biology/controls, original bibliography/method alternatives, and tool versions/assets/configuration/readiness. The later reviewer challenges evidence and stopping. Five names are editable configured roles; the runtime supports other names and scoped role creation. Specialists in parallel batches return findings only; native scientific work stays serialized under the controller. Review the deadline-versus-blocked behavior in protocol rather than assuming an early `finish` ends the run.

## Install into a fresh project, without executing

The operator must provision a new native GFP project and empty campaign, copying only reviewed target inputs and registering any reusable tool assets. Do not copy previous campaign databases, designs, scores, launches, histories or agent run directories. No scientific target/asset qualification is implied by copying an input file.

The proposed site layout is:

```text
/n/netscratch/kempner_bsabatini_lab/Lab/tbush/user-agent/gfp-parallel-v1/
  bindocracy.yaml
  campaign/
    campaign.yaml
    agent/                 # copy this entire bundle here
      run.yaml
      GOAL.md
      roles/
      documents/
```

Copy this complete bundle only into a **new, absent** `campaign/agent` destination; do not overwrite an existing or previous run. Reusable run.yaml deliberately uses `project: ../../bindocracy.yaml` and `campaign: ..`, resolved relative to its installed location. It is not expected to preview successfully directly from this repository directory. The provisioner may add `documents/site.md` with actual target paths/provenance, asset leads and site policy, register it in `documents`, and assign it to lead/target/tools; distinguish supplied metadata from scientific conclusions. Relative target paths in that document must state their base. Review every provisioner change before execution.

The initialized native campaign must point to that new project and contain no previous designs. Ensure the installed Bindocracy supports schema-v2 `max_parallel_roles`, `initial_tasks`, `completion_policy: deadline`, `delegate_parallel` and evidence-backed `blocked`. Older engines should reject unsupported keys; do not remove safety fields just to make an old engine launch.

Once provisioning and review are complete, the following is an **offline preview**, not authorization to launch:

```sh
BUNDLE=/n/netscratch/kempner_bsabatini_lab/Lab/tbush/user-agent/gfp-parallel-v1/campaign/agent
bindocracy agent run --config "$BUNDLE/run.yaml"
```

Preview must resolve the new project/campaign and all documents. It does not prove tool readiness or access, start models or submit GPU/native jobs. Inspect its reported role/document assignments, budgets and workflow. If the original corpus has not been provided, keep that gap explicit rather than claiming its contents are bundled.

## Launch only after explicit operator approval

The command below is documented for a future approved launch; **do not run it during template review or setup**:

```sh
bindocracy agent run --config "$BUNDLE/run.yaml" --execute
```

Use an authenticated OMP/Bindocracy environment and the reviewed scheduler account. Only one controller owns this new campaign. Keep its printed run directory and receipts. Stopping a controller does not necessarily cancel already submitted jobs; inspect/reconcile owned work before any replacement. Do not modify previous campaigns or frozen snapshots.

## Inspect and publish the local report

With the actual directory printed by an approved execution assigned to `RUN`, these commands inspect saved state or rebuild the local report without launching models/jobs:

```sh
bindocracy agent status --run "$RUN"
bindocracy agent report --run "$RUN"
```

Review `REPORT.html`, `REPORT.md`, `conversation.md`, `conversation.jsonl`, `TOKEN-USAGE.json` and `TOKEN-USAGE.md`, plus cited branch/lead source-coverage and decision artifacts and native scientific records. Reports must expose source gaps, actual observations, controls, failures, reservations, remaining jobs and provider-cost uncertainty. A blocked/deadline stop is not proof of scientific success. Share filtered public history rather than raw native sessions containing possible provider-private metadata. No Slack, Drive, external submission or order is authorized.

Previewing resume is separate from executing it: `bindocracy agent resume --run "$RUN"` preserves original snapshots and budgets. An executed resume requires explicit approval and adds `--execute`; it is not a way to silently refresh the deadline or adopt edited instructions. No automatic budget-amendment supervisor is part of this proposal.
