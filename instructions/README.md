# Agentic runs

Start with the [installed agent commands](../docs/agent-runs.md):
`bindocracy agent init` adds an editable run bundle to an existing campaign;
`bindocracy agent run --config agent/run.yaml` previews it without model calls or
jobs. Execution requires `--execute`. Goals, roles, document assignments and
budgets live beside the campaign, not inside this checkout.

The scripts below remain explicit-input examples and offline acceptance fixtures;
their reusable runtime is installed with Bindocracy.

- CPU-only document relay: `document-test/run.yaml`
- Bounded adaptive GFP campaign: `adaptive/run.yaml`

## Original smoke test: count three newlines

For the separate autonomous 100-candidate GFP campaign, see [gfp/README.md](gfp/README.md). For bounded evidence-driven iteration toward a fixed score/filter objective, see [adaptive/README.md](adaptive/README.md). Both opt-in launchers use tool-enabled OMP, preserved public sessions and single-H100 generation/scoring. The CPU smoke test below is unchanged.

For a separate **CPU-only, two-role document-to-configuration test**, see [document-test/README.md](document-test/README.md). It uses supplied synthetic documents, explicit main/literature handoffs, read-only OMP activations and deterministic grading; no campaign or GPU work is launched.

Review [PLAN.md](PLAN.md), [STATUS.md](STATUS.md), and [loop.py](loop.py). This checkout-only test uses `omp -p` with no tools or saved session; the Python runner owns the approval check, one submission, status polling, and verification. No Slack, Google Docs, or agent-to-agent service. No background service starts on install.

## Prepare and review (no submission or model call)

From an activated Bindocracy checkout on the submit host, set `WORK` to a **new absolute directory on shared storage**, and set `ACCOUNT` and `PARTITION` to your CPU Slurm settings. Use the built-in fixture, not an external file. See the [manual CPU example](../examples/manual_cpu/README.md) for setup.

```sh
bindocracy experiment init "$WORK" --account "$ACCOUNT" --partition "$PARTITION"
bindocracy campaign plan "$WORK/index.yaml" --site "$WORK/site.yaml" --output-dir "$WORK/plan"
bindocracy campaign show "$WORK/plan/plan.json"
```

Inspect the frozen workload: correct paths and account/partition, one `count-lf` function task, one worker maximum, zero GPUs. Review the function script and input. Stop here until the operator approves this exact digest. Never pipe the digest from `plan` or `show` into the runner.

## Only after approval

On the submit host, enter the checkout, activate the same environment, and ensure the authenticated `omp` and `bindocracy` CLIs are on PATH. Run in the foreground with the actual work path and manually reviewed digest:

```sh
python instructions/loop.py /absolute/path/to/work --approve 'sha256:<reviewed digest>'
```

The durable transcript is `agent-loop.jsonl` in the work directory. Pass means one submit request and a `verified` observation containing the verifier's run ID, `succeeded`, and measured `file_lf: 3`. Reporter prose is not evidence.

The runner polls every 30 seconds while active, reports state changes, and stops monitoring after roughly 15 minutes (in-flight calls have their own timeout). Unknown state, missing evidence, or a CLI error stops the loop without retrying or cancelling. A monitoring failure does not mean the job stopped. Inspect `bindocracy campaign status "$WORK/plan/plan.json"` and, once completed, `bindocracy experiment verify "$WORK"`. Do not delete the transcript to retry: a submission interrupted before its receipt was written may still be running. Use a fresh experiment and review for another test.
