# First manual job: count newline bytes

One worker reads a file, verifies its SHA-256, and counts LF bytes. The function connector collects and ingests the result into DuckDB. No model, image, GPU, downloads during execution or agent required. The built-in file contains `alpha\nbeta\ngamma\n`; the known result is **`file_lf=3`**. A synthetic input row satisfies the connector's input contract; it is not a model output.

## From a Linux checkout

Starting at the repository root, with `uv` and a compatible Python (3.12+) available:

```bash
uv sync --locked
REPO=$PWD
export PATH="$REPO/.venv/bin:$PATH"
EXAMPLE="$REPO/examples/manual_cpu"
WORK="$(mktemp -d)/local"   # prepare creates the final directory and refuses to overwrite it
python "$EXAMPLE/prepare.py" "$WORK"
(cd "$WORK" && snakemake --snakefile "$REPO/workflow/Snakefile" \
  --configfile index.yaml --executor local --cores 1 --resources db_writer=1)
python "$EXAMPLE/verify.py" "$WORK"
```

`verify.py` prints the actual run ID, `status: succeeded` and `file_lf: 3` as JSON. Missing receipts, an unsuccessful task, or a different collected/stored value produce a nonzero exit. To check a shared mount instead, add `--input /absolute/path/to/file.cif` to **prepare**. The worker opens that path in place and verifies the prepared digest. This tests byte identity and visibility, not structural equivalence, and does not change the original file. The expected count is then the `wc -l` of your file, not necessarily 3.

## Slurm: same job, separate experiment

Choose a new `WORK` on a shared filesystem and a `SITE` YAML readable by the controller. Do not use compute-node `/tmp` for `WORK`, the checkout, or the input. Set your own account and partition. The preparation script uses those labels for the worker as well; the schema still requires Slurm labels even for a local run.

```yaml
controller:
  account: YOUR_ACCOUNT
  partition: YOUR_CPU_PARTITION
  cpus: 1
  memory_gb: 2
  walltime: '00:10:00'
  gpus: 0
max_workers: 1
max_total_gpus: 0
```

```bash
python "$EXAMPLE/prepare.py" "$WORK" --site "$SITE"   # optionally add --input /shared/file.cif
bindocracy campaign plan "$WORK/index.yaml" --site "$WORK/site.yaml" --output-dir "$WORK/plan"
PLAN="$WORK/plan/plan.json"
bindocracy campaign show "$PLAN"
# Review the paths, one worker/task, zero GPUs and caps; use the digest from that review.
bindocracy campaign submit "$PLAN" --approve "$REVIEWED_DIGEST"
bindocracy campaign status "$PLAN"
# Once terminal:
python "$EXAMPLE/verify.py" "$WORK"
```

For an opt-in, bounded deployment check, use `campaign qualify "$PLAN" --approve "$REVIEWED_DIGEST"` **instead of submit**, on a fresh plan. It checks scheduler accounting as well as task receipts. A fast worker can finish before queue observation, making qualification inconclusive even if `verify.py` passes. To stop an ordinary Slurm submission use `campaign cancel "$PLAN"` then inspect `campaign status`; a cancellation request alone is not proof it stopped. For failures and uncertain submissions see the [manual job contract](../../docs/manual-job-contract.md#launch-and-evidence).
