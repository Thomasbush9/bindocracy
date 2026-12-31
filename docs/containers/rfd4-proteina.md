# RFD4-Proteina campaigns

`rfd4_proteina` is a built-in generator plugin, ported from the colleague's
binder-design repository. Like BoltzGen, it uses the normal configuration,
frozen-plan, Slurm worker and collection interfaces. It is **not** the legacy
RFdiffusion `rfd.sif` model. No `BINDOCRACY_PLUGINS` setting or editable checkout
is required.

## External runtime

Install the Bindocracy wheel with pip or uv as described in
[the Slurm install guide](../install-slurm.md). The host environment needs no
RFD4/Torch installation. Separately provide:

- A trusted Singularity SIF exposing `rfd4-generate`.
- A self-contained staged RFD4-Proteina checkpoint directory containing `config.json`
  and `model.safetensors`, and the revision used when staging it. A Hugging Face
  cache snapshot that symlinks outside that directory is rejected; use a staged
  `--local-dir` bundle instead.
- Target FASTA and mmCIF files accessible from the controller and workers.
- Singularity supporting `exec --no-eval` on the worker, a GPU and NVIDIA driver compatible with the image,
  and writable node-local scratch. The shared cu13 image requires a compatible
  driver; the wheel cannot certify that.

Use an existing read-only shared image and weight directory directly. They are
not copied into a campaign. The launcher binds the declared inputs, run output
and node-local scratch explicitly rather than relying on a cluster-wide `/n`
mount. Bind paths containing `:` or `,` are rejected because those characters
are separators in Singularity's bind syntax; spaces are supported.
Keep those source paths stable until every job finishes. Runtime network
weight downloads are disabled. `checkpoint_revision` records provenance but does
not cryptographically authenticate the staged files.

For inventory discovery, `bindocracy assets path rfd4_proteina --root DIRECTORY`
recognizes `rfd4_proteina.sif` or `rfd4_proteina/rfd4_proteina.sif`. For a shared
image named differently, put its existing absolute filename directly in
`runtime.container`; do not copy a large image just to rename it.

## Create a campaign

Use [project setup and target registration](../install-slurm.md) first. A setup
file for the existing shared Kempner RFD4 installation is included as
`examples/setup.kempner-rfd4.yaml`; copy it into your project before editing.
No generator YAML needs to be copied by hand:

```bash
bindocracy setup --config setup.yaml
bindocracy target-add gfp --directory /shared/targets/gfp \
  --structure gfp.cif --fasta gfp.fasta --chain A
bindocracy new-campaign gfp-first --target gfp \
  --tools rfd4_proteina --binder-length 80
cd gfp-first
```

The target paths above are examples, not bundled files. If known, pass
`--hotspots A45,A47` with your target's actual **author-numbered** residues.
No hotspots are invented when the option is absent.

The campaign contains `campaign.yaml` for the target/epitope and inherited defaults,
and `launches/rfd4_proteina/config.yaml` for sampling, binder length and worker
resources. Edit these, not a second native hotspot file. Each preparation
regenerates native inputs under its own `runs/rNNNN/inputs/` and freezes a separate
plan/results directory. The template maps author-numbered hotspots to RFD4's
**label** numbering, retaining selected target geometry and requested binder length.
Review the generated spec before submission; this is not a biologically validated
epitope choice. After a run is prepared, a changed target/epitope requires a new
campaign; changed tool settings can produce another run in the same campaign.

Runtime paths are inherited from the project. By default the template requests
one task, one design and one GPU; project/campaign model overrides may change
sampling. This plugin supports exactly **one GPU per task**, not distributed
inference. `settings.sampling.jobs` and campaign-wide concurrency control independent tasks.
`compile_lengths: null` avoids compiling unused buckets for a small run.

```bash
bindocracy tools describe rfd4_proteina
bindocracy launch-check rfd4_proteina
```

This validates generated inputs without executing the model, probing scheduler
admission or certifying CUDA compatibility.

Advanced users may still author model/spec files directly using
`examples/rfd4_proteina.example.yaml` and `examples/rfd4_proteina_spec.example.yaml`.
Use literal absolute paths, not shell substitutions in YAML. Exactly one native
example per spec is supported, so its replicate count matches the planned work.

## Launch

Keep the controller on a permitted **CPU** partition, separate from GPU workers.
The site-specific example uses account `kempner_bsabatini_lab`, controller partition
`test` and worker partition `kempner_h100`, with a one-GPU total budget. Adjust
walltimes and optional worker QoS to your site's actual limits. Do not apply worker
QoS to the CPU controller.

```bash
bindocracy launch-run rfd4_proteina
```

Review account, partitions, GPU request and concurrency before approving. This
prepares on the inherited CPU partition and submits target jobs only after approval.
Repeating this native `launch-run` creates a new execution; use status to inspect an existing one:

```bash
bindocracy status --tool rfd4_proteina
```

Use a new campaign directory rather than modifying a submitted/frozen CPU starter.
Do not upgrade an environment while jobs or frozen plans still depend on it.

## Results

The adapter reads `inference_metrics/per_example_metrics.csv` and the associated
`inference_samples/*_generated.cif` files. It extracts binder sequences/chains,
keeps target provenance and native artifacts, and reports incomplete/missing
output rather than manufacturing success. Native inline oracle metrics are
disabled: a generated design is **not** evidence of binding, and this generator's
`n_passed` is null. Import an evaluator with `launch-add`, then use
`score-run rNNNN --scorer CONFIG` to freeze and score that run's exact candidates.
The scoring execution records its source run and stores results in the same
campaign database; see the [scoring example](../install-slurm.md#6-score-a-completed-design-run).

CPU regression tests exercise frozen planning, launcher arguments, real saved
CSV/CIF collection and database ingestion. They do not execute the model or
validate a particular image, checkpoint or GPU.
