# Install Bindocracy on Slurm

For the simplified tools → campaign → run → results interface on
`feature/library-first-api`, start with the [library-first walkthrough](library-quickstart.md).
The native single-stage launch and frozen-plan interfaces below remain available
for advanced use; they are not prerequisites for authored runs.

Bindocracy 0.2.0a26 requires Python 3.12+, Slurm and Singularity. The wheel includes
plugins, generator and scoring drivers, default configuration profiles and the
execution backend. Containers, external weights and legacy binary runtime
overlays are separate assets; users do not need a source checkout to find our scripts.
Built-in scorer presets need no source checkout or host Torch installation.
This alpha is distributed as a wheel, not yet on PyPI.

## 1. Install or upgrade

`RELEASE` is the directory containing the wheel and tested `constraints.txt`.
It is only a convenience for installation, not a runtime environment variable.
Each user-facing update gets a new version and a new `slurm-VERSION` directory
containing its wheel and tested constraints. Previous release artifacts are never
overwritten. Upgrade instructions name that exact release; installing a mutable
source checkout is a development workflow, not a release upgrade.

Choose one installer:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -c "$RELEASE/constraints.txt" \
  "$RELEASE/bindocracy-0.2.0a26-py3-none-any.whl"
source .venv/bin/activate
```

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -c "$RELEASE/constraints.txt" \
  "$RELEASE/bindocracy-0.2.0a26-py3-none-any.whl"
source .venv/bin/activate
```

To upgrade an existing environment, omit its creation and repeat its install
command. Do not upgrade while jobs or frozen plans depend on that environment.
Both the environment and campaign directories must be visible from compute nodes.
Activate the environment in later shells; no `BINDOCRACY_*` exports are needed.

```bash
bindocracy check-install
```

This checks the installed package, required executables and any discovered project
assets. It does not submit jobs or claim GPU/model qualification. Installation
and campaign directories must be on a filesystem visible to compute nodes.

## 2. Set up project paths and tools once

```bash
bindocracy setup --account YOUR_ACCOUNT \
  --gpu-partition YOUR_GPU_PARTITION --cpu-partition YOUR_CPU_PARTITION
```

Without those flags, a terminal asks for missing account and partition choices.
It then displays a compact Rich table with **one entry per tool**, grouped by
category. Select a tool to see its description, upstream links, CPU RAM, GPU VRAM,
storage requirements (including explicit unknowns), installation methods and
registration health. Choose **existing** to link assets or **install** to acquire
them. Setup asks for missing asset paths and provenance instead of requiring
manual YAML repairs. Every model-backed tool has a source-build option; the
function runner and optimizer are bundled adapters, not separate model installs.
Model weights with restricted access still require the user's authorization.

For an optional full-screen interface, use:

```bash
bindocracy setup --tui
```

The TUI guides you through **Choose tool → Locate/install → Check → Confirm**:

1. Search for a tool and choose **Continue**.
2. Choose **Link existing installation** and enter the `.sif` file, its directory,
   or a previous Bindocracy project's directory. Choose **Check installation**: the required
   files are discovered automatically. Only missing, ambiguous or invalid inputs
   open editable fields, with an explanation beside each field.
3. Alternatively, choose **Install new**, select an installation option and set
   its destination. **Review install** checks local prerequisites without
   downloading or building anything.
4. Review the paths, license and build resources. Choose **Register tool** or
   **Install and register**. Required license/build approvals appear here only.
5. The confirmation names the project where the registration was saved.
   Optionally choose **GPU test**, review its allocation, check approval and
   choose **Run GPU test**. This is a separate opt-in step, never part of setup
   or a CPU build. You can also select an existing tool and choose **GPU test**
   from the tool list later. Choose **Add another tool** or **Done** to finish.

For RFD4, a `.sif` alone is insufficient: linking also needs its checkpoint
directory and actual checkpoint revision. A registered project or managed
installation receipt can supply that provenance automatically; an arbitrary image
filename cannot. Missing inputs appear in the requirements checklist.

### Readiness and the optional GPU test

`tools catalog` and the setup TUI distinguish **available**, **files valid** and
**GPU runtime OK**. Invalid assets, failed/cancelled tests and stale test receipts
are shown separately. Merely linking or building a container never grants GPU
readiness.

```bash
bindocracy tools test freebindcraft           # review only; no submission
bindocracy tools test freebindcraft --approve # explicitly submit one GPU test
bindocracy tools catalog freebindcraft-local # inspect readiness and receipt
```

The test uses the project's GPU account, partition and optional worker QoS:
**1 GPU, 2 CPUs, 8 GiB, 5 minutes**, with a six-minute client timeout including
queueing. It performs synchronized Torch/JAX GPU arithmetic inside the registered
image and checks the result; a visible GPU or successful import is not enough.
There are no downloads, binder generation, model-weight loading or campaign DB
writes. Run it from the login node; the command obtains its own Slurm allocation.
Cancel with Ctrl-C (or **Cancel** in the TUI). No local execution fallback is used.

This qualifies only the tested GPU runtime, not inference, model/weight compatibility,
custom kernels, memory needed for your target or binder quality. A small campaign
run is still needed to validate your scientific workflow. Results and logs live in
`PROJECT/.bindocracy/gpu-tests/TOOL/`. Changing registered settings, input-file
metadata, GPU account/partition/QoS or Bindocracy version makes the result stale;
a failed retest replaces the old success. Browsing checks bounded metadata, not
large-image hashes or recursive weight trees. A pending receipt is not success;
repeat an interrupted test.

### Linking a shared image directory

No recipe YAML is needed: a **recipe** is the shipped installation specification,
not your campaign configuration. Select a tool, choose **Link existing installation**,
and point to the `.sif` file or its directory. A directory may contain many tools;
**Check installation** uses the selected tool's declared filenames.
Bindocracy supplies its bundled drivers and default profiles automatically.
Only external model assets or ambiguous installations require further input.

For example, no driver, filter or advanced-settings paths are needed:

```bash
bindocracy tools link freebindcraft-local --directory /path/to/freebindcraft.sif
```

FreeBindCraft's filter and advanced profiles are copied into each new launch for
editing; changing them does not modify the installed package. Protein Hunter's
MSA mode is also a launch choice (default `single`), not an installation question.
Explicit custom companion paths and existing registered settings remain supported.
When linking a previous wheel installation, references to its bundled companions
are resolved from the current Bindocracy package; the old virtual environment is
not required. Explicit `--asset` overrides and custom files are preserved.

For the legacy shared layout, selecting `images/` or a SIF inside it also checks
declared sibling locations such as `overlays/` and `mosaic_setup/weights`.
Discovery is bounded to these declared locations, not a recursive filesystem search.

| Tool | Required local assets / settings |
| --- | --- |
| BindCraft 2, BoltzGen, Proteina Complexa | Matching `.sif` |
| PXDesign | Matching `.sif` with embedded inference weights; preset is a launch choice |
| FreeBindCraft | Matching `.sif`; driver and default filter/advanced profiles are bundled |
| Genie 3 | `.sif` and three external runtime overlay directories for the legacy image; driver is bundled |
| Mosaic design | `.sif` and external weights; execution wrapper and driver are bundled |
| Protein Hunter | Matching `.sif`; driver is bundled and MSA mode is a launch choice |
| AlphaFold 3 / OpenFold 3 | `.sif`, model directory / checkpoint and work directory |
| RFD4 | `.sif`, checkpoint directory and checkpoint revision |

A recognized filename is **not** proof of runtime compatibility. Unsupported
images are not automatically assigned a plugin. In particular, `rfd.sif` is the
legacy RFdiffusion image, **not RFD4**. A **link existing** option registers assets
you already have; select **Install new** to use that tool's source-build recipe.
Bundled scripts do not make an arbitrary upstream image compatible: its executable
paths, model APIs and runtime libraries must match the selected adapter.
Bundled defaults are starting configurations, not evidence of binder quality.

The interface follows the [btop reference](https://github.com/cola-runner/awesome-tui-design/tree/master/designs/btop):
rounded panels, muted green/olive/purple borders, black backgrounds, light text
and semantic status colors. Wide terminals show tool details beside the list;
narrow terminals stack them. No decorative animations or background model
operations run while browsing.

Advanced settings and technical logs start collapsed. **Esc** goes back or
cancels an active operation; **Ctrl+F** returns to search; **Ctrl+Q** exits
(cancelling first if necessary). The interface works in an 80×24 terminal.
Browsing does not launch a container, load a model or poll Slurm. Approved source
builds run in CPU Slurm allocations, not on the login node unless explicitly
overridden under Advanced settings. File validation is **not** GPU/model
qualification. An interactive terminal is required; scripts and agents should
keep using explicit flags and `--json`.

After initial setup, open either manager from the project directory:

```bash
bindocracy tools          # Rich prompts; add tools or review registrations
bindocracy tools --tui    # optional full-screen tool manager
bindocracy tools list    # compact read-only inventory, no prompts
```

Both managers can be reopened at any time; there is no need to repeat cluster
choices. `tools --project /path/to/project` also works outside the project.

The project defaults to the current directory, images to `./images`, and execution
to one worker/one GPU at a time. The CPU controller inherits the account and
defaults to 1 CPU, 2 GiB and two hours. Worker resources are separate.
Use `--images-dir /shared/assets` for shared storage, or a new directory for your
own installations. Linking does not copy assets. Installation happens only after
selection; source builds and license-gated tools require explicit approval.

For Kempner, use account `kempner_bsabatini_lab`, GPU partition `kempner_h100`
and CPU partition `test`; do not add a GPU-only QoS to the CPU controller.

A complete or partial YAML remains supported:

```bash
bindocracy setup --config setup.yaml --project-dir "$PWD"
```

Relative YAML paths use that file's directory; use literal paths, not shell
variables. Missing cluster choices are prompted in a terminal. `--non-interactive`
and `--json` report missing choices instead. Explicit settings are preserved;
`--max-workers` and `--max-gpus` set campaign admission defaults. Re-running setup
with explicit flags changes only those project defaults; selected tools are
registered without overwriting conflicting existing tool settings.

Saved `bindocracy.yaml` contains:

- `project_dir`: target registrations and campaign registry.
- `images_dir`: shared or local images; no image copy is required.
- `cluster`: default worker account and GPU partition.
- `resources`: default resources **per worker**.
- `site`: CPU controller defaults, maximum concurrent workers and total GPU budget.
  Optional `worker_qos` applies only to workers.
- `tools`: selected generators' and evaluators' installation paths and model defaults.
  Use `tools: {}` to initialize a project before obtaining its first model assets.
- `msa` (optional): existing ColabFold/GPU MMseqs2 container, GPU-prepared database
  directory, alignment cache and search resources. Configure with `msa-setup`;
  these are target-preparation assets, not another binder generator.

Cluster and resource defaults are inherited when creating a campaign. Missing
tool installation settings can be linked afterward; explicit campaign/launch
overrides win. Frozen runs never change. Setup recognizes
`images_dir/TOOL.sif` and `images_dir/TOOL/TOOL.sif`; an explicit
`runtime.container` supports differently named shared images. It validates paths,
SIF headers and plugin-specific requirements such as RFD4 checkpoint staging and
revision. `tools list` separates registered plugins from locally validated assets.
`tools describe TOOL` explains model fields; `config schema project` exports the
project schema.

Setup's validation does not execute model inference or test CUDA. Explicitly
selected installation recipes can download weights and build containers;
Bindocracy submits approved source builds to CPU Slurm resources automatically.
Re-running setup does not change existing campaigns or target registrations.
A successful build is not GPU execution qualification.

Build allocations now default to tool-specific planning recommendations, displayed
before approval in both setup interfaces and in tool details. These are not measured
minima or guaranteed build durations. Advanced TUI fields and CLI `--build-cpus`,
`--build-memory-gb`, `--build-walltime` override individual recommendations.
Custom recipes without a store recommendation retain 8 CPUs, 16 GiB and 2 hours.
Build resources are separate from campaign worker resources, and changing these
recommendations does not invalidate existing acquisition receipts. Build failures
show the worker/log cause, including failures that produced no structured result,
rather than just repeating the Slurm allocation banner.

The same workflow is available without interactive prompts:

```bash
# Link assets from a previous project or a recognized repository/images layout.
bindocracy setup --link rfd4-local --directory /path/to/existing-project \
  --non-interactive

# Fresh installation: download pinned sources/weights and build with Singularity.
bindocracy setup --install rfd4-cu13 --root /path/to/new-installations \
  --allow-build --fakeroot --non-interactive

# Inspect what is registered and whether its paths are still usable.
bindocracy tools catalog
bindocracy check-install
```

Supply the cluster flags above on the first invocation. Repeat `--link` or
`--install` for different tools; choose only one recipe per tool in a project.
For unattended nonstandard assets, `--asset ID=PATH` and `--set FIELD=TEXT` apply
to a single selected recipe. Interactive setup asks instead.
An existing RFD4 repository without installation metadata needs its actual
checkpoint revision, not a guessed commit.

Managed build defaults are 8 CPUs, 16 GiB RAM and two hours, using the saved CPU
controller account/partition, never the GPU worker QoS. Override with
`--build-cpus`, `--build-memory-gb`, and `--build-walltime` when required by a tool
or site. Build requests, results and logs live under
`PROJECT/.bindocracy/installations/`. There is no login-node build fallback.

### Source-build coverage

All model-backed tools have a shipped installer. A recipe defines a supported
installation path; it is **not** evidence that a build or inference has passed on
your hardware. `tools catalog RECIPE --definition` shows the exact source,
container definition, assets, licenses and required inputs.

| Tool | Fresh-install recipe | Additional requirements |
| --- | --- | --- |
| RFD4-Proteina | `rfd4-cu13` | CUDA 13-compatible runtime driver; public image download also available as `rfd4-cu13-runtime` |
| BindCraft 2 | `bindcraft2-cu13` | CUDA 13-compatible driver; hosting-restricted source license approval |
| BoltzGen | `boltzgen-source` | Downloads embedded public model assets during the build |
| FreeBindCraft | `freebindcraft-cu12` | Public AF2 parameters; no PyRosetta credentials |
| Genie 3 | `genie3-cu12` | Self-contained JAX CUDA runtime; no external overlays for this image |
| Mosaic design | `mosaic-boltz2` | Boltz2/ProteinMPNN design backend; not every upstream Mosaic backend |
| Protein Hunter | `protein_hunter-source` | Boltz/Chai design runtime; optional AF3/PyRosetta validation is excluded |
| Proteina Complexa | `proteina_complexa-source` | NVIDIA and third-party model terms approval |
| PXDesign | `pxdesign-source` | Public embedded inference weights |
| Structure scorer | `scorer-mosaic-boltz2` | Boltz2 scoring backend |
| Chai-1 | `chai1-0.6.1-source` | Public assets embedded for offline scoring |
| AlphaFold 3 | `af3-source` | Separately authorized `af3.bin.zst` weights; never embedded or redistributed |
| OpenFold 3 | `of3_upstream-0.4.5` | Public preview2 checkpoint; not OpenBind |

AlphaFold 3 and OpenFold 3 also require a writable `runtime.work_root`.
Setup prompts for it; with the CLI, supply
`--set runtime.work_root=/your/project/.bindocracy/work/TOOL`.
License acceptance does not supply AlphaFold 3 weights or grant access to them.

Builds fetch pinned source revisions and run container import checks. They need
outbound network access, a usable Singularity/Apptainer build configuration and
substantial disk space. CPU RAM, walltime and storage minima are not qualified
unless the catalog explicitly reports evidence. The default two-hour build
allocation may be insufficient for large environments; choose resources in
**Advanced settings** or with the build flags below. Do not substitute a GPU
partition for a CPU build allocation.

For example, inspect and then request a new BoltzGen installation:

```bash
bindocracy tools catalog boltzgen-source --definition
bindocracy tools install boltzgen-source --allow-build --fakeroot \
  --build-cpus 8 --build-memory-gb 64 --build-walltime 12:00:00
bindocracy tools list
bindocracy check-install
```

Those resource values are an initial allocation choice, **not measured minima**.
An installation failure leaves the existing project registration unchanged;
the command reports its build log. Re-run the same command after addressing the
reported prerequisite. A completed installation records its source, assets and
image hashes in a receipt. Linking an existing image remains available and does
not rebuild it.

### Install scoring models and weights

A **scoring preset** describes how to evaluate candidates; it does not install a
model. Install or link the runtime first. BoltzGen generation and Mosaic design
are separate registrations from the `scorer` used for Boltz2 prediction.

From your project directory, open `bindocracy tools --tui` (or `setup --tui`
during initial setup):

1. Select **Structure scorer (Mosaic)** (`scorer`; older wheels call it
   **Structure scorer**), then **Continue**.
2. Choose **Install new**. The shipped option is **Boltz2 scorer — build Mosaic
   runtime** (`scorer-mosaic-boltz2`). No recipe file or separate weight download
   is needed.
3. Set **Install into** to a writable tools directory. In **Advanced settings**,
   select the container builder and fakeroot if required by your cluster, and
   review build CPU, RAM and walltime. Leave **Build on THIS machine** unchecked
   on a login node.
4. Choose **Review install**. Review the CPU Slurm allocation, build source,
   downloads and destination, approve the source build, then choose **Install
   and register**. Builds use the saved CPU controller account/partition, not
   the GPU worker partition.
5. After success, run `bindocracy tools list` and `bindocracy check-install`.
   These check registration and paths, not GPU inference.

The recipe builds the Boltz2-only Mosaic image and downloads the execution
wrapper, `weights/boltz/boltz2_conf.ckpt`, `weights/boltz/ccd.pkl` and the molecular
dictionaries under `weights/boltz/mols`. Downloads have pinned checksums.
Other Mosaic models are **not** installed by this recipe.

Equivalent non-TUI commands for users and agents:

```bash
bindocracy tools catalog scorer-mosaic-boltz2 --definition
bindocracy tools install scorer-mosaic-boltz2 --allow-build --fakeroot
bindocracy tools list
bindocracy check-install
```

`--fakeroot` is site-dependent. The build defaults and overrides described above
apply; the recipe estimates about 40 GB of temporary build space, not a measured
disk minimum. Do not create scoring launch configurations until installation
succeeds.

To reuse an existing scoring installation, choose **Link existing installation**
instead. Supply its directory or a previous Bindocracy project. A `.sif` alone
is insufficient: the selected model's weights and compatible execution wrapper
must also exist. **Check installation** exposes missing or ambiguous paths.
Linking does not download missing weights or establish model compatibility.

```bash
bindocracy tools link scorer-local --directory /path/to/existing-installation \
  --accept-license
```

Accept only after reviewing the image and each model's terms. An empty weights
directory passing a path check is not a usable scoring installation.

| Scoring model or function | Acquisition in the tool store | Preset |
| --- | --- | --- |
| Boltz2 | `scorer-mosaic-boltz2`: build image and download weights | `boltz2-smoke` |
| Chai-1 | `chai1-0.6.1-source`: build image with embedded public weights | `chai1-smoke` |
| OpenFold 3 upstream | `of3_upstream-0.4.5`: build runtime and acquire preview2 checkpoint | `of3-upstream-smoke` |
| AlphaFold 3 | `af3-source`: build runtime; user must supply separately authorized weights | Explicit reviewed config; no smoke preset |
| Boltz1, AF2, ESMFold2 | `weights-install MODEL`: acquire model data; link a compatible Mosaic image separately | `boltz1-smoke`, `af2-smoke`, `esmfold2-smoke` |
| Protenix mini/base, Promera | `weights-install protenix-mini`, `protenix-base`, or `promera`; compatible Mosaic image still required | `protenix-mini-smoke`, `protenix-base-smoke`, `promera-smoke` |
| Sequence properties, hotspot geometry, weighted ranking | Bundled CPU functions; no model weights needed | `sequence`, `epitope`, `weighted-objective` |

#### Add model weights without rebuilding an image

Open `bindocracy tools --tui` and choose **Model weights**. Select the model,
review the download size, runtime requirements and license, choose a writable
weights directory and choose **Download weights**. This downloads data on the
current node; it does not build a container or reserve GPUs. Allow temporary
space for downloads and archive extraction. Cancellation stops the owned process;
retry re-verifies completed assets rather than downloading them again.

The selected model shows **Already downloaded**, **Not downloaded**,
**Incomplete download**, or **Files found** for the chosen directory. This refreshes
when you change models or directories and after a download finishes. Browsing uses
download receipts and quick file checks, not multi-gigabyte checksum scans.
**Verify / register** runs full verification and reuses matching files; it still
requires any applicable license approval. A recorded download is not GPU/runtime
qualification.

The same interface is available to scripts and agents:

```bash
bindocracy weights-list
bindocracy weights-install boltz2 --project /path/to/project --accept-license
bindocracy weights-install af2 --project /path/to/project --accept-license
bindocracy weights-install protenix-base --project /path/to/project --accept-license
```

Supported separate bundles: `boltz1`, `boltz2`, `af2`, `esmfold2`,
`protenix-mini`, `protenix-base`, `promera`, and `of3-upstream`.
Chai-1's source installer already embeds its weights and ESM2; use its normal
**Install new** flow. Sequence/geometry/ranking need no download. AF3 remains
explicitly excluded.

By default, additions use the scorer's registered weights directory, or
`images_dir/weights` before registration. `--directory PATH` selects another
library; `--tool mosaic` associates the same model layout with an existing
Mosaic design registration. Changing an existing registration to a different
directory requires `--replace-registration`; it does **not** copy models from
the previous library or rewrite existing launches. For an unregistered tool,
download first and then link a compatible image, using the reported weights
directory. OpenFold3 records its checkpoint path instead of a Mosaic weights root.

Bundles include auxiliary data, not just one checkpoint: Boltz CCD/molecular
files, all official AF2 parameter variants, Protenix chemical data and converted
Equinox weights, Promera TinyProt CCD/taxonomy, and ESMFold2's separate ESMC-6B
language model. ESMFold2 pins the older unbundled export expected by the supported
Mosaic loader, not an interchangeable latest export. Hugging Face caches contain
regular files and pinned refs, so they remain valid inside read-only container
binds. Scoring runs use offline model loading.

Downloads are SHA-256 checked; archives reject links, traversal and oversized
contents. Existing conflicting files are refused, never overwritten. Receipts
under `.bindocracy-weights` record exact sources. AF2's hash was measured from
the official archive; it is not an independently published upstream checksum.
Protenix/Promera skeleton pickles are trusted upstream model artifacts: the
installer never deserializes them.

**Downloaded is not runtime-qualified.** The bundled Boltz2-only image does not
gain other Python backends by downloading their weights. Link a compatible
Mosaic image for those backends and qualify a small scoring run separately.
No new all-backend GPU qualification is implied by the download command.

Use the upstream OpenFold 3 tool, not Mosaic's retired `of3` backend. The table is
installation coverage, not a claim that all these models have been GPU-qualified
on your cluster. A custom loss also needs the runtime and weights of its chosen
prediction model.

After Boltz2 installation, create the campaign pipeline with
`bindocracy pipeline-init round1 --all-generators --preset boltz2-smoke`.
Review the generated scientific and resource settings before `pipeline-run`.

### Link or install tools

Plugins are shipped Python interfaces; installations supply their images,
weights and wrappers. Discover recipes and inspect their requirements:

```bash
bindocracy tools catalog
bindocracy tools catalog scorer-local
bindocracy tools catalog rfd4-cu13 --definition
bindocracy tools catalog --schema
```

Link an existing installation without copying it:

```bash
bindocracy tools link rfd4-local --directory /path/to/previous-bindocracy-project
bindocracy tools link scorer-local --directory /shared/assets --accept-license
bindocracy tools list
bindocracy tools describe rfd4_proteina
bindocracy check-install
```

A previous project supplies its registered runtime paths. An asset directory uses
the finite `locations` declared in the recipe, or managed installation receipts
at their documented directory depths; no recursive cluster scan occurs.
A differently named `.sif` immediately inside the supplied directory can also be
selected. Multiple images require a choice. Image names and SIF headers alone
cannot prove model identity or compatibility.

**A `.sif` is not always a complete installation.** For example, RFD4 also needs
a checkpoint directory and its actual revision. The manager asks for missing
companions; when a supported download recipe exists, it can supply missing
weights instead. Other tools may need wrappers or their own weight layout.
Existing managed installations retain their receipts so these inputs can be
discovered without being re-entered. The link confirmation shows the selected
paths before anything is registered.

With no `--directory` or `--asset`, linking looks in the current project's
`images_dir`. Ambiguous/missing paths produce an explicit `--asset ID=PATH`
instruction rather than choosing arbitrarily. Relative asset paths use the
working directory. For nonstandard layouts:

```bash
bindocracy tools link rfd4-local \
  --asset image=/shared/rfd4-proteina-cu13.sif --asset weights=/shared/rfd4-weights \
  --set runtime.checkpoint_revision=YOUR_ACTUAL_CHECKPOINT_COMMIT
```

The shared scoring recipe requires the user's license acknowledgement. Its weights
directory must contain the chosen model's weights; directory existence is not
model qualification. Scratch is created in the new project, not inherited from
another user's scratch directory. An explicit `--set runtime.scratch=PATH`
overrides that default. `chai1-0.6.1` also supports directory linking.

For a missing RFD4 checkpoint, download verified public weights and reuse an image:

```bash
bindocracy tools catalog rfd4-weights
bindocracy tools install rfd4-weights --asset image=/path/to/rfd4-proteina-cu13.sif
```

For a missing RFD4 image and checkpoint, download the pinned public runtime
and weights (about 5.8 GB; no container-building permissions needed):

```bash
bindocracy tools catalog rfd4-cu13-runtime
bindocracy tools install rfd4-cu13-runtime
```

This is the shortest public installation route on a compatible Linux x86_64 GPU
cluster. The image and checkpoint have separate immutable revisions and SHA-256
pins. Internet access and enough space in `images_dir` are required.

Alternatively, inspect the pinned source-build recipe. Bindocracy requests the
CPU build allocation, so these commands can be run from a login shell:

```bash
bindocracy tools catalog rfd4-cu13
bindocracy tools install rfd4-cu13 --allow-build --fakeroot
```

CUDA 13 execution needs a compatible host driver. Building requires your site's
Singularity/Apptainer build permissions; an allocation does not grant them. The
source commit and checkpoint hashes are pinned, but upstream build dependencies
are resolved at build time: this is not a bit-reproducible container. A reviewed
custom recipe can be used in the same way: `tools install recipe.yaml`.

For a new public Boltz2 scoring installation, inspect `scorer-mosaic-boltz2`.
Bindocracy also manages its CPU build allocation:

```bash
bindocracy tools catalog scorer-mosaic-boltz2
bindocracy tools install scorer-mosaic-boltz2 --allow-build --fakeroot
```

This builds a Boltz2-only runtime from public, pinned Mosaic, Boltz and Joltz
sources and downloads the Boltz2 confidence checkpoint and molecular dictionaries.
No private repositories or previous cluster image are needed. The recipe declares
its complete container definition; it does not use Mosaic's all-model installer.
Python package versions come from the pinned Mosaic lockfile, with CPU Torch for
checkpoint loading and JAX CUDA 12 for prediction. The Ubuntu base, system packages
and Python build tooling are resolved at build time, so the image is not
bit-reproducible.

Allow about 40 GB of build space plus the installed image and 4.5 GB of
weights/dictionaries. The wrapper is checksum-verified and made executable;
the molecular archive is bounded and refuses links and unsafe paths. This recipe
does not install other Mosaic backends or notebook interfaces. Its code and
weights are MIT-licensed; bundled dependencies retain their own terms. Build-time
imports do not qualify GPU prediction; execution needs a compatible CUDA 12 host
driver and a separate real scoring run.

`tools install` obtains declared assets and registers their validated settings
with the predefined plugin. `--root DIRECTORY` selects installation storage.
`--asset ID=PATH` supplies assets declared as `local`. To link all of a recipe's
assets instead of acquiring them, use `tools link` with a previous project, the
installed content directory, or explicit assets. Grouped weights must retain the
recipe's relative layout under one directory; use a local-directory recipe such
as `scorer-local` for a different layout.
License-gated recipes require the user's explicit `--accept-license`.

Source builds additionally require `--allow-build`. Outside an existing Slurm
allocation, Bindocracy requests a CPU allocation and waits for its result. The
environment and installation storage must be visible on compute nodes. An
explicitly selected non-Slurm build host can use `tools install --allow-build
--local-build`; this is not a local campaign executor.
`--builder singularity|apptainer` selects the builder and `--fakeroot` explicitly
requests its supported unprivileged build mode. Bindocracy does not run `sudo`
or provide a sandbox for hostile build definitions.

Adapters remain bundled in the wheel; setup never copies Python plugin files
into the environment. Both linking and acquisition produce an installation
record that identifies the tool independently of the image filename:

```text
images/tools/
  <tool-id>/
    <installation-id>/
      installation.json
      content/              # downloaded/built assets; linked assets stay in place
```

`installation.json` records the recipe, asset paths, runtime settings, provenance,
adapter version and static validation. Selecting the installation directory, its
tool directory or the library root discovers these records without recursively
scanning shared storage. Multiple matching installations require a choice.
Existing shared images and earlier managed installations remain supported;
linking does not rename, move or copy them. Missing provenance is never invented.
If the default shared library is read-only, linking saves its record in the
project instead; `--root` explicitly selects another writable library.

Replacing a project's registered tool requires explicit approval. In the TUI,
select the replacement option, check the new installation, and review the old
and proposed settings before confirming. For scripts, use
`tools install RECIPE --replace-registration` or
`tools link RECIPE --directory DIRECTORY --replace-registration`.
This changes future project defaults only: old assets and frozen run inputs are
not deleted or rewritten. Existing campaigns retain their captured settings.

PXDesign's `preview` / `extended` preset belongs to launch science, not tool
installation. New PXDesign launches default to `preview`; select `extended` in
the launch config for both AF2-IG and Protenix confidence filters. Existing
explicit presets remain respected.

Presentation metadata is separate from acquisition identities, so updated store
descriptions do not invalidate previously installed assets.

The catalog distinguishes existing-asset linking, verified downloads and source
builds. It does not promise a public prebuilt image or an automatic installer for
every registered model. In particular, `scorer-local` links an existing scoring
installation; its model weights and wrapper must already be available.
Never substitute guessed URLs or hashes.

### Recipe contract for users and agents

`tools catalog --schema` is the authoritative versioned JSON Schema. A recipe has
`schema_version: 1`, an `id`, `version`, registered `tool`, description, license,
assets, bindings and optional runtime settings.

| Asset type | Required acquisition information |
|---|---|
| `local` | Asset ID and kind (`sif`, `file`, or `directory`); explicit `--asset` or optional relative `locations` for directory discovery |
| `download` | ID, kind, relative destination `path`, HTTPS `url`, SHA-256; optional `executable: true` for a trusted wrapper |
| `archive` | ID, directory destination `path`, HTTPS tar `url`, SHA-256, required `strip_prefix`, `max_files`, and `max_bytes` |
| `build` | ID, SIF destination `path`, HTTPS `repository`, full commit `revision`, relative `definition`; optional inline `definition_contents` and `build_files` supply packaged build inputs without overwriting source files |

`build_files` maps relative checkout destinations to resources bundled in the
Bindocracy package. Build receipts include their content hashes. Existing paths,
symlink parents, traversal and `.git` destinations are rejected; recipes cannot
copy arbitrary host files into a build.

For archives, `max_files` bounds both tar members and materialized files/directories,
including implicit parent directories. `max_bytes` bounds regular-file content
bytes. Links, special files and path traversal are rejected.

`bindings` maps plugin runtime path fields to asset IDs. A directory binding
(`{directory: relative-directory}`) groups downloaded weight files.
`settings` supplies runtime text fields, not scientific protocol overrides.
Recipes cannot replace plugin code, install an unknown plugin or silently modify
a user's model configuration. Unknown fields and unsafe paths are rejected.
Repeat installation reuses matching recorded assets. Conflicting project settings
require explicit `--replace-registration`; conflicting installation contents are
never silently overwritten.

Agents must review build definitions and license terms, verify actual upstream
URLs/revisions/checksums, and report whether testing was static or a real model
execution. See [Adding a tool](adding-a-tool.md) for plugin and parser requirements.
The existing `assets fetch` remains a low-level explicit image import; it does not
register the full installation or obtain undeclared dependencies.

## 3. Register a target

```bash
bindocracy target-add gfp --directory /shared/targets/gfp \
  --structure gfp.cif --fasta gfp.fasta --chain A --hotspots A67
```

Paths and residue 67 above are examples; use your actual files and justified
**author-numbered** hotspots. Files may remain in a shared target directory.
Registration discovers files when unambiguous, asks otherwise, and can derive
FASTA from the selected structure. `--hotspots ''` explicitly selects none.
`--structure` selects only the representations you name. For a campaign mixing
CIF-based tools (such as RFD4) and PDB-based tools (such as FreeBindCraft), repeat
it: `--structure gfp.cif --structure gfp.pdb`. Both selected structures are
validated against the target sequence, chain and author-numbered hotspots.
Original structures are never converted or overwritten implicitly.
The manifest is `targets/gfp.yaml`; original input paths must remain accessible.
An existing target registration is never silently overwritten.

### Optional: generate or reuse the target MSA

Configure once per project, using existing cluster assets. Run
`bindocracy setup --tui` (or `bindocracy tools --tui` in an existing project),
choose **MSA setup**, and enter the container image, GPU-prepared database
directory and existing alignment cache directory. **Search resources and database
options** contains CPU/RAM/time, database prefixes, runtime and environmental-search
settings. Account and GPU partition are inherited from your project.

Choose **Check and save** to validate and persist the settings. Missing or
incomplete assets are explained in the form; nothing is downloaded or submitted.
Reopening the page loads your saved settings. **Back** leaves unsaved edits behind.
Then run `target-msa` for a registered target as shown below.

The equivalent non-TUI setup is:

```bash
bindocracy msa-setup --container /shared/images/msa.sif \
  --database /shared/mmseq2_db --cache /shared/msa-cache
bindocracy target-msa gfp --dry-run
bindocracy target-msa gfp
```

All three paths are required on first setup. The database and cache directories
must already exist; new searches need writable cache space. Bindocracy never
downloads or modifies the sequence databases and never calls a public MSA server.
The container must provide GPU-capable `colabfold_search`; database components
must include the GPU-ready UniRef and, by default, environmental databases,
including their sequence, header and cluster-alignment components.
`check-install` validates these linked files without claiming GPU qualification.

`msa-setup --cpus 8 --memory-gb 64 --walltime 08:00:00` saves search resources.
Searches use **one GPU**, the project's worker account/partition, and the requested
CPU, memory and time limits. `target-msa` also accepts one-off resource,
`--account` and `--partition` overrides. It waits for an uncached Slurm search;
keep that terminal alive until it completes. An interrupted client is not a
durable/resumable workflow controller: inspect its Slurm job before retrying.

The validated A3M is registered in `targets/gfp.yaml`; **new** campaigns inherit
it. Existing campaigns and frozen runs are not rewritten. No prediction,
generation or scoring runs are started by this command. An existing campaign
can explicitly use the resulting path as `target.msa` in its editable config;
the scorer's `model.use_target_msa` controls whether it consumes the alignment.

A matching output or completed shared-cache entry is reused without a new job.
Cache identity includes the normalized target sequence, search settings and
container/database paths, sizes and modification times. It is not a full
database content hash; administrators should treat those assets as versioned
and immutable. The cache is namespaced under `bindocracy-msa-v1/`; existing
unrelated cache files are left alone. Query-only results are reported as such,
not as evidence that informative homologs were found. A changed or incompatible
existing alignment is refused; use `--output NEW_PATH` rather than overwrite it.

The same settings can be supplied through `bindocracy setup --config setup.yaml`:

```yaml
msa:
  container: /shared/images/msa.sif
  database: /shared/mmseq2_db
  cache: /shared/msa-cache
  runtime: auto
  uniref_db: uniref30_2302_db
  environment_db: colabfold_envdb_202108_db
  use_env: true
  resources:
    gpus: 1
    cpus: 8
    memory_gb: 64
    walltime: "08:00:00"
```

Relative paths resolve from that YAML file. MSA setup links pre-existing assets
through the TUI or CLI/YAML; it is not a database or container installer.
Search logs, input FASTA, command and resource provenance remain
beside each completed cache alignment; failed attempts retain their diagnostics.
Publication requires Slurm accounting to confirm `COMPLETED` with exit `0:0`;
a zero `sbatch --wait` exit alone is insufficient. Interrupted or timed-out
search intermediates are never accepted as final alignments.

## 4. Create one target-scoped campaign

```bash
bindocracy new-campaign gfp-a67 --target gfp --hotspots A67 \
  --tools rfd4_proteina --binder-length 80
cd gfp-a67
```

Select multiple configured generators with `--tools rfd4_proteina,boltzgen`, or
start without tools and add configurations later. Generator templates cover
Mosaic, BoltzGen, BindCraft2, FreeBindCraft, Genie3, PXDesign, Protein Hunter,
Proteina-Complexa and RFD4-Proteina. Each retains its model-specific input rules.

```text
gfp-a67/
  campaign.yaml                   # one target and inherited campaign defaults
  launches/
    rfd4_proteina/config.yaml      # one editable tool configuration and its resources
  runs/                           # created when a run is prepared
    r0001/
      manifest.json               # campaign/target/tool/config/run identity
      inputs/                     # authoring snapshots and generated native inputs
      plan/plan.json              # frozen, approved execution plan
      results/r0001/              # task outputs, logs, collection and ingestion records
  campaign.duckdb                  # created by result ingestion
```

Edit `campaign.yaml` for the campaign target/epitope and concurrency limits. Edit
`launches/rfd4_proteina/config.yaml` for binder length, sampling, model settings and
that launch's worker account/partition/GPU/CPU/memory/time. No duplicate native
hotspot file needs editing. Native inputs are regenerated when checking/planning.
For example, integer `67` or string `A67` is normalized using the selected chain.

The campaign's target identity and source-file contents are fixed after its first
run. Each launch can override hotspots for a different patch on that same target.
Tool settings and worker resources remain editable for later runs; previous
snapshots/results are never overwritten. Scorers use the source run's frozen
hotspots, not whatever is currently in a generator's YAML.

Add another configuration for the same target:

```bash
bindocracy launch-add patch-68 --tool rfd4_proteina --binder-length 100 \
  --hotspots A68 --gpus 1 --cpus 8 --memory-gb 64 --walltime 01:00:00
```

Campaign creation also accepts partial YAML overrides with `--config` and `--site`.
Resource precedence remains project defaults → project tool settings → campaign
defaults → campaign tool settings → explicit CLI options. Worker `--account` and
`--partition` never replace the inherited CPU controller settings.

## 5. Check, launch and inspect

```bash
bindocracy launch-check rfd4_proteina
bindocracy launch-run rfd4_proteina
# Or launch every generation configuration under shared campaign limits:
bindocracy generate-all
bindocracy status
bindocracy status --tool rfd4_proteina --config rfd4_proteina
```

`launch-check` validates generated native inputs and resource requests without
submitting. It does not certify scheduler access or model execution.
`launch-run NAME` uses the inherited CPU controller partition for a small planning
allocation, then displays the workload and asks before submitting target jobs.
Within an existing allocation it prepares locally. No SHA copying is needed.
This is the advanced single-stage interface, not the authored `run NAME` workflow.

Each invocation prepares a **new** run, even for the same configuration. Declining
submission leaves that run `WAITING`: prepared, **not queued in Slurm**. Status
rather than repeating `launch-run` is the way to inspect an existing execution.
Campaign-wide concurrency/GPU admission refuses another submission while capacity
is occupied or uncertain. Prepared standalone runs are not automatically queued
for later. `generate-all` creates a persistent generation
pipeline: independent generator configurations can run together, including every
job requested by their `settings.sampling.jobs`. When capacity is occupied,
the batch waits and admits the remaining configurations automatically. It survives
closing the terminal. Controllers are CPU orchestration jobs, not generation jobs.

Set `site.max_workers` and `site.max_total_gpus` in `campaign.yaml` to the aggregate
budget. Each launch still owns its job count and per-job resources. The pipeline
freezes a fair worker share for each simultaneously eligible stage; a one-GPU
ceiling intentionally serializes one-GPU generators, even if many jobs were
requested. `pipeline.yaml` also exposes `concurrency`, the maximum number of active
stages; newly authored pipelines inherit the campaign worker limit. Existing
pipelines with `concurrency: 1` remain serial until you author and approve a new
revision. No scheduler availability or GPU allocation is guaranteed by a plan.

For automation, use `generate-all --name round1 --plan-only`, then
`pipeline-run round1 --approve DIGEST`. Generation-only batches exclude scorer
configurations and do not make autonomous scientific choices.

Status groups target/campaign and shows tool, configuration, run, stage, actual
Slurm IDs, state, GPUs, elapsed time and available pending/failure reasons.
Controller Slurm names are structured and bounded. Worker Slurm names retain the
executor's workflow UUID: Snakemake needs it to recognize completion and submit
the next task. Readable worker labels and complete launch identity live in the
journal and `bindocracy status`, not in the worker's Slurm name. Missing
scheduler evidence is `UNKNOWN`, never assumed complete. `NO_COLOR` disables
terminal color; redirected output is plain text; `--json` is for programs.
Project-directory status lists registered campaigns without recursively scanning
large shared filesystems.

### Agent/noninteractive interface

```bash
bindocracy --json launch-plan rfd4_proteina --on-compute
bindocracy launch-submit r0001 --approve 'sha256:EXACT_RETURNED_PLAN_DIGEST'
bindocracy --json status --config rfd4_proteina
```

Use the returned run ID and **plan** digest, not a design-set digest.
`--on-compute` uses saved CPU controller settings; omit it to prepare on the current
host. This is useful when DuckDB/filesystem locks are unsuitable on login nodes.
Repeated `launch-submit` for the same prepared run does not duplicate submission.
For cancellation, use `campaign cancel runs/rNNNN/plan/plan.json`; review its help
and approval requirement. After a terminal failure/cancellation, prepare another
run rather than overwriting results. Campaign admission limits apply to these
launch commands; advanced direct backend submissions do not enforce cross-run
admission. Autonomous experiment selection is not implemented here.

## 6. Add, edit and run a scorer

Create a named reusable scorer in the project, without writing a model YAML by
hand or launching anything:

```bash
bindocracy add scorer boltz2 --preset boltz2-smoke
```

The command prints the editable `scorers/boltz2/config.yaml` path. The hyphenated
alias is `bindocracy scorer-add`. The preset exposes the model, sampling,
recycling, MSA policy, readers, sharding and worker resources; these remain normal
editable settings. The smoke protocol explicitly disables target MSA and saves
predicted structures. It is a small integration test, not a validated binding
criterion or a production scoring recommendation.

Configure the required scorer assets through project setup or `tools link`
before planning. Structural scoring drivers ship in the wheel; no source checkout
or manual `driver.script` path is required for a built-in preset.

From a campaign with a completed design run:

```bash
bindocracy score-run r0002 --scorer boltz2 --author-only
# Edit launches/boltz2/config.yaml for this campaign.
bindocracy score-run r0002 --scorer boltz2
bindocracy status
```

The first command copies the project scorer into the campaign without planning
or submission. Existing campaign launch configurations are never overwritten.
Without `--author-only`, an absent campaign scorer is materialized before normal
planning and approval. Later edits to a project preset do not silently replace
the campaign's copy. Use a new scorer name to compare protocols.

For CPU-only sequence properties, with no container or weights:

```bash
bindocracy add scorer sequence --preset sequence
bindocracy score-run r0002 --scorer sequence
```

CPU defaults use the saved CPU controller account/partition for these worker
jobs. Sequence properties are not evidence of binding. Other named presets cover
supported Mosaic scoring models, Chai-1 and upstream OpenFold3; inspect
`bindocracy add scorer --help`. AF3 still requires an explicit reviewed config,
not a built-in smoke preset. Import an existing protocol with
`bindocracy add scorer NAME --config model.yaml` or the existing campaign-local
`launch-add NAME --tool TOOL --config model.yaml`.

Scoring requires the source run's completed collection and ingestion, freezes
its exact candidates and records a separate immutable execution linked by
`parent_run_id`. Scores enter the same campaign database with source provenance.
`score-run ... --plan-only` freezes without submission. For agents, after authoring
use `launch-plan NAME --source-run r0002 --on-compute`, then approve its returned
run ID and digest through `launch-submit`.

## 7. An editable prediction → geometry → ranking pipeline

First register the `scorer` runtime and its model weights through setup/tools.
Sequence properties need no model; complex/monomer predictions use the
Mosaic-backed scorer container. They are different measurements, not alternative
names for the same score.

Initialize the standard smoke pipeline directly inside the campaign:

```bash
bindocracy pipeline-init review --source-run r0002 --preset esmfold2-smoke
bindocracy pipeline-run review
```

This creates editable prediction, geometry and ranking launch configurations and
automatically wires structures and score inputs in
`pipelines/review/pipeline.yaml`. No separate preset creation, UUID copying or
manual dependency YAML is needed. Geometry is omitted when the source has no
hotspots; ranking then uses confidence only. Each stage retains its own worker
resources and scientific settings. To generate candidates first, replace
`--source-run r0002` with one or more `--design NAME` options, or use
`--all-generators`:

```bash
# Any registered generator launches, not a hard-coded pair of tools:
bindocracy pipeline-init round1 --all-generators --preset boltz2-smoke
# Or choose an explicit subset and existing editable scorers:
bindocracy pipeline-init round2 --design site-a --design site-b \
  --scorer folded --scorer sequence
bindocracy pipeline-run round2
```

Independent generators run within the campaign budget. **Every selected generator
must finish successfully and commit ingestion before any scorer starts.** Scorers
then evaluate the exact union of those database candidates, not older campaign
results or designs arriving from another round. Independent scorers run together;
geometry and ranking wait for their actual structure/metric producers.

Launches with different hotspot contexts get separate scoring branches while
sharing the all-generation barrier. Their edited scorer launch configurations
remain reusable; stage names include `-context1`, `-context2`, etc. Each branch
keeps its own source context and candidate membership. Do not manually combine
different hotspot contexts into a single `sources` list.

Existing named project scorers remain supported:

```bash
bindocracy pipeline-init review --source-run r0002 \
  --scorer folded --scorer geometry --scorer ranking
```

Dependencies are inferred from protocols and metrics, not those example names.
Ambiguous custom inputs are never guessed: the error supplies a concrete
`pipeline-repair` command. `pipeline-repair review` can wire an older, unfrozen
standard pipeline while preserving edited settings. Frozen pipelines cannot be
rewired; use a new pipeline name. Each scorer still evaluates the original
candidates, with exact producer run UUIDs bound by the controller.

Set `controller.account` and `controller.partition` to your CPU allocation.
Increase `controller.walltime` and `deadline_seconds` for the whole pipeline:
the deadline must be shorter than controller walltime and includes queue wait.
Each stage also has a deadline. This controller profile also applies to each
stage's scheduler controller; worker resources remain in the launch configs.
New setup defaults provide a two-hour CPU controller; older project files may
still contain a five-minute limit and need an explicit longer pipeline controller
walltime. A deadline prevents further submissions; already submitted jobs are
not automatically cancelled and retain their approved worker walltimes.

The smoke prediction preset is deliberately small. Edit
the generated prediction config for sample count, recycling, diffusion steps,
MSA usage and resources before submitting. Complex and monomer readers perform
separate inference. For custom Mosaic losses, author a scorer with
`add scorer NAME --preset MODEL-smoke --custom-loss`; its editable `objective.py`
reuses the predicted complex and emits scalar measurements. It does not optimize
sequences or compute gradients.

Smoke ranking combines negative confidence, negative hotspot coverage and
`0.01 * epitope_offset` when hotspots exist, lower being better. These illustrative,
unit-dependent weights are not a validated binding criterion. Epitope offset is
mean hotspot-to-binder heavy-atom distance.
Geometry uses complex replicate 0; if no usable PAE sidecar/contact exists,
iPDAE stays unmeasured rather than becoming zero. Different models, conditions
and replicates are never silently pooled.

```bash
bindocracy pipeline-run review                 # readable plan and one approval
bindocracy pipeline-status review
bindocracy pipeline-results review --stage review-ranking \
  --metric weighted_objective_objective_loss --output ranked.csv
```

Use the exact stage identifier printed by `pipeline-status`, such as
`review-ranking`, rather than the shorthand `ranking`.

The persistent CPU controller survives closing the terminal. Dependencies release
only after their producers finish, outputs are collected, and database ingestion
succeeds. Failed, partial, empty or uncertain generation never silently releases
scoring. Successful sibling results remain in the database; already submitted
siblings retain their approved walltimes. To reconnect a stopped controller, use
`pipeline-run review --resume`; this neither reruns failed scientific jobs nor
extends the approved deadline. Reconnecting an active or uncertain submission
does not submit duplicate work.

For scripts or an agent, use `pipeline-plan review`, read its `digest`, then
`pipeline-run review --approve EXACT_DIGEST`. `--json` exposes structured
output; status/results accept `--digest` to inspect an older revision. Changes
to approved inputs/configs/scripts require a new plan. Custom Python callbacks
are trusted code, not a sandbox. No autonomous experiment selection is enabled.

Scientific metrics, poses, sidecars, input provenance and candidate IDs remain
in the campaign database/run archives. The CSV is an export, not a replacement
database. DIO3-style evaluation is now expressible as editable stages; reproducing
a historical result still requires its exact target, model protocol, custom
terms, weights and runtime.

### Browse committed results without SQL

```bash
bindocracy results
bindocracy results --source-run r0001
bindocracy results --design ID_PREFIX
bindocracy --json results --limit 100
```

The overview lists producing/evaluating runs, tools/configurations, frozen hotspots,
registered structural files and measurement coverage. Candidate rows are bounded
(default 20); a unique design ID prefix opens its sequence, parent lineage, local
file availability and individual measurements. The database remains read-only.

Coverage never combines evaluator runs, models or replicates. Missing rows are
counted only against that evaluator's frozen candidate selection. Without the
selection, coverage is reported as unknown rather than assuming every campaign
design was requested. The metric table describes recorded metric names and
replicates; it does not infer entirely absent protocol outputs or certify binding.
Use `pipeline-results` for ranking one explicitly selected metric/replicate.

### Review a shortlist and score only those candidates

```bash
# Choose an evaluator/metric from results; names below are examples.
bindocracy results --source-run r0001 --evaluator r0002 --metric iptm \
  --replicate 0 --min-score 0.7 --order score-desc
# --limit and --offset page the display; they never limit a reviewed selection.
bindocracy results --source-run r0001 --limit 20 --offset 20

# ALL matches are reviewed; the terminal asks before freezing.
bindocracy results-select shortlist --source-run r0001 \
  --evaluator r0002 --metric iptm --replicate 0 --min-score 0.7 \
  --sequences-only --order score-desc
bindocracy selection-show shortlist
bindocracy score-run --selection shortlist --scorer geometry --plan-only
```

Repeat `--source-run`, `--tool`, or `--design` to select several origins or an
explicit shortlist; each repeated `--hotspot A67` must be present in the source's
recorded hotspots. `--min-length`/`--max-length` filter sequence length. Scores are
always scoped to one exact evaluator and replicate. Thresholds are inclusive;
missing, failed, absent and nonfinite measurements never pass. Score ordering
does not imply a threshold, and neither scores nor selections validate binding.

`results-select --review-only` saves without prompting. Noninteractive commands
(including `--json`) **never freeze implicitly**. Inspect with `selection-show`,
then `selection-freeze NAME --approve REVIEW_DIGEST`; a terminal instead shows
the review and asks for confirmation, without requiring a digest to be copied.
This is the **review approval digest**, not a campaign-plan or DesignSet digest.

Selections live under `selections/NAME/`: immutable `review.json` evidence and,
once approved, a `frozen/` DesignSet manifest, FASTA and integrity receipt.
Changed selected evidence before approval requires a new review name.
New candidates cannot expand existing membership. Subsequent score updates do
not reinterpret a frozen selection, but altered sequences, source provenance or
damaged selection files prevent reuse. Empty/backbone-only selections cannot be
frozen; `--sequences-only` explicitly excludes backbone-only candidates.

A reviewed subset can come from ingested partial/failed runs; warnings make this
different from approving a complete generation batch. Scorers inherit the
producing target/hotspots, not today's edited campaign settings. Mixed target or
hotspot contexts must be reviewed/scored separately. `score-run --selection`
uses the normal editable scorer, resource settings and plan/approval path;
`--plan-only` never submits jobs. Full-run and pipeline scoring remain available.
Inspection is a CLI workflow; the setup TUI still manages installations.

`status` and `pipeline-status` distinguish requested tasks from Slurm jobs, queued
and active workers from CPU controllers, and successful task outputs from pending
collection/ingestion. Scorers waiting on generation name their uncommitted
dependencies. `results` shows only committed database data; it never advances
execution or silently ingests outputs.

## 8. Update the database and safely remove execution caches

```bash
bindocracy db-update
bindocracy status
bindocracy clean                 # preview only
bindocracy clean --apply --yes   # explicitly approve the previewed cleanup scope
```

`db-update` uses the existing model parsers and database lock; repeating it does
not duplicate candidates or scores. Exact source-run provenance is retained.
Incomplete or active executions are not presented as successful completed data;
the report explains skipped/failed runs.

`clean` is deliberately conservative. It removes only completed executions'
disposable Snakemake I/O cache, not generated structures, scores, logs, inputs,
database files, provenance or model weights. Active/unknown scheduler state,
symlinks and paths outside the expected run layout are refused. It is not a
general-purpose disk purge. Both commands accept an explicit campaign directory.
Use `--json` for agents; inspect `check-install --probe-site` when diagnosing
scheduler configuration without submitting a job.

## Existing flat campaigns and CPU smoke tests

Existing `index.yaml`/`site.yaml` workflows remain accessible through advanced
`campaign plan`, `campaign submit`, `campaign status` and `campaign run` commands.
They are not silently rewritten into the new layout. Preserve an old campaign;
create a new target-scoped one and transfer intentional tool settings explicitly.
The zero-GPU scheduler starter uses this advanced workflow:

```bash
bindocracy experiment init cpu-smoke --account YOUR_ACCOUNT --partition YOUR_CPU_PARTITION
cd cpu-smoke
bindocracy campaign run
bindocracy experiment verify .
```

This tests scheduler execution/collection, not GPU inference. For the tested
Kempner configuration, the CPU account is `kempner_bsabatini_lab`, partition `test`;
GPU workers use their own permitted partition/QoS. Do not apply GPU-only settings
to the CPU controller.
