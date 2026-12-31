# Adding a tool: human and agent guide

First distinguish an **installation** from a **plugin**. A supported tool with
missing containers or weights needs installation, not new Python plugin code.
A genuinely new model interface needs the typed config, launcher and output
adapter described below. Evaluation plugins use the same execution and ingestion
contracts; optimization has its own guide.

Target MSA preparation is not a binder-output plugin. Use `msa-setup` to link an
existing GPU ColabFold container, prepared database and cache, then
`target-msa TARGET` to generate/reuse and register an A3M. Agents use the same
commands (`--json` for structured results); no external sbatch script, model
rerun or sequence-database download is required. See the
[MSA setup instructions](install-slurm.md#optional-generate-or-reuse-the-target-msa).

A generation plugin implementation is **one package and one registration**.
Keep model-specific behavior inside that package. If the common contract cannot
represent the tool, extend the contract deliberately rather than introducing a
special-case CLI execution path. Add an onboarding template and installation
recipe so a user does not need your source checkout or cluster paths.

```text
src/bindocracy/tools/<tool>/
├── __init__.py     exports the plugin
├── config.py       what its YAML is allowed to say
├── preflight.py    what must be true before a GPU is touched
├── launch.py       the command for one task
├── adapter.py      its output → normalized records
└── plugin.py       the five methods that tie those together
```

Then one line in `src/bindocracy/tools/__init__.py`:

```python
register(YourPlugin)
```

A tool outside this repository registers itself the same way, by being named in
`BINDOCRACY_PLUGINS`. `tests/toytool/` is a complete worked example of exactly
that, and `tests/test_third_tool.py` drives it through the real workflow.

---

## Optional onboarding template

A binder generator can also supply `template.py` in its own plugin package and
set `authoring = template` on its `ToolPlugin` subclass. Modules implement the
`GeneratorTemplate` protocol in `bindocracy.onboarding.templates`:

- `runtime_fields`: `RuntimeField(path, kind, required=True)` entries describing
  installation inputs (`file`, `directory`, or `text`). List required drivers,
  weights and provenance, not generated outputs or node-local scratch directories
  as host-existing assets.
- `render(target, settings, directory, resources, binder_length)`: returns the
  model defaults, a mapping of relative supplementary filenames to contents, and
  warnings. Contents may be text, bytes, or JSON/YAML data. `resources` is the
  already-resolved effective request; do not reapply lower-priority settings.
  `directory` is the generator's input directory inside the future campaign.

The dispatcher validates the resulting typed config. The campaign writer creates
all files and runs the plugin's normal preflight without launching anything.
Templates must use the selected target and explicit binder length, preserve
scientific overrides, and reject unsupported numbering or missing assets. Never
invent hotspots, download models or execute containers during authoring.

`setup`, `tools list`, and `new-campaign` discover this optional hook through the
registry; no CLI special cases or second generator catalog are needed. Evaluators
and utilities keep `authoring = None`. See `tools/rfd4_proteina/template.py` and
`tests/test_generator_templates.py` for native-spec and preflight examples.

---

## Agent rules for installations and recipes

1. Discover the registered plugin and its typed configuration before writing
   code. An installation recipe cannot register a new Python plugin.
2. Inspect the installation catalog first. `tools catalog` and `tools list`
   show one entry per tool; `tools catalog RECIPE` shows descriptions, upstream
   URLs, resource requirements and local path validation. Use
   `tools catalog RECIPE --definition` to review exact acquisition inputs.
   A link-only entry is not a public image download. Never invent a download URL,
   digest, upstream commit or license entitlement to make a tool appear installable.
3. Prefer a trusted prebuilt image. Pin downloads by SHA-256 and source builds
   by full commit ID. Declare separately downloaded weights and required host
   wrappers; do not rely on a developer's home directory or a cluster mount.
4. A build definition executes code. Review the recipe and its upstream
   instructions, obtain explicit approval, and build without privilege escalation.
   License acceptance must come from the user, not an agent's assumption.
5. Keep code, weights and immutable installation receipts separate from writable
   scratch and campaign results. Never modify a shared installation in place.
6. Preserve existing project defaults and user-authored launches. Installation is
   not permission to replace scientific protocols, resubmit jobs or upgrade an
   environment used by active runs.
7. Report three different facts separately: the plugin is registered, declared
   assets pass static validation, and a real model execution was qualified.
   A valid SIF header is not evidence of the expected model or CUDA compatibility.
8. For unattended use, use JSON output and explicit approval options. Refuse
   missing required inputs instead of guessing paths or answering prompts for
   the user.

`setup --link RECIPE --directory PATH` and `setup --install RECIPE` are the primary
onboarding paths. In a terminal, plain `setup` offers the Rich store and asks for
missing inputs. `tools` reopens that manager; `setup --tui` and `tools --tui`
are optional human-facing interfaces backed by the same recipes. Agents should
use explicit selections and `--non-interactive`, not automate the TUI.
A directory containing an image may still be missing weights, wrappers or revision
metadata. Never treat successful image discovery as complete installation or GPU
qualification. Missing inputs must be collected or acquired through a supported
recipe before registration.
Approved source builds acquire CPU Slurm resources automatically; do not ask the
user to write an `srun` command or run a build on a login node. A failed allocation
or build is a failure, never permission to use an unapproved fallback.

Add presentation metadata to `src/bindocracy/provisioning/catalog.yaml` alongside
each new recipe. Separate CPU RAM, GPU VRAM and storage, and label measured
profiles as profiles, not minimums. Leave unknown requirements explicitly unknown.
Presentation changes must not change acquisition recipe fingerprints. Adapters
stay in the installed wheel; do not copy plugin Python files into an environment.

For the user workflow, prefer `tools init`, `tools link`/`tools install`,
`target-add`/`create-target`, `new-campaign`, `new-run`, `run` and `score`.
The advanced native `generate-all` command runs independent generation configurations in
parallel within the campaign resource ceilings; it is not an autonomous research
loop. `pipeline-init --preset MODEL-smoke` creates and
wires standard scoring stages. Do not make the user write producer UUIDs or
hand-wire an unambiguous standard pipeline. Preserve each source run's frozen
hotspots when scoring; do not reuse a subsequently edited generator's target.

Recipe `local` assets may declare finite relative `locations` for
`tools link --directory`. Missing/ambiguous assets must require an explicit
choice; do not recursively scan shared filesystems or silently select the first
image. A previous project's registered paths may be linked, but its scratch
directory must not become the new user's scratch. Public RFD4 runtime/download
and source-build recipes demonstrate acquisition. `scorer-mosaic-boltz2` supplies
a public scoring build, executable wrapper, checkpoint and bounded molecular
archive. Archive recipes must pin the downloaded tar, name its exact root prefix
and impose file-count and unpacked-byte limits; links and special files are
rejected. Their presence is not proof that another model is installable or that
a particular cluster allows builds.

Portable installation commands and recipe fields are documented in the
[Slurm installation guide](install-slurm.md). For scoring, use its
[model and weight acquisition table](install-slurm.md#install-scoring-models-and-weights):
a preset is a scientific protocol, not evidence that its model has an installer.
The `scorer-mosaic-boltz2` recipe acquires Boltz2 weights and dictionaries only.
`weights-list` exposes pinned, additive downloads for Boltz1/2, AF2, ESMFold2,
Protenix mini/base, Promera and upstream OpenFold3. Use
`--json weights-list` to review exact files, sizes, licenses and runtime notes;
then `weights-install MODEL --project PROJECT --accept-license` only after
approval. These bundles include auxiliary chemical data and required language
models. They do not install missing runtime code. A different weights directory
requires explicit registration replacement; never silently drop the models
already used by a project. Do not modify a shared read-only library.
Chai-1 embeds weights during its source build. AlphaFold 3 weights
require the user's authorization and supplied file, never an access workaround.
Use `--json tools catalog` for machine-readable acquisition options,
`tools catalog RECIPE --definition` to review sources, and explicit
`tools install`/`tools link` commands rather than TUI automation for unattended
agents. Registration is a file check, not model execution qualification.
GPU execution still uses Slurm; provisioning on another machine does not
introduce a local execution backend.

---

## Before you write anything

**Run the tool by hand once and keep the output.** Every adapter here was
written against observed output, and every time the docs disagreed with the
files, the files were right. `docs/harness-design.md` §3 lists cases where
upstream documentation described directories the code never creates and flags
that were dead.

**Read `docs/known-issues.md`.** Most of it is not about protein design. Node-
local `TMPDIR`, the container CA bundle, and `--cleanenv` dropping
`CUDA_VISIBLE_DEVICES` have each killed a real run here.

**Answer these four questions.** They are what the contract asks for, and the
tools already in the tree answer them differently:

| Question | Mosaic | BoltzGen | Genie 3 | PXDesign | Protein-Hunter |
|---|---|---|---|---|---|
| What form of the target? | sequence + MSA | structure (CIF) | a problem set: renumbered PDB + FASTA + epitope | structure (CIF) + a precomputed MSA directory | **a sequence on the command line** |
| What is consumed and archived? | a driver script it executes | a design spec bound into the container | both — a driver, and the experiment YAML it renders per task | an input spec passed to `pipeline -i` | a driver, which seeds an MSA cache before the pipeline |
| What does it write? | JSON lines, one per design | a 237-column CSV | a 51-column CSV with one row *per design per fold* | a 31-column CSV, always exactly `--N_sample` rows | a **wide** CSV, one row per *trajectory* with a block of columns per cycle |
| Does it judge its own output? | no | yes — `produced` and `passed` differ | yes — a v0 success reducer | yes — **four** filters that disagree | yes — a threshold table, in a second file |

Protein-Hunter is the one to read if your tool's output is not one row per
design. Its table is one row per trajectory with a block of `cycle_N_*`
columns across it, so a design is a cell block rather than a row — and its
`best_*` columns go blank when a trajectory's every cycle trips an internal
cap, which does not mean the trajectory produced nothing.

PXDesign is the shortest of the five and the one to copy first: no driver, no
rendering, and every value the harness owns is a CLI flag. What it costs
instead is config surface, because three of its CLI defaults are wrong for a
campaign — a preset that configures no filters, a sampling schedule the CLI
overwrites, and a seed taken from the clock — and each is answered by a
required or explicitly-defaulted field rather than left to the default.

Genie 3 is the one to read if your tool has no CLI override for its output
directory. It has none for its seed or its sample count either, so a driver
renders one config per task from the archived template, and preflight refuses a
template that sets any of those three itself. Two answers to "how many designs
did this run ask for" is worse than none.

---

## The five methods

`ToolPlugin` (`src/bindocracy/tools/base.py`) is the whole contract.

### 1. `config_type` — what the YAML may say

Subclass `ToolConfig`, which fixes `schema_version`, `name`, `tool`, and
`resources`. Everything else is yours. `tool` must be a `Literal`, because it
is what selects your plugin.

```python
class YourConfig(ToolConfig):
    schema_version: Literal[1]
    tool: Literal["yourtool"]
    sampling: YourSamplingConfig
    runtime: YourRuntimeConfig
```

Configs are `extra="forbid"` and frozen, so a typo fails in a second rather
than forty minutes into a GPU job.

**Bump `schema_version` when you add a required field.** A stored config that
cannot be re-validated is unreadable data, and the version is what makes the
error say why.

### 2. `preflight` — refuse, don't warn

Runs after structural validation, before anything is planned. Assert what your
tool actually needs and nothing else: `TargetConfig.msa` and `structure_cif`
are both optional precisely so each tool can require what it reads.

The assertions worth writing are the ones that would otherwise fail *silently*.
BoltzGen's spec carries its own structure path, so preflight checks it is the
campaign's target — without that, a spec pointing elsewhere designs against the
wrong protein and the output looks entirely normal.

**Consume every campaign field your tool can use, or refuse the run.** This is
the rule that caught the most: three tools once ignored `target.hotspots`
entirely, so a campaign with an epitope would have compared one tool designing
against a patch with another designing against the whole surface, and called
the difference a result. Use `parse_hotspots` / `hotspot_numbers` from
`config.preflight` to read the epitope, map it onto whatever your tool expresses
it as, and refuse anything you cannot map. A tool with no way to express one
(Mosaic's generation driver) refuses outright.

**An alignment is of a protein.** `require_alignment_of` checks that an a3m's
query is the campaign target. An a3m for something else is a well-formed file
that folds the wrong target and looks entirely normal.

**Keep the canonical rich CIF separate from PDB conversion inputs.** BoltzGen
needs polymer/entity metadata that PDB cannot represent. Do not strip
`target.structure_cif` to make another tool's conversion succeed. Prefer an
explicit target PDB from the original source, or a separately prepared and
reviewed coordinate-only representation with its source/provenance retained;
keep the rich CIF configured for consumers that need it.

`target materialize` remains lossless and refuses unsupported conversion.
For CIF-to-PDB, it reports independently checkable blockers together: qualified
category/field names, one-based atom rows, and offending values/identity context.
Python callers can inspect the raised `ConfigPreflightError`'s `blockers` facts
for these structured conversion refusals. Malformed document syntax can still
stop parsing immediately. Refusal does not rewrite the source or publish a
partial representation; it is not permission to discard the named metadata.

### 3. `tool_plan` — the shape of a run

```python
ToolPlan(
    jobs=...,                  # tasks, each one Slurm job
    designs_per_task=...,      # final outputs asked for
    generated_per_task=...,    # candidates attempted, if that differs
    designs_file="...",        # per-task output, relative to the task dir
    archives={"driver": path}, # inputs consumed by the run
    container=...,
    workflow={...},            # anything worth recording about the run
    inputs={"label": path},    # every file the tool reads
)
```

Two things people get wrong here:

**`archives` is for what the run *consumes*, not what describes it.** The
driver or spec is copied into `provenance/` and executed from the copy, so what
a run used stays inspectable when the working tree moves. Your harness config
is *not* archived — it is stored whole in the database.

**`inputs` is what your tool actually opens.** It is digested at planning and
verified immediately before launch, so a FASTA replaced in place stops the run
instead of quietly changing it. Declaring files you do not read makes runs fail
for no reason.

### 4. `launch_spec` — one task's command

Returns argv, environment, resources, log path, and expected outputs. **It
takes the manifest, not the loaded config**, and rebuilds the config from what
the manifest stored via `self.configs_of(manifest)`. A planned run must launch
what it was planned with, even if the YAML has changed since.

Never call `sbatch`. Snakemake submits; you describe.

Use `slurm_resources(cluster, resources)` unless your tool genuinely needs
something else.

### 5. `adapter` — output to records

Implement `OutputAdapter.collect(run_dir, run) -> CollectedRun`. Use the shared
helpers in `adapters/common.py` for manifest reading, artifacts, and the run
window; write the parsing yourself, because that is where tools differ.

Four rules, each of which cost something to learn:

**Skip bad rows; don't fail the run.** One malformed line must not cost the
designs written before and after it. Count what you skipped in `count_details`.

**Native IDs must be unique within a run.** If your tool numbers designs per
task, qualify them (`task-0000-...`). BoltzGen did not, and a two-task run
silently collected half its designs.

**Producing and passing are different facts.** A candidate your tool's own
filters rejected is still `produced`; the verdict is a `DecisionRecord`. A rank
needs the `scope_id` of the pool it was ranked *within* — per task, if your tool
ranks per task.

**Everything must be deterministic.** Record IDs come from `stable_id(...)` over
stable inputs, and timestamps from the files or the manifest — never
`utcnow()`. Re-collecting an unchanged directory must produce an identical
bundle, or re-ingestion looks like a conflicting rewrite.

**Check the shape per task, not in aggregate.** A run-level count lets one
task's shortfall hide behind another's surplus. Say what the table should be —
exactly `n_requested` rows, ranks 1..N, every trajectory holding cycles
1..`cycles` — and record the differences in `count_details`. For Protein-Hunter
this decides whether an absent threshold table is a genuine zero or an
unfinished run, so it is load-bearing rather than tidy.

**A second output file is evidence, not truth.** Where a tool writes a verdict
table naming designs its main table also names, check them against each other:
a key that matches no design, a repeated key, or a row whose sequence and
scores disagree with the primary table is a stale or corrupted file marking the
wrong design as passed. Count each kind rather than dropping them silently.

**Record the whole filter, not the part that is configurable.** Protein-Hunter's
`high_iptm` gate is ipTM *and* pLDDT *and* a hard-coded 20% alanine cap *and*,
with an epitope, a contact check — two of which appear in no configuration at
all. The run records the complete protocol, and every verdict row carries it.

---

## Does the tool write its own `status.json`?

Most tools do not, and that is fine: the harness records the outcome around the
process. Write your own **only if you know more than your exit code does** —
Mosaic's driver does, because only it can distinguish a walltime kill that kept
nine designs (`partial`) from a crash that kept none (`failed`).

A status the tool wrote is never overwritten.

An ordinary tool failure is **not** a workflow failure. It is recorded, and
collection still runs, so the failed run reaches the database as history.

---

## Testing it

Mirror the existing tests; each file name says what seam it guards.

| Test | What it must catch |
|---|---|
| `test_<tool>_launch.py` | wrong argv, wrong resources, a preflight that would let a silent-wrong-answer through |
| `test_<tool>_adapter.py` | truncation, invalid rows, duplicate IDs, missing tasks, non-determinism |
| `test_third_tool.py` | that your plugin needs no change to the library |

**Use real output as the fixture.** `tests/fixtures/boltzgen/` is four
unmodified rows from a real benchmark run. Writing it that way immediately
caught a bug: `X` is a legal letter, so a sequence regex accepted unknown
residues that cannot be ordered.

**Do not let a fixture write files the tool never produces.** The BoltzGen
fixture wrote a `status.json` BoltzGen does not write, which hid the fact that a
successful run would fail Snakemake for want of a declared output.

**Check your test fails.** Break the thing on purpose and confirm the right
test goes red. Several bugs here survived a green suite.

Run the plugin's launch, preflight and adapter tests, plus onboarding,
provisioning and workflow tests that exercise its callers. Build and install a
wheel into an isolated environment; run the same path from outside the source
checkout. A source-tree test alone cannot prove the driver or recipe ships.

For a live qualification, use a small approved allocation and verify native
outputs, parsed candidate identities, metrics and database provenance. Static
path checks and mocked build/download tests are not GPU qualification.

---

## A first run

After installing the plugin, configuring its assets and registering a target,
use the public campaign interface from the installed environment:

```bash
bindocracy tools describe yourtool
bindocracy new-campaign tool-smoke --target YOUR_REGISTERED_TARGET --tools yourtool
cd tool-smoke
# Edit launches/yourtool/config.yaml: one task, minimal supported output count,
# explicit model protocol and site-approved per-worker resources.
bindocracy launch-check yourtool
bindocracy --json launch-plan yourtool --on-compute
bindocracy launch-submit r0001 --approve 'sha256:EXACT_RETURNED_PLAN_DIGEST'
bindocracy status
```

Do not hardcode `r0001` in an agent: use the run ID and digest returned by planning.
The first real run qualifies the container/plugin boundary. Inspect task-level
outputs and parsed records even if Slurm reports completion. A smoke run is not
a scientific benchmark or proof that a generated binder works.

Afterwards:

```sql
SELECT tool, status, n_requested, n_attempted, n_produced, n_passed FROM runs;
SELECT producing_tool, count(*) FROM design_history GROUP BY 1;
```

---

## Scoring and pipeline agents

Use existing scorer presets before adding a new container. Sequence properties,
complex/monomer prediction, saved-structure geometry and custom objectives are
different stages. Create editable presets with `add scorer`, then
`pipeline-init`; do not write a second scheduler or silently choose newer runs.

- `--custom-loss` copies a trusted Mosaic callback evaluated during prediction.
  It must return the declared finite scalar metrics with explicit directions.
  It does not optimize or differentiate sequences.
- `--preset weighted-objective --term ALIAS=WEIGHT` creates a CPU score over
  explicitly bound stored metrics. Required aliases must all be bound.
- Keep `source` tied to the generator/source candidates. Use stage names in
  pipeline `structures_from` and `metric_inputs`; the controller resolves exact
  successfully ingested database run UUIDs.
- Pin model protocol, conditions, replicate and objective units/weights. Do not
  interpret smoke defaults as a validated scientific protocol.
- Review per-launch resources and pipeline controller/deadline budgets.
  `pipeline-plan` submits nothing. Noninteractive submission requires its exact
  digest with `pipeline-run --approve`.
- Poll `pipeline-status`; export an exact stage/metric using `pipeline-results`.
  Failed, partial, missing and uncertain outcomes are not successful evidence.
  Resume restarts only a controller under the original approval/deadline; do not
  retry scientific stages or extend budgets without a new user-approved plan.
- Registered complex PAE sidecars are frozen with their poses for epitope
  analysis. Undefined iPDAE stays absent, never zero. Retain artifact and metric
  provenance when adding derived measurements.

Read [scoring functions](scoring-functions.md) and the
[Slurm pipeline walkthrough](install-slurm.md#7-an-editable-prediction--geometry--ranking-pipeline)
before authoring a new callback. Full autonomous decision-making is separate
from this explicitly approved execution pipeline.

## Things that are not your job

- **Submitting.** Snakemake owns it.
- **Writing to DuckDB.** One serialized rule does, and only it.
- **Naming run directories.** The workflow index does.
- **Deciding a run succeeded.** Collection does, from the artifacts — exit
  status is corroboration, not evidence (`harness-design.md` §6).

## Where to look when stuck

| You want | Read |
|---|---|
| the contract | `src/bindocracy/tools/base.py` |
| a simple worked example | `tests/toytool/plugin.py` |
| a tool with a driver | `src/bindocracy/tools/mosaic/` |
| a tool with its own filters | `src/bindocracy/tools/boltzgen/` |
| a tool whose config must be written per task | `src/bindocracy/tools/genie3/` |
| a tool that scores each design several times | `src/bindocracy/tools/genie3/adapter.py` |
| a tool whose CLI defaults are actively wrong | `src/bindocracy/tools/pxdesign/config.py` |
| a tool whose output table is wide, not long | `src/bindocracy/tools/protein_hunter/adapter.py` |
| a tool with no seed, and how to say so | `src/bindocracy/tools/protein_hunter/plugin.py` |
| what the tables mean | `docs/database.md` |
| what has already gone wrong | `docs/known-issues.md` |
