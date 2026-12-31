# Tutorial: initialize Bindocracy and link RFD4 on netscratch

This tutorial follows an **actual successful attempt**, not a proposed workflow: the isolated `recipe-user` in the [netscratch review](netscratch-onboarding-review.md). We initialized a new user configuration, linked an existing RFD4 installation, repeated the link, and validated the registered paths.

The shell variables below replace the attempt's temporary directory names. The reported results come from its saved CLI receipts. No campaign, model download, container execution or GPU job is part of this tutorial.

## 1. What you need

- The current `feature/library-first-api` checkout, including the linking fixes. The previously published alpha wheel is not sufficient; the version number alone does not identify these changes.
- Bash, `uv`, Python 3.12, and permission to create a directory on netscratch.
- Read access and authorization to use an existing installation. Linking does not grant a model license or access to another user's files.

For this attempt, the source configuration was:

```text
/n/netscratch/bsabatini_lab/Everyone/tbush/bindocracy-onboarding.SQ5jtb/shared/config.yaml
```

It was created through `bindocracy tools init --config examples/setup.kempner-rfd4.yaml`, with a separate source config and cache. It registers these real external assets:

```text
Image:   /n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/RFD4-Proteina/rfd4-proteina-cu13.sif
Weights: /n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/rfd4-dio3-overnight-20261022/weights
```

You do **not** need to copy either asset or manually enter its recorded checkpoint revision. The retained source directory belongs to the testing account; another user should substitute an authorized, readable Bindocracy environment. Scratch retention may eventually remove these test files.

## 2. Install the CLI separately from the model cache

Run the following from the current checkout. Keep using the same Bash shell for subsequent blocks.

```bash
CHECKOUT="$PWD"
SCRATCH_BASE=/n/netscratch/bsabatini_lab/Everyone/tbush
SHARED="$SCRATCH_BASE/bindocracy-onboarding.SQ5jtb/shared"

TUTORIAL=$(mktemp -d "$SCRATCH_BASE/bindocracy-tutorial.XXXXXX")
PYENV=$(mktemp -d /tmp/bindocracy-tutorial-env.XXXXXX)
mkdir -p "$TUTORIAL/home" "$TUTORIAL/work" "$TUTORIAL/receipts"

uv venv --python 3.12 "$PYENV" &&
  uv pip install --link-mode copy --python "$PYENV/bin/python" "$CHECKOUT"
```

**Stop if installation fails.** The successful attempt installed the checkout into a node-local Python environment, with user data on netscratch. An earlier attempt to install the Python environment directly on netscratch exceeded a 180-second command deadline; we did not use that interrupted environment. That timeout does not prove installation on netscratch is unsupported.

`PYENV` contains Python packages. The cache selected below contains tool installation records/assets. They are different things. `/tmp` is node-local and temporary: use a site-approved persistent Python environment for everyday work.

## 3. Initialize and link as a fresh user

This block runs in a subshell. Its temporary HOME and environment changes do not replace your normal login configuration. It simulates a new Bindocracy user under your existing Unix account, not a new UID.

```bash
(
  set -euo pipefail
  export HOME="$TUTORIAL/home"
  export PATH="$PYENV/bin:$PATH"
  unset BINDOCRACY_CONFIG BINDOCRACY_CACHE BINDOCRACY_IMAGE_ROOT PYTHONPATH
  cd "$TUTORIAL/work"

  bindocracy --json tools init --cache "$TUTORIAL/cache" \
    | tee "$TUTORIAL/receipts/init.json"

  bindocracy --json tools link rfd4-local --directory "$SHARED" \
    | tee "$TUTORIAL/receipts/link.json"

  bindocracy --json tools link rfd4-local --directory "$SHARED" \
    | tee "$TUTORIAL/receipts/repeat-link.json"

  bindocracy --json tools validate rfd4_proteina \
    | tee "$TUTORIAL/receipts/validate.json"

  bindocracy tools list
)
```

The recorded attempt used `tools validate` without the tool argument; only RFD4 was registered. The tool-specific form above was also successfully exercised in the same review.

The working directory is deliberately outside the checkout and outside an existing legacy project: an ancestor `bindocracy.yaml` can otherwise select that project's settings.

### What initialization means

In the actual `recipe-source-init` receipt, these `result` fields were:

```json
{
  "tools": [],
  "execution_configured": false
}
```

That is success: an empty environment needs no Slurm account. The command also reported the private config path and selected cache path. In your replay they should be:

- `$TUTORIAL/home/.bindocracy/config.yaml`
- `$TUTORIAL/cache`

### What the first link means

Selected `result` fields from `fixed-recipe-user-config-directory`:

```json
{
  "tool": "rfd4_proteina",
  "recipe": "rfd4-local",
  "mode": "link",
  "reused": false,
  "runtime_qualified": false
}
```

The CLI reads the registered image, weights and required metadata from the source config. It saves your registration and an installation receipt, without copying the external image or weights. The receipt path is returned as `result.receipt`; you do not need to construct its internal directory name.

In this attempt, the source config was read-only and its old, unused cache directory was absent. Linking still succeeded after the fix because the actual registered assets remained readable elsewhere. Do not recreate an obsolete source cache just to satisfy a checker.

### What repeating the link means

The `fixed-recipe-repeat` receipt reported `reused: true` and the same installation path. Repeating this command did not create another installation or require manually editing YAML.

### What validation means—and does not mean

Selected `result` fields from `fixed-static-validation`:

```json
{
  "tools": ["rfd4_proteina"],
  "valid": true,
  "runtime_qualified": false,
  "model_inference_qualified": false
}
```

This confirms static paths and image headers, **not** GPU compatibility or a successful design. Validation is an optional onboarding diagnostic, not a required step before every run.

In the separately recorded terminal walkthrough, `tools list` showed RFD4 as **files valid**. Other tools appeared as **available**: that means they are supported, not installed. A long inventory is not evidence that all its models are ready.

## 4. Know what was written

Your replay leaves:

```text
$TUTORIAL/
  home/.bindocracy/config.yaml   Your private tool registration
  cache/tools/rfd4_proteina/     Link receipt, not a copied model image
  receipts/                     JSON outputs saved by this tutorial
  work/                         Working directory; no campaign yet
```

In the actual attempt, destination configs had private permissions, source config bytes and image metadata were unchanged, and no SIF appeared in destination caches. Source scheduler identity and node-local scratch settings were not imported. Those observations do not establish cross-UID permissions for every shared filesystem.

To use this isolated environment again, run commands in a subshell with the same HOME and CLI:

```bash
(
  export HOME="$TUTORIAL/home"
  export PATH="$PYENV/bin:$PATH"
  unset BINDOCRACY_CONFIG BINDOCRACY_CACHE BINDOCRACY_IMAGE_ROOT PYTHONPATH
  cd "$TUTORIAL/work"
  bindocracy tools list
)
```

For normal use, keep your real HOME instead of this tutorial's isolated one. `tools init` then creates your normal `$HOME/.bindocracy/config.yaml`.

## 5. Two alternative entry points we actually tested

**Link every registered tool:** replace the recipe-link command with `bindocracy --json tools link "$SHARED"`. This imports the source's configured tools rather than selecting just RFD4. It also worked before explicit initialization, creating a private user configuration with the default user cache. Initialize first when you want to choose a particular cache.

**Select an exact configuration:** use `bindocracy --json tools link rfd4-local --directory "$SHARED/config.yaml"`. This succeeded and reused the receipt in the recorded attempt. Use an exact YAML path if the source directory contains multiple Bindocracy configurations; do not rely on an arbitrary choice.

### Terminal alternative

Instead of the noninteractive initialization/linking block, open `bindocracy tools` in a fresh isolated HOME with the installed CLI on PATH. In our actual PTY session we answered:

| Prompt | Answer |
| --- | --- |
| Shared asset cache | The test's `terminal-cache` directory on netscratch |
| Tools: list, catalog, init, link, install, validate, test, quit | `link` |
| Previous Bindocracy directory or config YAML | The retained `shared` directory above |
| Tools menu | `list`, then `quit` at the next prompt |

The terminal reported: “Shared assets/configuration were not changed” and “Static validation only; GPU runtime and model inference are not qualified.” It exited successfully and saved the private user configuration. This menu route links the whole environment; the command-line recipe route above selects RFD4 alone.

## 6. If your result differs

| Symptom | What happened in our attempt / what to do |
| --- | --- |
| Image and weights reported missing even though the source `config.yaml` registered them | This was the original selective-linking bug. It was fixed to recognize user configs. Use the updated checkout and reinstall the CLI. If it persists, check the actual registered paths and your access to them. |
| `images_dir: expected a readable existing directory` for the source's unused cache | This was the second reproduced bug. Updated linking checks the actual imported assets without requiring that unused cache. Missing real assets still correctly fail. |
| Conflicting registration | A separate check refused a changed `sampling.seed_base` and preserved the destination. Review the difference before deliberately using `--replace-registration`; do not add that flag routinely. |
| `No such option` or missing `tools init` | Confirm that your shell is using the newly installed CLI, not an older alpha installation. |
| `runtime_qualified: false` | Expected here. No GPU test or model inference was performed. |

## 7. Stop here for this tutorial

You now have an initialized user environment and a statically validated linked generator. No scorer or MSA installation, target, campaign or run has been created by these steps. Continue with the [library quickstart](library-quickstart.md) when you are ready to test those separately.

The original attempt's evidence remains under:

```text
/n/netscratch/bsabatini_lab/Everyone/tbush/bindocracy-onboarding.SQ5jtb/receipts/
  cli.jsonl          Commands, exit codes, original failures and successful retries
  local-install.log Successful Python installation
  terminal.txt       Actual terminal interaction
```

Receipt case names used above are `recipe-source-init`, `fixed-recipe-user-config-directory`, `fixed-recipe-repeat`, and `fixed-static-validation`. The original disposable Python environments were removed; install your own as shown rather than trying to activate those old paths.
