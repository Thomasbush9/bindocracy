# Netscratch onboarding review

Branch: `feature/library-first-api`. Scope: installation, `tools init`, and linking existing tools. No model builds, downloads, inference, or Slurm jobs are authorized by this walkthrough.

## Environment and evidence

- Isolated test HOME, user configurations, caches and receipts: `/n/netscratch/bsabatini_lab/Everyone/tbush/bindocracy-onboarding.SQ5jtb`.
- This simulates a new Bindocracy user under the current Unix account; it is not a test with a separate UID or different group membership.
- Installed the checkout into a fresh Python environment and ran the installed public CLI from the scratch work directory, outside the checkout. No internal registration API was used to repair the walkthrough.
- Linked the real RFD4-Proteina image and checkpoint directory recorded in `examples/setup.kempner-rfd4.yaml`. Source assets remain external; linking does not mean GPU/model qualification.
- `receipts/cli.jsonl` records the public commands, isolated homes, overrides, exit statuses and diagnostics, including the original failures.

## Findings

| ID | Observed failure | Correction | Verification |
| --- | --- | --- | --- |
| N1 | `tools link rfd4-local --directory shared` reported missing image/weights even though `shared/config.yaml` registered both. Selective discovery only recognized legacy `bindocracy.yaml`. | Recognize user-environment configurations as well as legacy projects. Accept an exact environment YAML through `--directory`; reject ambiguous directory configurations and let the caller choose explicitly. Ignore unrelated tool configuration mappings. | Passed regression cases for all three directory layouts, exact YAML, ambiguity and unrelated tool configuration. Installed CLI passed directory, exact-YAML and nested-user-home linking. |
| N2 | Whole-environment linking failed with `images_dir: expected a readable existing directory` after removing the source's empty, unused cache. The registered image and weights were still readable elsewhere. | Do not require a source cache that will not be imported. Validate the actual merged tool/MSA inputs before publishing the destination config. | Passed regression and installed-CLI rerun, including a fresh destination user and read-only source configuration. Missing MSA database and invalid tool assets still fail without registration. |
| N3 | An existing manager test still exercised the removed `tools --project` command shape. | Update the caller regression to the current `tools list --project` interface and terminal-only `tools --tui` behavior. | Passed focused regression. |

The fixes retain missing/invalid asset errors, private configuration publication, conflict refusal, source ownership boundaries, and the distinction between static validation and scientific qualification.

## Installation observation, not a library defect

Creating the Python environment directly on netscratch exceeded the walkthrough's 180-second command deadline while installing dependencies. The interrupted environment was not used. A fresh node-local Python environment installed successfully in about 75 seconds; all Bindocracy user data remained on netscratch. This does not establish that installation on netscratch cannot finish, or identify the underlying storage bottleneck.

For tomorrow, use the Python environment location recommended by your site. Do not use an interrupted environment as evidence that the library is broken. The [quickstart](library-quickstart.md) documents installation repair and the public workflow.

## Acceptance record

Initial public-CLI checks passed: empty inventory, scheduler-free initialization, repeat initialization, whole-environment link, repeat link and static validation of the linked real tool. The source environment was also created through `tools init --config`, not by writing private registration state.

After the fixes, all 14 installed-CLI rerun cases produced their expected outcomes:

- Direct linking before initialization, with an absent source cache.
- Selective recipe linking from a user config directory, its exact YAML, and a home containing `.bindocracy/config.yaml`.
- Repeated recipe linking reused the existing receipt.
- Custom `BINDOCRACY_CONFIG` and `BINDOCRACY_CACHE`, including paths with spaces; the environment cache override won over `--cache`.
- Conflicting registration was refused without changing the config; explicit replacement succeeded.
- Invalid reinitialization preserved the saved registration.
- Static validation succeeded without claiming runtime or model-inference qualification.

Source configuration bytes and image inode/size/modification time were unchanged. No SIF was copied into destination caches. Destination configurations were private, and no source scheduler identity or node-local scratch setting was imported.

A real PTY walkthrough also passed: new-user cache prompt → link the read-only source with its missing unused cache → list RFD4 → quit. The saved private configuration was checked. The raw transcript is `receipts/terminal.txt`.

### Automated checks

**145 passed** across these focused files:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/test_user_environment.py tests/test_installation_layout.py \
  tests/test_tool_manager_cli.py tests/test_setup_store.py tests/test_provisioning.py
```

**3 passed** for terminal discovery callers:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/test_setup_tui.py::test_shared_directory_links_boltzgen_without_custom_recipe \
  tests/test_setup_tui.py::test_direct_sif_uses_bundled_companions_without_showing_path_prompts
```

Final Ruff checks passed for both changed source files and both changed regression files. A nested-context style diagnostic in the existing lock regression was corrected. No whole-suite pass is claimed.

## Tomorrow

Start with the [new-user instructions](library-quickstart.md), using a fresh environment from this branch. The isolated netscratch configurations and receipts remain available for inspection; the interrupted netscratch Python environment and disposable node-local Python environment are removed, not production installations.

Live GPU/MSA execution, installation of new model assets, and cross-UID shared-cache permissions remain unverified. Existing production configurations and shared model assets were not modified.
