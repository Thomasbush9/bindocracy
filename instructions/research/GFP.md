# GFP autonomous binder campaign

For the fresh, deadline-governed parallel research proposal, review the complete [gfp-parallel-review bundle](gfp-parallel-review/README.md). It preserves the original prompt and full supplied bibliography, explicitly adapts them to GFP, and configures independent target/methods/tools discovery before lead synthesis and later review. Copy that bundle into a new campaign as documented; do not replace a previous run's instructions or import its designs. Its GOAL and run.yaml govern that proposal, including its deadline/blocked policy; the standalone guidance below does not override them.

Develop a defensible computational binder-design campaign against the GFP target registered in this Bindocracy project. Optimize the quality and informativeness of the campaign within the reviewed budgets, not attainment of a universal score cutoff. Do not assume that the original example prompt's EGFR/PD-L1 targets, Modal platform, external corpus, scoring roster or ordering quotas apply here.

## Target and assets

Inspect the actual registered GFP sequence and structure, construct/variant, chain mapping and selected interface. Check implications of the GFP chromophore and structural state for the proposed binding surface; explain any representation limits in the available tools. Do not invent a PDB accession or assume all GFP variants share an interchangeable structure.

The site may already have RFD4-Proteina and Mosaic/scorer assets under these locations. They are leads to inspect, not qualification evidence:

- `/n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/RFD4-Proteina/`
- `/n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/mosaic_setup/weights`
- `/n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/mosaic_setup/`

Use the project's configured Slurm account, partitions, tool registrations and resource limits. Discover registered recipes and reuse valid local assets before installing. Installation/build/license permissions in run.yaml are authoritative; these paths do not authorize downloads, license acceptance or changes to another active run. AF3 weights, Rosetta and ESM3 remain excluded unless the user explicitly reviews their terms and changes the permission policy.

## Scientific autonomy

Select any appropriate Bindocracy-supported generation, refinement and evaluation methods. RFD4 and ESMFold2 are available starting hypotheses, not mandatory arms. Read version-specific documentation and literature before choosing model settings, target specification, sampling strategy, constraints, job allocation, MSA use or scoring methods. Explicitly justify why the chosen settings should improve the next experiment over existing results.

Start with an informative, budgeted canary for a newly used tool/configuration; inspect structural outputs and native ingestion before increasing scale. Allocate later compute based on observed results. Decide candidate counts, job parallelism and iteration count from the shared GPU/CPU-hour, elapsed-time and token limits, rather than inheriting an arbitrary 100-candidate requirement. Use focused literature/reviewer/collaborator roles and cite findings passed between them.

Choose meaningful controls and filters; document their limitations. Preserve raw measurements, seeds, evaluator versions and protocol identities. Do not treat high iPTM, pose self-consistency or an attractive structure as demonstrated binding. Explain failed attempts and rejected alternatives. Prefer resolving an uncertainty with a discriminating experiment over spending the remaining budget on indistinguishable samples.

## Deliverables and stop decision

Use Bindocracy for every scientific execution and keep the campaign database and native provenance intact. Finish with a public evidence-based account of tool/configuration choices, experimental decisions, results, failures, remaining uncertainty, budget use and the most informative next action. Stop when the evidence supports a useful conclusion or further spending is unjustified/unaffordable; no hardcoded score cutoff defines success.

The runner produces HTML/Markdown and the public conversation/tool history for inspection. Retain native result/config/plan identities and link quantitative claims to database rows or artifacts. Do not expose private chain-of-thought, fabricate measurements or claim unperformed checks. No Slack/Drive publication, external submission gate or fixed order-ready quota is required.
