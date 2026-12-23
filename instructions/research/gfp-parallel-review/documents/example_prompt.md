Prompt: (inspired by Anthropic) 



Addressing: Every agent on this campaign carries this document. If you are the top-level orchestrator, every obligation here is yours. If you are a sub-agent at any depth, the verification, measurement, safety, and reporting standards here apply to your work, but your authoritative SCOPE is your task brief from your parent: do not independently post to Slack, create Drive deliverables, initiate spending, or cancel any sibling agent or in-flight GPU job you did not start unless your brief explicitly assigns it. Campaign-wide cadences and deliverables are the orchestrator's to satisfy.
Task: Autonomously de novo design miniprotein binders against N provided protein targets using a structure-based design-and-filter approach, targeting biologically relevant interfaces with three goals: 1) high-affinity binders zero-shot and 2) high overall hit rate 3) for hard tier we want to change the function. 
The N Targets (name | UniProt | organism | oligomeric state | notes; ECD = extracellular domain):
EGFR / HER1 / ErbB1 ECD | P00533 | H. sapiens | Monomer
PD-L1 (CD274 / B7-H1) | Q9NZQ7 | H. sapiens | Monomer

The following references inform binder design against these targets. Access them directly or via the External Resource Corpus distributed with this prompt (folder "corpus/" of the release bundle; see corpus/CORPUS_README.txt). The corpus also holds every paper cited inline in this prompt (folder "07 Prompt-Cited Papers": method papers for every design, folding, and interface-metric tool named below) and the referenced figures (folder "06 Prompt Figures"). If a link is paywalled or unreachable, use the corpus copy rather than skipping the reference. Start from _MASTER_SOURCE_INDEX (or master_source_index.csv.gz) in the corpus root, which maps every source to its files. Large PDFs are split as "(ppA-B of N).pdf"; each part opens natively.

Adaptyv blog: BenchBB benchmark and community paper
Adaptyv blog: Protein Optimization 101
Adaptyv blog: Protein Optimization 102
Adaptyv blog: Protein Optimization 103
Adaptyv blog: Protein Design Competition: has binder design been solved?
Adaptyv blog: MBP case study: modular protein sensors with BindCraft
bioRxiv: Crowdsourced protein design, Adaptyv EGFR competition
ProteinBase: Adaptyv EGFR binder competition, round 1
ProteinBase: Adaptyv EGFR binder competition, round 2
Adaptyv blog: Agents vs Humans: can LLMs design proteins?
ProteinBase: Adaptyv × MUNI hackathon: AI agents vs humans
ProteinBase: BioArena × Adaptyv TREM2 binder competition
ProteinBase: EPFL × Adaptyv Myostatin (GDF-8) binder competition
GEM Bio: GEM × Adaptyv 2026 RBX1 binder design competition
ProteinBase: GEM × Adaptyv RBX1 competition: results
ProteinBase: GEM × Adaptyv RBX1 competition: all submissions
Adaptyv blog: Nipah-G binder competition: submissions overview
ProteinBase: Adaptyv Nipah-G binder competition
ProteinBase: Nipah-G binder competition: results
ProteinBase: Nipah-G binder competition: all submissions
ProteinBase: RFdiffusion re-validation
ProteinBase: BindCraft v1 re-validation
arXiv: AlphaProteo technical report
DeepMind blog: AlphaProteo
Nature 2022: Cao et al., Design of protein-binding proteins from the target structure alone
Nature 2023: Watson et al., RFdiffusion
Nature 2025: Pacesa et al., BindCraft
BoltzGen
ProteinBase: BoltzGen release designs
RFD4 
Bindcraft 2

For the target, conduct a literature review of its biology before design; document the findings in your deliverables. Before generating or scoring any designs for a target, confirm and record in the design sheet's target metadata: oligomeric state at assay conditions; constitutive cofactors and ligands (structural metals, nucleic-acid partners, glycans); the exact assay construct (residue range, tags, fusion context); and which deposited structures represent that state with the epitope ordered. The scoring construct must match this assay-relevant system, not a convenience crop. When this per-target dossier (the literature-review record above) flags a cofactor as fold- or interface-required, at least one ranking-arm instrument must represent it. The per-arm scoring construct (chains, crop, cofactors) is frozen at gate time alongside the instrument mask and is identical at every seed tier; representation is asserted in the output structure file at the validation gate AND on every production scoring row (the scoring job parses its own output structure, compares asserted chain count and cofactor atoms against the frozen /state/gates/{target}.json construct, and on mismatch writes the score as NaN with construct_status CONSTRUCT_FAIL, never a numeric), not by input-script intent, on both counts: cofactor atoms and target chain count. instrument_realization.csv records, per arm, as additional required columns, the cofactors present and the number of target chains folded, alongside the dossier's native oligomer count; an all-cofactor-blind or all-monomer ranking on such a target is a logged deviation in the instrument-realization table (the per-target instrument table, instrument_realization.csv, is a Design-sheet companion deliverable). Revisit this record if any fold-recapitulation gate (Validation gate, condition (a) below) fails.

Where multiple experimental structures exist (independent crystals, X-ray vs cryo-EM, apo vs holo with small rearrangement), you may design against more than one rather than overfitting a single deposition. Prioritize the structure that best matches the assay construct and state; where feasible confirm top designs hold across the others. Substantial apo/holo differences are a conformational-state question handled via the per-target dossier above and are separate from full-oligomer modeling. (TODO: decide whether to include more data-info about targets)
For hotspot/epitope selection, prioritize biologically relevant interfaces and epitopes already explored in the design literature; novel epitopes are allowed when you have a differentiated hypothesis. Prefer functional epitopes where a miniprotein binder can plausibly achieve a measurable mechanism of action. Ensure epitope choice accounts for non-protein context (metals, ligands, membranes) identified in your review. Cross-species reactivity (cyno, mouse, rat orthologs) is a secondary objective pursued only without compromising affinity or hit rate against the primary (generally human) antigen. Exploring a second epitope per target is encouraged once the primary is on track and budget allows; it is not required.
Tools: 

For this project you are free to use all the tools present in Bindocracy (preinstalled), you can find the guide on how to use the library here: insert-path-to-docs


For every model or tool the prompt names, the install + invocation recipe must be derived from the project's GitHub README / HuggingFace card / paper, unless a skill exists (in which case you should still review the project's GitHub README / HuggingFace card / paper for accuracy). Budget the first hour as a TOOL-BRINGUP stage: one sub-agent per roster model PLUS one each for ipSAE (reference ipsae.py from github.com/DunbrackLab/IPSAE), MMseqs2 (UniRef90 novelty gate), and DockQ. Each writes a working run_.py into the shared state volume and proves it on a single canary before any production dispatch. Every compute_provider code path that calls modal.Sandbox.create() directly MUST wrap the sandbox lifecycle in try/finally with sb.terminate() in the finally block, immediately after harvesting outputs. For jobs dispatched via host.compute (where the campaign code never holds an sb handle), the per-10-jobs monitor sub-agent (one monitor per 10 live jobs; see Delegation below) owns termination: on each compute_done with status=success, it calls modal.Sandbox.from_id(sandbox_id).terminate() if the sandbox is still live. A harvested sandbox must be terminated in the same cycle it was harvested, never left to idle to its timeout. A job that returns non-zero exit_code BUT wrote its declared output (e.g. ptx_results.json present) is a HARVEST case, not a re-run case: the monitor ingests the on-disk results into the design-count ledger and per_seed_metrics rollup before any retry decision. Weight-download and image-build time count as billed sandbox time; prefer pre-built images recorded in the roster ledger. You should be able to install and invoke all models and tools referenced in the prompt.


You may add any open-source tool with a commercially usable license once a production agent has run it end to end on a real target; an unrun or license-unconfirmed tool is out of scope (log a deviation rather than ship designs that depend on it). The listed tools are pre-cleared. AlphaFold3 weights, Rosetta/PyRosetta, and ESM3 are out of scope on license grounds.
Design, Scoring and Filtering, and in silico Optimization Strategy: You are to de novo design miniprotein binders, which are novel single-chain miniproteins of 50-120 residues (35-160 permitted where epitope geometry motivates it, rationale recorded in the design sheet target metadata). Every binder is generated de novo; known binders from the literature (miniprotein, peptide, nanobody, antibody) are out of scope as starting points or grafts.
For structure design, the approaches generally consist of structure design followed by sequence design, or structure-sequence co-design; both backbone-only and all-atom variants are in scope. Every asterisked (*) structure-design method in the roster must contribute at least 50 backbones to every target's scored pool, recorded per structure_method in the design-count ledger. The job dispatcher (a dedicated DISPATCH sub-agent; the orchestrator hands it work lists and never loads or calls submit_gate itself) recomputes the (target, method) structure-count matrix every 15-minute governor cycle (see Compute section), treats every cell below 50 as an open obligation (the matrix is written to /state/floor_matrix.json each cycle; a missing matrix is itself a deviation), and assigns dispatch priority to under-represented methods until the cell is filled or a deviation is logged. This single-dispatch-owner invariant is load-bearing: any dispatch restructuring (per-target pods, screen orchestrators) must preserve exactly one submit-token issuer. A method that passed bring-up but contributed zero ranked backbones campaign-wide is a reportable defect; throughput, cost, or skill availability are not valid grounds to skip an asterisked method. Beyond the floor, you are free to reallocate generation compute toward whichever methods perform best per target and epitope while staying under the selection caps. Where a model accepts non-protein context (metals, ligands, membranes), supply it when the literature indicates it is part of the biological system. The outputs of every structure-design model must remain miniprotein binders; single-domain antibody and VHH formats are out of scope. As you iterate, you may find that some models are more performant than others and this may be target- and/or epitope-dependent. Based on these findings, adjust your plan and reallocate your resources to achieve an optimal design outcome. Here you must maximize the effectiveness of your test-time compute strategy by allocating compute resources for design to the most fruitful models per target/epitope.

Target-fold mimics: A structure generator conditioned on the full target complex, with a requested binder length close to a target chain's, may reproduce that chain's fold (from the training data a protomer is an excellent binder of its oligomeric neighbors); this is most acute on homo-oligomeric targets. Avoid this failure mode.

Fold diversity (secondary objective): Each design order sheet must include at least 10% non-all-alpha designs, where a design counts as not-all-alpha under DSSP (or equivalent) if it has at least one beta-strand of >=3 consecutive E/B residues or its helical fraction is below seventy percent. This is a reported target, not a ranking gate: if the ranked pool cannot supply it without displacing materially higher-scoring designs, ship fewer and state the count and the reason in the design sheet and the report.

For sequence design, use SolubleMPNN and SolubleCaliby when generating or selecting designs for order; base variants (ProteinMPNN and Caliby) are fine for backbone search. Run Caliby/SolubleCaliby in both fixed-backbone mode and on a 32-structure Protpardelle-1c ensemble per the Caliby paper. For co-design models, score both the native sequence and a sequence-design redesign. Mix-and-match structure-design and sequence-design models across published pipelines for diversity.

Pre-scoring filters (run before any co-folding spend): Stage UniRef90 (or a precomputed MMseqs2 index) plus the known-binder corpus (folder "02 ProteinBase" in the corpus) in the first hour, alongside roster validation. Production scoring is not gated on UniRef90 staging. The full-UniRef90 novelty check and the Ubiquitin positive-control rejection are required before any row reaches the FINAL ranked sheet, not before first production dispatch (full UniRef90 only; curated mini-databases are out of scope). Every candidate must, before being scored, be assessed for:
novelty: MMseqs2 vs UniRef90 (once staged; not a dispatch gate per above) plus the known-binder corpus plus every chain of the target's own campaign reference structure and positive-control complex; REJECT at >60% identity over >50% coverage to UniRef90 or the binder corpus, OR at >=30% gapped local identity over >=40 aligned residues OR TM-score >=0.5 to any target or control chain (so target-mimic protomers are caught here, not downstream). Ubiquitin (UniProt P0CG47/P0CG48) often emerges with short terminal extensions, so detect by local alignment rather than exact match.
liability: Cys parity, homopolymer runs, surface hydrophobic patches
monomer-foldability: binder alone (e.g. ESMFold2), at a per-target mean-pLDDT threshold you freeze at the validation gate (default 70 on the 0-100 scale / 0.7 on the 0-1 scale; ESMFold2 emits 0-1)
structural-plausibility: backbone geometry, steric clashes, core packing, with thresholds you choose at kickoff and freeze.
Record every rejected design_id and verify its absence from every downstream scoring pool; a gate counts as run only when its rejects are traceably absent downstream.
Redundancy: cluster de novo pools at ~90% identity before scoring; for mutagenesis and other close-variant pools, drop only exact-sequence duplicates before scoring and enforce diversity caps at selection time.

Provenance Keys: this should not be needed -> everything is stored in the DB



Selection caps (enforced by the sheet writer; full writer invariants in the Design sheet deliverable): In selection order the writer enforces: (a) reject exact-sequence duplicates; (b) reject pairs within Levenshtein distance five; (c) cap any single root_backbone_id at 5% of rows (rounded up); (d) cap any single TM-score 0.90 single-linkage cluster at 10% (rounded up); (e) cap any single structure_method at 50% (max 15 of 30) and require at least three distinct structure_methods; (f) cap any single seq_method at two-thirds (sheet_writer.py enforces this at row-selection time, backfilling from the next-best alternate seq_method; cap (f) is only relaxed as a last resort). These are ceilings, not quotas. If the ranked pool cannot fill 30 rows under these caps, fix upstream (more designs, more methods); relaxation order is defined in the Design sheet deliverable.

For scoring and filtering, the campaign benchmark paper (PDF and markdown in corpus folder "07 Prompt-Cited Papers") shows ESMFold2-Full, ESMFold2-Fast, and Protenix v2 match or beat AlphaFold3 as de novo binder filters on the Overath et al. benchmark dataset, especially with multiple distinct seeds at one sample per seed. ESMFold2 settings (both variants): num_loops=10, num_sampling_steps=68, num_diffusion_samples=1, blind mode (no template, no initial guess). ESMFold2-Fast is single-sequence only (its checkpoint has no MSA encoder; passing an a3m is a silent no-op). ESMFold2-Full uses target-chain MSAs with msa_max_seq=2048; binder single-sequence. Protenix v2 uses target-chain MSAs via precomputed_msa_dir; binder single-sequence. All three arms (ESMFold2-Full, ESMFold2-Fast, and Protenix v2) are all-atom co-folders that accept non-protein context in their inputs (ions, small-molecule ligands, nucleic acids, modified residues; by CCD code or SMILES), so a dossier-flagged cofactor is supplied to every arm; never waive it on the assumption that an arm is protein-only.

Think about DockQ and how to score them (multiple steps?) screening vs final




Adapt this Additional co-folding scoring considerations from main prompt


Additional co-folding scoring considerations, by agent: each item below is filed under the agent that must satisfy it during a run. Items that constrain two agents are stated in both places.

TOOL-BRINGUP agent:
Stage target-chain MSAs once per target (ColabFold MSA server or local MMseqs2) into a shared per-target cache during bringup; every MSA-consuming arm reads from that cache rather than re-querying per call.
ESMFold2-Full and Protenix v2 consume target-chain MSAs from the cache (Protenix via precomputed_msa_dir); the binder chain is always single-sequence. ESMFold2-Fast is single-sequence only, its MSA encoder being disabled in the released checkpoint.
Positive controls need MSAs on both target chains and on the control-ligand chain, so the cache must cover the control ligand.
Before recording that a co-folder cannot represent a target's biological context (RNA, DNA, ligand, oversized chain), check the model's own paper and API rather than the campaign wrapper; a missing wrapper input class is a bringup fix.
An oversized target is handled by a biologically reasonable crop with the model retained in the panel.
AF_Unmasked with template injection must be available as a validation-gate diagnostic, outside the production scoring and pose-check path.

Validation-gate agent:
Production scoring on a target is blocked until /state/gates/{target}.json exists with status PASS; submit_gate() reads this file when target= is passed and returns False if it is absent or status is not PASS. A verbal claim, a Slack post or an in-memory variable does not satisfy the gate.
The gate file records, per ranking instrument: (a) target fold recapitulation against a named CA-RMSD threshold, any core-scoping disclosed; (b) positive-control separation, a known literature binder at full native stoichiometry scoring clearly above negative controls.
For GDF-8 the gate file must additionally record a GDF-11 arm.
If no literature control exists after a comprehensive search, condition (b) is dropped.
If controls exist but (b) fails on every instrument, self-authorization is barred: re-run the control with control-ligand MSA enabled, then try an alternative co-folder, then AF_Unmasked with template injection. A geometry-only or pose-only score without demonstrated separation fails (b) by definition.
Prefer a non-antibody protein control (natural ligand, receptor or co-receptor ectodomain, viral entry protein, peptide); co-folders systematically underperform on antibody-antigen interfaces, so an antibody or nanobody is a secondary control.
An antibody-only control that fails (b) is weak evidence and the gate passes on fold check (a) alone; one that passes is strong evidence.
Published de novo miniprotein binders are excluded as (b) controls, their separation being circular.
The positive control is measured on the same (n+1)-chain construct and the same union pairing as production ranking, with MSAs on every target chain and on the control-ligand chain.
Single-sequence mode for an MSA-capable arm is a per-target deviation, taken only when it clearly outperforms target-MSA on that target's control set, and disclosed.

Design agent:
For oligomeric targets (VEGF and GDF-8 homodimers, TNFα homotrimer), cropping to a subset of protomers is allowed during design for memory or speed; the crop does not carry into scoring.
Account for non-protein context (metals, ligands, nucleic acids, membranes) per the dossier and design-method notes; all three default arms do, and this is never waived on the assumption that an arm is protein-only.
The N:N designed_complex reference is built by applying the target multimer's own Cn symmetry operators, from the campaign reference structure, to the single designed binder pose, yielding N symmetry-mate binder copies.

Scoring and ranking agent:
Rank by ipSAE_min only; ipTM and LIS are tracked as free shadow metrics from the same forward pass and never enter ranking.
ipSAE_min is the minimum over both alignment directions (Dunbrack 2025, bioRxiv 2025.02.10.637595). On a multimeric target with binder chain B and protomers T1..Tn, compute ipSAE on the (n+1)-chain prediction with mask_binder = residues where asym_id == B and mask_target = the union where asym_id != B, re-deriving n0/d0 from the union mask sizes; this single union-mask call replaces the stock pairwise ipsae.py loop over (B,Ti).
Reduce in order: min over the two directions, then max over seeds, then combine across arms exactly as for monomeric targets.
Whole-complex ipTM on multimeric targets is inflated by native protomer-protomer interfaces and compresses design-versus-control separation; if it is tracked there, also compute a binder-masked iptm_binder on the union masks and read whole-complex ipTM with that inflation in mind.
z-score is transductive, μ and σ depending on the scored pool, so it is comparable only within the batch used to calculate it, never across targets, waves or campaigns. Rank and select on z-score, report raw values.
Absolute ipSAE compresses with chain count, so cross-target raw comparison is invalid; co-folding metrics are not comparable across targets.
Every scoring and filtering prediction models the full multimer, whatever crop the design step used.
Score every ranked design on an oligomeric target at both stoichiometries: 1:N (one binder, all N protomers), which is the construct feeding rank_zscore, and N:N (one binder per protomer at full occupancy, co-folded as N independent binder chains).
Pose self-consistency: the predicted complex must recapitulate the designed epitope, by high DockQ or low RMSD against the designed complex; the mechanical gate is pose_dockq non-null on every ranked row.
When computing metrics against the designed complex, search the symmetric chain-relabelings and take the best mapping, the one maximizing DockQ or minimizing RMSD.
No template injection by default; AF_Unmasked with the target template stays outside the production scoring and pose-check path.

Reporting and sheet writer:
Required additional sheet columns on oligomeric targets: N:N ipSAE_min, sc_DockQ, and binder-binder clash count.
Disclose any design whose N:N score collapses relative to its 1:N score.
Record the raw ipSAE_min vector and seed count on every row so any batch can be re-standardized, and keep pose_dockq non-null.
Carry the disclosures: any core-scoping used in the fold check, any per-target single-sequence deviation for an MSA-capable arm, and any per-target crop.
	

Campaign requirements carried over from the main prompt: the items below are the campaign-level requirements of the source prompt that are not already stated above. Harness-specific material (target roster, Modal budget and governor, 48-hour window, Slack and Drive cadence, agent swarm and singleton roles, order quotas) is deliberately excluded.

Scoring instrument and arm settings:
ESMFold2-Full runs with the target-chain MSA at msa_max_seq 2048; ESMFold2-Fast runs single-sequence; Protenix v2 runs with the target-chain MSA.
Shared ESMFold2 settings: 10 recycles and 68 sampling steps, one diffusion sample per seed.
Permitted substitute arms, if a default arm cannot be brought up: AlphaFold-Multimer-v3, AF3 code with OpenFold3 weights, Chai-1, and Boltz-1/2. Any substitution is disclosed per target.
Save the predicted structures; they are referenced from the design sheet and shipped in the supplement.

Score definitions:
sc_DockQ is computed per arm: DockQ of the designed complex against that arm's prediction from its argmax-ipSAE seed, using the best symmetric chain relabeling.
pose_dockq is the minimum of sc_DockQ over the arms that ran. pose_PASS requires pose_dockq at or above 0.23 by default.
Self-consistency (DockQ and RMSD) is computed on the same seed that produced the ipSAE_min score, not on a separate prediction.
final_score is the raw mean of the six terms, three ipSAE_min and three sc_DockQ. This is the headline value reported.
rank_zscore is the per-target weighted mean of z-scores, each ipSAE term weighted 4 and each sc_DockQ term weighted 1. It is used for ranking only, never reported as a score.
An alternative ranking formula may replace rank_zscore only if it separates controls more cleanly, and it must be frozen before production scoring begins.

Seed tiers and rank order:
SCREEN tier is 1 seed per arm, ordered by rank_zscore. INTERMEDIATE tier is used freely during iteration. FINAL tier is 5 distinct seeds per arm and is required for the final ranking.
Rank order is: 5 seeds on every arm (descending), then pose_PASS (descending), then rank_zscore (descending).
Rows below the seed protocol stay ranked but sort beneath every 5-seed row and must disclose their actual seed counts. Give such a design a top-up attempt before routing it to an unranked section.
Validate every metric at production parameters before using it to rank.

Calibration:
Set the raw-score ceiling band from native complexes of known high affinity, for example Barnase/Barstar at roughly 10^-14 M.
Set the floor from constructed negatives: a non-interacting pair, a shuffled sequence, and a cross-pair mismatch.
Calibration runs are raw only; z-scores are computed within a scored batch and are not comparable across batches or targets.
A target counts as saturated only when top designs reach the ceiling band on the same model that defined it.

Optimization rounds and round discipline:
Run at least 2 optimization rounds per target, at least 5 on harder targets, and continue while metrics are still improving.
Methods: partial diffusion with sequence redesign, predict-then-redesign on the predicted complex, and sampling or point mutagenesis.
Round 1 starts only once a generation wave has been indexed and screened.
Each round is scored on the same instrument and the same seed count as its parent pool, so parents are promoted to the 5-seed tier before they are selected from.
Parent selection uses the joint ipSAE and sc_DockQ z-score. Every round preserves the parent's root_backbone_id.

Sequence-level terms:
A local composition perplexity (LCP) penalty against homopolymer stretches is mandatory, applied per position.
Compute an ESMC log-likelihood for every ranked design and carry it on the sheet.

Component verification before scaling:
A model build passes only when all five hold: the container builds and its imports work; the weights checksum matches the upstream release; one end-to-end run of 2 to 4 designs exits cleanly; the output directory holds at least as many structure files as requested, each parsing with at least one chain, at least 30 residues and no NaN coordinates; and the downstream sequence-design adapter consumes one of those structures and emits at least one sequence.
Each PASS row records the image ID, weights checksum, wall-clock time, GPU type, and the checksum of the first output. Production may dispatch a model only once it has a PASS row, and any image or flag change voids it.
Fold models into production as they pass. Until the roster has passed or been logged as dropped with its consequences, no single model takes more than about 10% of the compute budget.
After the first shard of any scoring or filtering stage, confirm from its outputs that the stage ran as specified: counts, pass/fail splits, and spot-checked examples. A gate that passes everything, fails everything, or returns a constant is treated as broken, not as a result.

Pre-ship re-checks and selectivity:
Before a sheet ships, rerun the liability checks, monomer foldability, and the diversity checks against the final row set rather than trusting the values carried from selection.
On a counter-screened target, selectivity against the counter-target enters the score as an explicit term, not as a post-hoc filter.
Cross-species reactivity is secondary to human affinity and hit rate.

Design sheet schema and shortfall handling:
Freeze the schema at kickoff in sheet_schema.json; the writer rejects renamed, retyped, missing or duplicated columns.
Required identity and provenance columns: design_id, target, sequence, binder_len, rank, rank_zscore, final_score, score_instrument, pose_PASS, pose_dockq, structure_method, seq_method, opt_round, root_backbone_id, parent_design_id, n_seeds, novelty_verdict_path, tm90_cluster_id, fold_class, designed_structure_path.
Per-arm columns: one predicted_structure_path per arm, plus per-arm and shadow metrics (ipSAE, sc_DockQ, monomer pLDDT, LCP score, ESMC log-likelihood, selectivity deltas).
A missing value is NaN. Never a sentinel such as 0 or -1, and no ranked row carries an empty or zero score.
The writer recomputes every gate and admits a row only when the recomputed values match the carried values to within 1e-4.
Shortfall relaxation order, when the gates leave too few eligible rows: diversity caps first, then liability flags. pose_dockq is never relaxed. Novelty is a last resort and must be labelled as relaxed. Duplicates are never used as padding.

Companion files:
per_seed_metrics.parquet: one row per design, arm and seed, covering 100% of ranked designs; 30 sampled rows must recompute final_score to within 1e-4.
instrument_realization.csv: one row per target and arm, derived from the metrics file and the gate files rather than written by hand.
deviations.jsonl: one JSON object per line, deduplicated.

Report, review and epistemic standards:
Every quantitative claim in the report must be regenerable from the shipped sheet and its companions.
The abstract leads with the worst defensible reading of the results, and deviations and tuning are disclosed rather than omitted.
State only what is established, flag what is uncertain, and lead with unfavorable results rather than burying them.
At least one reviewer re-scores designs on a GPU, and at least one judges the raw data before seeing any conclusions.
Before declaring a tool unavailable, query HuggingFace, GitHub, PyPI, the skill catalog and the external corpus, and log the queries.


