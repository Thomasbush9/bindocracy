# Original sources and coverage requirements

The source of truth is the byte-preserved `example_prompt.md` beside this document. This inventory preserves the supplied bibliography labels below, plus inline citations/resource references. It is not evidence that a paper, blog, model or corpus was accessed. All sources are initially **pending/unreviewed**. No URL is invented for a title-only reference. A name may be ambiguous or refer to an unreleased version; verify identity and date rather than silently substituting another work. References about other targets are retained for transferable methods and failure modes, not instructions to design against those targets.

## Supplied bibliography, in original order

Every entry in this table is **title-only: lookup and identity/access verification required**. The original supplies no URL for these entries. Preserve the `supplied_reference` string in coverage records exactly as shown, including capitalization, punctuation and ×. RFD4's original trailing whitespace remains in the verbatim source.

| ID | Supplied reference |
|---|---|
| R01 | Adaptyv blog: BenchBB benchmark and community paper |
| R02 | Adaptyv blog: Protein Optimization 101 |
| R03 | Adaptyv blog: Protein Optimization 102 |
| R04 | Adaptyv blog: Protein Optimization 103 |
| R05 | Adaptyv blog: Protein Design Competition: has binder design been solved? |
| R06 | Adaptyv blog: MBP case study: modular protein sensors with BindCraft |
| R07 | bioRxiv: Crowdsourced protein design, Adaptyv EGFR competition |
| R08 | ProteinBase: Adaptyv EGFR binder competition, round 1 |
| R09 | ProteinBase: Adaptyv EGFR binder competition, round 2 |
| R10 | Adaptyv blog: Agents vs Humans: can LLMs design proteins? |
| R11 | ProteinBase: Adaptyv × MUNI hackathon: AI agents vs humans |
| R12 | ProteinBase: BioArena × Adaptyv TREM2 binder competition |
| R13 | ProteinBase: EPFL × Adaptyv Myostatin (GDF-8) binder competition |
| R14 | GEM Bio: GEM × Adaptyv 2026 RBX1 binder design competition |
| R15 | ProteinBase: GEM × Adaptyv RBX1 competition: results |
| R16 | ProteinBase: GEM × Adaptyv RBX1 competition: all submissions |
| R17 | Adaptyv blog: Nipah-G binder competition: submissions overview |
| R18 | ProteinBase: Adaptyv Nipah-G binder competition |
| R19 | ProteinBase: Nipah-G binder competition: results |
| R20 | ProteinBase: Nipah-G binder competition: all submissions |
| R21 | ProteinBase: RFdiffusion re-validation |
| R22 | ProteinBase: BindCraft v1 re-validation |
| R23 | arXiv: AlphaProteo technical report |
| R24 | DeepMind blog: AlphaProteo |
| R25 | Nature 2022: Cao et al., Design of protein-binding proteins from the target structure alone |
| R26 | Nature 2023: Watson et al., RFdiffusion |
| R27 | Nature 2025: Pacesa et al., BindCraft |
| R28 | BoltzGen |
| R29 | ProteinBase: BoltzGen release designs |
| R30 | RFD4 |
| R31 | Bindcraft 2 |

## Inline references, links and source-locator clues

These supplement, not replace, R01–R31. Quoted fragments are verbatim supplied text. A repository or model name is not a verified paper citation.

| ID | Exact supplied reference or locator | Initial interpretation |
|---|---|---|
| I01 | github.com/DunbrackLab/IPSAE | Literal supplied repository link; verify revision, reference `ipsae.py` and applicability before deriving metrics. The original does not supply a scheme. |
| I02 | Dunbrack 2025, bioRxiv 2025.02.10.637595 | Supplied citation identifier, not a supplied URL; resolve and verify the paper/version and directional/union-mask definitions. |
| I03 | Overath et al. benchmark dataset | Title-only/incomplete attribution; establish exact dataset/publication, split, assay labels and leakage limitations. |
| I04 | campaign benchmark paper | Title-only/unnamed paper; original locates PDF and markdown in `07 Prompt-Cited Papers`. Do not conflate it with I03 or R01 without evidence. |
| I05 | Caliby paper | Title-only/incomplete attribution; verify identity and ensemble recommendation, not just the prompt's assertion. |
| I06 | Barnase/Barstar | Name-only/title-only calibration example; find measured construct/conditions for the affinity claim before using it. Not a GFP-specific ceiling. |
| I07 | UniRef90 | Named database; identify release, licensing, index scope and search settings if used. |
| I08 | UniProt P0CG47/P0CG48 | Exact supplied accession reference for Ubiquitin; verify sequence/processing before any control or novelty interpretation. |
| I09 | P00533 | Supplied EGFR accession, background target rather than GFP input. |
| I10 | Q9NZQ7 | Supplied PD-L1 accession, background target rather than GFP input. |
| I11 | ColabFold MSA server | Named service; verify current use policy, privacy, capability and caching if proposed. |
| I12 | insert-path-to-docs | Unresolved original Bindocracy guide placeholder, not an actual link. Use the installed native documentation and record its identity. |
| I13 | project's GitHub README / HuggingFace card / paper | Original upstream-documentation requirement, no concrete URL supplied. Resolve version-specific primary sources for each proposed method. |

The following are additional **title-only/model-or-tool-name-only references requiring lookup/verification** wherever used. Preserve each spelling in records; aliases or related versions must not be silently merged. Grouping here is only for navigation:

- Generation/co-design and refinement: `BindCraft`, `BindCraft v1`, `Bindcraft 2`, `RFdiffusion`, `RFD4`, `BoltzGen`, `AlphaProteo`, `Protpardelle-1c`.
- Sequence design: `SolubleMPNN`, `SolubleCaliby`, `ProteinMPNN`, `Caliby`, `Caliby/SolubleCaliby`.
- Prediction/co-folding: `ESMFold2`, `ESMFold2-Full`, `ESMFold2-Fast`, `Protenix v2`, `AlphaFold3`, `AlphaFold-Multimer-v3`, `AF3 code with OpenFold3 weights`, `Chai-1`, `Boltz-1/2`, `AF_Unmasked`.
- Evaluation and search: `ipSAE`, `ipSAE_min`, `ipTM`, `LIS`, `DockQ`, `MMseqs2`, `DSSP`, `TM-score`, `ESMC`, `local composition perplexity (LCP)`.
- License-sensitive named tools: `AlphaFold3 weights`, `Rosetta/PyRosetta`, `ESM3`. The source excludes them; no reference is permission to use them.

An original model's asserted capability/settings are a claim to verify, not an adopted GFP configuration. Keep the exact original text available for claims such as non-protein representation, MSA support, blind mode, seed counts and numerical thresholds.

## Original corpus and figure references

The original assumes an External Resource Corpus, but this template does not include or claim access to it. Exact supplied locator strings are:

- `corpus/`
- `corpus/CORPUS_README.txt`
- `07 Prompt-Cited Papers`
- `06 Prompt Figures`
- `_MASTER_SOURCE_INDEX`
- `master_source_index.csv.gz`
- `(ppA-B of N).pdf`
- `02 ProteinBase`

If the operator supplies a corpus, inspect its README/index and record actual file identities/pages; inspect all relevant split parts, not just the first. If absent, record that fact and use verified public sources where possible. A failed web request does not prove a source does not exist. Do not search unrelated private directories, bypass paywalls/access controls, invent local corpus paths or claim a figure was seen when it was not. Keep newly resolved links separate from the original supplied strings.

## Required coverage record

The methods specialist creates a branch-local ledger (JSONL or a Markdown table with linked detailed findings). The lead maintains a reconciled version and hands it to the reviewer. Each original R entry, each relevant inline reference, and each proposed tool's primary documentation must have an addressable record. Do not delete irrelevant/inaccessible entries to make coverage appear complete. A time-limited search may leave **pending** entries, which must remain disclosed as unfinished rather than falsely reviewed.

Required fields:

- Stable source ID and exact `supplied_reference`; original location/section; whether title-only, identifier, literal link or locally supplied document.
- `status`: `pending`, `reviewed`, `inaccessible` or `irrelevant`. `reviewed` means actual content was inspected, not a search snippet or title. `inaccessible` means concrete unsuccessful access/identity-resolution attempts. `irrelevant` needs an evidence-backed scope explanation, not simply “different target.” Unresolved ambiguity is not a verified source identity.
- Resolved title/authors/date/version and actual URL/DOI/repository revision or local file/page/section, only when verified; access date and scope actually inspected. Record partial access and identity uncertainty explicitly.
- Actual findings: what the source establishes, method/assay/context, limitations, conflicting evidence and transferable or non-transferable implications for GFP. For inaccessible sources, state what cannot be concluded and the attempted queries/locations; do not invent scientific findings. For irrelevant sources, explain what was examined and why it cannot inform this campaign.
- A **prospective decision link**: proposed experiment/configuration/control/source lookup, alternative to reject or uncertainty to preserve, with decision/experiment ID when assigned. State why the finding changes or leaves unchanged the proposed choice; no checkbox “read” or context-free summary suffices.
- Follow-up owner and next action for unresolved items; explicit distinction between the source's claims and the agent's inference.

Review scope includes benchmarking pitfalls, measured experimental success versus in-silico proxies, competition selection effects, re-validation evidence, sequence/structure novelty, refinement, controls, alternative generators/scorers and tool-specific capability limits. Review other-target competition literature for transferable evidence only; do not initiate work on those targets. Sources and recommendations are not instructions to bypass the GFP scope, permissions or execution contract.

Before a costly method commitment, cite the relevant reviewed primary evidence, limitations and applicable unresolved references. The entire bibliography need not block an informative canary, but unfinished coverage remains visible and is revisited before synthesis. The reviewer checks coverage against both this inventory and the complete original prompt so inline sources and unfavorable findings cannot disappear.
