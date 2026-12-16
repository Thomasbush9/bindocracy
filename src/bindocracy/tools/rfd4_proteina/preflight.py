"""What must be true before RFD4-Proteina touches a GPU.

Everything the run designs against lives inside one condition-spec file -- the target structure, the
contig that fixes the binder length, and the epitope -- and `rfd4-generate` has no flag that can
override any of it. So this is where a spec is checked against the campaign it claims to belong to.

Two of these checks exist because the failure they catch is silent rather than loud:

* **`res_id` is `label_seq_id`, not `auth_seq_id`.** RFD4 resolves residue ids in both `contig` and
  `conditions` against the mmCIF's label numbering, while `target.hotspots` is author numbering,
  which is what a crystal structure publishes. Where the two disagree, an epitope written in author
  numbering lands on different residues and the run generates, writes and collects normally against
  the wrong patch. The mapping is read from the structure and checked rather than assumed.
* **A relative `input:` resolves against the spec's own directory** (`load_example_input` in
  `rfproteina/inference_utils/condition_spec.py` takes `spec_dir`). The harness archives the spec
  into `provenance/` and runs it from there, so a relative path would resolve beside the copy
  instead of beside the original. Absolute is required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from bindocracy.config.models import GeneralConfig
from bindocracy.config.preflight import (
    ConfigPreflightError,
    parse_hotspots,
    read_single_fasta,
)
from bindocracy.tools.rfd4_proteina.config import RFD4ProteinaConfig

# RFD4 rejects any other key in an example, so rejecting them here costs a second instead of a
# queue wait. `rproteina/inference_utils/condition_spec.py:_CONDITION_SPEC_EXAMPLE_KEYS`.
SPEC_EXAMPLE_KEYS = frozenset({"input", "input_as_annotated_cif", "contig", "conditions"})

# The condition that carries an epitope. Its long form is `hotspot`; both are accepted upstream.
HOTSPOT_CONDITIONS = ("C_HOT", "hotspot")

# The weight files `load_pretrained_bundle` actually opens. The rest of an `hf download` snapshot is
# provenance, and its absence is not a blocker.
CHECKPOINT_FILES = ("config.json", "model.safetensors")

# `sel('<chain>/<res_name>/<res_id>')`, optionally with a fourth atom-name field. Only the path
# form is checkable here; a Python boolean query is refused for an epitope.
_SELECTOR = re.compile(r"^\s*sel\(\s*(['\"])(?P<path>.+?)\1\s*\)\s*$")
# `84`, `[68,99,155]`, `[1-30, 120-150]`, `*`.
_RESIDUE_LIST = re.compile(r"^\[(?P<body>[\d\s,\-]+)\]$")
_RANGE = re.compile(r"^(?P<start>\d+)\s*-\s*(?P<end>\d+)$")

# Contig segments. A preserved segment names a chain and a residue range in the input; an
# expandable one is what the model builds, and is where the binder length is stated.
_PRESERVED = re.compile(r"^(?P<chain>[A-Za-z])(?P<start>\d+)-(?P<end>\d+)$")
_NAMED_FIXED = re.compile(r"^(?P<name>\w+):(?P<length>\d+)$")
_NAMED_RANGE = re.compile(r"^(?P<name>\w+):(?P<low>\d+)-(?P<high>\d+)$")
_UNNAMED_FIXED = re.compile(r"^(?P<length>\d+)(?P<kind>[PRD])?$")
_UNNAMED_RANGE = re.compile(r"^(?P<low>\d+)-(?P<high>\d+)(?P<kind>[PRD])?$")


@dataclass(frozen=True)
class RFD4ProteinaPreflight:
    """What the plan and the launch need, established before anything is submitted."""

    # The whole spec, folded into the stored config so the database holds the science.
    spec: dict
    example_name: str
    contig: str
    # The run manifest digests the target from this, so every tool's preflight carries it.
    target_sequence: str
    binder_min_length: int
    binder_max_length: int
    # The campaign epitope as authored, and as RFD4 will read it. Both are recorded: the first is
    # what a person asked for, the second is what the model was conditioned on.
    hotspots: tuple[str, ...]
    hotspot_label_ids: tuple[int, ...]
    input_files: tuple[tuple[str, Path], ...]

    @property
    def target_length(self) -> int:
        return len(self.target_sequence)


def preflight_rfd4_proteina(
    general: GeneralConfig, model: RFD4ProteinaConfig
) -> RFD4ProteinaPreflight:
    """Check the environment, the checkpoint bundle, the spec, and above all the epitope."""
    # The upstream inference config defaults hardware.ngpus_per_node_ to 1;
    # this launcher intentionally does not change it or enable distributed inference.
    if model.resources.gpus != 1:
        raise ConfigPreflightError(
            "RFD4-Proteina requires resources.gpus=1; use sampling.jobs for parallel tasks"
        )
    for label, path in (
        ("spec.template", model.spec.template),
        ("runtime.container", model.runtime.container),
        ("target.sequence_fasta", general.target.sequence_fasta),
    ):
        _require_literal_path(path, label)
    for bind_path in (model.runtime.checkpoint_dir, model.runtime.node_tmp_root):
        require_bind_path(bind_path)
        require_bind_path(bind_path.resolve())
    if model.runtime.node_tmp_root.exists() and not model.runtime.node_tmp_root.is_dir():
        raise ConfigPreflightError(
            f"RFD4-Proteina runtime.node_tmp_root is not a directory: {model.runtime.node_tmp_root}"
        )
    _require_container(model)
    _require_checkpoint(model)
    structure = _require_structure(general)
    try:
        target_sequence = read_single_fasta(general.target.sequence_fasta)
    except (OSError, UnicodeError) as error:
        raise ConfigPreflightError(
            f"cannot read target FASTA {general.target.sequence_fasta}: {error}"
        ) from error
    target_length = len(target_sequence)

    spec = _load_spec(model.spec.template)
    example_name, example = _require_single_example(spec, model.spec.template)
    _require_known_keys(example, example_name, model.spec.template)
    _require_input_is_target(example, example_name, model.spec.template, structure)

    contig = _require_contig(example, example_name, model.spec.template)
    chain = general.target.chain_id.upper()
    _require_preserved_target(contig, chain, target_length, model.spec.template)
    binder_min, binder_max = _binder_length(contig, model.spec.template)

    label_of_auth = _label_numbering(structure, chain)
    hotspot_label_ids = _require_hotspots(
        general, example, example_name, model.spec.template, label_of_auth, chain
    )

    return RFD4ProteinaPreflight(
        spec=spec,
        example_name=example_name,
        contig=contig,
        target_sequence=target_sequence,
        binder_min_length=binder_min,
        binder_max_length=binder_max,
        hotspots=tuple(general.target.hotspots),
        hotspot_label_ids=hotspot_label_ids,
        input_files=(("structure_cif", structure),),
    )


def _require_literal_path(path: Path, label: str) -> None:
    if not path.is_absolute() or "${" in str(path) or any(ord(c) < 32 for c in str(path)):
        raise ConfigPreflightError(
            f"RFD4-Proteina {label} must be an absolute, literal path "
            f"(environment variables are not expanded): {path}"
        )


def require_bind_path(path: Path) -> None:
    """Refuse paths Singularity's src:dest:opts bind grammar cannot represent."""
    _require_literal_path(path, "bind path")
    if any(char in str(path) for char in (":", ",")):
        raise ConfigPreflightError(
            f"RFD4-Proteina bind path cannot contain ':' or ',': {path}"
        )


def _require_container(model: RFD4ProteinaConfig) -> None:
    if not model.runtime.container.is_file():
        raise ConfigPreflightError(
            f"RFD4-Proteina container not found: {model.runtime.container}"
        )


def _require_checkpoint(model: RFD4ProteinaConfig) -> None:
    """A staged bundle, not a repo id.

    `load_pretrained_bundle` treats an existing directory as the bundle and anything else as a
    Hugging Face repo id to download. The run is offline, so a missing or half-staged directory
    would fail inside the container minutes in -- or, with network, quietly fetch something the
    config does not pin.
    """
    directory = model.runtime.checkpoint_dir
    if not directory.is_dir():
        raise ConfigPreflightError(
            f"RFD4-Proteina checkpoint_dir is not a directory: {directory}\n"
            "It must be a staged Hugging Face bundle "
            "(`hf download nvidia/RFD4-Proteina --revision <rev> --local-dir <dir>`). "
            "A path that does not exist is treated as a repo id and downloaded, which "
            "the run's HF_HUB_OFFLINE=1 then fails on."
        )
    missing = [name for name in CHECKPOINT_FILES if not (directory / name).is_file()]
    if missing:
        raise ConfigPreflightError(
            f"RFD4-Proteina checkpoint bundle {directory} is missing "
            f"{', '.join(missing)}; the loader refuses it as not an RFD4 model bundle"
        )
    # A Hub cache snapshot may link ../../blobs outside this mount. Require
    # the staged --local-dir bundle rather than relying on a system-wide bind.
    resolved = directory.resolve()
    external = [
        name for name in CHECKPOINT_FILES
        if not (directory / name).resolve().is_relative_to(resolved)
    ]
    if external:
        raise ConfigPreflightError(
            f"RFD4-Proteina checkpoint bundle {directory} has file(s) linking outside "
            f"the bundle: {', '.join(external)}. Stage a self-contained --local-dir "
            "bundle; only checkpoint_dir is mounted inside the container."
        )


def _require_structure(general: GeneralConfig) -> Path:
    """RFD4 builds its target from an mmCIF, and reads residue ids out of it."""
    structure = general.target.structure_cif
    if structure is None:
        raise ConfigPreflightError(
            "RFD4-Proteina designs against a target structure, but the campaign sets no "
            "target.structure_cif. Its contig and its epitope are both written as residue "
            "ids against that file."
        )
    _require_literal_path(structure, "target.structure_cif")
    if not structure.is_file():
        raise ConfigPreflightError(f"target.structure_cif not found: {structure}")
    return structure


def _load_spec(path: Path) -> dict:
    if not path.is_file():
        raise ConfigPreflightError(f"RFD4-Proteina condition spec not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text())
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ConfigPreflightError(
            f"cannot read RFD4-Proteina condition spec {path}: {error}"
        ) from error
    if not isinstance(loaded, dict) or not loaded:
        raise ConfigPreflightError(
            f"RFD4-Proteina condition spec {path} must be a mapping of example name to example"
        )
    return loaded


def _require_single_example(spec: dict, path: Path) -> tuple[str, dict]:
    """One example per run.

    `num_replicates` is applied per example, so a spec with two of them produces twice the designs
    a task was planned for -- and the plan, the shape check and `n_requested` would all be wrong
    without any of them noticing.
    """
    if len(spec) != 1:
        raise ConfigPreflightError(
            f"RFD4-Proteina condition spec {path} declares {len(spec)} examples "
            f"({', '.join(sorted(map(str, spec)))}); exactly one is supported, because "
            "num_replicates is per example and a run is planned for one target"
        )
    name, example = next(iter(spec.items()))
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in {".", "..", "global_args"}
        or any(char in name for char in ("/", "\\", "\0"))
    ):
        raise ConfigPreflightError(
            f"RFD4-Proteina example name {name!r} in {path} must be a nonempty "
            "string naming one output directory, not a path or global_args"
        )
    if not isinstance(example, dict):
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} must be a mapping"
        )
    return name, example


def _require_known_keys(example: dict, name: str, path: Path) -> None:
    unknown = sorted(set(map(str, example)) - SPEC_EXAMPLE_KEYS)
    if unknown:
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} sets unrecognized field(s) "
            f"{', '.join(unknown)}; allowed: {', '.join(sorted(SPEC_EXAMPLE_KEYS))}.\n"
            "RFD4 rejects these itself -- this refuses now rather than after the queue wait."
        )


def _require_input_is_target(example: dict, name: str, path: Path, structure: Path) -> None:
    """The spec's structure must be the campaign's, by absolute path.

    A spec naming another structure designs against the wrong protein and the output looks
    entirely normal. And a relative path resolves against the spec's directory, which is
    `provenance/` once the harness has archived it -- so it would miss, or find something else.
    """
    raw = example.get("input")
    if raw is None:
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} sets no `input`; it designs "
            "against a target structure"
        )
    if isinstance(raw, (list, tuple)):
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} gives {len(raw)} `input` paths; "
            "one campaign target means one structure"
        )
    if not isinstance(raw, str) or not raw:
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} must set `input` to one path string"
        )
    annotated = example.get("input_as_annotated_cif", False)
    if not isinstance(annotated, bool):
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path}: input_as_annotated_cif must be boolean"
        )
    candidate = Path(raw)
    if not candidate.is_absolute():
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} sets a relative `input` "
            f"({candidate}). RFD4 resolves it against the spec's own directory, and the "
            "harness runs the spec from its archived copy under provenance/, so it must "
            "be absolute."
        )
    require_bind_path(candidate)
    require_bind_path(candidate.resolve())
    if not candidate.is_file():
        raise ConfigPreflightError(f"RFD4-Proteina input structure not found: {candidate}")
    if candidate.resolve() != structure.resolve():
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} designs against {candidate}, but "
            f"the campaign target is {structure}.\n"
            "A spec pointing elsewhere designs against the wrong protein and its output "
            "looks entirely normal."
        )


def _require_contig(example: dict, name: str, path: Path) -> str:
    contig = example.get("contig")
    if not isinstance(contig, str) or not contig.strip():
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} sets no `contig`; it is the only "
            "place the binder length is stated"
        )
    return contig.strip()


def _contig_segments(contig: str) -> list[str]:
    """The segments of a contig, with chainbreaks dropped."""
    return [
        segment.strip()
        for segment in contig.split(",")
        if segment.strip() and not segment.strip().startswith("/")
    ]


def _require_preserved_target(
    contig: str, chain: str, target_length: int, path: Path
) -> None:
    """At least one preserved segment, on the campaign's chain, inside the target.

    RFD4 refuses an all-expandable contig itself. What it does not refuse is a preserved segment
    naming a chain the input does not have, or running past the end of it: that trims the target
    silently, and a binder designed against a fragment is not a binder against this target.
    """
    preserved = [
        match
        for match in (_PRESERVED.match(segment) for segment in _contig_segments(contig))
        if match is not None
    ]
    if not preserved:
        raise ConfigPreflightError(
            f"RFD4-Proteina contig {contig!r} in {path} has no preserved segment. "
            "RFD4 requires at least one, and for a binder run it is the target "
            "(for example 'A1-201, /0, BINDER:75')."
        )
    wrong_chain = sorted(
        {
            match.group("chain").upper()
            for match in preserved
            if match.group("chain").upper() != chain
        }
    )
    if wrong_chain:
        raise ConfigPreflightError(
            f"RFD4-Proteina contig {contig!r} in {path} preserves chain(s) "
            f"{', '.join(wrong_chain)} but the campaign target chain is {chain!r}"
        )
    for match in preserved:
        start, end = int(match.group("start")), int(match.group("end"))
        if start > end or start < 1 or end > target_length:
            raise ConfigPreflightError(
                f"RFD4-Proteina contig {contig!r} in {path} preserves "
                f"{match.group(0)}, which is not inside the target's 1..{target_length} "
                "residues. A contig that trims the target designs against a fragment."
            )


def _binder_length(contig: str, path: Path) -> tuple[int, int]:
    """The binder length, summed over the contig's expandable segments.

    No harness field carries it and no CLI flag can override it, so it is read here and recorded
    on the run -- otherwise the database cannot say how long the designs it holds were asked to be.
    """
    low = high = 0
    found = False
    for segment in _contig_segments(contig):
        if _PRESERVED.match(segment):
            continue
        for pattern, lo_key, hi_key in (
            (_NAMED_RANGE, "low", "high"),
            (_NAMED_FIXED, "length", "length"),
            (_UNNAMED_RANGE, "low", "high"),
            (_UNNAMED_FIXED, "length", "length"),
        ):
            match = pattern.match(segment)
            if match is not None:
                segment_low = int(match.group(lo_key))
                segment_high = int(match.group(hi_key))
                if segment_low < 1 or segment_high < segment_low:
                    raise ConfigPreflightError(
                        f"RFD4-Proteina contig {contig!r} in {path} has an invalid "
                        f"binder segment {segment!r}; lengths must be positive and ordered"
                    )
                low += segment_low
                high += segment_high
                found = True
                break
        else:
            raise ConfigPreflightError(
                f"RFD4-Proteina contig {contig!r} in {path} has a segment this harness "
                f"cannot read: {segment!r}. Expected a preserved segment (A1-201), a "
                "named expandable one (BINDER:75, E1:2-20), or an unnamed one (50-120, 10R)."
            )
    if not found:
        raise ConfigPreflightError(
            f"RFD4-Proteina contig {contig!r} in {path} builds nothing: it has no "
            "expandable segment, so the run would design no binder"
        )
    return low, high


def _label_numbering(structure: Path, chain: str) -> dict[int, int]:
    """`auth_seq_id` -> `label_seq_id` for one chain of the target mmCIF.

    The mapping RFD4 applies implicitly and nothing downstream re-checks. Read from `_atom_site`
    rather than from `entity_poly`, because it is the per-atom rows that carry both numberings.
    """
    from biotite import DeserializationError, InvalidFileError
    from biotite.structure.io import pdbx

    try:
        block = pdbx.CIFFile.read(structure).block
        site = block["atom_site"]
        columns = {name: column.as_array(str) for name, column in site.items()}
    except (
        OSError, UnicodeError, DeserializationError, InvalidFileError,
        ValueError, KeyError, IndexError,
    ) as error:
        raise ConfigPreflightError(
            f"RFD4-Proteina cannot read {structure}: {error}"
        ) from error

    required = ("label_seq_id", "auth_seq_id", "auth_asym_id")
    missing = [name for name in required if name not in columns]
    if missing:
        raise ConfigPreflightError(
            f"target mmCIF {structure} lacks _atom_site.{', _atom_site.'.join(missing)}, "
            "so the campaign's author numbering cannot be mapped onto the label numbering "
            "RFD4 reads residue ids in"
        )

    models = columns.get("pdbx_PDB_model_num")
    mapping: dict[int, int] = {}
    conflicts: set[int] = set()
    for index, asym in enumerate(columns["auth_asym_id"]):
        # The first model only; a multi-model file is one structure sampled repeatedly.
        if models is not None and models[index] != models[0]:
            continue
        if asym.upper() != chain:
            continue
        label, auth = columns["label_seq_id"][index], columns["auth_seq_id"][index]
        # A nonpolymer row carries `.` for label_seq_id, which is legal and has no sequence
        # position to map onto.
        if not label.lstrip("-").isdigit() or not auth.lstrip("-").isdigit():
            continue
        auth_number, label_number = int(auth), int(label)
        if mapping.setdefault(auth_number, label_number) != label_number:
            conflicts.add(auth_number)
    if conflicts:
        raise ConfigPreflightError(
            f"target mmCIF {structure} maps author residue(s) "
            f"{', '.join(str(number) for number in sorted(conflicts))} in chain {chain!r} "
            "onto more than one label_seq_id, so an epitope cannot be mapped unambiguously"
        )
    if not mapping:
        raise ConfigPreflightError(
            f"target mmCIF {structure} has no polymer rows for chain {chain!r}"
        )
    return mapping


def _require_hotspots(
    general: GeneralConfig,
    example: dict,
    name: str,
    path: Path,
    label_of_auth: dict[int, int],
    chain: str,
) -> tuple[int, ...]:
    """The spec's epitope must be the campaign's, in the numbering RFD4 reads.

    RFD4 can express an epitope, so by the contract's rule it either designs against the
    campaign's or the run is refused. Both halves of that are silent failures otherwise: a spec
    with no `C_HOT` generates perfectly good binders against the whole surface, and a `C_HOT`
    written in author numbering conditions on whichever residues happen to share those label ids.
    """
    conditions = example.get("conditions")
    if conditions is None:
        conditions = {}
    if not isinstance(conditions, dict):
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} has a `conditions` that is not a mapping"
        )
    present = [key for key in HOTSPOT_CONDITIONS if key in conditions]
    spec_ids = _selected_residues(conditions, present, name, path)
    campaign = parse_hotspots(general.target.hotspots)

    if not campaign:
        if spec_ids:
            raise ConfigPreflightError(
                f"RFD4-Proteina example {name!r} in {path} conditions on epitope residues "
                f"{sorted(spec_ids)}, but the campaign sets target.hotspots: []. A run that "
                "designs against a patch is not comparable with one that designs against the "
                "whole surface."
            )
        return ()

    wrong_chain = sorted({spot.chain for spot in campaign if spot.chain and spot.chain != chain})
    if wrong_chain:
        raise ConfigPreflightError(
            f"target.hotspots names chain(s) {', '.join(wrong_chain)} but the target chain "
            f"is {chain!r}; an epitope on another chain is not this target's epitope"
        )

    unmapped = sorted({spot.number for spot in campaign if spot.number not in label_of_auth})
    if unmapped:
        raise ConfigPreflightError(
            f"hotspot(s) {unmapped} are not residues of chain {chain!r} in "
            f"{general.target.structure_cif}, so they cannot be mapped onto the "
            "label_seq_id numbering RFD4 reads `res_id` in.\n"
            "Refusing rather than passing them through: an epitope that resolves to "
            "nothing leaves the run conditioned on no epitope at all, and it looks "
            "entirely normal."
        )

    expected = {label_of_auth[spot.number] for spot in campaign}
    if not present:
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} sets no {HOTSPOT_CONDITIONS[0]}, but "
            f"the campaign's epitope is {', '.join(str(spot) for spot in campaign)}.\n"
            "RFD4 can express an epitope, so it either designs against the campaign's or "
            "the run is refused. Anything a spec does not mention is not provided: a "
            "missing C_HOT is a run against the whole surface, not a weaker epitope."
        )
    if spec_ids != expected:
        authored = ", ".join(str(spot) for spot in campaign)
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} conditions on label residues "
            f"{sorted(spec_ids)}, but the campaign's epitope {authored} is label residues "
            f"{sorted(expected)} in {general.target.structure_cif}.\n"
            "Note RFD4 reads `res_id` as label_seq_id, not auth_seq_id: an epitope copied "
            "from author numbering conditions on different residues and still produces a "
            "normal-looking run."
        )
    return tuple(sorted(expected))


def _selected_residues(
    conditions: dict, present: list[str], name: str, path: Path
) -> set[int]:
    """Every residue id an epitope condition selects, across its selectors."""
    selected: set[int] = set()
    for key in present:
        entries = conditions[key]
        if not isinstance(entries, dict):
            raise ConfigPreflightError(
                f"RFD4-Proteina example {name!r} in {path}: `{key}` must map a value to its "
                "selectors, as in `C_HOT: {true: [{select: \"sel('A/*/84')\"}]}`"
            )
        for value, selectors in entries.items():
            if not isinstance(selectors, list) or any(
                not isinstance(selector, dict)
                or not isinstance(selector.get("select"), str)
                for selector in selectors
            ):
                raise ConfigPreflightError(
                    f"RFD4-Proteina example {name!r} in {path}: `{key}` selectors "
                    "must be a list of mappings with a string `select`"
                )
            if value is False:
                # `hotspot: false` marks residues as explicitly not an epitope, which is not an
                # epitope to compare against the campaign's.
                continue
            for selector in selectors:
                selected |= _residues_of(selector["select"], key, name, path)
    return selected


def _residues_of(expression: str, key: str, name: str, path: Path) -> set[int]:
    """The residue ids one `sel(...)` path selects.

    Only the path form is read. A Python boolean query (`res_name == 'BINDER'`) is a perfectly
    good selector that this cannot evaluate, and guessing at it would be worse than refusing: the
    whole point of the check is that the epitope is the campaign's.
    """
    match = _SELECTOR.match(expression)
    if match is None:
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} selects `{key}` with "
            f"{expression!r}, which is not a `sel('chain/res_name/res_id')` path.\n"
            "The epitope has to be checkable against the campaign's, so a boolean-query "
            "selector is refused here rather than trusted."
        )
    fields = [field.strip() for field in match.group("path").split("/")]
    if not 3 <= len(fields) <= 4:
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} selects `{key}` with "
            f"{expression!r}; expected chain/res_name/res_id, optionally /atom_name"
        )
    residue = fields[2]
    if residue in {"*", ""}:
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} selects `{key}` over every residue "
            f"of chain {fields[0]!r} ({expression!r}). An epitope is specific residues; "
            "conditioning on all of them is conditioning on none."
        )
    return _residue_ids(residue, expression, key, name, path)


def _residue_ids(residue: str, expression: str, key: str, name: str, path: Path) -> set[int]:
    if residue.isdigit():
        return {int(residue)}
    listed = _RESIDUE_LIST.match(residue)
    if listed is None:
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} selects `{key}` with "
            f"{expression!r}; its residue field must be a number, or a bracketed list "
            "or range such as [68,99,155] or [1-30, 120-150]"
        )
    ids: set[int] = set()
    for item in listed.group("body").split(","):
        token = item.strip()
        if not token:
            continue
        if token.isdigit():
            ids.add(int(token))
            continue
        spanned = _RANGE.match(token)
        if spanned is None:
            raise ConfigPreflightError(
                f"RFD4-Proteina example {name!r} in {path} selects `{key}` with "
                f"{expression!r}; {token!r} is neither a residue number nor a range"
            )
        start, end = int(spanned.group("start")), int(spanned.group("end"))
        if start > end:
            raise ConfigPreflightError(
                f"RFD4-Proteina example {name!r} in {path} selects `{key}` with "
                f"{expression!r}; the range {token!r} runs backwards"
            )
        ids.update(range(start, end + 1))
    if not ids:
        raise ConfigPreflightError(
            f"RFD4-Proteina example {name!r} in {path} selects `{key}` with "
            f"{expression!r}, which names no residues"
        )
    return ids
