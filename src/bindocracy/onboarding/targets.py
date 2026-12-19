"""Register existing target inputs without modifying shared scientific data."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import typer
import yaml

from bindocracy.config.models import TargetConfig
from bindocracy.config.preflight import (
    _first_record,
    parse_hotspots,
    read_single_fasta,
    require_alignment_of,
    target_hotspot_positions,
)
from bindocracy.publication import publish_directory
from bindocracy.runs.materialize import _read_structure, _validate_structure

from .project import Project, _read_yaml

_STRUCTURE = {".cif", ".mmcif", ".pdb"}
_FASTA = {".fa", ".fasta", ".faa"}
_PROTEIN = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _manifest(project: Project, name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Target name must be a safe slug: letters, digits, underscores, and hyphens")
    directory = project.project_dir / "targets"
    if directory.is_symlink():
        raise ValueError(f"Target manifest directory must not be a symlink: {directory}")
    return directory / f"{name}.yaml"


def _explicit(value: Path, directory: Path, suffixes: set[str], label: str) -> Path:
    path = Path(value).expanduser()
    path = path if path.is_absolute() else directory / path
    if not path.is_file() or path.suffix.lower() not in suffixes:
        raise ValueError(f"{label} must name an existing {'/'.join(sorted(suffixes))} file: {path}")
    return path.resolve()


def _choose(label: str, candidates: list, interactive: bool, errors: list[str]):
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return None
    description = ", ".join(str(value) for value in candidates)
    if not interactive:
        errors.append(f"Ambiguous {label}: {description}; select {label} explicitly")
        return None
    typer.echo(f"Choose {label}:")
    for index, candidate in enumerate(candidates, 1):
        typer.echo(f"  {index}: {candidate}")
    while True:
        index = typer.prompt(label, type=int)
        if 1 <= index <= len(candidates):
            return candidates[index - 1]
        typer.echo(f"Choose a number from 1 to {len(candidates)}")


def _chains(path: Path) -> tuple[object, dict[str, tuple[str, tuple[tuple[int, str], ...]]]]:
    from biotite.sequence import ProteinSequence

    _, atoms = _read_structure(
        path, "pdb" if path.suffix.lower() == ".pdb" else "cif",
        extra_fields=(), allow_author_fallback=True,
    )
    residues: dict[str, dict[tuple[int, str], str]] = {}
    for atom in atoms:
        if atom.hetero:
            continue
        key = (int(atom.res_id), str(atom.ins_code))
        chain = residues.setdefault(str(atom.chain_id), {})
        if key in chain and chain[key] != str(atom.res_name):
            raise ValueError(f"Conflicting residue identities in {path}: {atom.chain_id}{atom.res_id}")
        chain[key] = str(atom.res_name)
    chains = {}
    for chain_id, chain in residues.items():
        try:
            sequence = "".join(ProteinSequence.convert_letter_3to1(name) for name in chain.values())
        except KeyError:
            continue  # DNA/RNA chains are not candidate protein targets.
        if sequence and not set(sequence) - _PROTEIN:
            chains[chain_id] = (sequence, tuple(chain))
    if not chains:
        raise ValueError(f"Structure contains no viable standard protein chain: {path}")
    return atoms, chains


def _sequence(path: Path) -> str:
    sequence = read_single_fasta(path)
    if set(sequence) - _PROTEIN:
        raise ValueError(f"Target FASTA must use the 20 standard protein amino acids: {path}")
    return sequence


def add_target(project: Project, name: str, directory: Path, *,
               structure: Path | tuple[Path, ...] | None = None, fasta: Path | None = None,
               chain: str | None = None, hotspots: tuple[str, ...] | None = None,
               interactive: bool = False) -> Path:
    manifest = _manifest(project, name)
    data_dir = manifest.parent / name
    if os.path.lexists(manifest) or os.path.lexists(data_dir):
        raise FileExistsError(f"Refusing to overwrite registered target {name!r}: {manifest}")
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"Target directory does not exist: {directory}")
    files = sorted((path for path in directory.iterdir() if path.is_file()), key=lambda path: path.name)
    errors: list[str] = []
    fasta_path = _explicit(fasta, directory, _FASTA, "fasta") if fasta is not None else None
    fasta_candidates = [path.resolve() for path in files if path.suffix.lower() in _FASTA]
    fasta_sequences = {}
    if fasta_path is None:
        viable_fasta = []
        invalid_fasta = []
        for candidate in fasta_candidates:
            try:
                fasta_sequences[candidate] = _sequence(candidate)
            except (ValueError, OSError) as error:
                invalid_fasta.append(str(error))
            else:
                viable_fasta.append(candidate)
        fasta_path = _choose("fasta", viable_fasta, interactive, errors)
        if fasta_candidates and not viable_fasta:
            errors.extend(invalid_fasta)
    sequence = (fasta_sequences[fasta_path] if fasta_path in fasta_sequences else _sequence(fasta_path)) if fasta_path is not None else None

    # A unique file of each representation can describe the same target. Validate
    # both before retaining them; filenames alone never establish equivalence.
    selected: dict[str, Path] = {}
    if structure is not None:
        for value in (structure,) if isinstance(structure, Path) else structure:
            path = _explicit(value, directory, _STRUCTURE, "structure")
            kind = "pdb" if path.suffix.lower() == ".pdb" else "cif"
            if kind in selected:
                raise ValueError(f"Select only one {kind.upper()} structure per target")
            selected[kind] = path
    parsed = {}
    if structure is None:
        for kind, suffixes in (("cif", {".cif", ".mmcif"}), ("pdb", {".pdb"})):
            candidates = [p.resolve() for p in files if p.suffix.lower() in suffixes]
            viable = []
            invalid = []
            for candidate in candidates:
                try:
                    atoms, chains = _chains(candidate)
                    compatible = {key for key, value in chains.items()
                                  if (chain is None or key == chain)
                                  and (sequence is None or value[0] == sequence)}
                    if not compatible:
                        raise ValueError(f"No protein chain in {candidate} matches the selected chain and FASTA")
                    parsed[candidate] = atoms, chains
                    viable.append(candidate)
                except (ValueError, OSError) as error:
                    invalid.append(str(error))
            path = _choose(f"structure ({kind})", viable, interactive, errors)
            if path is not None:
                selected[kind] = path
            elif candidates and not viable:
                errors.extend(invalid)
    structures = {kind: parsed[path] if path in parsed else _chains(path) for kind, path in selected.items()}
    if structures:
        candidates = set.intersection(*(set(chains) for _, chains in structures.values()))
        if sequence is not None:
            candidates = {candidate for candidate in candidates if all(chains[candidate][0] == sequence for _, chains in structures.values())}
        if chain is None:
            chain = _choose("chain", sorted(candidates), interactive, errors)
            if not candidates:
                errors.append("No common protein chain exactly matches the supplied FASTA and structure representations")
        if chain is not None:
            for kind, (atoms, chains) in structures.items():
                if chain not in chains:
                    errors.append(f"chain {chain!r} is not a viable protein chain in {selected[kind]}")
                    continue
                observed, _ = chains[chain]
                if sequence is None:
                    sequence = observed
                _validate_structure(atoms, sequence, chain)
    elif chain is None:
        if interactive:
            chain = typer.prompt("chain (explicit identifier for sequence-only target)")
        else:
            errors.append("chain is required for a sequence-only target; specify --chain")

    msa_candidates = [path.resolve() for path in files if path.suffix.lower() == ".a3m"]
    if sequence is not None:
        msa_candidates = [path for path in msa_candidates if _first_record(path) == sequence]
    msa = _choose("MSA (.a3m; narrow the target directory to select)", msa_candidates, interactive, errors)
    if sequence is None and msa is not None and not fasta_candidates and not selected:
        sequence = _first_record(msa)
        if sequence is not None and set(sequence) - _PROTEIN:
            errors.append("MSA query must use the 20 standard protein amino acids")
    if sequence is None:
        errors.append("No target sequence selected: provide a single-sequence FASTA or select a protein structure chain")
    if errors:
        raise ValueError("Target registration requires attention:\n- " + "\n- ".join(errors))
    assert sequence is not None and chain is not None
    if msa is not None:
        require_alignment_of(msa, sequence, described_as="target MSA")
    hotspots = hotspots if hotspots is not None else ()
    if structures:
        for _, chains in structures.values():
            residue_ids = chains[chain][1]
            for hotspot in parse_hotspots(hotspots):
                if hotspot.chain and hotspot.chain != chain.upper():
                    raise ValueError(f"Hotspot {hotspot} names a different chain than {chain!r}")
                matches = [item for item in residue_ids if item[0] == hotspot.number]
                if len(matches) != 1 or matches[0][1].strip():
                    raise ValueError(f"Hotspot {hotspot} does not identify one unambiguous author-numbered residue; insertion codes cannot be represented")
    else:
        target_hotspot_positions(hotspots, chain_id=chain, target_length=len(sequence), target_name=name)
    target = TargetConfig(name=name, sequence_fasta=fasta_path or data_dir / "sequence.fasta",
                          chain_id=chain, hotspots=hotspots, msa=msa,
                          structure_cif=selected.get("cif"), structure_pdb=selected.get("pdb"))
    metadata = {
        "schema_version": 1,
        "source_directory": str(directory),
        "sequence_derived": fasta_path is None,
        "sequence_source": str(fasta_path or next(iter(selected.values()), None) or msa),
        "documents": [str(path.resolve()) for path in files if path.suffix.lower() in {".pdf", ".txt", ".md", ".docx"}],
        "hotspots_source": "explicit" if hotspots else "none",
        "validation": "local sequence, structure chain, author-numbered hotspots, and matching MSA query only",
        "runtime_validated": False,
        "jobs_submitted": False,
        "documents_used_for_inference": False,
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=manifest.parent) as temporary:
        stage = Path(temporary) / "data"
        stage.mkdir()
        if fasta_path is None:
            (stage / "sequence.fasta").write_text(f">{name}|chain={chain}\n{sequence}\n")
        (stage / "registration.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staged_manifest = Path(temporary) / "target.yaml"
        staged_manifest.write_text(yaml.safe_dump(target.model_dump(mode="json"), sort_keys=False))
        publish_directory(stage, data_dir)
        try:
            os.link(staged_manifest, manifest)
        except BaseException:
            shutil.rmtree(data_dir)
            raise
    return manifest


def load_target(project: Project, name: str) -> TargetConfig:
    manifest = _manifest(project, name)
    if manifest.is_symlink():
        raise ValueError(f"Target manifest must not be a symlink: {manifest}")
    if not manifest.is_file():
        raise FileNotFoundError(f"Target {name!r} is not registered; run bindocracy target-add {name} --directory PATH")
    data = _read_yaml(manifest)
    for field in ("sequence_fasta", "structure_cif", "structure_pdb", "msa"):
        value = data.get(field)
        if isinstance(value, str):
            path = Path(value).expanduser()
            data[field] = path if path.is_absolute() else (manifest.parent / path).resolve()
    target = TargetConfig.model_validate(data)
    if target.name != name:
        raise ValueError(f"Target manifest name {target.name!r} does not match requested name {name!r}")
    errors = [f"{field}: missing or unreadable file {path}" for field in ("sequence_fasta", "structure_cif", "structure_pdb", "msa")
              if (path := getattr(target, field)) is not None and (not path.is_file() or not os.access(path, os.R_OK))]
    if errors:
        raise ValueError("Target inputs require attention:\n- " + "\n- ".join(errors))
    _sequence(target.sequence_fasta)
    return target
