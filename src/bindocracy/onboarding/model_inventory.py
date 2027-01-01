"""Bounded, read-only discovery of Mosaic model assets in a configured cache."""
from __future__ import annotations

import json
import os
import stat
from importlib.resources import files
from pathlib import Path
from typing import get_args

from bindocracy.tools.scorer.config import (
    ACCEPTS_TARGET_MSA,
    DEPRECATED_MODELS,
    PROTENIX_VARIANT,
    ScorerRuntime,
    ScoringModelName,
)


def _file_present(path: Path) -> bool:
    """Follow linked legacy caches, but never deserialize or hash model data."""
    try:
        info = path.stat()
        return stat.S_ISREG(info.st_mode) and info.st_size > 0 and os.access(path, os.R_OK)
    except OSError:
        return False


def _snapshot(root: Path, relative: str, revisions: dict[str, str | None]) -> Path | None:
    """Resolve a known HF repository's active ref without enumerating snapshots."""
    repository, separator, remainder = relative.partition("/snapshots/")
    if not separator:
        return root / relative
    if repository not in revisions:
        ref = root / repository / "refs/main"
        if not _file_present(ref):
            revisions[repository] = None
            return None
        try:
            with ref.open() as stream:
                revision = stream.read(129).strip()
            revisions[repository] = (
                revision if len(revision) == 40
                and all(character in "0123456789abcdef" for character in revision) else None
            )
        except (OSError, UnicodeError):
            revisions[repository] = None
    revision = revisions[repository]
    if revision is None:
        return None
    return root / repository / "snapshots" / revision / remainder.split("/", 1)[1]


def _archive_present(root: Path, relative: str) -> bool:
    # These are the only archives used by Mosaic scorer bundles. Empty cache
    # directories and a lone AF2 checkpoint must not advertise a complete model.
    if relative == "alphafold/params":
        return all(
            _file_present(root / relative / f"params_model_{index}{suffix}.npz")
            for suffix in ("", "_ptm", "_multimer_v3") for index in range(1, 6)
        )
    if relative == "boltz/mols":
        return all(
            _file_present(root / relative / f"{residue}.pkl")
            for residue in (
                "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
            )
        )
    return False


def scorer_models(runtime: ScorerRuntime | dict) -> list[dict]:
    """List complete local weight sets, not runtime/GPU/inference qualification.

    Only manifest paths, fixed archive members and HF ``refs/main`` are read.
    Managed download receipts are deliberately unnecessary: existing linked
    caches are equally usable. No model code is imported and no weights opened.
    """
    weights = runtime.get("weights") if isinstance(runtime, dict) else runtime.weights
    if not weights:
        return []
    root = Path(weights).expanduser()
    bundles = json.loads(
        files("bindocracy.provisioning").joinpath("weight-bundles.json").read_text()
    )
    revisions: dict[str, str | None] = {}
    present: dict[str, dict] = {}
    for bundle_name, bundle in bundles.items():
        name, _, variant = bundle_name.partition("-")
        if (bundle["tool"] != "scorer" or name not in get_args(ScoringModelName)
                or name in DEPRECATED_MODELS):
            continue
        if variant and (name != "protenix" or variant not in get_args(PROTENIX_VARIANT)):
            continue
        complete = True
        for asset in bundle["assets"]:
            relative = asset["path"]
            if asset["type"] == "archive":
                ready = _archive_present(root, relative)
            else:
                path = _snapshot(root, relative, revisions)
                ready = path is not None and _file_present(path)
            if not ready:
                complete = False
                break
        if not complete:
            continue
        row = present.setdefault(name, {
            "name": name, "variants": [], "weights": str(root), "status": "installed",
            "accepts_target_msa": ACCEPTS_TARGET_MSA[name],
        })
        if variant:
            row["variants"].append(variant)
    for row in present.values():
        row["variants"].sort()
    return [present[name] for name in sorted(present)]
