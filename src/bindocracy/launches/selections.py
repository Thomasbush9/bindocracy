"""Review exact committed evidence, then publish a reusable immutable DesignSet."""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from bindocracy.config.load import sha256_file
from bindocracy.config.models import TargetConfig
from bindocracy.launches.authoring import load_campaign
from bindocracy.launches.models import safe_name
from bindocracy.runs.designset import (
    DesignSet,
    build_design_set,
    read_fasta_entries,
    write_design_set,
)
from bindocracy.runs.selection import read_only
from bindocracy.store import reporting
from bindocracy.store.inspection import ResultsQuery, candidates, resolve_query
from bindocracy.store.query import DesignQuery, DesignRow
from bindocracy.store.records import canonical_json, sha256_text, utc_now

_IDENTITY_FIELDS = ("design_id", "run_id", "run_name", "tool", "native_id", "parent_design_id",
                    "candidate_type", "length", "status", "sequence", "hotspots")
_SCORE_FIELDS = ("metric_value", "metric_status", "metric_direction")


def _location(directory: Path, name: str):
    campaign, root = load_campaign(directory)
    name = safe_name(name)
    parent = root / "selections"
    location = parent / name
    if parent.is_symlink() or location.is_symlink():
        raise ValueError("Selection directories must not be symlinks")
    return campaign, root, location


@contextmanager
def _writer(location: Path):
    location.parent.mkdir(exist_ok=True)
    with (location.parent / ".lock").open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _sources(connection, identifiers: list[str]) -> list[dict]:
    return reporting.rows(connection, """
        SELECT r.run_id, r.name, r.tool, r.kind, r.status, r.model_config_id,
               r.container_digest, r.code_revision, r.output_uri,
               c.general_config_json, c.model_config_json, c.general_config_hash,
               c.model_config_hash, c.model_source_uri
        FROM runs r JOIN configs c USING (model_config_id)
        WHERE r.run_id IN (SELECT unnest(?)) ORDER BY r.run_id
    """, [identifiers])


def _evidence(rows: list[dict], *, scores: bool) -> list[dict]:
    fields = (*_IDENTITY_FIELDS, *_SCORE_FIELDS) if scores else _IDENTITY_FIELDS
    return [{key: row[key] for key in fields} for row in rows]


def _read_review(directory: Path, name: str):
    campaign, root, location = _location(directory, name)
    path = location / "review.json"
    if path.is_symlink():
        raise ValueError("Selection reviews must not be symlinks")
    document = json.loads(path.read_text())
    digest = document.pop("digest")
    if sha256_text(canonical_json(document)) != digest:
        raise ValueError("Selection review integrity mismatch; create a new review")
    if (document["schema_version"] != 1 or document["name"] != name
            or document["campaign"] != campaign.name or document["target"] != campaign.target.name
            or document["database"] != str(root / "campaign.duckdb")):
        raise ValueError("Selection belongs to a different campaign/database")
    document["digest"] = digest
    return document, location


def _current(connection, review: dict, *, scores: bool) -> None:
    identifiers = [row["design_id"] for row in review["candidates"]]
    if not identifiers:
        raise ValueError("Cannot freeze an empty selection; revise the filters")
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Selection contains duplicate design IDs")
    query = ResultsQuery(designs=tuple(identifiers), **{
        key: review["query"][key] for key in ("evaluator", "metric", "replicate")
    }) if scores else ResultsQuery(designs=tuple(identifiers))
    count, current = candidates(connection, query, limit=None, include_sequences=True)
    if count != len(identifiers):
        raise ValueError("Reviewed candidates are missing from the database")
    by_id = {row["design_id"]: row for row in current}
    current = [by_id[identifier] for identifier in identifiers]
    if _evidence(current, scores=scores) != _evidence(review["candidates"], scores=scores):
        raise ValueError("Reviewed candidate evidence changed; inspect results and create a new named review")
    sources = _sources(connection, [source["run_id"] for source in review["sources"]])
    expected = review["sources"]
    if not scores:
        sources = [{key: value for key, value in source.items() if key != "status"} for source in sources]
        expected = [{key: value for key, value in source.items() if key != "status"} for source in expected]
    if sources != expected:
        raise ValueError("Reviewed source provenance changed; create a new named review")
    if (scores and review["evaluator"]
            and _sources(connection, [review["query"]["evaluator"]]) != review["evaluator"]):
        raise ValueError("Reviewed evaluator provenance changed; create a new named review")


def _design_set(review: dict) -> DesignSet:
    rows = []
    for row in review["candidates"]:
        if not row["sequence"] or row["length"] != len(row["sequence"]):
            raise ValueError("Cannot freeze candidates without valid sequences. Review with --sequences-only "
                             "to explicitly exclude backbone-only candidates")
        rows.append(DesignRow(**{key: row[key] for key in (
            "design_id", "run_id", "run_name", "tool", "native_id", "sequence", "length", "candidate_type",
        )}, metadata={}))
    selected = build_design_set(rows, database=Path(review["database"]), query=DesignQuery(),
                               created_at=datetime.fromisoformat(review["created_at"]))
    return selected.model_copy(update={"query": {
        "reviewed_selection": review["name"], "review_digest": review["digest"],
        "results_query": review["query"], "source_run_ids": [source["run_id"] for source in review["sources"]],
        "sources": review["sources"], "evaluator": review["evaluator"],
    }})


def _frozen(review: dict, location: Path) -> tuple[DesignSet, Path, Path]:
    folder = location / "frozen"
    receipt = json.loads((folder / "receipt.json").read_text())
    expected = _design_set(review)
    stem = expected.digest.removeprefix("sha256:")[:16]
    manifest, fasta = folder / f"{stem}.json", folder / f"{stem}.fasta"
    if folder.is_symlink() or manifest.is_symlink() or fasta.is_symlink():
        raise ValueError("Frozen selections must not be symlinks")
    actual = DesignSet.read(manifest)
    if (receipt["review_digest"] != review["digest"] or actual != expected
            or receipt["manifest_sha256"] != sha256_file(manifest)
            or receipt["fasta_sha256"] != sha256_file(fasta)):
        raise ValueError("Frozen selection manifest/FASTA integrity mismatch")
    entries = read_fasta_entries(fasta)
    if ([sequence for _, sequence in entries] != [entry.sequence for entry in actual.entries]
            or [header.split()[0] for header, _ in entries] != [f"{index:06d}" for index in range(len(entries))]):
        raise ValueError("Frozen selection FASTA membership mismatch")
    return actual, manifest, fasta


def _public(review: dict, location: Path) -> dict:
    manifest = fasta = None
    if (location / "frozen").exists():
        _, manifest, fasta = _frozen(review, location)
    return {**review, "review": str(location / "review.json"),
            "state": "frozen" if manifest else "review",
            "manifest": str(manifest) if manifest else None, "fasta": str(fasta) if fasta else None,
            "candidate_count": len(review["candidates"])}


def review_selection(directory: Path, name: str, query: ResultsQuery) -> dict:
    campaign, root, location = _location(directory, name)
    database = root / "campaign.duckdb"
    with _writer(location):
        if location.exists():
            raise ValueError(f"Selection {name!r} already exists; use selection-show or a new name")
        with read_only(database) as connection:
            query = resolve_query(connection, query)
            _, selected = candidates(connection, query, limit=None, include_sequences=True)
            sources = _sources(connection, sorted({row["run_id"] for row in selected})) if selected else []
            evaluator = _sources(connection, [query.evaluator]) if query.evaluator else []
        warnings = [f"Source {source['name']} is {source['status']}; this is an explicit reviewed subset, "
                    "not a completed generation batch." for source in sources if source["status"] != "succeeded"]
        if not selected:
            warnings.append("No matching candidates. An empty selection cannot be frozen.")
        if any(not row["sequence"] for row in selected):
            warnings.append("Backbone-only candidates are present. Use --sequences-only in a new review before freezing.")
        if query.metric and any(row["metric_status"] != "ok" for row in selected):
            warnings.append("Some candidates lack a finite OK selected measurement. No threshold was satisfied for those rows.")
        if not query.metric:
            warnings.append("No score criterion selected; this is not a score-qualified shortlist.")
        review = {"schema_version": 1, "name": name, "campaign": campaign.name,
                  "target": campaign.target.name, "database": str(database), "created_at": utc_now().isoformat(),
                  "query": query.model_dump(mode="json"), "candidates": selected,
                  "sources": sources, "evaluator": evaluator, "warnings": warnings}
        review["digest"] = sha256_text(canonical_json(review))
        temporary = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=location.parent))
        try:
            (temporary / "review.json").write_text(json.dumps(review, indent=2, allow_nan=False) + "\n")
            os.rename(temporary, location)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    return _public(review, location)


def show_selection(directory: Path, name: str) -> dict:
    review, location = _read_review(directory, name)
    return _public(review, location)


def freeze_selection(directory: Path, name: str, approve: str) -> dict:
    _, _, location = _location(directory, name)
    with _writer(location):
        review, location = _read_review(directory, name)
        if approve != review["digest"]:
            raise ValueError("--approve must exactly match the saved review digest, not the DesignSet digest")
        if (location / "frozen").exists():
            load_frozen_selection(directory, name)
            return _public(review, location)
        with read_only(review["database"]) as connection:
            _current(connection, review, scores=True)
            selected = _design_set(review)
            temporary = Path(tempfile.mkdtemp(prefix=".freeze-", dir=location))
            try:
                fasta, manifest = write_design_set(selected, temporary)
                receipt = {"review_digest": review["digest"], "manifest_sha256": sha256_file(manifest),
                           "fasta_sha256": sha256_file(fasta)}
                (temporary / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
                os.rename(temporary, location / "frozen")
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
    return _public(review, location)


def selection_target(selection: DesignSet) -> TargetConfig:
    """Scorers inherit the generating context, never today's editable campaign."""
    targets = [TargetConfig.model_validate(source["general_config_json"]["target"])
               for source in selection.query["sources"]]
    if not targets or any(target != targets[0] for target in targets[1:]):
        raise ValueError("Selected sources have different target/hotspot contexts; review them separately")
    return targets[0]


def load_frozen_selection(directory: Path, name: str) -> DesignSet:
    review, location = _read_review(directory, name)
    if not (location / "frozen").is_dir():
        raise ValueError(f"Selection {name!r} is only a review; use selection-freeze first")
    selected, _, _ = _frozen(review, location)
    with read_only(review["database"]) as connection:
        _current(connection, review, scores=False)
    return selected
