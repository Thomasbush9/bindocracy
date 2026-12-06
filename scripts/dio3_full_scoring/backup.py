#!/usr/bin/env python3
"""GPU-allocated, single-publication preservation; never migrates the native store."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tarfile

import duckdb

MANIFESTS = ("collection.json", "designs.json", "planned_designs.json", "parents.json",
             "tasks.json", "campaign.json", "provenance.json", "designs.fasta", "launches.json")
EVIDENCE_SUFFIXES = {".json", ".jsonl", ".csv", ".tsv", ".log", ".fasta", ".fa",
                     ".yaml", ".yml", ".txt", ".out", ".err"}
MAX_FILES = 150000
MAX_BYTES = 64 * 1024**3
MAX_FILE_BYTES = 512 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    temporary = path.with_name("." + path.name + ".partial")
    with temporary.open("w") as stream:
        stream.write(encoded(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_dir(path.parent)


def quote(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def table_fingerprints(con):
    """Read every native column, detecting corruption and changed native rows."""
    result = {}
    tables = con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main' "
                         "AND table_type='BASE TABLE' ORDER BY table_name").fetchall()
    for (name,) in tables:
        columns = con.execute("SELECT column_name FROM information_schema.columns "
                              "WHERE table_schema='main' AND table_name=? ORDER BY ordinal_position", [name]).fetchall()
        expression = "hash(" + ",".join(quote(row[0]) for row in columns) + ")"
        row = con.execute(f"SELECT count(*),sum({expression}::HUGEINT),bit_xor({expression}) FROM main.{quote(name)}").fetchone()
        result[name] = {"rows": row[0], "hash_sum": str(row[1]), "hash_xor": str(row[2])}
    return result


def inventory(con):
    columns = ["stage", "arm", "generator", "count", "missing_sequence", "invalid_sequence"]
    rows = con.execute("""SELECT stage,arm,generator,count(*),
        count(*) FILTER (WHERE sequence IS NULL OR sequence=''),
        count(*) FILTER (WHERE sequence IS NOT NULL AND sequence<>''
                        AND NOT regexp_full_match(sequence,'[ACDEFGHIKLMNPQRSTVWY]+'))
        FROM generation_candidates GROUP BY stage,arm,generator ORDER BY stage,arm,generator""").fetchall()
    return [dict(zip(columns, row)) for row in rows]


class EvidenceArchive:
    """Only explicitly bounded manifests and task evidence, never a structure tree."""
    def __init__(self, path, root):
        self.root = root
        self.tar = tarfile.open(path, "w:gz", compresslevel=3)
        self.files = {}
        self.total = 0

    def add(self, path):
        path = Path(path)
        require(path.is_relative_to(self.root), f"Evidence outside optimization root: {path}")
        name = str(path.relative_to(self.root))
        if name in self.files:
            return None
        require(not path.is_symlink(), f"Refusing evidence symlink: {path}")
        before = path.stat()
        require(before.st_size <= MAX_FILE_BYTES, f"Evidence exceeds per-file bound: {path}")
        require(len(self.files) < MAX_FILES and self.total + before.st_size <= MAX_BYTES,
                "Optimization evidence exceeds archive bound")
        data = path.read_bytes()
        after = path.stat()
        require((before.st_size, before.st_mtime_ns, before.st_ino) ==
                (after.st_size, after.st_mtime_ns, after.st_ino), f"Source changed while reading: {path}")
        sha = hashlib.sha256(data).hexdigest()
        info = self.tar.gettarinfo(str(path), arcname=name)
        self.tar.addfile(info, io.BytesIO(data))
        self.files[name] = {"sha256": sha, "size_bytes": len(data), "mtime_ns": after.st_mtime_ns}
        self.total += len(data)
        return data

    def json(self, path):
        data = self.add(path)
        require(data is not None, f"Manifest already consumed: {path}")
        return json.loads(data)

    def directory(self, path):
        if not path.is_dir():
            return
        for child in sorted(path.iterdir()):
            if child.is_file() and child.suffix.lower() in EVIDENCE_SUFFIXES:
                self.add(child)

    def close(self):
        self.tar.close()

    def verify(self, path):
        seen = set()
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                require(member.isfile() and member.name in self.files and member.name not in seen,
                        f"Unexpected archive member: {member.name}")
                stream = archive.extractfile(member)
                h = hashlib.sha256()
                for block in iter(lambda: stream.read(1024**2), b""):
                    h.update(block)
                expected = self.files[member.name]
                require(h.hexdigest() == expected["sha256"] and member.size == expected["size_bytes"],
                        f"Archive verification failed: {member.name}")
                seen.add(member.name)
                archive.members.clear()
        require(seen == set(self.files), "Archive is incomplete")
        for name, expected in self.files.items():
            stat = (self.root / name).stat()
            require((stat.st_size, stat.st_mtime_ns) == (expected["size_bytes"], expected["mtime_ns"]),
                    f"Optimization source changed during backup: {name}")


def import_optimization(con, root, packed):
    collection = packed.json(root / "collection.json")
    require(collection.get("status") != "publishing", "Optimization collector is publishing")
    planned = packed.json(root / "planned_designs.json")
    available = packed.json(root / "designs.json")
    parents = packed.json(root / "parents.json")
    tasks = packed.json(root / "tasks.json")
    require(len(planned) == collection["planned_children"] and len(available) == collection["available_children"],
            "Optimization collection counts disagree")
    available_by_id = {row["child_id"]: row for row in available}
    require(len(available_by_id) == len(available), "Duplicate available child")
    require({row["child_id"] for row in planned if row["sequence"] is not None} == set(available_by_id),
            "Available and planned child cohorts disagree")
    for row in planned:
        if row["sequence"] is not None:
            require(row == available_by_id[row["child_id"]], "Available/planned child content differs")
    con.execute("CREATE SCHEMA optimization")
    con.execute("CREATE TABLE optimization.children (child_id VARCHAR PRIMARY KEY,parent_design_id VARCHAR,"
                "task_id BIGINT,trajectory INTEGER,arm VARCHAR,generator VARCHAR,sequence VARCHAR,loss DOUBLE,"
                "status VARCHAR,record JSON,raw_metrics JSON)")
    con.execute("CREATE TABLE optimization.parents (candidate_id VARCHAR PRIMARY KEY,record JSON)")
    con.execute("CREATE TABLE optimization.tasks (task_id BIGINT PRIMARY KEY,record JSON,result JSON,"
                "result_path VARCHAR,result_sha256 VARCHAR)")
    con.execute("CREATE TABLE optimization.collection (singleton BOOLEAN PRIMARY KEY CHECK(singleton),record JSON)")
    con.execute("CREATE TABLE optimization.manifests (path VARCHAR PRIMARY KEY,sha256 VARCHAR,size_bytes BIGINT)")
    con.execute("BEGIN TRANSACTION")
    con.execute("INSERT INTO optimization.collection VALUES (true,?)", [encoded(collection)])
    con.executemany("INSERT INTO optimization.parents VALUES (?,?)",
                    [(row["candidate_id"], encoded(row)) for row in parents])
    raw_by_child = {}
    task_rows = []
    for task in tasks:
        result_path = Path(task["output_dir"]) / f"designs_seed{task['seed']}.json"
        result, result_sha = None, None
        if result_path.is_file():
            result = packed.json(result_path)
            result_sha = packed.files[str(result_path.relative_to(root))]["sha256"]
            results = {row["trajectory"]: row for row in result["results"]}
            require(len(results) == len(result["results"]), f"Duplicate trajectory: {result_path}")
            for child in task["children"]:
                raw = results.get(child["trajectory"])
                if raw is not None:
                    raw_by_child[child["child_id"]] = raw
        task_rows.append((task["task_id"], encoded(task), encoded(result) if result is not None else None,
                          str(result_path), result_sha))
        packed.directory(Path(task["output_dir"]))
        attempts = root / "optimization/attempts" / f"task{task.get('production_task_id', task['task_id']):04d}"
        if attempts.is_dir():
            for attempt in sorted(attempts.iterdir()):
                if attempt.is_dir() and not attempt.is_symlink():
                    packed.directory(attempt)
    con.executemany("INSERT INTO optimization.tasks VALUES (?,?,?,?,?)", task_rows)
    child_rows = []
    for row in planned:
        raw = raw_by_child.get(row["child_id"])
        if row["sequence"] is not None:
            require(raw is not None and raw["sequence"] == row["sequence"] and raw["loss"] == row["loss"],
                    f"Raw optimization result missing or differs: {row['child_id']}")
        child_rows.append((row["child_id"], row["parent_design_id"], row["task_id"], row["trajectory"],
                           row["arm"], row["generator"], row["sequence"], row["loss"], row["optimization_status"],
                           encoded(row), encoded(raw) if raw is not None else None))
    con.executemany("INSERT INTO optimization.children VALUES (?,?,?,?,?,?,?,?,?,?,?)", child_rows)
    for prefix in (root, root / "qualification"):
        for name in MANIFESTS:
            path = prefix / name
            if path.is_file() and str(path.relative_to(root)) not in packed.files:
                packed.add(path)
        packed.directory(prefix / "recipes")
        packed.directory(prefix / "inputs")
        packed.directory(prefix / "inputs/target")
        packed.directory(prefix / "control")
    for label, query in {
        "child-parent": "SELECT count(*) FROM optimization.children c LEFT JOIN optimization.parents p ON c.parent_design_id=p.candidate_id WHERE p.candidate_id IS NULL",
        "parent-native": "SELECT count(*) FROM optimization.parents p LEFT JOIN designs d ON p.candidate_id=d.design_id WHERE d.design_id IS NULL",
        "child-task": "SELECT count(*) FROM optimization.children c LEFT JOIN optimization.tasks t USING(task_id) WHERE t.task_id IS NULL",
    }.items():
        require(con.execute(query).fetchone()[0] == 0, f"Broken optimization {label} lineage")
    con.executemany("INSERT INTO optimization.manifests VALUES (?,?,?)",
                    [(name, row["sha256"], row["size_bytes"]) for name, row in packed.files.items()])
    con.execute("COMMIT")
    return collection


def backup(args):
    require(os.environ.get("SLURM_JOB_ID") and
            (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_GPUS_ON_NODE")),
            "Backup requires a Slurm GPU allocation; never run on the login node")
    destination, control = args.destination.resolve(), args.control.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    control.mkdir(parents=True, exist_ok=True)
    ready = destination / "backup-ready.json"
    database = destination / "campaign.duckdb"
    archive = destination / "optimization-evidence.tar.gz"
    with (destination / ".backup.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if ready.exists():
            receipt = json.loads(ready.read_text())
            require(receipt.get("ready") is True and receipt["database"] == str(database)
                    and database.is_file() and archive.is_file(), "Invalid existing backup publication")
            # The sole scoring collector may have legitimately changed the DB since publication.
            atomic_json(control / "backup-receipt.json", receipt)
            print(encoded({"event": "already_published", "ready": str(ready)}), flush=True)
            return
        source = args.source.resolve()
        source_receipt = json.loads(args.source_receipt.read_text())
        require(source_receipt["snapshot_verified"] is True and source_receipt["snapshot"] == str(source),
                "Unverified/mismatched immutable source receipt")
        require(not Path(str(source) + ".wal").exists(), "Immutable source unexpectedly has a WAL")
        expected_sha = source_receipt["sha256"]
        require(digest(source) == expected_sha, "Immutable source checksum mismatch")
        require(shutil.disk_usage(destination).free > source.stat().st_size * 3 + 8 * 1024**3,
                "Insufficient durable space for atomic database and evidence publication")
        temporary_db = destination / ".campaign.duckdb.partial"
        temporary_archive = destination / ".optimization-evidence.tar.gz.partial"
        # No ready marker means no collector can have consumed these unpublished outputs.
        for path in (temporary_db, Path(str(temporary_db) + ".wal"), temporary_archive):
            path.unlink(missing_ok=True)
        config = {"threads": args.cpus, "memory_limit": "24GB", "temp_directory": str(control / "duckdb-temp")}
        with duckdb.connect(str(source), read_only=True, config=config) as original:
            native = table_fingerprints(original)
            counts = inventory(original)
            total = sum(row["count"] for row in counts)
            production = sum(row["count"] for row in counts if row["stage"] == "production")
            require(total == source_receipt["candidates"], "Source candidate count differs from verified receipt")
            require(production == args.expected_production, "Source production count differs from frozen cohort")
            print(encoded({"event": "source_verified", "generation_count": total,
                           "production_count": production, "inventory": counts}), flush=True)
            shutil.copyfile(source, temporary_db)
            require(digest(temporary_db) == expected_sha, "Copied database checksum differs")
        packed = EvidenceArchive(temporary_archive, args.optimization.resolve())
        try:
            with duckdb.connect(str(temporary_db), config=config) as con:
                collection = import_optimization(con, args.optimization.resolve(), packed)
                require(table_fingerprints(con) == native, "Original native tables changed during optimization import")
                require(inventory(con) == counts, "Original generation inventory changed")
                con.execute("CHECKPOINT")
        finally:
            packed.close()
        packed.verify(temporary_archive)
        require(digest(source) == expected_sha, "Immutable source changed during backup")
        with duckdb.connect(str(temporary_db), read_only=True, config=config) as con:
            require(con.execute("SELECT count(*) FROM optimization.children WHERE sequence IS NOT NULL").fetchone()[0]
                    == collection["available_children"], "Reopened optimization count mismatch")
        db_sha, archive_sha = digest(temporary_db), digest(temporary_archive)
        receipt = {"schema_version": 1, "ready": True, "published_at": now(),
                   "job_id": os.environ["SLURM_JOB_ID"], "database": str(database),
                   "database_sha256_at_publication": db_sha, "source_snapshot": str(source),
                   "source_sha256": expected_sha, "source_receipt": source_receipt,
                   "generation_count": total, "production_count": production,
                   "qualification_count": total - production, "generation_inventory": counts,
                   "native_table_fingerprints": native, "optimization": collection,
                   "optimization_archive": str(archive), "optimization_archive_sha256": archive_sha,
                   "optimization_archive_files": len(packed.files), "optimization_uncompressed_bytes": packed.total,
                   "artifacts_complete": False,
                   "path_policy": "Native tables and source structure paths unchanged. Structures remain original scratch/archive references; not copied or claimed durable. Optimization manifests, raw JSON results, and bounded task logs/metrics are packed, not structures.",
                   "writer_policy": "Initial backup is immutable after ready; sole scoring collector may subsequently mutate campaign.duckdb."}
        for path in (temporary_db, temporary_archive):
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        os.replace(temporary_archive, archive)
        os.replace(temporary_db, database)
        sync_dir(destination)
        atomic_json(ready, receipt)
        atomic_json(control / "backup-receipt.json", receipt)
        print(encoded({"event": "backup_ready", "receipt": receipt}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-receipt", type=Path, required=True)
    parser.add_argument("--optimization", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--expected-production", type=int, default=751080)
    parser.add_argument("--cpus", type=int, default=4)
    args = parser.parse_args()
    try:
        backup(args)
    except Exception as exc:
        args.control.mkdir(parents=True, exist_ok=True)
        atomic_json(args.control / "backup-failure.json", {"ready": False, "failed_at": now(),
                    "job_id": os.environ.get("SLURM_JOB_ID"), "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
