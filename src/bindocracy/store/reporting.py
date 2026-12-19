"""Read-side campaign summaries, lossless table exports, and bundle comparisons.

All selectors identify the owning run, never an implicit union of evaluator scopes.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any

from bindocracy.runs.selection import resolve_run_ids
from bindocracy.store.query import select_metrics
from bindocracy.store.records import CollectedRun, ConfigRecord

TABLE_KEYS = {
    "runs": "run_id",
    "designs": "design_id",
    "metrics": "metric_id",
    "decisions": "decision_id",
    "artifacts": "artifact_id",
}
_JSON = {
    "general_config_json",
    "model_config_json",
    "count_details",
    "workflow_metadata",
    "resources",
    "error",
    "metadata",
    "details",
    "reason",
}


def rows(connection, sql: str, params=()) -> list[dict[str, Any]]:
    cursor = connection.execute(sql, params)
    names = [column[0] for column in cursor.description]
    return [
        {
            name: json.loads(value) if name in _JSON and isinstance(value, str) else value
            for name, value in zip(names, row, strict=True)
        }
        for row in cursor.fetchall()
    ]


def selected_runs(connection, selectors=()) -> tuple[dict[str, Any], ...]:
    ids = tuple(dict.fromkeys(resolve_run_ids(connection, tuple(selectors))))
    where = f" WHERE run_id IN ({','.join('?' for _ in ids)})" if selectors else ""
    return tuple(rows(connection, "SELECT * FROM runs" + where + " ORDER BY run_id", ids))


def run_records(connection, table: str, run_id: str) -> tuple[dict[str, Any], ...]:
    if table not in TABLE_KEYS:
        raise ValueError(f"unknown record table {table!r}")
    # Never normalize evidence through write-side models: a lowercase sequence
    # or whitespace in a stored value is a real difference during an audit.
    return tuple(rows(connection, f"SELECT * FROM {table} WHERE run_id = ?", [run_id]))


def summarize_run(connection, run: dict[str, Any]) -> dict:
    metrics = select_metrics(connection, run_ids=[run["run_id"]])
    groups = defaultdict(list)
    for metric in metrics:
        groups[(metric.name, metric.direction)].append(metric)
    summaries = []
    for (name, direction), measurements in sorted(groups.items()):
        finite = [
            m.value
            for m in measurements
            if m.status == "ok" and m.value is not None and math.isfinite(m.value)
        ]
        coverage = defaultdict(lambda: {"observed": [], "finite_ok": []})
        for metric in measurements:
            coverage[metric.design_id]["observed"].append(metric.replicate)
            if metric.status == "ok" and metric.value is not None and math.isfinite(metric.value):
                coverage[metric.design_id]["finite_ok"].append(metric.replicate)
        summaries.append(
            {
                "run_id": run["run_id"],
                "name": name,
                "direction": direction,
                "rows": len(measurements),
                "status_counts": dict(Counter(m.status for m in measurements)),
                "finite_ok_rows": len(finite),
                "nonfinite_rows": sum(
                    m.value is not None and not math.isfinite(m.value) for m in measurements
                ),
                "null_rows": sum(m.value is None for m in measurements),
                "min": min(finite) if finite else None,
                "max": max(finite) if finite else None,
                # Scaling first avoids overflow on otherwise finite large measurements.
                "mean": math.fsum(value / len(finite) for value in finite) if finite else None,
                "replica_coverage": [
                    {
                        "design_id": design_id,
                        **{key: sorted(value) for key, value in counts.items()},
                    }
                    for design_id, counts in sorted(coverage.items())
                ],
            }
        )
    decisions = run_records(connection, "decisions", run["run_id"])
    cohorts = defaultdict(list)
    for decision in decisions:
        cohorts[(decision["kind"], decision["name"], decision["scope_id"])].append(decision)
    design_status_counts = {
        row["status"]: row["count"]
        for row in rows(
            connection,
            "SELECT status, count(*) AS count FROM designs WHERE run_id = ? "
            "GROUP BY status ORDER BY status",
            [run["run_id"]],
        )
    }
    attempted, produced = run["n_attempted"], run["n_produced"]
    units = {
        "generate": "designs",
        "optimize": "requested/attempted parents; produced children",
        "import": "designs",
        "evaluate": "evaluation outputs (not new designs)",
        "filter": "decided candidates",
        "rank": "decided candidates",
        "cluster": "decided candidates",
    }
    return {
        "run": _json_row(run),
        "scientific_outcome": {
            "status": run["status"],
            "count_unit": units[run["kind"]],
            "requested": run["n_requested"],
            "attempted": attempted,
            "produced": produced,
            "attempted_not_produced": attempted - produced
            if run["kind"] != "optimize"
            and attempted is not None
            and produced is not None
            and attempted >= produced
            else None,
            "new_design_rows": sum(design_status_counts.values()),
            "design_status_counts": design_status_counts,
        },
        "workflow_completion": "not inferred from scientific outcome or database presence",
        "metrics": summaries,
        "cohorts": [
            {
                "run_id": run["run_id"],
                "kind": kind,
                "name": name,
                "scope_id": scope,
                "members": [
                    _json_row(item)
                    for item in sorted(
                        members, key=lambda item: (item["rank"] or 0, item["design_id"])
                    )
                ],
            }
            for (kind, name, scope), members in sorted(
                cohorts.items(), key=lambda item: str(item[0])
            )
        ],
    }


# Campaign browsing uses aggregates and bounded candidate queries, never loads every
# metric/sequence into Python just to count them.
_STRUCTURE = r"regexp_matches(lower(a.uri), '\.(pdb|cif|mmcif)(\.gz)?$')"


def result_runs(connection) -> list[dict]:
    return rows(connection, f"""
        WITH candidates AS (
            SELECT run_id, count(*) AS n FROM designs GROUP BY run_id
        ), structures AS (
            SELECT run_id, count(*) AS n FROM artifacts a
            WHERE {_STRUCTURE} GROUP BY run_id
        )
        SELECT r.run_id, r.parent_run_id, r.name, r.tool, r.kind, r.status,
               r.model_config_id, r.workflow_metadata, r.output_uri, r.error,
               c.model_name, c.model_source_uri, c.general_config_json,
               coalesce(d.n, 0) AS n_candidates, coalesce(a.n, 0) AS n_structures
        FROM runs r JOIN configs c USING (model_config_id)
        LEFT JOIN candidates d USING (run_id) LEFT JOIN structures a USING (run_id)
        ORDER BY r.created_at, r.run_id
    """)


def _result_scope(source_id, design_id, *, alias="d"):
    clauses, parameters = [], []
    for field, value in (("run_id", source_id), ("design_id", design_id)):
        if value is not None:
            clauses.append(f"{alias}.{field} = ?")
            parameters.append(value)
    return " AND ".join(clauses) or "TRUE", parameters


def result_design_id(connection, prefix: str, source_id: str | None) -> str:
    where, parameters = _result_scope(source_id, None)
    matches = connection.execute(
        f"SELECT d.design_id FROM designs d WHERE {where} "
        "AND starts_with(d.design_id, ?) ORDER BY d.design_id LIMIT 2",
        [*parameters, prefix],
    ).fetchall()
    if len(matches) != 1:
        raise ValueError(f"Design {prefix!r} must match one exact ID or unique prefix in this selection")
    return matches[0][0]


def result_candidates(connection, *, source_id=None, design_id=None, limit=20):
    where, parameters = _result_scope(source_id, design_id)
    count = connection.execute(
        f"SELECT count(*) FROM designs d WHERE {where}", parameters,
    ).fetchone()[0]
    selected = rows(connection, f"""
        WITH selected AS (
            SELECT d.* FROM designs d WHERE {where}
            ORDER BY d.run_id, d.native_id, d.design_id LIMIT ?
        ), structures AS (
            SELECT a.design_id, count(*) AS n FROM artifacts a
            JOIN selected s USING (design_id) WHERE {_STRUCTURE} GROUP BY a.design_id
        ), measured AS (
            SELECT m.design_id, count(*) AS n FROM metrics m
            JOIN selected s USING (design_id)
            WHERE m.status = 'ok' AND m.value IS NOT NULL AND isfinite(m.value)
            GROUP BY m.design_id
        )
        SELECT s.design_id, s.run_id, r.name AS run_name, r.tool, s.native_id,
               s.parent_design_id, s.candidate_type, s.length, s.status,
               {"s.sequence" if design_id else "NULL::VARCHAR AS sequence"},
               coalesce(a.n, 0) AS n_structures, coalesce(m.n, 0) AS n_valid
        FROM selected s JOIN runs r ON r.run_id = s.run_id
        LEFT JOIN structures a USING (design_id) LEFT JOIN measured m USING (design_id)
        ORDER BY s.run_id, s.native_id, s.design_id
    """, [*parameters, limit])
    return count, selected


def result_coverage(connection, run_id, requested, *, source_id=None, design_id=None):
    where, parameters = _result_scope(source_id, design_id)
    expected = None
    if requested is not None:
        known = connection.execute(
            "SELECT count(*) FROM designs WHERE design_id IN (SELECT unnest(?))",
            [requested],
        ).fetchone()[0]
        if known != len(requested):
            raise ValueError(f"Evaluator {run_id}: frozen candidates are missing from the database")
        expected = connection.execute(
            f"SELECT count(*) FROM designs d WHERE {where} "
            "AND d.design_id IN (SELECT unnest(?))", [*parameters, requested],
        ).fetchone()[0]
        outside = connection.execute(
            "SELECT count(*) FROM metrics WHERE run_id = ? "
            "AND design_id NOT IN (SELECT unnest(?))", [run_id, requested],
        ).fetchone()[0]
        if outside:
            raise ValueError(f"Evaluator {run_id}: measurements lie outside its frozen selection")
    measured = connection.execute(
        f"SELECT count(DISTINCT m.design_id) FROM metrics m JOIN designs d USING (design_id) "
        f"WHERE m.run_id = ? AND {where}", [run_id, *parameters],
    ).fetchone()[0]
    coverage = rows(connection, f"""
        SELECT m.run_id, m.name, m.direction, m.replicate, count(*) AS recorded,
               count(*) FILTER (WHERE m.status = 'ok' AND m.value IS NOT NULL
                                AND isfinite(m.value)) AS ok,
               count(*) FILTER (WHERE m.status = 'failed') AS failed,
               count(*) FILTER (WHERE m.status = 'missing') AS missing,
               count(*) FILTER (WHERE m.status = 'ok' AND
                                (m.value IS NULL OR NOT isfinite(m.value))) AS invalid
        FROM metrics m JOIN designs d USING (design_id)
        WHERE m.run_id = ? AND {where}
        GROUP BY m.run_id, m.name, m.direction, m.replicate
        ORDER BY m.name, m.replicate, m.direction
    """, [run_id, *parameters])
    for item in coverage:
        item["requested"] = expected
        item["unreported"] = expected - item["recorded"] if expected is not None else None
        # Unknown membership must not appear as zero missing measurements.
        item["explicit_missing"] = item["missing"]
        item["missing"] = item["missing"] + item["unreported"] if expected is not None else None
    return {"requested": expected, "measured": measured,
            "unreported": expected - measured if expected is not None else None}, coverage


def result_artifacts(connection, design_id):
    return rows(connection, "SELECT a.artifact_id, a.run_id, r.name AS run_name, a.kind, "
                "r.output_uri, a.uri, a.sha256, a.size_bytes, a.metadata FROM artifacts a "
                "JOIN runs r USING (run_id) WHERE a.design_id = ? ORDER BY r.name, a.uri",
                [design_id])


def result_measurements(connection, design_id):
    return rows(connection, "SELECT m.run_id, r.name AS run_name, r.tool, r.model_config_id, "
                "m.name, m.value, m.unit, m.direction, m.replicate, m.status, m.details "
                "FROM metrics m JOIN runs r USING (run_id) WHERE m.design_id = ? "
                "ORDER BY r.name, m.run_id, m.name, m.replicate", [design_id])


def export_query(table: str, run_ids: tuple[str, ...]) -> tuple[str, list[str]]:
    if table not in TABLE_KEYS:
        raise ValueError(f"unknown export table {table!r}; choose {', '.join(TABLE_KEYS)}")
    # Each join follows a primary key: never multiply measurements by decisions/artifacts.
    owner = "t" if table == "runs" else "r"
    joins = "" if table == "runs" else " JOIN runs r ON r.run_id = t.run_id"
    joins += f" JOIN configs c ON c.model_config_id = {owner}.model_config_id"
    provenance = (
        f", {owner}.name AS owner_run_name, {owner}.tool AS owner_tool, "
        f"{owner}.kind AS owner_kind, {owner}.workflow_metadata AS owner_workflow_metadata, "
        f"{owner}.container_digest AS owner_container_digest, {owner}.code_revision AS owner_code_revision, "
        f"{owner}.output_uri AS owner_output_uri, c.general_config_id AS provenance_general_config_id, "
        "c.model_config_id AS provenance_model_config_id, c.general_config_hash, c.model_config_hash, "
        "c.general_config_json, c.model_config_json"
    )
    if table in {"metrics", "decisions", "artifacts"}:
        joins += " LEFT JOIN designs d ON d.design_id = t.design_id"
        provenance += ", d.run_id AS producing_run_id, d.native_id, d.sequence, d.parent_design_id"
    where = f"t.run_id IN ({','.join('?' for _ in run_ids)})" if run_ids else "FALSE"
    key = TABLE_KEYS[table]
    return (
        f"SELECT t.*{provenance} FROM {table} t{joins} WHERE {where} ORDER BY t.run_id, t.{key}",
        list(run_ids),
    )


def bundle_mismatches(
    connection, bundle: CollectedRun, digest: str, config: ConfigRecord
) -> list[dict]:
    """Compare actual typed records, not only the stored digest or row counts."""
    differences = []
    expected_run = bundle.run.model_copy(
        update={
            "workflow_metadata": {**(bundle.run.workflow_metadata or {}), "bundle_sha256": digest}
        }
    )
    for table, key in TABLE_KEYS.items():
        expected = (expected_run,) if table == "runs" else getattr(bundle, table)
        actual = run_records(connection, table, bundle.run.run_id)
        expected_map = {getattr(row, key): row for row in expected}
        actual_map = {row[key]: row for row in actual}
        missing = sorted(expected_map.keys() - actual_map.keys())
        extra = sorted(actual_map.keys() - expected_map.keys())
        changed = sorted(
            identifier
            for identifier in expected_map.keys() & actual_map.keys()
            if _comparable(expected_map[identifier].model_dump())
            != _comparable(actual_map[identifier])
        )
        if missing or extra or changed:
            differences.append(
                {"table": table, "missing": missing, "extra": extra, "changed": changed}
            )
    configs = rows(
        connection, "SELECT * FROM configs WHERE model_config_id = ?", [config.model_config_id]
    )
    # Identical configs may have been ingested earlier, retaining their first timestamp/source.
    fields = (
        "general_config_id",
        "model_config_id",
        "general_config_json",
        "model_config_json",
        "general_config_hash",
        "model_config_hash",
    )
    if not configs or any(configs[0][field] != getattr(config, field) for field in fields):
        differences.append({"table": "configs", "model_config_id": config.model_config_id})
    return differences


def target_digest(connection) -> str | None:
    row = connection.execute("SELECT value FROM _meta WHERE key = 'target_sha256'").fetchone()
    return row[0] if row else None


def _json_row(row: dict) -> dict:
    """Serialize native timestamp columns without normalizing scientific values."""
    return {
        key: value.isoformat() if isinstance(value, datetime) else value
        for key, value in row.items()
    }


def _comparable(value):
    if isinstance(value, dict):
        return {key: _comparable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_comparable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, datetime):
        return value.timestamp()
    return value
