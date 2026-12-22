"""Bounded result queries with explicit measuring-run and replicate semantics."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from bindocracy.runs.selection import resolve_run_ids
from bindocracy.store import reporting


class ResultsQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_runs: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    hotspots: tuple[str, ...] = ()
    designs: tuple[str, ...] = ()
    min_length: int | None = Field(default=None, gt=0)
    max_length: int | None = Field(default=None, gt=0)
    require_sequence: bool = False
    evaluator: str | None = None
    metric: str | None = None
    replicate: int = Field(default=0, ge=0)
    min_score: FiniteFloat | None = None
    max_score: FiniteFloat | None = None
    order: Literal["id", "score-asc", "score-desc"] = "id"

    @model_validator(mode="after")
    def coherent_scope(self):
        if bool(self.evaluator) != bool(self.metric):
            raise ValueError("--evaluator and --metric are required together; inspect results for available runs/metrics")
        if not self.metric and (self.min_score is not None or self.max_score is not None
                                or self.order != "id" or self.replicate != 0):
            raise ValueError("Score bounds, replicate and score ordering require --evaluator and --metric")
        for lower, upper, label in ((self.min_score, self.max_score, "score"),
                                    (self.min_length, self.max_length, "length")):
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(f"Maximum {label} cannot be below minimum {label}")
        if any(not value.strip() for values in (self.source_runs, self.tools, self.hotspots, self.designs)
               for value in values):
            raise ValueError("Selectors must not be empty")
        return self


def resolve_query(connection, query: ResultsQuery) -> ResultsQuery:
    sources = tuple(dict.fromkeys(resolve_run_ids(connection, query.source_runs)))
    evaluator = resolve_run_ids(connection, (query.evaluator,))[0] if query.evaluator else None
    resolved = query.model_copy(update={"source_runs": sources, "evaluator": evaluator, "designs": ()})
    if evaluator:
        found = connection.execute(
            "SELECT 1 FROM metrics WHERE run_id = ? AND name = ? AND replicate = ? LIMIT 1",
            [evaluator, query.metric, query.replicate],
        ).fetchone()
        if not found:
            raise ValueError(f"No recorded metric {query.metric!r} at replicate {query.replicate} "
                             "in the selected evaluator; no missing metric is invented")
    # Resolve explicit IDs within the other filters; an exact match wins over prefixes.
    where, parameters = scope_sql(resolved)
    identifiers = []
    for prefix in query.designs:
        found = connection.execute(
            f"SELECT d.design_id FROM designs d WHERE {where} AND starts_with(d.design_id, ?) "
            "ORDER BY (d.design_id = ?) DESC, d.design_id LIMIT 2", [*parameters, prefix, prefix],
        ).fetchall()
        if not found or len(found) > 1 and found[0][0] != prefix:
            raise ValueError(f"Design {prefix!r} must match one exact ID or unique prefix in this selection")
        identifiers.append(found[0][0])
    return resolved.model_copy(update={"designs": tuple(dict.fromkeys(identifiers))})


def scope_sql(query: ResultsQuery, *, alias: str = "d") -> tuple[str, list]:
    clauses, parameters = [], []
    for column, values in (("run_id", query.source_runs), ("design_id", query.designs)):
        if values:
            clauses.append(f"{alias}.{column} IN (SELECT unnest(?))")
            parameters.append(list(values))
    if query.tools:
        clauses.append(f"EXISTS (SELECT 1 FROM runs sr WHERE sr.run_id = {alias}.run_id "
                       "AND sr.tool IN (SELECT unnest(?)))")
        parameters.append(list(query.tools))
    for hotspot in query.hotspots:
        clauses.append(f"EXISTS (SELECT 1 FROM runs sr JOIN configs sc USING (model_config_id), "
                       "json_each(sc.general_config_json, '$.target.hotspots') h "
                       f"WHERE sr.run_id = {alias}.run_id AND json_extract_string(h.value, '$') = ?)")
        parameters.append(hotspot)
    for bound, operator in ((query.min_length, ">="), (query.max_length, "<=")):
        if bound is not None:
            clauses.append(f"{alias}.length {operator} ?")
            parameters.append(bound)
    if query.require_sequence:
        clauses.append(f"{alias}.sequence IS NOT NULL AND length({alias}.sequence) > 0")
    if query.min_score is not None or query.max_score is not None:
        bounds = []
        parameters.extend([query.evaluator, query.metric, query.replicate])
        for bound, operator in ((query.min_score, ">="), (query.max_score, "<=")):
            if bound is not None:
                bounds.append(f"fm.value {operator} ?")
                parameters.append(bound)
        clauses.append(f"EXISTS (SELECT 1 FROM metrics fm WHERE fm.design_id = {alias}.design_id "
                       "AND fm.run_id = ? AND fm.name = ? AND fm.replicate = ? "
                       "AND fm.status = 'ok' AND fm.value IS NOT NULL AND isfinite(fm.value) AND "
                       + " AND ".join(bounds) + ")")
    return " AND ".join(clauses) or "TRUE", parameters


def candidates(connection, query: ResultsQuery, *, limit: int | None = 20, offset: int = 0,
               include_sequences: bool = False) -> tuple[int, list[dict]]:
    if offset < 0 or limit is not None and limit < 1:
        raise ValueError("Candidate offset must be nonnegative and limit positive")
    where, parameters = scope_sql(query)
    count = connection.execute(f"SELECT count(*) FROM designs d WHERE {where}", parameters).fetchone()[0]
    metric_join, metric_parameters = "", []
    value, status, direction = "NULL::DOUBLE", "NULL::VARCHAR", "NULL::VARCHAR"
    if query.evaluator:
        metric_join = ("LEFT JOIN metrics im ON im.design_id = d.design_id "
                       "AND im.run_id = ? AND im.name = ? AND im.replicate = ?")
        metric_parameters = [query.evaluator, query.metric, query.replicate]
        value = "CASE WHEN im.status = 'ok' AND isfinite(im.value) THEN im.value END"
        status = ("CASE WHEN im.metric_id IS NULL THEN 'unreported' "
                  "WHEN im.status = 'ok' AND (im.value IS NULL OR NOT isfinite(im.value)) "
                  "THEN 'invalid' ELSE im.status END")
        direction = "im.direction"
    ordering = "d.design_id"
    if query.order != "id":
        ordering = f"metric_value {'ASC' if query.order == 'score-asc' else 'DESC'} NULLS LAST, d.design_id"
    page = ""
    if limit is not None:
        page += " LIMIT ?"
        parameters = [*parameters, limit]
    page += " OFFSET ?"
    selected = reporting.rows(connection, f"""
        WITH selected AS (
            SELECT d.design_id, d.run_id, d.native_id, d.parent_design_id,
                   d.candidate_type, d.length, d.status,
                   {'d.sequence' if include_sequences else 'NULL::VARCHAR AS sequence'},
                   {value} AS metric_value, {status} AS metric_status, {direction} AS metric_direction,
                   row_number() OVER (ORDER BY {ordering.replace('metric_value', value)}) AS display_order
            FROM designs d {metric_join} WHERE {where} ORDER BY {ordering} {page}
        ), structures AS (
            SELECT a.design_id, count(*) AS n FROM artifacts a JOIN selected s USING (design_id)
            WHERE {reporting._STRUCTURE} GROUP BY a.design_id
        ), measured AS (
            SELECT m.design_id, count(*) AS n FROM metrics m JOIN selected s USING (design_id)
            WHERE m.status = 'ok' AND m.value IS NOT NULL AND isfinite(m.value) GROUP BY m.design_id
        )
        SELECT s.* EXCLUDE(display_order), r.name AS run_name, r.tool,
               c.general_config_json, coalesce(a.n, 0) AS n_structures, coalesce(m.n, 0) AS n_valid
        FROM selected s JOIN runs r USING (run_id) JOIN configs c USING (model_config_id)
        LEFT JOIN structures a USING (design_id) LEFT JOIN measured m USING (design_id)
        ORDER BY s.display_order
    """, [*metric_parameters, *parameters, offset])
    for row in selected:
        row["hotspots"] = row.pop("general_config_json").get("target", {}).get("hotspots", [])
    return count, selected
