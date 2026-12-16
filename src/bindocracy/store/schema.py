"""DuckDB schema for one target-design campaign.

One database follows one target through heterogeneous generation, evaluation,
selection, and optional optimization runs. Target and campaign metadata live
in the general configuration; they are intentionally not repeated on every row.
"""

from __future__ import annotations

SCHEMA_VERSION = 3

TABLE_ORDER = ["configs", "runs", "designs", "artifacts", "metrics", "decisions"]

TABLES: dict[str, str] = {
    # One row is one directly inspectable general + model configuration pair.
    # Several model rows may share a general_config_id. JSON is the durable
    # source of truth; source URIs and raw-file hashes are provenance aids.
    "configs": """
        CREATE TABLE IF NOT EXISTS configs (
            model_config_id       VARCHAR PRIMARY KEY,
            general_config_id     VARCHAR NOT NULL,

            general_name          VARCHAR NOT NULL,
            general_schema_version INTEGER NOT NULL CHECK (general_schema_version > 0),
            general_config_json   JSON NOT NULL,
            general_config_hash   VARCHAR NOT NULL,
            general_source_uri    VARCHAR,
            general_source_sha256 VARCHAR,

            model_name            VARCHAR NOT NULL,
            tool                  VARCHAR NOT NULL,
            model_schema_version  INTEGER NOT NULL CHECK (model_schema_version > 0),
            model_config_json     JSON NOT NULL,
            model_config_hash     VARCHAR NOT NULL,
            model_source_uri      VARCHAR,
            model_source_sha256   VARCHAR,

            author                VARCHAR,
            rationale             VARCHAR,
            created_at            TIMESTAMPTZ NOT NULL,

            UNIQUE (general_config_id, model_name, model_config_hash)
        )
    """,
    # Every operation is a run. Generation/optimization runs produce designs;
    # evaluation runs produce metrics; filter/cluster/rank runs produce decisions.
    "runs": """
        CREATE TABLE IF NOT EXISTS runs (
            run_id             VARCHAR PRIMARY KEY,
            parent_run_id      VARCHAR REFERENCES runs(run_id),
            name               VARCHAR NOT NULL,
            tool               VARCHAR NOT NULL,
            kind               VARCHAR NOT NULL CHECK (kind IN (
                                   'generate', 'evaluate', 'filter', 'cluster',
                                   'optimize', 'rank', 'import'
                               )),
            model_config_id    VARCHAR NOT NULL REFERENCES configs(model_config_id),
            status             VARCHAR NOT NULL CHECK (status IN (
                                   'planned', 'running', 'succeeded', 'partial',
                                   'failed', 'cancelled'
                               )),
            n_requested        BIGINT CHECK (n_requested IS NULL OR n_requested >= 0),
            n_attempted        BIGINT CHECK (n_attempted IS NULL OR n_attempted >= 0),
            n_produced         BIGINT CHECK (n_produced IS NULL OR n_produced >= 0),
            n_passed           BIGINT CHECK (n_passed IS NULL OR n_passed >= 0),
            count_details      JSON,
            container_digest   VARCHAR,
            code_revision      VARCHAR,
            workflow_metadata  JSON,
            resources          JSON,
            output_uri         VARCHAR,
            error              JSON,
            created_at         TIMESTAMPTZ NOT NULL,
            started_at         TIMESTAMPTZ,
            finished_at        TIMESTAMPTZ,
            CHECK (finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at)
        )
    """,
    # A design is a candidate produced by a run. Backbone-only candidates are
    # valid, so sequence fields are nullable. Optimization children point to the
    # design they were derived from, regardless of which tool produced either.
    "designs": """
        CREATE TABLE IF NOT EXISTS designs (
            design_id        VARCHAR PRIMARY KEY,
            run_id           VARCHAR NOT NULL REFERENCES runs(run_id),
            parent_design_id VARCHAR REFERENCES designs(design_id),
            native_id        VARCHAR NOT NULL,
            candidate_type   VARCHAR NOT NULL CHECK (candidate_type IN (
                                 'sequence', 'backbone', 'complex'
                             )),
            sequence         VARCHAR,
            length           INTEGER CHECK (length IS NULL OR length > 0),
            seed             BIGINT,
            status           VARCHAR NOT NULL CHECK (status IN (
                                 'produced', 'partial', 'invalid'
                             )),
            metadata         JSON,
            created_at       TIMESTAMPTZ NOT NULL,
            UNIQUE (run_id, native_id),
            CHECK (
                (sequence IS NULL AND length IS NULL)
                OR
                (sequence IS NOT NULL AND length IS NOT NULL)
            )
        )
    """,
    # Runs and designs can each have many files. URIs should normally be relative
    # to the campaign root; checksums make relocated archives auditable.
    "artifacts": """
        CREATE TABLE IF NOT EXISTS artifacts (
            artifact_id VARCHAR PRIMARY KEY,
            run_id      VARCHAR NOT NULL REFERENCES runs(run_id),
            design_id   VARCHAR REFERENCES designs(design_id),
            kind        VARCHAR NOT NULL,
            uri         VARCHAR NOT NULL,
            media_type  VARCHAR,
            sha256      VARCHAR,
            size_bytes  BIGINT CHECK (size_bytes IS NULL OR size_bytes >= 0),
            metadata    JSON,
            created_at  TIMESTAMPTZ NOT NULL,
            UNIQUE (run_id, uri)
        )
    """,
    # Long format: one numeric observation per design, evaluator run, metric,
    # and replicate. Evaluator identity/version/parameters are reached through
    # the run's paired config rather than being repeated in every row.
    "metrics": """
        CREATE TABLE IF NOT EXISTS metrics (
            metric_id   VARCHAR PRIMARY KEY,
            run_id      VARCHAR NOT NULL REFERENCES runs(run_id),
            design_id   VARCHAR NOT NULL REFERENCES designs(design_id),
            name        VARCHAR NOT NULL,
            value       DOUBLE,
            unit        VARCHAR,
            direction   VARCHAR NOT NULL CHECK (direction IN ('min', 'max', 'none')),
            replicate   INTEGER NOT NULL DEFAULT 0 CHECK (replicate >= 0),
            status      VARCHAR NOT NULL CHECK (status IN ('ok', 'failed', 'missing')),
            details     JSON,
            measured_at TIMESTAMPTZ NOT NULL,
            UNIQUE (run_id, design_id, name, replicate),
            CHECK ((status = 'ok' AND value IS NOT NULL) OR status <> 'ok')
        )
    """,
    # Non-numeric outcomes remain distinct from metrics. A persisted rank must
    # identify the candidate scope/protocol that made the rank meaningful.
    "decisions": """
        CREATE TABLE IF NOT EXISTS decisions (
            decision_id VARCHAR PRIMARY KEY,
            run_id      VARCHAR NOT NULL REFERENCES runs(run_id),
            design_id   VARCHAR NOT NULL REFERENCES designs(design_id),
            kind        VARCHAR NOT NULL CHECK (kind IN (
                            'filter', 'cluster', 'selection', 'rank', 'label'
                        )),
            name        VARCHAR NOT NULL,
            value       VARCHAR,
            passed      BOOLEAN,
            rank        BIGINT CHECK (rank IS NULL OR rank > 0),
            scope_id    VARCHAR,
            reason      JSON,
            created_at  TIMESTAMPTZ NOT NULL,
            UNIQUE (run_id, design_id, kind, name),
            CHECK (kind <> 'rank' OR (rank IS NOT NULL AND scope_id IS NOT NULL))
        )
    """,
}

INDEXES: list[str] = [
    "CREATE INDEX IF NOT EXISTS idx_configs_general ON configs(general_config_id)",
    "CREATE INDEX IF NOT EXISTS idx_configs_hashes ON configs(general_config_hash, model_config_hash)",
    "CREATE INDEX IF NOT EXISTS idx_runs_kind_status ON runs(kind, status)",
    "CREATE INDEX IF NOT EXISTS idx_designs_run ON designs(run_id)",
    "CREATE INDEX IF NOT EXISTS idx_designs_parent ON designs(parent_design_id)",
    "CREATE INDEX IF NOT EXISTS idx_artifacts_design ON artifacts(design_id)",
    "CREATE INDEX IF NOT EXISTS idx_metrics_design ON metrics(design_id)",
    "CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics(name)",
    "CREATE INDEX IF NOT EXISTS idx_decisions_design ON decisions(design_id)",
    "CREATE INDEX IF NOT EXISTS idx_decisions_kind ON decisions(kind, name)",
]

# Stable views only. Metric pivots are deliberately exports, not schema: a
# database must not change columns merely because a new scorer was ingested.
VIEWS: dict[str, str] = {
    "design_history": """
        CREATE OR REPLACE VIEW design_history AS
        SELECT
            d.*,
            r.name AS producing_run_name,
            r.tool AS producing_tool,
            r.kind AS producing_run_kind,
            c.general_config_id,
            r.model_config_id,
            c.general_name,
            c.model_name,
            c.general_config_json,
            c.model_config_json
        FROM designs d
        JOIN runs r USING (run_id)
        JOIN configs c USING (model_config_id)
    """,
    "metric_history": """
        CREATE OR REPLACE VIEW metric_history AS
        SELECT
            m.*,
            r.name AS evaluator_run_name,
            r.tool AS evaluator_tool,
            c.general_config_id,
            r.model_config_id,
            c.general_name,
            c.model_name
        FROM metrics m
        JOIN runs r USING (run_id)
        JOIN configs c USING (model_config_id)
    """,
}

# v3 drops designs.sequence_hash. DuckDB cannot drop a column a CHECK depends
# on, and cannot drop `designs` while artifacts/metrics/decisions reference it,
# so the table and its three children are rebuilt in dependency order. Every
# statement runs inside the single transaction schema.apply() already opens.
_DESIGN_COLUMNS_V3 = (
    "design_id, run_id, parent_design_id, native_id, candidate_type, "
    "sequence, length, seed, status, metadata, created_at"
)
_REBUILT = ("designs", "artifacts", "metrics", "decisions")

MIGRATIONS: dict[int, list[str]] = {
    3: [
        f"CREATE TABLE _v3_designs AS SELECT {_DESIGN_COLUMNS_V3} FROM designs",
        *[f"CREATE TABLE _v3_{name} AS SELECT * FROM {name}" for name in _REBUILT[1:]],
        # children first, then the parent they reference
        *[f"DROP TABLE {name}" for name in reversed(_REBUILT)],
        *[TABLES[name] for name in _REBUILT],
        *[f"INSERT INTO {name} SELECT * FROM _v3_{name}" for name in _REBUILT],
        *[f"DROP TABLE _v3_{name}" for name in _REBUILT],
    ],
}


def apply(con) -> None:
    """Create or migrate the schema in one transaction."""
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS _meta (key VARCHAR PRIMARY KEY, value VARCHAR)"
        )
        _check_version(con)
        for name in TABLE_ORDER:
            con.execute(TABLES[name])
        # Migrations before indexes, not after. A migration that rebuilds a
        # table drops its indexes with it, and creating them first meant a
        # freshly migrated database ran unindexed until the next time it was
        # opened -- which is exactly when nobody is looking.
        _migrate(con)
        for ddl in INDEXES:
            con.execute(ddl)
        for ddl in VIEWS.values():
            con.execute(ddl)
        _stamp(con)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def _repair_run_parent(con, run_id: str, parent_run_id: str) -> None:
    """Repair one legacy NULL under the writer lock, preserving every dependent row.

    DuckDB rewrites indexed FK updates as DELETE/INSERT; an evaluator with
    metrics or children therefore cannot be updated in place. Rebuild the
    affected tables transactionally, as schema migrations do, only for this
    historical repair. Ordinary ingestion never takes this path.
    """
    rebuilt = tuple(TABLE_ORDER[1:])
    con.execute("BEGIN TRANSACTION")
    try:
        current = con.execute("SELECT parent_run_id FROM runs WHERE run_id = ?", [run_id]).fetchone()
        if current == (parent_run_id,):
            con.execute("COMMIT")
            return
        if current != (None,):
            raise ValueError("Parent repair requires an existing run with no stored parent")
        if run_id == parent_run_id or not con.execute(
            "SELECT 1 FROM runs WHERE run_id = ?", [parent_run_id],
        ).fetchone():
            raise ValueError("Parent repair requires a different, already ingested source run")
        for name in rebuilt:
            con.execute(f"CREATE TEMP TABLE _parent_repair_{name} AS SELECT * FROM {name}")
        con.execute(
            "UPDATE _parent_repair_runs SET parent_run_id = ? WHERE run_id = ?",
            [parent_run_id, run_id],
        )
        for name in VIEWS:
            con.execute(f"DROP VIEW {name}")
        for name in reversed(rebuilt):
            con.execute(f"DROP TABLE {name}")
        for name in rebuilt:
            con.execute(TABLES[name])
            if name in ("runs", "designs"):
                key, parent = (("run_id", "parent_run_id") if name == "runs"
                               else ("design_id", "parent_design_id"))
                total = con.execute(f"SELECT count(*) FROM _parent_repair_{name}").fetchone()[0]
                restored = 0
                while restored < total:
                    con.execute(
                        f"INSERT INTO {name} SELECT * FROM _parent_repair_{name} "
                        f"WHERE {key} NOT IN (SELECT {key} FROM {name}) "
                        f"AND ({parent} IS NULL OR {parent} IN (SELECT {key} FROM {name}))"
                    )
                    count = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                    if count == restored:
                        raise ValueError(f"Parent repair would create cyclic or missing {name} provenance")
                    restored = count
            else:
                con.execute(f"INSERT INTO {name} SELECT * FROM _parent_repair_{name}")
        for ddl in INDEXES:
            con.execute(ddl)
        for ddl in VIEWS.values():
            con.execute(ddl)
        for name in rebuilt:
            con.execute(f"DROP TABLE _parent_repair_{name}")
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise


def _current_version(con) -> int | None:
    row = con.execute("SELECT value FROM _meta WHERE key = 'schema_version'").fetchone()
    return None if row is None else int(row[0])


def _check_version(con) -> None:
    current = _current_version(con)
    if current is not None and current > SCHEMA_VERSION:
        raise RuntimeError(
            f"database is schema v{current}, this code supports up to v{SCHEMA_VERSION}"
        )


def _migrate(con) -> None:
    current = _current_version(con)
    if current is None:
        return
    for version in range(current + 1, SCHEMA_VERSION + 1):
        statements = MIGRATIONS.get(version)
        if statements is None:
            raise RuntimeError(
                f"database schema v{current} cannot be migrated automatically to v{SCHEMA_VERSION}; "
                "create a new database"
            )
        for statement in statements:
            con.execute(statement)


def _set_meta(con, key: str, value: str) -> None:
    con.execute("DELETE FROM _meta WHERE key = ?", [key])
    con.execute("INSERT INTO _meta VALUES (?, ?)", [key, value])


def _stamp(con) -> None:
    import duckdb

    _set_meta(con, "schema_version", str(SCHEMA_VERSION))
    _set_meta(con, "duckdb_version", duckdb.__version__)
    con.execute(
        "INSERT INTO _meta "
        "SELECT 'database_id', CAST(uuid() AS VARCHAR) "
        "WHERE NOT EXISTS (SELECT 1 FROM _meta WHERE key = 'database_id')"
    )
    con.execute(
        "INSERT INTO _meta "
        "SELECT 'created_at', CAST(current_timestamp AS VARCHAR) "
        "WHERE NOT EXISTS (SELECT 1 FROM _meta WHERE key = 'created_at')"
    )
