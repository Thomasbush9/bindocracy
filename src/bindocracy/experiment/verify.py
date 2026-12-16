"""Check the task, collection and ingested metric, not just scheduler completion."""

import json
from pathlib import Path

from bindocracy.runs.selection import read_only
from bindocracy.runs.staging import read_collected


def verify(work: Path) -> dict:
    work = work.resolve()
    run = work / "runs" / "count-lf"
    expected = json.loads((work / "expected.json").read_text())["file_lf"]
    task = json.loads((run / "tasks/0000/status.json").read_text())
    # Function workers write semantic status before the harness returns; that
    # tool-authored receipt need not carry the wrapper process's exit code.
    if task["status"] != "succeeded" or task["exit_code"] not in (None, 0):
        raise ValueError(f"worker did not succeed: {task}")
    bundle = read_collected(run / "collected.json")
    if bundle.run.status != "succeeded" or [
        (row.name, row.status, row.value) for row in bundle.metrics
    ] != [("file_lf", "ok", expected)]:
        raise ValueError(f"unexpected collection: {run / 'collected.json'}")
    database = work / "campaign.duckdb"
    marker = json.loads((run / "ingested.json").read_text())
    if Path(marker["database"]) != database or not (run / "generation.done").is_file():
        raise ValueError("workflow has not completed ingestion into the expected database")
    with read_only(database) as con:
        rows = con.execute(
            "SELECT r.status, m.design_id, m.name, m.status, m.value FROM runs r "
            "JOIN metrics m ON m.run_id = r.run_id WHERE r.run_id = ?", [bundle.run.run_id],
        ).fetchall()
    if rows != [("succeeded", bundle.metrics[0].design_id, "file_lf", "ok", expected)]:
        raise ValueError(f"unexpected database result: {rows}")
    return {"run_id": bundle.run.run_id, "status": rows[0][0], "file_lf": int(rows[0][4])}
