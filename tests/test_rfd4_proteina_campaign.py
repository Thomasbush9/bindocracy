"""Plan through the registry, then ingest real saved output without running a model."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from conftest import RFD4_BINDER, write_rfd4_configs, write_rfd4_task

from bindocracy.campaign.plan import PlanError, build_plan, load_plan
from bindocracy.runs import ingest_bundle, read_collected, write_collected
from bindocracy.runs.manifest import RunManifest
from bindocracy.store import CampaignStore, create_database
from bindocracy.tools import collect_run


def campaign_request(root: Path) -> tuple[Path, Path, Path]:
    general, model = write_rfd4_configs(root, sampling={"jobs": 2})
    index = root / "index.yaml"
    index.write_text(yaml.safe_dump({
        "database": str(root / "campaign.duckdb"),
        "run_root": str(root / "runs"),
        "general_config": str(general),
        "runs": [{"name": "rfd4", "config": str(model)}],
    }))
    site = root / "site.yaml"
    site.write_text(yaml.safe_dump({
        "controller": {
            "account": "test-account",
            "partition": "test-controller",
            "cpus": 1,
            "memory_gb": 4,
            "walltime": "01:00:00",
            "gpus": 0,
        },
        "max_workers": 2,
        "max_total_gpus": 2,
    }))
    return index, site, root / "plan"


def test_registry_campaign_collects_and_round_trips_real_output(tmp_path: Path) -> None:
    root = tmp_path / "campaign with spaces"
    root.mkdir()
    request = campaign_request(root)
    frozen = build_plan(*request)
    run = frozen["runs"][0]
    manifest = RunManifest.read(run["manifest"])

    assert run["tool"] == "rfd4_proteina"
    assert run["kind"] == "generate"
    assert run["tasks"] == 2
    assert run["resources"]["gpu"] == 1
    assert run["scope"]["generation_request_slots"] == 8
    assert run["scope"]["guaranteed_outputs"] is False
    assert not Path(frozen["database"]).exists()

    # A frozen campaign must not re-read the user's mutable config pair at collection.
    (root / "general.yaml").write_text("not a general config\n")
    (root / "rfd4_proteina.yaml").write_text("tool: nonexistent\n")
    for task in manifest.tasks:
        write_rfd4_task(manifest.directory, task.task_id, status={
            "task_id": task.task_id,
            "status": "succeeded",
            "started_at": "2026-10-22T19:00:00+00:00",
            "finished_at": "2026-10-22T20:33:00+00:00",
            "exit_code": 0,
            "written_by": "harness",
        })

    collected = collect_run(run["manifest"])
    bundle = write_collected(collected, manifest.directory / "collected.json")
    recovered = read_collected(bundle)
    assert recovered.content_hash() == collected.content_hash()

    database = create_database(frozen["database"])
    assert ingest_bundle(database, bundle) is True
    assert ingest_bundle(database, bundle) is False

    with CampaignStore(database, read_only=True) as store:
        connection = store.connection
        assert connection.execute(
            "SELECT tool, kind, status, n_requested, n_attempted, n_produced, n_passed "
            "FROM runs"
        ).fetchall() == [("rfd4_proteina", "generate", "succeeded", 8, 8, 8, None)]
        assert connection.execute(
            "SELECT native_id, sequence, length, seed FROM designs ORDER BY native_id"
        ).fetchall() == [
            (f"task-{task:04d}-y84_{index}", RFD4_BINDER, len(RFD4_BINDER), 202610224)
            for task in range(2)
            for index in range(4)
        ]
        assert connection.execute("SELECT count(*) FROM metrics").fetchone() == (0,)
        structures = connection.execute(
            "SELECT uri FROM artifacts WHERE kind = 'design_structure' ORDER BY uri"
        ).fetchall()
        assert structures == [
            (f"tasks/{task:04d}/inference_samples/y84_{index}/y84_{index}_generated.cif",)
            for task in range(2)
            for index in range(4)
        ]
        assert all((manifest.directory / uri).is_file() for (uri,) in structures)
    assert load_plan(request[2] / "plan.json")["digest"] == frozen["digest"]


@pytest.mark.parametrize(
    "changed", ["target.cif", "weights/config.json", "weights/model.safetensors"]
)
def test_frozen_campaign_refuses_changed_target_or_checkpoint(tmp_path: Path, changed: str) -> None:
    request = campaign_request(tmp_path)
    frozen = build_plan(*request)
    path = tmp_path / changed
    path.write_bytes(path.read_bytes() + b"\nchanged\n")

    with pytest.raises(PlanError, match="changed"):
        load_plan(request[2] / "plan.json")
    assert load_plan(request[2] / "plan.json", verify=False)["digest"] == frozen["digest"]
