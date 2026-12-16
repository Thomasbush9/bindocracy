"""Geometry preserves registered confidence sidecars without inventing measurements."""
from pathlib import Path

import numpy as np
import pytest
import test_scoring_functions as functions
from test_ipdae import _write_pose

from bindocracy.functions.contract import FunctionInput
from bindocracy.functions.models import builtin
from bindocracy.functions.run import FunctionRunError, run_function
from bindocracy.functions.runner import FunctionError, preflight_custom, run_custom
from bindocracy.runs.inputs import digest_of
from bindocracy.store import CampaignStore
from bindocracy.store.records import RunStatus

function_campaign = functions.function_campaign


def test_epitope_geometry_completes_without_undefined_confidence(tmp_path):
    pose = tmp_path / "complex.pdb"
    _write_pose(pose, np.array([[0., 0., 0.], [1., 0., 0.], [100., 0., 0.],
                                [101., 0., 0.], [102., 0., 0.]]), 2)
    function = builtin("epitope", args=("--hotspots", "1"))
    result = run_custom(
        function, [FunctionInput(index=0, design_id="candidate", sequence="AA", structure=pose,
                                 source_model="boltz2")], run_id="geometry",
        work_dir=tmp_path / "geometry", measured_at=functions.WHEN,
    )
    assert result.n_scored == 1 and not result.failures and not result.incomplete
    values = {row.name: row.value for row in result.records}
    assert values["boltz2_epitope_coverage"] == 0
    assert values["boltz2_epitope_offset"] > 90
    assert "boltz2_ipdae_epitope" not in values
    assert all(row.details["unmeasured_optional_metrics"] == ["ipdae_epitope"]
               for row in result.records)


def test_optional_outputs_must_be_declared_measurements():
    function = builtin("epitope", args=("--hotspots", "1"))
    with pytest.raises(FunctionError, match="optional_metrics.*undeclared"):
        preflight_custom(function.model_copy(update={"optional_metrics": ("typo",)}))


def test_confidence_sidecar_requires_a_structure():
    function = builtin("epitope", args=("--hotspots", "1"))
    with pytest.raises(ValueError, match="interface_pae.*structure"):
        type(function).model_validate({**function.model_dump(), "inputs": ["interface_pae"]})


@pytest.fixture
def sidecars(function_campaign, tmp_path):
    database, general, config, artifacts = function_campaign
    paths = []
    with CampaignStore(database) as store:
        for index, artifact in enumerate(artifacts):
            path = tmp_path / "source" / f"{index}.pae.npz"
            np.savez(path, interface_pae=np.full((4, 4), index + 0.5), binder_length=4)
            digest = digest_of(path)
            store.connection.execute(
                "INSERT INTO artifacts SELECT * REPLACE (? AS artifact_id, ? AS kind, ? AS uri, "
                "? AS sha256, ? AS size_bytes) FROM artifacts WHERE artifact_id = ?",
                [f"pae-{index}", "interface_pae", path.name, digest.sha256,
                 digest.size_bytes, artifact.artifact_id],
            )
            paths.append(path)
    config.function.script.write_text(
        "from pathlib import Path\n"
        "from bindocracy_io import run_scoring\n"
        "def score(row, args):\n"
        "    pose = Path(row['structure'])\n"
        "    sidecar = pose.with_name(pose.stem + '.pae.npz')\n"
        "    return {'byte_count': len(sidecar.read_bytes()), 'other_value': 7}\n"
        "if __name__ == '__main__': run_scoring(score)\n"
    )
    config = config.model_copy(update={
        "function": config.function.model_copy(update={"inputs": ("structure", "interface_pae")}),
    })
    return database, general, config, paths


@pytest.mark.parametrize("managed", [False, True])
def test_registered_pae_bytes_are_frozen_and_provenance_survives(sidecars, tmp_path, managed):
    database, general, config, paths = sidecars
    expected = {f"d{i}": path.stat().st_size for i, path in enumerate(paths)}
    if managed:
        manifest = functions._managed_plan(tmp_path, general, config)
        for path in paths:
            path.write_text("mutable source no longer contains the approved data")
        result = functions._managed_execute(manifest)
    else:
        result, _ = run_function(database=database, general=general, config=config,
                                 output_dir=tmp_path / "derived")
    assert result.run.status == RunStatus.SUCCEEDED
    assert {row.design_id: row.value for row in result.metrics
            if row.name == "synthetic_byte_count"} == expected
    for row in result.metrics:
        evidence = row.details["source_artifact"]["interface_pae"]
        archived = Path(evidence["consumed_path"])
        assert archived.is_file() and archived not in paths
        assert digest_of(archived).sha256 == evidence["sha256"] == evidence["recorded_sha256"]
        assert evidence["artifact_id"] == f"pae-{row.design_id[1:]}"


@pytest.mark.parametrize("mutation", ["changed", "missing", "duplicate"])
def test_invalid_registered_sidecar_is_rejected_before_worker(sidecars, tmp_path, mutation):
    database, general, config, paths = sidecars
    if mutation == "changed":
        paths[0].write_bytes(b"x" * paths[0].stat().st_size)
    elif mutation == "missing":
        paths[0].unlink()
    else:
        with CampaignStore(database) as store:
            store.connection.execute(
                "INSERT INTO artifacts SELECT * REPLACE ('duplicate-pae' AS artifact_id, ? AS uri) "
                "FROM artifacts WHERE artifact_id = 'pae-0'",
                [str(paths[0])],
            )
    with pytest.raises((FunctionRunError, OSError)):
        functions._managed_plan(tmp_path, general, config)
    assert not (tmp_path / "managed/tasks").exists()
