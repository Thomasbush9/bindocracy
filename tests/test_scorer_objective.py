"""Custom-objective plumbing with small synthetic model outputs, never a GPU.

The callback loader, validation, scorer loop, archive, adapter and database are
real. The model/JAX backend and structure writer in loop tests are substitutes;
these tests do not verify Mosaic weights, GPU inference or gradient behavior.
"""
from __future__ import annotations

import importlib.util
import json
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from bindocracy.adapters.base import CollectionError
from bindocracy.config.load import sha256_file
from bindocracy.paths import DRIVER_ROOT
from bindocracy.runs.manifest import ManifestError
from bindocracy.store import CampaignStore, create_database
from bindocracy.store.records import (
    CandidateType,
    CollectedRun,
    DesignRecord,
    MetricDirection,
    MetricStatus,
    RunKind,
    RunRecord,
    RunStatus,
)
from bindocracy.tools import load_configs, plan
from bindocracy.tools.scorer.adapter import ScorerOutputAdapter, _read_metrics
from bindocracy.tools.scorer.config import ScorerConfig, ScorerObjective
from bindocracy.tools.scorer.plugin import ScorerPlugin

DRIVER = DRIVER_ROOT / "scorer/score_designs.py"
WHEN = datetime(2026, 12, 15, tzinfo=UTC)
CALLBACK = '''def evaluate(*, pssm, output, key, condition, binder_length, target, parameters):
    assert pssm.shape == (binder_length, 20)
    assert target["sequence"] and target["chain_id"] == "A"
    assert target["epitope_idx"] == []
    return {"iptm": output.plddt[:binder_length].mean() + parameters["bias"]}
'''


@pytest.fixture
def driver(monkeypatch):
    # The real loader registers its callback module for Python features such
    # as dataclasses. Restore that process-global slot after each test.
    monkeypatch.setitem(sys.modules, "bindocracy_objective_callback", None)
    spec = importlib.util.spec_from_file_location("objective_scorer_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def planned(tmp_path, scorer_configs, write_design_set):
    general, model = scorer_configs
    script = tmp_path / "callback with spaces.py"
    script.write_text(CALLBACK)
    data = model.model_dump(mode="json")
    data.update(
        design_set=str(write_design_set(["AC"])),
        driver={"script": str(DRIVER)},
        readers={"complex": True, "monomer": True},
        objective={
            "script": str(script), "parameters": {"bias": -2.5, "label": "a 'quoted' value"},
            # Deliberately matches a built-in bare key: the objective namespace
            # must preserve its different direction without overriding iptm.
            "metrics": {"iptm": {"direction": "min", "unit": "fixture"}},
            "conditions": ["complex", "monomer"],
        },
    )
    data["model"]["num_samples"] = 2
    general_path, model_path = tmp_path / "general.yaml", tmp_path / "scorer.yaml"
    general_path.write_text(yaml.safe_dump(general.model_dump(mode="json")))
    model_path.write_text(yaml.safe_dump(data))
    loaded = load_configs(general_path, model_path)
    manifest = plan(loaded, tmp_path / "run with spaces")
    return loaded, manifest, script


def test_archive_launch_and_config_are_independent_of_live_script(planned, driver):
    loaded, manifest, script = planned
    frozen_hash = loaded.model.protocol_hash
    script.write_text("raise AssertionError('mutable source must not execute')\n")
    launch = ScorerPlugin().launch_spec(manifest, 0)
    parsed = shlex.split(launch.command)
    assert parsed[-len(launch.argv):] == list(launch.argv)
    archived = Path(launch.argv[launch.argv.index("--objective-script") + 1])
    config = json.loads(launch.argv[launch.argv.index("--objective-config") + 1])
    assert archived != script and archived.read_text() == CALLBACK
    assert config["parameters"] == {"bias": -2.5, "label": "a 'quoted' value"}
    assert loaded.model.protocol_hash == frozen_hash
    script.unlink()
    manifest.verify_inputs()
    callback = driver.load_objective(archived, config)
    values = driver.evaluate_objective(
        callback, config, pssm=np.eye(20)[:2],
        output=SimpleNamespace(plddt=np.array([70., 90., 50.])),
        key=17, condition="complex", binder_length=2,
    )
    assert values == {"iptm": 77.5}
    archived.write_text(CALLBACK + "\n# changed archive\n")
    with pytest.raises(ManifestError, match="archived"):
        manifest.verify_inputs()
    with pytest.raises(ValueError, match="digest"):
        driver.load_objective(archived, config)


def test_code_and_parameters_change_protocol_and_config_identity(planned):
    loaded, manifest, script = planned
    script.write_text(CALLBACK + "\n# revised science\n")
    changed_code = load_configs(loaded.general_path, loaded.model_path)
    assert changed_code.model.protocol_hash != loaded.model.protocol_hash
    assert changed_code.to_record().model_config_id != loaded.to_record().model_config_id
    data = yaml.safe_load(loaded.model_path.read_text())
    data["objective"]["parameters"]["bias"] = 5
    loaded.model_path.write_text(yaml.safe_dump(data))
    changed_parameters = load_configs(loaded.general_path, loaded.model_path)
    assert changed_parameters.model.protocol_hash != changed_code.model.protocol_hash
    assert manifest.workflow["objective"]["parameters"]["bias"] == -2.5


def test_preflight_never_imports_user_code_and_detects_changes(planned):
    loaded, _, script = planned
    script.write_text("raise RuntimeError('never import on login node')\n")
    reloaded = load_configs(loaded.general_path, loaded.model_path)
    assert reloaded.model.objective.script_sha256 == sha256_file(script)
    script.write_text("raise RuntimeError('edited after loading')\n")
    with pytest.raises(ValueError, match="changed after preflight"):
        ScorerPlugin().tool_plan(reloaded)


@pytest.mark.parametrize("update,fragment", [
    ({"conditions": []}, "nonempty"),
    ({"conditions": ["complex", "complex"]}, "unique"),
    ({"conditions": ["unknown"]}, "complex"),
    ({"metrics": {}}, "at least 1"),
    ({"metrics": {"bad.name": {"direction": "min"}}}, "lower_snake_case"),
    ({"metrics": {"loss": {"direction": "none"}}}, "min"),
    ({"parameters": {"weight": float("nan")}}, "JSON"),
])
def test_invalid_objective_declarations_are_rejected(tmp_path, update, fragment):
    config = {"script": tmp_path / "unused.py", "metrics": {"loss": {"direction": "min"}}}
    with pytest.raises(ValueError, match=fragment):
        ScorerObjective.model_validate({**config, **update})


def test_objective_cannot_request_an_unfolded_condition(scorer_configs, tmp_path):
    _, model = scorer_configs
    data = model.model_dump(mode="json")
    data["objective"] = {
        "script": str(tmp_path / "unused.py"), "conditions": ["monomer"],
        "metrics": {"loss": {"direction": "min"}},
    }
    with pytest.raises(ValueError, match="no enabled reader"):
        ScorerConfig.model_validate(data)


@pytest.mark.parametrize("value", [None, [1.], np.array([1.]), np.nan, np.inf, True, "1", 1 + 2j])
def test_callback_rejects_nonscalar_or_nonfinite_values(driver, value):
    config = {"conditions": ["complex"], "metrics": {"loss": {}}, "target": {}, "parameters": {}}
    with pytest.raises(ValueError, match="scalar|finite"):
        driver.evaluate_objective(
            lambda **kw: {"loss": value}, config, pssm=None, output=None,
            key=None, condition="complex", binder_length=2,
        )


@pytest.mark.parametrize("result", [{}, {"loss": 1., "undeclared": 3.}, {"wrong": 2.}, 3.])
def test_callback_requires_exact_declared_mapping(driver, result):
    config = {"conditions": ["complex"], "metrics": {"loss": {}}, "target": {}, "parameters": {}}
    with pytest.raises((TypeError, ValueError), match="mapping|missing|undeclared"):
        driver.evaluate_objective(
            lambda **kw: result, config, pssm=None, output=None,
            key=None, condition="complex", binder_length=2,
        )


def test_callback_receives_original_objects_and_skips_other_conditions(driver):
    pssm, output, key = np.eye(20)[:2], SimpleNamespace(score=-0.75), object()
    config = {"conditions": ["complex"], "metrics": {"loss": {}},
              "target": {"epitope_idx": [3]}, "parameters": {"weight": 2}}

    def callback(**kw):
        assert kw["pssm"] is pssm and kw["output"] is output and kw["key"] is key
        assert kw["binder_length"] == 2 and kw["condition"] == "complex"
        assert kw["target"] == {"epitope_idx": [3]}
        return {"loss": kw["output"].score * kw["parameters"]["weight"]}

    assert driver.evaluate_objective(
        callback, config, pssm=pssm, output=output, key=key, condition="complex", binder_length=2,
    ) == {"loss": -1.5}
    assert driver.evaluate_objective(
        callback, config, pssm=pssm, output=output, key=key, condition="monomer", binder_length=2,
    ) == {}


def _run_fixture_model(monkeypatch, driver, manifest):
    """Run the actual scoring loop with a synthetic CPU model, not GPU evidence."""
    jax = SimpleNamespace(
        __version__="fixture", default_backend=lambda: "gpu", devices=lambda: ["fixture"],
        clear_caches=lambda: None, random=SimpleNamespace(key=lambda seed: seed),
        nn=SimpleNamespace(one_hot=lambda values, n: np.eye(n)[values]), numpy=np,
    )
    monkeypatch.setitem(sys.modules, "jax", jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", np)
    predictions = []
    output = SimpleNamespace(plddt=np.array([70., 90., 50.]), pae=np.ones((3, 3)))
    monkeypatch.setattr(driver, "load_model", lambda *args: object())
    monkeypatch.setattr(driver, "build_features", lambda *args, **kw: (object(), None))

    def predict(*args, **kw):
        predictions.append(kw["sample"])
        return output

    def builtin(pssm, actual, **kw):
        assert actual is output
        return {"iptm": .8} if kw["condition"] == "complex" else {"mono_plddt": 80.}

    def save_pose(actual, path, save_dir):
        assert actual is output
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic pose bytes\n")
        return str(path.relative_to(save_dir))

    monkeypatch.setattr(driver, "fold", predict)
    monkeypatch.setattr(driver, "metrics", builtin)
    monkeypatch.setattr(driver, "save_structure", save_pose)
    launch = ScorerPlugin().launch_spec(manifest, 0)
    monkeypatch.setattr(sys, "argv", list(launch.argv[2:]))
    code = driver.main()
    rows = [json.loads(line) for line in manifest.path(manifest.tasks[0].designs).read_text().splitlines()]
    status = json.loads(manifest.path(manifest.tasks[0].status).read_text())
    return code, rows, status, predictions


def test_same_predictions_feed_custom_builtin_structures_and_database(planned, driver, monkeypatch, tmp_path):
    _, manifest, _ = planned
    code, rows, status, predictions = _run_fixture_model(monkeypatch, driver, manifest)
    assert code == 0 and status["status"] == "succeeded"
    assert predictions == [0, 1, 0, 1]  # two samples per condition; no custom refold
    assert {row["objective_metrics"]["iptm"] for row in rows} == {77.5}
    collected = ScorerOutputAdapter().collect(manifest.directory, manifest.to_run_record())
    assert collected.run.status == RunStatus.SUCCEEDED
    assert len(collected.designs) == 0
    structures = [item for item in collected.artifacts if item.kind == "predicted_structure"]
    assert {(item.metadata["condition"], item.metadata["replicate"]) for item in structures} == {
        ("complex", 0), ("complex", 1), ("monomer", 0), ("monomer", 1),
    }
    assert all(manifest.path(item.uri).read_text() == "synthetic pose bytes\n" for item in structures)
    assert any(item.kind == "objective_script" for item in collected.artifacts)
    assert all(
        metric.direction == MetricDirection.MIN and metric.unit == "fixture"
        for metric in collected.metrics if "_objective_" in metric.name
    )
    database = create_database(tmp_path / "campaign.duckdb")
    source = RunRecord(run_id="source", name="source", tool="fixture", kind=RunKind.GENERATE,
                       model_config_id=manifest.model_config_id, status=RunStatus.SUCCEEDED)
    with CampaignStore(database) as store:
        store.ingest(CollectedRun(run=source, designs=(DesignRecord(
            design_id="design-000", run_id="source", native_id="0",
            candidate_type=CandidateType.SEQUENCE, sequence="AC",
        ),)), configs=[manifest.config])
        store.ingest(collected)
        stored = store.connection.execute(
            "SELECT run_id, design_id, name, value, direction, replicate, "
            "details->>'condition' FROM metrics ORDER BY name, replicate"
        ).fetchall()
    assert set(stored) == {
        (manifest.run_id, "design-000", name, value, direction, sample, condition)
        for name, value, direction, condition in (
            ("boltz2_iptm", .8, "max", "complex"),
            ("boltz2_mono_plddt", 80., "max", "monomer"),
            ("boltz2_objective_complex_iptm", 77.5, "min", "complex"),
            ("boltz2_objective_monomer_iptm", 77.5, "min", "monomer"),
        ) for sample in (0, 1)
    }


@pytest.mark.parametrize("source,fragment", [
    ("def evaluate(**kw): raise RuntimeError('callback exploded')\n", "callback exploded"),
    ("raise RuntimeError('import exploded')\n", "import exploded"),
    ("not_a_callback = 1\n", "callable evaluate"),
    ("def evaluate(**kw): return {}\n", "missing"),
    ("def evaluate(**kw): return {'iptm': [1]}\n", "scalar"),
    ("def evaluate(**kw): return {'iptm': float('nan')}\n", "finite"),
])
def test_callback_failures_preserve_partial_metrics_and_saved_poses(
    planned, driver, monkeypatch, tmp_path, source, fragment,
):
    loaded, _, script = planned
    script.write_text(source)
    manifest = plan(load_configs(loaded.general_path, loaded.model_path), tmp_path / "failed custom")
    code, rows, status, predictions = _run_fixture_model(monkeypatch, driver, manifest)
    assert code == 1 and status["status"] == "partial" and status["objective_failures"] == 4
    assert predictions == [0, 1, 0, 1]
    assert all(fragment in row["objective_failed"] for row in rows)
    collected = ScorerOutputAdapter().collect(manifest.directory, manifest.to_run_record())
    assert collected.run.status == RunStatus.PARTIAL
    assert collected.run.count_details["fold_failures"]["objective"] == 4
    assert len([item for item in collected.artifacts if item.kind == "predicted_structure"]) == 4
    custom = [metric for metric in collected.metrics if "_objective_" in metric.name]
    assert len(custom) == 4 and all(metric.status == MetricStatus.FAILED for metric in custom)
    assert all(fragment in metric.details["error"] for metric in custom)
    assert all(metric.status == MetricStatus.OK for metric in collected.metrics if metric not in custom)


def test_only_requested_conditions_invoke_the_objective(planned, driver, monkeypatch, tmp_path):
    loaded, _, script = planned
    script.write_text(
        "def evaluate(**kw):\n"
        "    assert kw['condition'] == 'complex'\n"
        "    return {'iptm': -0.5}\n"
    )
    data = yaml.safe_load(loaded.model_path.read_text())
    data["objective"]["conditions"] = ["complex"]
    loaded.model_path.write_text(yaml.safe_dump(data))
    manifest = plan(load_configs(loaded.general_path, loaded.model_path), tmp_path / "complex only")
    code, rows, status, predictions = _run_fixture_model(monkeypatch, driver, manifest)
    assert code == 0 and status["status"] == "succeeded"
    assert predictions == [0, 1, 0, 1]
    assert [row["condition"] for row in rows if "objective_metrics" in row] == ["complex", "complex"]
    collected = ScorerOutputAdapter().collect(manifest.directory, manifest.to_run_record())
    assert {metric.name for metric in collected.metrics} == {
        "boltz2_iptm", "boltz2_mono_plddt", "boltz2_objective_complex_iptm",
    }


def test_normal_scorer_path_has_no_objective_output(planned, driver, monkeypatch, tmp_path):
    loaded, _, _ = planned
    data = yaml.safe_load(loaded.model_path.read_text())
    data.pop("objective")
    loaded.model_path.write_text(yaml.safe_dump(data))
    manifest = plan(load_configs(loaded.general_path, loaded.model_path), tmp_path / "normal")
    code, rows, status, predictions = _run_fixture_model(monkeypatch, driver, manifest)
    assert code == 0 and status["status"] == "succeeded"
    assert predictions == [0, 1, 0, 1]
    assert all("objective_metrics" not in row for row in rows)
    assert "objective" not in manifest.workflow and "objective_script" not in manifest.provenance
    collected = ScorerOutputAdapter().collect(manifest.directory, manifest.to_run_record())
    assert {metric.name for metric in collected.metrics} == {"boltz2_iptm", "boltz2_mono_plddt"}


@pytest.mark.parametrize("custom", [None, {}, {"iptm": 2, "extra": 3}, {"iptm": [2]}, {"iptm": float("inf")}])
def test_ingestion_marks_invalid_custom_output_failed_without_losing_builtins(planned, tmp_path, custom):
    _, manifest, _ = planned
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps({
        "index": 0, "condition": "complex", "replicate": 3, "metrics": {"iptm": .7},
        "objective_metrics": custom, "structure": "kept.pdb",
    }) + "\n")
    records, counts = _read_metrics(
        path, index_to_design={0: "candidate"}, prefix="boltz2", run_id="run",
        fallback_time=WHEN, objective=manifest.workflow["objective"],
    )
    assert counts["failures"] == {"objective": 1}
    assert counts["structures"] == [("kept.pdb", "candidate", "complex", 3)]
    assert {(record.name, record.status) for record in records} == {
        ("boltz2_iptm", MetricStatus.OK), ("boltz2_objective_complex_iptm", MetricStatus.FAILED),
    }
    assert all(record.replicate == 3 and record.details["condition"] == "complex" for record in records)


def test_target_hotspots_are_mapped_and_hashed_with_callback_context(planned, tmp_path):
    loaded, original, _ = planned
    target = loaded.general.target
    three_letter = dict(zip(
        "ACDEFGHIKLMNPQRSTVWY",
        ("ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS",
         "LEU", "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR"),
    ))
    sequence = loaded.preflight.target_sequence
    pdb = tmp_path / "author numbered target.pdb"
    pdb.write_text("\n".join(
        f"ATOM  {i + 1:>5d}  CA  {three_letter[aa]} A{i + 101:>4d}    "
        f"{float(i):>8.3f}{0.:>8.3f}{0.:>8.3f}  1.00  0.00           C"
        for i, aa in enumerate(sequence)
    ) + "\nEND\n")
    general = loaded.general.model_dump(mode="json")
    general["target"].update(structure_pdb=str(pdb), hotspots=["A103", "A101"])
    loaded.general_path.write_text(yaml.safe_dump(general))
    reloaded = load_configs(loaded.general_path, loaded.model_path)
    manifest = plan(reloaded, tmp_path / "mapped hotspots")
    assert manifest.workflow["objective"]["target"] == {
        "name": target.name, "sequence": sequence, "chain_id": "A",
        "hotspots": ["A103", "A101"], "epitope_idx": [0, 2],
    }
    assert manifest.workflow["protocol_sha256"] != original.workflow["protocol_sha256"]
    assert manifest.inputs["objective_target_structure"].sha256 == sha256_file(pdb)


def test_undeclared_condition_output_is_not_ingested(planned, tmp_path):
    _, manifest, _ = planned
    config = {**manifest.workflow["objective"], "conditions": ["complex"]}
    path = tmp_path / "wrong-condition.jsonl"
    path.write_text(json.dumps({"index": 0, "condition": "monomer", "objective_metrics": {"iptm": 1}}))
    with pytest.raises(CollectionError, match="not declared"):
        _read_metrics(path, index_to_design={0: "d"}, prefix="boltz2", run_id="r",
                      fallback_time=WHEN, objective=config)
