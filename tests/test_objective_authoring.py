"""Editable objectives keep source protocols and missing measurements explicit."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import test_onboarding_cli as onboarding
import yaml
from test_onboarding_cli import invoke, result_of
from test_scorer_onboarding import make_campaign

from bindocracy.config.models import GeneralConfig
from bindocracy.functions.run import FunctionRunConfig, FunctionRunError, resolve_function
from bindocracy.launches.authoring import load_launch
from bindocracy.paths import DRIVER_ROOT

onboarded = onboarding.onboarded


def test_mosaic_conditions_and_editable_callback_are_independent_per_campaign(onboarded, tmp_path):
    project, _ = onboarded
    result = result_of(invoke(
        "add", "scorer", "custom", "--project", project, "--preset", "boltz2-smoke",
        "--condition", "complex", "--condition", "monomer", "--custom-loss",
    ))
    saved = yaml.safe_load(Path(result["config"]).read_text())["settings"]
    assert saved["readers"]["complex"] and saved["readers"]["monomer"]
    assert saved["objective"]["metrics"]["loss"]["direction"] == "min"
    assert saved["objective"]["metrics"]["interface_confidence"]["direction"] == "max"
    source = Path(saved["objective"]["script"])
    source.write_text(source.read_text() + "\n# project edits\n")
    campaign = make_campaign(project, tmp_path)
    result_of(invoke("score-run", "r0002", "--scorer", "custom", "--directory", campaign, "--author-only"))
    local = Path(load_launch(campaign, "custom").settings["objective"]["script"])
    assert local.parent == campaign / "launches/custom"
    assert local.read_text() == source.read_text()
    frozen = local.read_bytes()
    source.write_text(source.read_text() + "\n# later project edit\n")
    result_of(invoke("score-run", "r0002", "--scorer", "custom", "--directory", campaign, "--author-only"))
    assert local.read_bytes() == frozen


@pytest.mark.parametrize("conditions", [("complex",), ("monomer",), ("complex", "monomer")])
def test_explicit_fold_conditions_select_only_requested_inferences(onboarded, conditions):
    project, _ = onboarded
    flags = [value for condition in conditions for value in ("--condition", condition)]
    result = result_of(invoke(
        "add", "scorer", "fold", "--project", project, "--preset", "boltz2-smoke", *flags,
    ))
    readers = result["protocol"]["readers"]
    assert readers["complex"] == ("complex" in conditions)
    assert readers["monomer"] == ("monomer" in conditions)


@pytest.mark.parametrize("options, message", [
    (["--preset", "weighted-objective"], "requires --term"),
    (["--preset", "weighted-objective", "--term", "x=nan"], "finite-WEIGHT"),
    (["--preset", "weighted-objective", "--term", "x=1", "--term", "x=2"], "Duplicate"),
    (["--preset", "sequence", "--term", "x=1"], "only for"),
    (["--preset", "sequence", "--condition", "monomer"], "Mosaic scorer"),
    (["--preset", "sequence", "--custom-loss"], "requires a Mosaic"),
    (["--preset", "boltz2-smoke", "--condition", "monomer", "--custom-loss"], "complex condition"),
    (["--preset", "boltz2-smoke", "--condition", "other"], "complex or monomer"),
])
def test_invalid_objective_authoring_never_publishes(onboarded, options, message):
    project, _ = onboarded
    result = invoke("add", "scorer", "invalid", "--project", project, *options)
    assert result.exit_code == 2
    assert message in json.loads(result.stderr)["error"]["message"]
    assert not (project / "scorers/invalid").exists()


def test_weighted_objective_requires_exact_metric_bindings_before_execution(onboarded, tmp_path):
    project, _ = onboarded
    authored = result_of(invoke(
        "add", "scorer", "rank", "--project", project, "--preset", "weighted-objective",
        "--term", "confidence=-1", "--term", "distance=0.1",
    ))
    settings = yaml.safe_load(Path(authored["config"]).read_text())["settings"]
    assert settings["function"]["required_metrics"] == ["confidence", "distance"]
    model = FunctionRunConfig.model_validate({
        "name": "rank", "tool": "function", "design_set": tmp_path / "design-set.json",
        "resources": {"gpus": 0, "cpus": 1, "memory_gb": 1, "walltime": "00:01:00"},
        **settings,
    })
    # Resolution refuses aliases before reading a database or starting the driver.
    with pytest.raises(FunctionRunError, match="confidence, distance"):
        resolve_function(model, GeneralConfig.model_construct(), "ACDE")
    bound = FunctionRunConfig.model_validate({
        **model.model_dump(),
        "metric_inputs": {
            "confidence": {"run_id": "exact-confidence-run", "metric": "boltz2_iptm", "replicate": 0},
            "distance": {"run_id": "exact-geometry-run", "metric": "distance", "replicate": 0},
        },
    })
    assert resolve_function(bound, GeneralConfig.model_construct(), "ACDE").name == "weighted_objective"
    campaign = make_campaign(project, tmp_path)
    result_of(invoke("score-run", "r0002", "--scorer", "rank", "--directory", campaign, "--author-only"))
    local = load_launch(campaign, "rank")
    assert Path(local.settings["function"]["script"]).parent == campaign / "launches/rank"
    assert local.resources.gpus == 0


def run_objective(tmp_path, candidates, *terms):
    script = tmp_path / "objective.py"
    shutil.copyfile(DRIVER_ROOT / "functions/weighted_objective.py", script)
    shutil.copyfile(DRIVER_ROOT / "bindocracy_io.py", tmp_path / "bindocracy_io.py")
    inputs, outputs = tmp_path / "inputs.jsonl", tmp_path / "outputs.jsonl"
    inputs.write_text("".join(json.dumps(row) + "\n" for row in candidates))
    args = [value for term in terms for value in ("--term", term)]
    result = subprocess.run(
        [sys.executable, str(script), "--inputs", str(inputs), "--outputs", str(outputs), *args],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": ""}, capture_output=True, text=True, timeout=10, check=False,
    )
    rows = [json.loads(line) for line in outputs.read_text().splitlines()] if outputs.exists() else []
    return result, rows


def test_weighted_loss_preserves_signs_and_missing_measurements(tmp_path):
    result, rows = run_objective(tmp_path, [
        {"index": 0, "metrics": {"confidence": 0.8, "distance": 4}},
        {"index": 1, "metrics": {"confidence": 0.6, "distance": 2}},
        {"index": 2, "metrics": {"confidence": 0.9}},
        {"index": 3, "metrics": {"confidence": None, "distance": 1}},
    ], "confidence=-1", "distance=0.1")
    assert result.returncode == 0, result.stderr
    assert rows[0]["metrics"]["objective_loss"] == pytest.approx(-0.4)
    assert rows[1]["metrics"]["objective_loss"] == pytest.approx(-0.4)
    assert "failed" in rows[2] and "distance" in rows[2]["failed"]
    assert "failed" in rows[3] and "confidence" in rows[3]["failed"]
    assert "metrics" not in rows[2] and "metrics" not in rows[3]


@pytest.mark.parametrize("terms", [("x=nan",), ("x=inf",), ("x=1", "x=2"), ("=1",)])
def test_invalid_weighted_protocol_fails_without_output(tmp_path, terms):
    result, rows = run_objective(tmp_path, [{"index": 0, "metrics": {"x": 1}}], *terms)
    assert result.returncode == 2 and rows == []
