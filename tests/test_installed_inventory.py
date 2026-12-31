"""Installed inventory checks tiny explicit assets, never user caches or runtimes."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.runs.msa import MsaConfig, _database_files


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BINDOCRACY_CONFIG", str(tmp_path / "private" / "config.yaml"))
    monkeypatch.setenv("BINDOCRACY_CACHE", str(tmp_path / "cache"))


def invoke(*args, machine=True):
    return CliRunner().invoke(app, [*(["--json"] if machine else []), "tools", *map(str, args)])


def payload(result):
    assert result.exit_code == 0, result.output
    assert not result.stderr
    return json.loads(result.stdout)["result"]


def image(path):
    path.write_bytes(bytes(32) + b"SIF_MAGIC\0" + b"fixture")
    return path


def configure(root, tools=None, msa=None):
    config = root / "bindocracy.yaml"
    config.write_text(yaml.safe_dump({
        "project_dir": str(root), "images_dir": str(root / "uncreated-assets"),
        "tools": tools or {}, **({"msa": msa} if msa is not None else {}),
    }))
    return config


def scorer_settings(root):
    weights = root / "weights"
    weights.mkdir()
    wrapper = root / "exec.sh"
    wrapper.write_text("#!/bin/sh\nexit 1\n")
    return {"runtime": {"container": str(image(root / "mosaic.sif")),
                        "weights": str(weights), "exec_wrapper": str(wrapper),
                        "scratch": str(root / "uncreated-scratch")}}


def msa_settings(root):
    database = root / "msa-db"
    database.mkdir()
    cache = root / "msa-cache"
    cache.mkdir()
    settings = {"container": str(image(root / "msa.sif")), "database": str(database),
                "cache": str(cache), "use_env": False}
    for path in _database_files(MsaConfig.model_validate(settings)):
        path.write_bytes(b"fixture")
    return settings


@pytest.mark.parametrize("configured", [False, True])
def test_empty_inventory_has_no_catalog_rows_or_side_effects(tmp_path, configured):
    if configured:
        configure(tmp_path)
    listed = payload(invoke("list"))
    assert listed["tools"] == []
    assert listed["installations"] == {}
    assert listed["invalid_count"] == 0
    assert listed["project"] == (str(tmp_path / "bindocracy.yaml") if configured else None)
    text = invoke("list", machine=False)
    assert text.exit_code == 0, text.output
    assert "No configured tools passed filesystem validation" in text.output
    assert "bindocracy tools catalog" in text.output
    assert "rfd4_proteina" not in text.output
    assert "Historical images" not in text.output
    for name in ("home", "private", "cache", "uncreated-assets"):
        assert not (tmp_path / name).exists()


def test_valid_bindcraft_scorer_and_msa_inventory_is_bounded_and_honest(tmp_path, monkeypatch):
    scorer = scorer_settings(tmp_path)
    msa = msa_settings(tmp_path)
    config = configure(tmp_path, {
        "bindcraft2": {"runtime": {"container": str(image(tmp_path / "bindcraft2.sif"))}},
        "scorer": scorer,
    }, msa)
    before = config.read_bytes()

    def unexpected(*args, **kwargs):
        raise AssertionError("Listing must not scan caches or execute runtime probes")

    monkeypatch.setattr(Path, "rglob", unexpected)
    monkeypatch.setattr(Path, "iterdir", unexpected)
    monkeypatch.setattr(os, "walk", unexpected)
    monkeypatch.setattr(subprocess, "run", unexpected)
    original_open = Path.open

    def bounded_open(path, *args, **kwargs):
        assert not path.is_relative_to(Path(scorer["runtime"]["weights"]))
        assert not path.is_relative_to(Path(msa["database"]))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", bounded_open)
    result = payload(invoke("list"))
    assert result["tools"] == ["bindcraft2", "msa", "scorer"]
    assert set(result["installations"]) == set(result["tools"])
    for entry in result["installations"].values():
        assert entry["configured"] and entry["paths_valid"]
        assert entry["status"] == "files valid" and entry["issues"] == []
        assert not entry["runtime_qualified"] and not entry["model_inference_qualified"]
    assert result["installations"]["msa"]["locations"]["database"] == msa["database"]
    runtime = result["installations"]["scorer"]
    assert runtime["locations"]["runtime.weights"] == scorer["runtime"]["weights"]
    assert not runtime["model_assets_verified"]
    assert "every backend" in runtime["qualification"]
    assert not {"protenix", "esmfold2", "boltz2"}.intersection(result["tools"])
    assert config.read_bytes() == before
    text = invoke("list", machine=False)
    assert text.exit_code == 0, text.output
    assert "Tool / ID" in text.output and "Configured locations" in text.output
    assert "files valid" in text.output and "model inference" in text.output
    assert "mosaic.sif" in text.output and "bindcraft2.sif" in text.output
    assert "rfd4_proteina" not in text.output
    assert not (tmp_path / "uncreated-scratch").exists()
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("damage", ["missing", "bad-header"])
@pytest.mark.parametrize("mixed", [False, True])
def test_invalid_entries_are_warned_not_presented_as_valid(tmp_path, damage, mixed):
    asset = image(tmp_path / "bindcraft2.sif")
    tools = {"bindcraft2": {"runtime": {"container": str(asset)}}}
    if mixed:
        tools["scorer"] = scorer_settings(tmp_path)
    config = configure(tmp_path, tools)
    before = config.read_bytes()
    if damage == "missing":
        asset.unlink()
    else:
        asset.write_bytes(b"not an image")
    result = payload(invoke("list", "--project", config))
    assert result["tools"] == (["scorer"] if mixed else [])
    assert result["invalid_tools"] == ["bindcraft2"] and result["invalid_count"] == 1
    broken = result["installations"]["bindcraft2"]
    assert broken["configured"] and not broken["paths_valid"] and broken["issues"]
    assert not broken["runtime_qualified"]
    assert "tools validate --project" in result["warnings"][0]
    text = invoke("list", "--project", config, machine=False)
    assert text.exit_code == 0, text.output
    assert "Warning: 1 configured" in text.output
    assert "bindcraft2" not in text.output.split("Warning:")[0]
    assert config.read_bytes() == before
    validation = invoke("validate", "--project", config)
    assert validation.exit_code == 2 and "bindcraft2" in validation.output


@pytest.mark.parametrize("explicit", [False, True])
def test_msa_only_configuration_can_be_listed_and_validated(tmp_path, explicit):
    configure(tmp_path, msa=msa_settings(tmp_path))
    assert payload(invoke("list"))["tools"] == ["msa"]
    result = payload(invoke("validate", *(["msa"] if explicit else [])))
    assert result["tools"] == ["msa"] and result["valid"]
    assert not result["runtime_qualified"] and not result["model_inference_qualified"]


def test_invalid_msa_is_reported_alongside_other_broken_configurations(tmp_path):
    msa = msa_settings(tmp_path)
    (Path(msa["database"]) / "uniref30_2302_db.GPU_READY").unlink()
    configure(tmp_path, {"bindcraft2": {"runtime": {"container": str(tmp_path / "missing.sif")}}}, msa)
    result = payload(invoke("list"))
    assert result["tools"] == []
    assert result["invalid_tools"] == ["bindcraft2", "msa"]
    assert result["invalid_count"] == 2
    assert "GPU_READY" in result["installations"]["msa"]["issues"][0]
    for args in (("validate",), ("validate", "msa")):
        validation = invoke(*args)
        assert validation.exit_code == 2
        assert "MSA database is incomplete" in validation.output
    assert "bindcraft2" in invoke("validate").output


def test_relative_configured_paths_are_reported_resolved(tmp_path):
    image(tmp_path / "local.sif")
    configure(tmp_path, {"bindcraft2": {"runtime": {"container": "local.sif"}}})
    result = payload(invoke("list"))
    assert result["tools"] == ["bindcraft2"]
    assert result["installations"]["bindcraft2"]["locations"] == {
        "runtime.container": str(tmp_path / "local.sif")}


def test_malformed_configuration_is_not_silently_an_empty_inventory(tmp_path):
    configure(tmp_path, {"bindcraft2": {"runtime": "not a mapping"}})
    result = invoke("list")
    assert result.exit_code == 2
    assert "bindcraft2" in result.output and "tools validate" in result.output


def test_missing_explicit_configuration_is_not_an_empty_inventory(tmp_path):
    result = invoke("list", "--project", tmp_path / "missing")
    assert result.exit_code == 2 and "Project configuration not found" in result.output
    assert not (tmp_path / "missing").exists()
