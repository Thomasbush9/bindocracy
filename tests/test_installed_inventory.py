"""Installed inventory checks tiny explicit assets, never user caches or runtimes."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.onboarding.inventory import inventory_report, render_inventory
from bindocracy.onboarding.model_inventory import scorer_models
from bindocracy.provisioning.weights import weight_bundles
from bindocracy.runs.msa import MsaConfig, _database_files
from bindocracy.tools.scorer.config import ScorerRuntime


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
    assert "No tools installed yet" in text.output
    assert "bindocracy tools list --all" in text.output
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
        assert entry["status"] == "installed" and entry["issues"] == []
        assert not entry["runtime_qualified"] and not entry["model_inference_qualified"]
    assert result["installations"]["msa"]["locations"]["database"] == msa["database"]
    runtime = result["installations"]["scorer"]
    assert runtime["locations"]["runtime.weights"] == scorer["runtime"]["weights"]
    assert runtime["model_assets_checked"] and not runtime["model_assets_verified"]
    assert runtime["models"] == []
    assert "runtime compatibility not tested" in runtime["qualification"]
    assert not {"protenix", "esmfold2", "boltz2"}.intersection(result["tools"])
    assert config.read_bytes() == before
    text = invoke("list", machine=False)
    assert text.exit_code == 0, text.output
    assert "installed · GPU untested" in text.output and "model inference" in text.output
    assert "mosaic.sif" not in text.output and "rfd4_proteina" not in text.output
    assert "weights: no complete model assets" in text.output
    text = invoke("list", "--paths", machine=False)
    assert "mosaic.sif" in text.output and "bindcraft2.sif" in text.output
    text = invoke("list", "--all", machine=False)
    assert "rfd4_proteina" in text.output and "install " in text.output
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
    assert "needs fix" in text.output and "1 needs fix" in text.output
    assert "bindocracy tools validate" in text.output
    assert "bindcraft2" in text.output and "▲" in text.output
    assert "installed · GPU" not in next(line for line in text.output.splitlines() if "bindcraft2" in line)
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


def install_bundle(root, name):
    """Tiny files at real runtime paths, not managed download receipts."""
    bundle = weight_bundles()[name]
    for asset in bundle.assets:
        target = root / asset.path
        if asset.type == "archive":
            target.mkdir(parents=True, exist_ok=True)
            if name == "af2":
                members = [
                    f"params_model_{index}{suffix}.npz"
                    for suffix in ("", "_ptm", "_multimer_v3") for index in range(1, 6)
                ]
            else:
                members = [
                    f"{residue}.pkl" for residue in (
                        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
                    )
                ]
            for member in members:
                (target / member).write_bytes(b"fixture")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"fixture")
    for relative, value in bundle.files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(value)


@pytest.mark.parametrize("bundle,model,variants,msa", [
    ("af2", "af2", [], True),
    ("boltz1", "boltz1", [], True),
    ("boltz2", "boltz2", [], True),
    ("esmfold2", "esmfold2", [], True),
    ("promera", "promera", [], False),
    ("protenix-base", "protenix", ["base"], True),
    ("protenix-mini", "protenix", ["mini"], True),
])
def test_only_complete_local_model_assets_are_listed(tmp_path, bundle, model, variants, msa):
    settings = scorer_settings(tmp_path)["runtime"]
    runtime = ScorerRuntime.model_validate(settings)
    assert scorer_models(runtime) == []
    root = runtime.weights
    install_bundle(root, bundle)
    assert scorer_models(runtime) == [{
        "name": model, "variants": variants, "weights": str(root),
        "status": "installed", "accepts_target_msa": msa,
    }]
    assert scorer_models(settings) == scorer_models(runtime)
    assert not (root / ".bindocracy-weights").exists()


@pytest.mark.parametrize("missing", [
    "boltz/boltz2_conf.ckpt", "boltz/ccd.pkl", "boltz/mols/ALA.pkl",
])
@pytest.mark.parametrize("damage", ["missing", "empty", "directory", "broken-link"])
def test_partial_boltz_assets_are_not_selectable(tmp_path, missing, damage):
    install_bundle(tmp_path, "boltz2")
    path = tmp_path / missing
    path.unlink()
    if damage == "empty":
        path.touch()
    elif damage == "directory":
        path.mkdir()
    elif damage == "broken-link":
        path.symlink_to(tmp_path / "absent")
    assert scorer_models({"weights": tmp_path}) == []


def test_shared_boltz_assets_do_not_install_another_checkpoint(tmp_path):
    install_bundle(tmp_path, "boltz2")
    assert [row["name"] for row in scorer_models({"weights": tmp_path})] == ["boltz2"]
    (tmp_path / "boltz/boltz1_conf.ckpt").write_bytes(b"fixture")
    assert [row["name"] for row in scorer_models({"weights": tmp_path})] == ["boltz1", "boltz2"]


def test_protenix_variants_require_checkpoint_skeleton_and_shared_data(tmp_path):
    install_bundle(tmp_path, "protenix-mini")
    install_bundle(tmp_path, "protenix-base")
    assert scorer_models({"weights": tmp_path})[0]["variants"] == ["base", "mini"]
    (tmp_path / "protenix/protenix_base_default_v1.0.0.skeleton.pkl").unlink()
    assert scorer_models({"weights": tmp_path})[0]["variants"] == ["mini"]
    (tmp_path / "protenix/components.v20240608.cif.rdkit_mol.pkl").unlink()
    assert scorer_models({"weights": tmp_path}) == []


def test_partial_af2_and_missing_esm_language_model_are_not_selectable(tmp_path):
    install_bundle(tmp_path, "af2")
    (tmp_path / "alphafold/params/params_model_5_multimer_v3.npz").unlink()
    install_bundle(tmp_path, "esmfold2")
    shard = next(asset.path for asset in weight_bundles()["esmfold2"].assets
                 if "model-00006-of-00006" in asset.path)
    (tmp_path / shard).unlink()
    assert scorer_models({"weights": tmp_path}) == []


def test_linked_legacy_cache_is_discovered_without_recursion_or_weight_reads(tmp_path, monkeypatch):
    source = tmp_path / "legacy"
    source.mkdir()
    install_bundle(source, "boltz2")
    linked = tmp_path / "linked"
    linked.symlink_to(source, target_is_directory=True)

    def unexpected(*args, **kwargs):
        raise AssertionError("Must not walk caches or open weights")

    original_open = Path.open

    def bounded_open(path, *args, **kwargs):
        assert not path.is_relative_to(source) and not path.is_relative_to(linked)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", bounded_open)
    monkeypatch.setattr(Path, "iterdir", unexpected)
    monkeypatch.setattr(Path, "rglob", unexpected)
    monkeypatch.setattr(os, "walk", unexpected)
    monkeypatch.setattr(os, "scandir", unexpected)
    assert [row["name"] for row in scorer_models({"weights": linked})] == ["boltz2"]


def test_hf_linked_active_snapshot_and_missing_ref(tmp_path):
    install_bundle(tmp_path, "promera")
    repository = tmp_path / "hf/hub/models--escalante-bio--jpromera"
    ref = repository / "refs/main"
    old_revision = ref.read_text()
    revision = "a" * 40
    (repository / "snapshots" / revision).symlink_to(
        repository / "snapshots" / old_revision, target_is_directory=True)
    ref.write_text(revision + "\n")
    assert scorer_models({"weights": tmp_path})[0]["name"] == "promera"
    ref.write_text("../outside")
    assert scorer_models({"weights": tmp_path}) == []
    ref.unlink()
    assert scorer_models({"weights": tmp_path}) == []


def test_upstream_and_deprecated_models_are_excluded(tmp_path):
    install_bundle(tmp_path, "of3-upstream")
    retired = tmp_path / "openfold3/jax"
    retired.mkdir(parents=True)
    for name in ("of3.eqx", "of3.skeleton.pkl"):
        (retired / name).write_bytes(b"fixture")
    assert scorer_models({"weights": tmp_path}) == []


def test_project_inventory_shows_models_not_catalog_choices(tmp_path):
    settings = scorer_settings(tmp_path)
    install_bundle(Path(settings["runtime"]["weights"]), "protenix-mini")
    configure(tmp_path, {"scorer": settings})
    result = payload(invoke("list"))
    assert result["tools"] == ["scorer"]
    assert result["installations"]["scorer"]["models"][0]["variants"] == ["mini"]
    text = invoke("list", machine=False).output
    assert "protenix (mini)" in text
    assert "boltz2" not in text and "esmfold2" not in text and "base" not in text


def test_model_assets_do_not_make_invalid_scorer_runtime_installed(tmp_path):
    settings = scorer_settings(tmp_path)
    install_bundle(Path(settings["runtime"]["weights"]), "boltz2")
    Path(settings["runtime"]["container"]).unlink()
    configure(tmp_path, {"scorer": settings})
    result = payload(invoke("list"))
    assert result["tools"] == []
    assert result["invalid_tools"] == ["scorer"]
    assert result["installations"]["scorer"]["models"] == []
    assert not result["installations"]["scorer"]["model_assets_checked"]


def test_nearest_local_and_explicit_project_override_user_configuration(tmp_path, monkeypatch):
    global_root = tmp_path / "global"
    global_root.mkdir()
    global_config = configure(global_root, {"scorer": scorer_settings(global_root)})
    monkeypatch.setenv("BINDOCRACY_CONFIG", str(global_config))
    local_root = tmp_path / "project"
    local_root.mkdir()
    local_config = configure(local_root, {
        "bindcraft2": {"runtime": {"container": str(image(local_root / "bindcraft2.sif"))}},
    })
    nested = local_root / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    local = payload(invoke("list"))
    assert local["project"] == str(local_config)
    assert local["tools"] == ["bindcraft2"]
    explicit = payload(invoke("list", "--project", global_config))
    assert explicit["project"] == str(global_config) and explicit["tools"] == ["scorer"]
    empty = configure(nested)
    assert payload(invoke("list"))["project"] == str(empty)
    assert payload(invoke("list"))["tools"] == []


def test_inventory_is_green_and_fits_narrow_terminal(tmp_path, monkeypatch):
    settings = scorer_settings(tmp_path)
    install_bundle(Path(settings["runtime"]["weights"]), "protenix-base")
    configure(tmp_path, {"scorer": settings})
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "60")
    rendered = render_inventory(inventory_report())
    assert "\x1b[32minstalled\x1b[0m" in rendered
    plain = re.sub(r"\x1b\[[0-9;]*m", "", rendered)
    assert max(map(len, plain.splitlines())) <= 60
    assert "runtime.weights" not in plain and "mosaic.sif" not in plain
    assert "protenix (base)" in plain
