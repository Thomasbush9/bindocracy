"""Small deterministic acquisition fixtures; never download trained model weights."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from test_provisioning import SIF, mock_download
from test_provisioning import project as project  # noqa: PLC0414
from test_provisioning_archives import tar_bytes
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.provisioning import weights


def bundle(payload=b"model-data", *, paths=("boltz/model.ckpt",), archive=False):
    assets = [{"id": f"file-{i}", "type": "download", "kind": "file", "path": path,
               "url": f"https://example.invalid/{i}",
               "sha256": hashlib.sha256(payload).hexdigest()} for i, path in enumerate(paths)]
    if archive:
        assets = [{"id": "parameters", "type": "archive", "path": "alphafold/params",
                   "url": "https://example.invalid/params.tar",
                   "sha256": hashlib.sha256(payload).hexdigest(), "strip_prefix": "",
                   "max_files": 5, "max_bytes": 100}]
    return weights.WeightBundle.model_validate({
        "description": "Fixture model", "license": {"name": "Fixture terms",
        "url": "https://example.invalid/terms", "acceptance_required": True},
        "assets": assets, "files": {}, "download_bytes": len(payload),
        "runtime_note": "Fixture only; no model inference", "tool": "scorer",
    })


def test_additive_models_reuse_shared_data_without_replacing_other_models(tmp_path, monkeypatch):
    calls = mock_download(monkeypatch, b"model-data")
    first = bundle(paths=("boltz/first.ckpt", "boltz/ccd.pkl"))
    second = bundle(paths=("boltz/second.ckpt", "boltz/ccd.pkl"))
    root = tmp_path / "library"
    weights.acquire_weights(first, root, accept_license=True)
    result = weights.acquire_weights(second, root, accept_license=True)
    assert result["downloaded"] == 1 and result["reused"] == 1
    assert (root / "boltz/first.ckpt").read_bytes() == b"model-data"
    assert (root / "boltz/second.ckpt").read_bytes() == b"model-data"
    assert len(calls) == 3
    assert weights.acquire_weights(second, root, accept_license=True)["reused"] == 2
    assert len(calls) == 3


def test_failed_download_never_publishes_weights_or_receipt_and_retry_succeeds(tmp_path, monkeypatch):
    root = tmp_path / "library"
    model = bundle()
    mock_download(monkeypatch, b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        weights.acquire_weights(model, root, accept_license=True)
    assert not (root / "boltz/model.ckpt").exists()
    assert not list(root.glob(".bindocracy-weights/bundle-*.json"))
    assert not list(root.rglob(".weights-stage-*"))
    mock_download(monkeypatch, b"model-data")
    result = weights.acquire_weights(model, root, accept_license=True)
    assert Path(result["receipt"]).is_file()
    assert (root / "boltz/model.ckpt").read_bytes() == b"model-data"


def test_license_required_before_any_files_or_network(tmp_path, monkeypatch):
    calls = mock_download(monkeypatch, b"model-data")
    root = tmp_path / "library"
    with pytest.raises(ValueError, match="License acceptance"):
        weights.acquire_weights(bundle(), root, accept_license=False)
    assert not root.exists() and not calls


@pytest.mark.parametrize("symlink", [False, True])
def test_conflicts_and_symlinks_preserve_existing_bytes(tmp_path, monkeypatch, symlink):
    calls = mock_download(monkeypatch, b"model-data")
    root = tmp_path / "library"
    root.mkdir()
    destination = root / "boltz"
    if symlink:
        outside = tmp_path / "outside"
        outside.mkdir()
        destination.symlink_to(outside, target_is_directory=True)
    else:
        destination.mkdir()
    (destination / "model.ckpt").write_bytes(b"existing")
    with pytest.raises(ValueError, match="symlink|failed verification"):
        weights.acquire_weights(bundle(), root, accept_license=True)
    assert (destination / "model.ckpt").read_bytes() == b"existing" and not calls


def test_cache_refs_are_only_published_after_all_weights_and_never_changed(tmp_path, monkeypatch):
    model = bundle(paths=("hf/hub/model/snapshots/rev/weights",))
    model.files = {"hf/hub/model/refs/main": "rev"}
    root = tmp_path / "library"
    mock_download(monkeypatch, b"wrong")
    with pytest.raises(ValueError):
        weights.acquire_weights(model, root, accept_license=True)
    ref = root / "hf/hub/model/refs/main"
    assert not ref.exists()
    mock_download(monkeypatch, b"model-data")
    weights.acquire_weights(model, root, accept_license=True)
    assert ref.read_text() == "rev"
    model.files = {"hf/hub/model/refs/main": "another"}
    calls = mock_download(monkeypatch, b"model-data")
    with pytest.raises(ValueError, match="cache reference conflicts"):
        weights.acquire_weights(model, root, accept_license=True)
    assert ref.read_text() == "rev" and not calls


def test_flat_af2_archive_is_reused_and_modified_tree_is_refused(tmp_path, monkeypatch):
    data = tar_bytes([("params_model_1_multimer_v3.npz", b"parameters")])
    model = bundle(data, archive=True)
    calls = mock_download(monkeypatch, data)
    root = tmp_path / "library"
    weights.acquire_weights(model, root, accept_license=True)
    target = root / "alphafold/params/params_model_1_multimer_v3.npz"
    assert target.read_bytes() == b"parameters"
    assert weights.acquire_weights(model, root, accept_license=True)["reused"] == 1
    assert len(calls) == 1
    target.write_bytes(b"modified")
    with pytest.raises(ValueError, match="failed verification"):
        weights.acquire_weights(model, root, accept_license=True)
    assert target.read_bytes() == b"modified"


@pytest.mark.parametrize("name", ["../escape", "/absolute", "nested/../../escape"])
def test_flat_archive_still_rejects_traversal(tmp_path, monkeypatch, name):
    data = tar_bytes([(name, b"bad")])
    mock_download(monkeypatch, data)
    root = tmp_path / "library"
    with pytest.raises(ValueError):
        weights.acquire_weights(bundle(data, archive=True), root, accept_license=True)
    assert not (root / "alphafold/params").exists()
    assert not list(root.glob(".bindocracy-weights/bundle-*.json"))
    assert not (tmp_path / "escape").exists()


def test_cli_download_before_registration_then_link_preserves_configuration(project, tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "weight_bundles", lambda: {"fixture": bundle()})
    calls = mock_download(monkeypatch, b"model-data")
    runner = CliRunner()
    args = ["--json", "weights-install", "fixture", "--project", str(project), "--accept-license"]
    before = project.read_bytes()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    downloaded = json.loads(result.stdout)["result"]
    assert downloaded["registered"] is False
    assert project.read_bytes() == before
    image, wrapper = tmp_path / "mosaic.sif", tmp_path / "exec.sh"
    image.write_bytes(SIF)
    wrapper.write_text("#!/bin/sh\nexit 0\n")
    wrapper.chmod(0o755)
    result = runner.invoke(app, ["tools", "link", "scorer-local", "--project", str(project),
        "--asset", f"image={image}", "--asset", f"weights={downloaded['directory']}",
        "--asset", f"wrapper={wrapper}", "--accept-license"])
    assert result.exit_code == 0, result.output
    before = project.read_bytes()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["result"]["registered"] is True
    assert project.read_bytes() == before
    assert len(calls) == 1
    other = tmp_path / "other library"
    result = runner.invoke(app, [*args, "--directory", str(other)])
    assert result.exit_code == 2 and "replace-registration" in result.output
    assert not other.exists() and project.read_bytes() == before
    result = runner.invoke(app, [*args, "--directory", str(other), "--replace-registration"])
    assert result.exit_code == 0, result.output
    saved = yaml.safe_load(project.read_text())
    assert saved["tools"]["scorer"]["runtime"]["weights"] == str(other)
    assert saved["tools"]["scorer"]["runtime"]["container"] == str(image)
    assert (Path(downloaded["directory"]) / "boltz/model.ckpt").is_file()


def test_weight_status_tracks_downloads_and_missing_files_without_writing(tmp_path, monkeypatch):
    model = bundle(paths=("boltz/model.ckpt", "boltz/ccd.pkl"))
    root = tmp_path / "weights"
    assert weights.weight_status(model, root) == "missing"
    assert not root.exists()
    mock_download(monkeypatch, b"model-data")
    result = weights.acquire_weights(model, root, accept_license=True)
    assert weights.weight_status(model, root) == "downloaded"
    (root / "boltz/ccd.pkl").unlink()
    assert weights.weight_status(model, root) == "incomplete"
    (root / "boltz/ccd.pkl").write_bytes(b"model-data")
    receipt = Path(result["receipt"])
    receipt.write_text("invalid receipt")
    assert weights.weight_status(model, root) == "unverified"
    receipt.unlink()
    assert weights.weight_status(model, root) == "unverified"
    assert (root / "boltz/model.ckpt").read_bytes() == b"model-data"


def test_weight_status_detects_empty_archives_and_changed_cache_refs(tmp_path, monkeypatch):
    data = tar_bytes([("params.npz", b"parameters")])
    model = bundle(data, archive=True)
    model.files = {"cache/refs/main": "revision"}
    root = tmp_path / "weights"
    mock_download(monkeypatch, data)
    weights.acquire_weights(model, root, accept_license=True)
    assert weights.weight_status(model, root) == "downloaded"
    (root / "cache/refs/main").write_text("other revision")
    assert weights.weight_status(model, root) == "incomplete"
    (root / "cache/refs/main").write_text("revision")
    (root / "alphafold/params/params.npz").unlink()
    assert weights.weight_status(model, root) == "incomplete"


def test_weight_status_refuses_symlinked_assets(tmp_path):
    root = tmp_path / "weights"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "model.ckpt").write_bytes(b"user data")
    (root / "boltz").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        weights.weight_status(bundle(), root)
    assert (outside / "model.ckpt").read_bytes() == b"user data"


def test_public_catalog_covers_models_and_excludes_af3(project):
    runner = CliRunner()
    result = runner.invoke(app, ["--json", "weights-list"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["result"]
    assert set(data["bundles"]) == {"af2", "boltz1", "boltz2", "esmfold2", "of3-upstream",
                                    "protenix-mini", "protenix-base", "promera"}
    result = runner.invoke(app, ["weights-install", "af3", "--project", str(project), "--accept-license"])
    assert result.exit_code == 2 and "never downloaded" in result.output
