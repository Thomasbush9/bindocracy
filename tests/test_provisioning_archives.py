"""Archive acquisition rejects unsafe data before publishing an installation."""
import hashlib
import io
import os
import subprocess
import tarfile
from pathlib import Path

import pytest
import yaml
from test_provisioning import SIF, mock_download
from test_provisioning import project as project  # noqa: PLC0414

from bindocracy.provisioning import install
from bindocracy.provisioning.schema import Recipe


def tar_bytes(entries):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for name, payload in entries:
            info = tarfile.TarInfo(name)
            if isinstance(payload, bytes):
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            else:
                info.type = payload[0]
                info.linkname = "../../outside"
                archive.addfile(info)
    return data.getvalue()


def archive_recipe(tmp_path, data, **limits):
    image = tmp_path / "model.sif"
    image.write_bytes(SIF)
    recipe = Recipe.model_validate({
        "schema_version": 1, "id": "archive-fixture", "version": "1", "tool": "af3",
        "description": "Tiny molecular dictionary fixture",
        "license": {"name": "Fixture", "url": "https://example.invalid/terms", "acceptance_required": False},
        "assets": [
            {"id": "image", "type": "local", "kind": "sif"},
            {"id": "weights", "type": "archive", "path": "models",
             "url": "https://example.invalid/models.tar", "sha256": hashlib.sha256(data).hexdigest(),
             "strip_prefix": "mols", "max_files": 10, "max_bytes": 100, **limits},
        ],
        "bindings": {"runtime.container": "image", "runtime.model_dir": "weights"},
        "settings": {"runtime.work_root": "/tmp/archive-fixture"},
    })
    return recipe, {"image": image}


def acquire(recipe, project, assets):
    return install.provision(recipe, project_path=project, local_assets=assets, text_settings={})


def test_verified_archive_is_usable_and_reused_without_network(project, tmp_path, monkeypatch):
    data = tar_bytes([("mols/", (tarfile.DIRTYPE,)), ("mols/ALA.pkl", b"alanine"),
                      ("mols/nested/GLY.pkl", b"glycine")])
    recipe, assets = archive_recipe(tmp_path, data)
    calls = mock_download(monkeypatch, data)
    result = acquire(recipe, project, assets)
    root = Path(result["assets"]["weights"])
    assert (root / "ALA.pkl").read_bytes() == b"alanine"
    assert (root / "nested/GLY.pkl").read_bytes() == b"glycine"
    assert yaml.safe_load(project.read_text())["tools"]["af3"]["runtime"]["model_dir"] == str(root)
    assert acquire(recipe, project, assets)["reused"]
    assert len(calls) == 1
    (root / "ALA.pkl").write_bytes(b"changed")
    before = project.read_bytes()
    with pytest.raises(ValueError, match="Installed asset changed"):
        acquire(recipe, project, assets)
    assert project.read_bytes() == before and (root / "ALA.pkl").read_bytes() == b"changed"


@pytest.mark.parametrize("entry", [
    ("/outside", b"bad"), ("mols/../../outside", b"bad"), ("other/a", b"bad"),
    ("mols/link", (tarfile.SYMTYPE,)), ("mols/link", (tarfile.LNKTYPE,)),
    ("mols/device", (tarfile.CHRTYPE,)), ("mols/pipe", (tarfile.FIFOTYPE,)),
    ("mols/sparse", (tarfile.GNUTYPE_SPARSE,)),
])
def test_unsafe_archive_never_changes_project_or_escapes(project, tmp_path, monkeypatch, entry):
    data = tar_bytes([("mols/safe", b"ok"), entry])
    recipe, assets = archive_recipe(tmp_path, data)
    mock_download(monkeypatch, data)
    before = project.read_bytes()
    with pytest.raises(ValueError):
        acquire(recipe, project, assets)
    assert project.read_bytes() == before
    assert not (tmp_path / "outside").exists()
    assert not list((tmp_path / "images/.bindocracy-installed").glob(".stage-*"))
    assert not (tmp_path / "images/.bindocracy-installed/archive-fixture-1").exists()


@pytest.mark.parametrize("limits", [{"max_files": 1}, {"max_bytes": 3}])
def test_archive_file_and_size_limits_are_enforced(project, tmp_path, monkeypatch, limits):
    data = tar_bytes([("mols/a", b"ab"), ("mols/b", b"cd")])
    recipe, assets = archive_recipe(tmp_path, data, **limits)
    mock_download(monkeypatch, data)
    before = project.read_bytes()
    with pytest.raises(ValueError, match="limit"):
        acquire(recipe, project, assets)
    assert project.read_bytes() == before


@pytest.mark.parametrize("entries", [[], [("mols/a", b"one"), ("mols/a", b"two")],
                                      [("mols/a", b"one"), ("mols/a/b", b"two")]])
def test_empty_or_colliding_archives_are_not_published(project, tmp_path, monkeypatch, entries):
    data = tar_bytes(entries)
    recipe, assets = archive_recipe(tmp_path, data)
    mock_download(monkeypatch, data)
    before = project.read_bytes()
    with pytest.raises((ValueError, OSError)):
        acquire(recipe, project, assets)
    assert project.read_bytes() == before
    assert not (tmp_path / "images/.bindocracy-installed/archive-fixture-1").exists()


def test_truncated_tar_is_not_published_even_with_matching_download_hash(project, tmp_path, monkeypatch):
    data = tar_bytes([("mols/a", b"a" * 4096)])[:612]
    recipe, assets = archive_recipe(tmp_path, data, max_bytes=8192)
    mock_download(monkeypatch, data)
    before = project.read_bytes()
    with pytest.raises(ValueError, match="truncated"):
        acquire(recipe, project, assets)
    assert project.read_bytes() == before


def test_reused_archive_rejects_added_links_without_reading_them(project, tmp_path, monkeypatch):
    data = tar_bytes([("mols/a", b"ok")])
    recipe, assets = archive_recipe(tmp_path, data)
    mock_download(monkeypatch, data)
    result = acquire(recipe, project, assets)
    root = Path(result["assets"]["weights"])
    outside = tmp_path / "outside"
    outside.write_bytes(b"private")
    (root / "link").symlink_to(outside)
    with pytest.raises(ValueError, match="contains a link"):
        acquire(recipe, project, assets)
    assert outside.read_bytes() == b"private"


def test_archive_limit_counts_implicit_directories_before_installing(project, tmp_path, monkeypatch):
    data = tar_bytes([("mols/implicit/a", b"ok")])
    recipe, assets = archive_recipe(tmp_path, data, max_files=1)
    mock_download(monkeypatch, data)
    before = project.read_bytes()
    with pytest.raises(ValueError, match="limit"):
        acquire(recipe, project, assets)
    assert project.read_bytes() == before
    assert not (tmp_path / "images/.bindocracy-installed/archive-fixture-1").exists()


def test_direct_archive_download_preserves_existing_directory(tmp_path, monkeypatch):
    data = tar_bytes([("mols/a", b"new")])
    recipe, _ = archive_recipe(tmp_path, data)
    mock_download(monkeypatch, data)
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        install.download(recipe.assets[1], existing)
    assert (existing / "keep").read_bytes() == b"old"
    assert not (existing / "a").exists()


def test_verified_wrapper_executes_and_permission_changes_are_not_hidden(project, tmp_path, monkeypatch):
    script = b"#!/bin/sh\nexit 17\n"
    image = tmp_path / "mosaic.sif"
    image.write_bytes(SIF)
    weights = tmp_path / "weights"
    weights.mkdir()
    recipe = Recipe.model_validate({
        "schema_version": 1, "id": "wrapper-fixture", "version": "1", "tool": "scorer",
        "description": "Executable wrapper acquisition fixture",
        "license": {"name": "Fixture", "url": "https://example.invalid/terms", "acceptance_required": False},
        "assets": [
            {"id": "image", "type": "local", "kind": "sif"},
            {"id": "weights", "type": "local", "kind": "directory"},
            {"id": "wrapper", "type": "download", "kind": "file", "path": "wrapper.sh",
             "url": "https://example.invalid/wrapper.sh", "sha256": hashlib.sha256(script).hexdigest(),
             "executable": True},
        ],
        "bindings": {"runtime.container": "image", "runtime.weights": "weights", "runtime.exec_wrapper": "wrapper"},
    })
    mock_download(monkeypatch, script)
    assets = {"image": image, "weights": weights}
    result = acquire(recipe, project, assets)
    wrapper = Path(result["assets"]["wrapper"])
    assert subprocess.run([str(wrapper)], check=False).returncode == 17
    wrapper.chmod(0o600)
    before = project.read_bytes()
    with pytest.raises(ValueError, match="execution permission"):
        acquire(recipe, project, assets)
    assert project.read_bytes() == before and not os.access(wrapper, os.X_OK)
