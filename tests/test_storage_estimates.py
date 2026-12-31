"""Storage previews read shipped metadata, never acquire or inventory assets."""
import hashlib
import json
import os
import socket
import subprocess
import urllib.request
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from bindocracy.provisioning import storage
from bindocracy.provisioning.catalog import catalog_report, recipe_info, render_tool_details
from bindocracy.provisioning.schema import Recipe


def recipe(name):
    return Recipe.model_validate(yaml.safe_load(
        files("bindocracy.provisioning").joinpath("recipes", f"{name}.yaml").read_text()
    ))


def test_mixed_recipe_and_weights_preserve_known_lower_bound():
    report = storage.estimate_storage(
        recipes=(recipe("af3-source"),), weight_ids=("of3-upstream",)
    )
    assert report["known_download_bytes"] == 2287928196
    assert report["download_complete"] is False
    assert report["installed_bytes"] is None
    assert report["temporary_bytes"] is None
    assert report["free_bytes"] is None
    assert any("build downloads" in reason for reason in report["unknown_items"])
    text = storage.format_storage_estimate(report)
    assert "lower bound" in text
    assert "Peak storage is unknown" in text
    assert "do not establish sufficient space" in text
    assert "weight-bundles.json#of3-upstream.download_bytes" in text
    provenance = report["items"][1]["provenance"][0]
    assert provenance["urls"] == [
        "https://openfold3-data.s3.amazonaws.com/openfold3-parameters/of3-p2-155k.pt"
    ]
    assert json.loads(json.dumps(report)) == report


def test_single_archive_uses_download_metadata_not_extraction_limit():
    report = storage.estimate_storage(weight_ids=("af2",))
    assert report["known_download_bytes"] == 5587968000
    assert report["download_complete"] is True
    assert report["installed_bytes"] is None
    assert report["temporary_bytes"] is None
    assert any("extracted size" in reason for reason in report["unknown_items"])
    assert "6000000000" not in storage.format_storage_estimate(report)


def test_repeated_selections_do_not_duplicate_storage():
    selected = recipe("of3_upstream-0.4.5")
    once = storage.estimate_storage(recipes=(selected,), weight_ids=("af2",))
    repeated = storage.estimate_storage(
        recipes=(selected, selected), weight_ids=("af2", "af2")
    )
    assert repeated == once


@pytest.mark.parametrize("ids, bound", [
    (("boltz1", "boltz2"), 4488082677),
    (("protenix-base", "protenix-mini"), 2037390192),
])
def test_shared_bundle_assets_have_explicit_conservative_bounds(ids, bound):
    report = storage.estimate_storage(weight_ids=ids)
    reverse = storage.estimate_storage(weight_ids=reversed(ids))
    assert report["known_download_bytes"] == reverse["known_download_bytes"] == bound
    assert report["download_complete"] is False
    assert any("Shared-asset sizes" in reason for reason in report["unknown_items"])
    assert "lower bound" in storage.format_storage_estimate(report)


def test_disjoint_bundle_totals_remain_additive_with_shared_component():
    report = storage.estimate_storage(weight_ids=("boltz1", "boltz2", "af2"))
    assert report["known_download_bytes"] == 4488082677 + 5587968000
    assert report["download_complete"] is False
    disjoint = storage.estimate_storage(weight_ids=("of3-upstream", "af2"))
    assert disjoint["known_download_bytes"] == 2287928196 + 5587968000
    assert disjoint["download_complete"] is True


def test_same_bytes_in_distinct_destinations_are_not_shared():
    report = storage.estimate_storage(
        recipes=(recipe("mosaic-boltz2"), recipe("scorer-mosaic-boltz2")),
        weight_ids=("boltz2",),
    )
    assert report["known_download_bytes"] == 3 * 4488082677
    assert report["download_complete"] is False  # Two builds have additional unknown downloads.
    assert all(row["known_download_bytes"] == 4488082677 for row in report["items"])


def test_missing_size_metadata_remains_unknown(monkeypatch):
    metadata = storage._bundles()
    for bundle in metadata.values():
        bundle.pop("download_bytes", None)
    monkeypatch.setattr(storage, "_bundles", lambda: metadata)
    report = storage.estimate_storage(
        recipes=(recipe("of3_upstream-0.4.5"),), weight_ids=("of3-upstream",)
    )
    assert report["known_download_bytes"] == 0
    assert report["download_complete"] is False
    text = storage.format_storage_estimate(report)
    assert "Download: unknown" in text
    assert "Download: 0" not in text
    assert all(not item["provenance"] for item in report["items"])


def test_link_only_has_no_download_but_unknown_existing_footprint():
    report = storage.estimate_storage(recipes=(recipe("af3-local"),))
    assert report["known_download_bytes"] == 0
    assert report["download_complete"] is True
    assert report["installed_bytes"] is None
    assert any("existing/bundled asset size" in reason for reason in report["unknown_items"])


def test_missing_destination_uses_only_ancestor_stats(tmp_path, monkeypatch):
    destination = tmp_path / "missing" / "weights"
    visited = []

    def statvfs(path):
        visited.append(path)
        if path == tmp_path:
            return SimpleNamespace(f_bavail=17, f_frsize=4096)
        raise FileNotFoundError(path)

    monkeypatch.setattr(storage.os, "statvfs", statvfs)
    report = storage.estimate_storage(weight_ids=("af2",), directory=destination)
    assert report["free_bytes"] == 17 * 4096
    assert visited == [destination, destination.parent, tmp_path]
    assert not destination.parent.exists()


@pytest.mark.parametrize("error", [PermissionError, NotADirectoryError, OSError])
def test_unavailable_free_space_is_unknown(tmp_path, monkeypatch, error):
    def fail(path):
        raise error("unavailable")

    monkeypatch.setattr(storage.os, "statvfs", fail)
    report = storage.estimate_storage(weight_ids=("af2",), directory=tmp_path)
    assert report["free_bytes"] is None
    assert "Cache filesystem free space: unknown" in storage.format_storage_estimate(report)


def test_preview_never_probes_assets_or_runs_external_work(tmp_path, monkeypatch):
    selected = recipe("mosaic-boltz2")

    def forbidden(*args, **kwargs):
        raise AssertionError("Preview performed forbidden I/O")

    with monkeypatch.context() as guard:
        guard.setattr(Path, "mkdir", forbidden)
        guard.setattr(Path, "rglob", forbidden)
        guard.setattr(os, "scandir", forbidden)
        guard.setattr(os, "statvfs", forbidden)  # No directory was supplied.
        guard.setattr(hashlib, "sha256", forbidden)
        guard.setattr(socket, "create_connection", forbidden)
        guard.setattr(urllib.request, "urlopen", forbidden)
        guard.setattr(subprocess, "Popen", forbidden)
        report = storage.estimate_storage(recipes=(selected,), weight_ids=("af2",))
        assert report["known_download_bytes"] == 4488082677 + 5587968000
        assert report["free_bytes"] is None
    assert list(tmp_path.iterdir()) == []


def test_recipe_details_expose_estimate_without_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    info = recipe_info("of3_upstream-0.4.5")
    assert info["storage_estimate"]["known_download_bytes"] == 2287928196
    report = catalog_report()
    text = render_tool_details(report, "of3_upstream")
    assert "Download: at least" in text
    assert "Installed storage: unknown" in text
    assert "weight-bundles.json#of3-upstream.download_bytes" in text


def test_unknown_bundle_is_an_input_error():
    with pytest.raises(ValueError, match="Unknown weight bundle: missing"):
        storage.estimate_storage(weight_ids=("missing",))
