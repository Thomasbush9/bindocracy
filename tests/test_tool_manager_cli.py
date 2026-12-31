"""User-visible manager entry points and bounded existing-image discovery."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.provisioning.cli import _recipe
from bindocracy.provisioning.discovery import discover_assets


@pytest.mark.parametrize("options", [["--tui"], ["--tui", "--non-interactive"], ["--json", "--tui"]])
def test_tui_requires_terminal_before_creating_project(tmp_path, options):
    args = ["--json"] if "--json" in options else []
    args += ["setup", "--project-dir", str(tmp_path / "new"), *[x for x in options if x != "--json"]]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "interactive terminal" in result.output
    assert not (tmp_path / "new").exists()


def test_tools_noninteractive_does_not_open_wizard(tmp_path, monkeypatch):
    monkeypatch.setenv("BINDOCRACY_CONFIG", str(tmp_path / "user.yaml"))
    monkeypatch.setenv("BINDOCRACY_CACHE", str(tmp_path / "cache"))
    runner = CliRunner()
    project = tmp_path / "project"
    setup = runner.invoke(app, ["--json", "setup", "--project-dir", str(project),
                               "--account", "account", "--gpu-partition", "gpu",
                               "--cpu-partition", "cpu", "--non-interactive"])
    assert setup.exit_code == 0, setup.output
    before = (project / "bindocracy.yaml").read_bytes()
    result = runner.invoke(app, ["--json", "tools", "list", "--project", str(project)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)["result"]
    assert payload["tools"] == []
    assert payload["installations"] == {}
    assert payload["project"] == str(project / "bindocracy.yaml")
    assert (project / "bindocracy.yaml").read_bytes() == before
    refused = runner.invoke(app, ["tools", "--tui"])
    assert refused.exit_code == 2
    assert "interactive terminal" in refused.output


def test_regular_cli_does_not_import_textual():
    result = subprocess.run(
        [sys.executable, "-c", (
            "import sys; import bindocracy.cli; "
            "assert not any(n == 'textual' or n.startswith('textual.') for n in sys.modules)"
        )], capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_arbitrary_image_name_requires_explicit_selection_even_with_checkpoint(tmp_path):
    image = tmp_path / "my-container.sif"
    image.write_bytes(bytes(32) + b"SIF_MAGIC\0")
    recipe = _recipe("rfd4-local")
    with pytest.raises(ValueError, match="weights: not found"):
        discover_assets(recipe, tmp_path, {})
    (tmp_path / "weights").mkdir()
    with pytest.raises(ValueError, match="image: unrecognized image"):
        discover_assets(recipe, tmp_path, {})
    assets, settings = discover_assets(recipe, tmp_path, {"image": image})
    assert assets == {"image": image, "weights": tmp_path / "weights"}
    assert "runtime.checkpoint_revision" not in settings


def test_multiple_nonstandard_images_require_selection(tmp_path):
    for name in ("first.sif", "second.sif"):
        (tmp_path / name).write_bytes(bytes(32) + b"SIF_MAGIC\0")
    (tmp_path / "weights").mkdir()
    recipe = _recipe("rfd4-local")
    with pytest.raises(ValueError, match="image: ambiguous"):
        discover_assets(recipe, tmp_path, {})
    seen = []

    def choose(asset, candidates: list[Path], root):
        seen.append((asset.id, set(candidates), root))
        return root / "second.sif"

    assets, _ = discover_assets(recipe, tmp_path, {}, choose=choose)
    assert assets["image"] == tmp_path / "second.sif"
    assert seen == [("image", {tmp_path / "first.sif", tmp_path / "second.sif"}, tmp_path)]


def test_image_discovery_does_not_scan_nested_directories(tmp_path):
    nested = tmp_path / "unrelated" / "deep"
    nested.mkdir(parents=True)
    (nested / "hidden.sif").write_bytes(bytes(32) + b"SIF_MAGIC\0")
    (tmp_path / "weights").mkdir()
    with pytest.raises(ValueError, match="image: not found"):
        discover_assets(_recipe("rfd4-local"), tmp_path, {})
