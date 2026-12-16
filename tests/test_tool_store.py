"""Store browsing uses tiny local fixtures, never containers, downloads or Slurm."""
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.provisioning.catalog import catalog_report, recipe_info, render_catalog


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "project with spaces"
    result = CliRunner().invoke(app, [
        "setup", "--project-dir", str(root), "--account", "lab",
        "--gpu-partition", "gpu", "--cpu-partition", "cpu", "--non-interactive",
    ])
    assert result.exit_code == 0, result.output
    return root / "bindocracy.yaml"


def link_chai(project: Path, tmp_path: Path) -> Path:
    image = tmp_path / "independently supplied image.sif"
    image.write_bytes(bytes(32) + b"SIF_MAGIC\0" + b"fixture-only")
    result = CliRunner().invoke(app, [
        "tools-link", "chai1-0.6.1", "--project", str(project),
        "--asset", f"image={image}",
    ])
    assert result.exit_code == 0, result.output
    return image


def test_no_project_catalog_has_readable_numbered_choices(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = catalog_report()
    text = render_catalog(report)

    assert report["project"] is None
    assert "browsing without a project" in text
    assert "Generation recipes" in text and "Scoring recipes" in text
    assert "\x1b[" not in text
    assert "Local registration inventory" in text
    for number, row in enumerate(report["recipes"], 1):
        assert f"{number}. {row['display_name']} [{row['id']}]" in text
        assert f"Repository: {row['repository_url']}" in text
        assert f"Docs: {row['documentation_url']}" in text
        assert row["description"] in text
    assert all(row["status"] == "available" and not row["configured"] for row in report["tools"])
    assert all(row["paths_valid"] is None for row in report["tools"])
    assert json.loads(json.dumps(report))["recipes"] == report["recipes"]
    assert not (tmp_path / "bindocracy.yaml").exists()


def test_unknown_requirements_are_not_inferred_from_project_resources(project):
    report = catalog_report(project)
    text = render_catalog(report)

    # A project's scheduler resource defaults are not measured tool requirements.
    row = next(row for row in report["recipes"] if row["id"] == "chai1-0.6.1")
    for requirement in row["requirements"].values():
        assert requirement["status"] == "unknown"
        assert requirement["value"] is None
        assert requirement["evidence"] is None
    assert "CPU RAM: unknown; GPU VRAM: unknown; Storage: unknown" in text
    assert "tested profiles are not minimums" in text
    assert "compatibility is tied to the installed Bindocracy version" in text


def test_unknown_requirement_does_not_display_an_unqualified_value(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = catalog_report()
    row = report["recipes"][0]
    row["requirements"] = {
        "cpu_ram": {"status": "unknown", "value": "999 GiB", "evidence": None},
        "gpu_vram": {"status": "unknown", "value": None, "evidence": None},
        "storage": {
            "status": "tested_profile", "value": "123 GiB",
            "evidence": "synthetic test profile, not an upstream requirement",
        },
    }
    text = render_catalog(report)
    assert "999 GiB" not in text
    assert "Storage: tested profile 123 GiB (not a minimum; synthetic test profile" in text


def test_registered_runtime_is_not_claimed_as_a_recipe_installation(project, tmp_path):
    before = catalog_report(project)
    image = link_chai(project, tmp_path)
    saved = project.read_bytes()
    report = catalog_report(project.parent)
    tool = next(row for row in report["tools"] if row["id"] == "chai1")
    text = render_catalog(report)

    assert tool["status"] == "registered valid"
    assert tool["paths_valid"] is True and tool["issues"] == []
    assert tool["settings"]["runtime"]["container"] == str(image)
    assert tool["runtime_qualified"] is False
    assert report["recipes"] == before["recipes"]
    assert all(not row["runtime_qualified"] for row in report["recipes"])
    assert "not matched to any particular recipe" in text
    assert f"Registered image: {image}" in text
    assert project.read_bytes() == saved


@pytest.mark.parametrize("damage", ["missing", "not-sif"])
def test_broken_registered_image_remains_visible_as_invalid(project, tmp_path, damage):
    image = link_chai(project, tmp_path)
    if damage == "missing":
        image.unlink()
    else:
        image.write_bytes(b"not a SIF image")
    saved = project.read_bytes()
    report = catalog_report(project)
    tool = next(row for row in report["tools"] if row["id"] == "chai1")
    text = render_catalog(report)

    assert tool["configured"] is True and tool["paths_valid"] is False
    assert tool["status"] == "invalid"
    assert any("runtime.container" in issue for issue in tool["issues"])
    assert "Chai-1 [chai1]: invalid" in text
    assert str(image) in text
    assert tool["issues"][0] in text
    assert project.read_bytes() == saved


def test_mosaic_design_adapter_is_not_promised_the_scorer_recipe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = catalog_report()
    mosaic = next(row for row in report["tools"] if row["id"] == "mosaic")
    text = render_catalog(report)

    assert mosaic["recipe_ids"] == [] and not mosaic["installable"]
    assert "Mosaic [mosaic]: available; adapter only — not yet installable from the store" in text
    assert "scoring recipe does not install this design plugin" in text
    assert any(row["tool"] == "scorer" and "Mosaic" in row["display_name"]
               for row in report["recipes"])


def test_missing_explicit_project_is_not_silently_treated_as_no_project(tmp_path):
    with pytest.raises(FileNotFoundError, match="Project configuration not found"):
        catalog_report(tmp_path / "missing-project")


def test_recipe_details_accept_cli_id_and_explain_link_only_assets():
    info = recipe_info("chai1-0.6.1")
    assert info["link_only"]
    assert info["install_methods"] == ["link"]
    assert "user-supplied offline image" in info["description"]
    assert "no automatic public download or build" in info["description"]
    with pytest.raises(ValueError, match="Unknown store recipe"):
        recipe_info("../catalog")
