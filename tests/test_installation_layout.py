"""Durable installation identity, bounded discovery and non-destructive registration."""
import errno
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from test_provisioning import SIF, invoke, mock_download
from test_provisioning import project as project  # noqa: PLC0414
from test_provisioning import recipe_data as recipe_data  # noqa: PLC0414

from bindocracy.onboarding.project import load_project
from bindocracy.paths import bundled_asset
from bindocracy.provisioning import install
from bindocracy.provisioning.cli import _recipe
from bindocracy.provisioning.discovery import discover_assets
from bindocracy.provisioning.layout import installation_root, managed_content
from bindocracy.provisioning.schema import Recipe
from bindocracy.provisioning.service import install_recipe


def test_linking_old_wheel_rebinds_bundles_but_preserves_custom_and_explicit_paths(tmp_path):
    recipe = _recipe("freebindcraft-local")
    library = tmp_path / "library"
    library.mkdir()
    image = library / "freebindcraft.sif"
    image.write_bytes(SIF)
    old = tmp_path / "deleted-env/lib/python3.12/site-packages/bindocracy"
    settings = {"runtime": {"container": str(image)}}
    for field, binding in recipe.bindings.items():
        asset = next(item for item in recipe.assets if item.id == binding)
        if asset.bundled:
            section, key = field.split(".")
            settings.setdefault(section, {})[key] = str(old / asset.bundled)
    receipt = library / "installation.json"
    receipt.write_text(json.dumps({"recipe": recipe.model_dump(mode="json"), "settings": settings}))
    assets, _ = discover_assets(recipe, image, {})
    for asset in recipe.assets:
        if asset.bundled:
            assert assets[asset.id] == bundled_asset(asset.bundled)
    custom = tmp_path / "custom-driver.py"
    custom.write_text("# User-maintained driver\\n")
    settings["driver"]["script"] = str(custom)
    receipt.write_text(json.dumps({"recipe": recipe.model_dump(mode="json"), "settings": settings}))
    assets, _ = discover_assets(recipe, image, {})
    driver = next(binding for field, binding in recipe.bindings.items() if field == "driver.script")
    assert assets[driver] == custom
    explicit = tmp_path / "pinned/site-packages/bindocracy/drivers/freebindcraft/run_freebindcraft.py"
    explicit.parent.mkdir(parents=True)
    explicit.write_text("# Explicitly pinned implementation\\n")
    assets, _ = discover_assets(recipe, image, {driver: explicit})
    assert assets[driver] == explicit


@pytest.mark.parametrize("linked", [False, True])
def test_receipt_discovers_exact_assets_at_each_standard_depth(project, recipe_data, tmp_path, monkeypatch, linked):
    recipe = Recipe.model_validate(recipe_data)
    supplied = {}
    if linked:
        image = tmp_path / "external.sif"
        image.write_bytes(SIF)
        supplied["image"] = image
    calls = mock_download(monkeypatch)
    result = install_recipe(recipe, project_path=project, local_assets=supplied,
                            text_settings={}, link_only=linked)
    installation = Path(result["installation"])
    receipt = json.loads(Path(result["receipt"]).read_text())
    loaded, _ = load_project(project)
    library = installation_root(loaded)
    assert installation.parent == library / recipe.tool
    assert Path(result["receipt"]) == installation / "installation.json"
    assert receipt["tool"] == recipe.tool
    assert receipt["adapter"]["kind"] == "bundled"
    assert receipt["validation"]["static"] and not receipt["runtime_qualified"]
    if linked:
        assert result["assets"]["image"] == str(image)
        assert not calls and not list(installation.rglob("*.sif"))
    else:
        assert Path(result["assets"]["image"]) == managed_content(recipe, library) / "images/model.sif"
    expected = {key: Path(value) for key, value in result["assets"].items()}
    for directory in (loaded.images_dir, library, installation.parent, installation, installation / "content"):
        assets, _ = discover_assets(recipe, directory, {})
        assert assets == expected
    before = Path(result["receipt"]).read_bytes()
    repeated = install_recipe(recipe, project_path=project, local_assets=supplied,
                              text_settings={}, link_only=linked)
    assert repeated["reused"] and repeated["installation"] == result["installation"]
    assert Path(result["receipt"]).read_bytes() == before


def test_link_identity_distinguishes_assets_and_explicit_provenance(project, tmp_path):
    recipe = _recipe("rfd4-local")
    image = tmp_path / "external.sif"
    image.write_bytes(SIF)
    weights = tmp_path / "weights"
    weights.mkdir()
    inputs = {"image": image, "weights": weights}
    first = install_recipe(recipe, project_path=project, local_assets=inputs,
                           text_settings={"runtime.checkpoint_revision": "a" * 40}, link_only=True)
    first_receipt = Path(first["receipt"]).read_bytes()
    second = install_recipe(recipe, project_path=project, local_assets=inputs,
                            text_settings={"runtime.checkpoint_revision": "b" * 40}, link_only=True, replace=True)
    assert second["installation"] != first["installation"]
    assert Path(first["receipt"]).read_bytes() == first_receipt
    for result, revision in ((first, "a" * 40), (second, "b" * 40)):
        assets, settings = discover_assets(recipe, Path(result["installation"]), {})
        assert assets == inputs and settings["runtime.checkpoint_revision"] == revision
    with pytest.raises(ValueError, match="Conflicting installation metadata"):
        discover_assets(recipe, Path(second["installation"]).parent, {})


def test_link_identity_includes_inherited_checkpoint_provenance(project, tmp_path):
    recipe = _recipe("rfd4-local")
    image = tmp_path / "external.sif"
    image.write_bytes(SIF)
    weights = tmp_path / "weights"
    weights.mkdir()
    data = yaml.safe_load(project.read_text())
    data["tools"][recipe.tool] = {"runtime": {"container": str(image), "checkpoint_dir": str(weights),
                                           "checkpoint_revision": "a" * 40}}
    project.write_text(yaml.safe_dump(data))
    inputs = {"image": image, "weights": weights}
    first = install_recipe(recipe, project_path=project, local_assets=inputs, text_settings={}, link_only=True)
    data["tools"][recipe.tool]["runtime"]["checkpoint_revision"] = "b" * 40
    project.write_text(yaml.safe_dump(data))
    second = install_recipe(recipe, project_path=project, local_assets=inputs, text_settings={}, link_only=True)
    assert first["installation"] != second["installation"]
    for result, revision in ((first, "a" * 40), (second, "b" * 40)):
        _, settings = discover_assets(recipe, Path(result["installation"]), {})
        assert settings["runtime.checkpoint_revision"] == revision


def test_link_replacement_preserves_science_other_tools_and_old_assets(project, recipe_data, tmp_path):
    first_image = tmp_path / "first.sif"
    second_image = tmp_path / "second.sif"
    first_image.write_bytes(SIF)
    second_image.write_bytes(SIF + b"second")
    recipe_file = tmp_path / "recipe.yaml"
    recipe_file.write_text(yaml.safe_dump(recipe_data))
    first = invoke("tools", "link", recipe_file, "--project", project, "--asset", f"image={first_image}")
    assert first.exit_code == 0, first.output
    original = yaml.safe_load(project.read_text())
    original["tools"]["boltzgen"]["sampling"] = {"num_designs": 7}
    original["tools"]["chai1"] = {"runtime": {"container": str(first_image), "scratch": "/tmp/chai-fixture"}}
    project.write_text(yaml.safe_dump(original))
    before = project.read_bytes()
    args = ["tools", "link", recipe_file, "--project", project, "--asset", f"image={second_image}"]
    refused = invoke(*args)
    assert refused.exit_code != 0 and "--replace-registration" in refused.output
    assert project.read_bytes() == before
    accepted = invoke(*args, "--replace-registration")
    assert accepted.exit_code == 0, accepted.output
    updated = yaml.safe_load(project.read_text())
    expected = original.copy()
    expected["tools"] = {**original["tools"], "boltzgen": {
        **original["tools"]["boltzgen"], "runtime": {"container": str(second_image)}}}
    assert updated["tools"] == expected["tools"]
    assert updated["resources"] == original["resources"]
    assert first_image.read_bytes() == SIF
    first_result = json.loads(first.stdout)["result"]
    assert Path(first_result["receipt"]).is_file()


def test_download_replaces_only_registration_with_explicit_flag(project, recipe_data, tmp_path, monkeypatch):
    image = tmp_path / "old.sif"
    image.write_bytes(SIF)
    recipe_file = tmp_path / "recipe.yaml"
    recipe_file.write_text(yaml.safe_dump(recipe_data))
    linked = invoke("tools", "link", recipe_file, "--project", project, "--asset", f"image={image}")
    assert linked.exit_code == 0, linked.output
    calls = mock_download(monkeypatch)
    refused = invoke("tools", "install", recipe_file, "--project", project)
    assert refused.exit_code != 0 and not calls
    installed = invoke("tools", "install", recipe_file, "--project", project, "--replace-registration")
    assert installed.exit_code == 0, installed.output
    result = json.loads(installed.stdout)["result"]
    assert Path(result["assets"]["image"]).read_bytes() == SIF
    assert image.read_bytes() == SIF and len(calls) == 1


@pytest.mark.parametrize("wrapped", [False, True])
def test_legacy_receipts_preserve_explicit_text_settings_and_external_assets(tmp_path, wrapped):
    recipe = _recipe("rfd4-cu13")
    root = tmp_path / "legacy"
    content = root / ".bindocracy-installed/rfd4-cu13-test/content"
    content.mkdir(parents=True)
    assets = {}
    for asset in recipe.assets:
        path = content / asset.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(SIF if asset.kind == "sif" else b"fixture")
        assets[asset.id] = str(path)
    revision = "f" * 40
    saved = {"schema_version": 1, "recipe": recipe.model_dump(mode="json"),
             "local_assets": {}, "text_settings": {"runtime.checkpoint_revision": revision}}
    receipt = content / "installation.json"
    if wrapped:
        receipt = root / ".bindocracy/tool-installations/rfd4_proteina.json"
        receipt.parent.mkdir(parents=True)
        saved["registration"] = {"assets": assets, "tool": recipe.tool}
    receipt.write_text(json.dumps(saved))
    resolved, settings = discover_assets(_recipe("rfd4-local"), root, {})
    assert resolved == {"image": content / "rfd4_proteina.sif", "weights": content / "weights"}
    assert settings["runtime.checkpoint_revision"] == revision


def test_previous_managed_install_reuses_original_paths_without_migration(project, recipe_data, tmp_path, monkeypatch):
    recipe = Recipe.model_validate(recipe_data)
    content = tmp_path / "images/.bindocracy-installed/boltzgen-test-1/content"
    image = content / "images/model.sif"
    image.parent.mkdir(parents=True)
    image.write_bytes(SIF)
    identity = {"recipe": recipe.model_dump(mode="json"), "local_assets": {}, "text_settings": {},
                "builder": None, "fakeroot": False}
    receipt = {"schema_version": 1, **identity, "sha256": {"image": hashlib.sha256(SIF).hexdigest()},
               "fingerprint": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
               "runtime_qualified": False}
    (content / "installation.json").write_text(json.dumps(receipt))
    original_receipt = (content / "installation.json").read_bytes()
    calls = mock_download(monkeypatch)
    result = install_recipe(recipe, project_path=project, local_assets={}, text_settings={})
    assert result["reused"] and result["assets"]["image"] == str(image) and not calls
    assert (content / "installation.json").read_bytes() == original_receipt
    assert not (tmp_path / "images/tools").exists()


@pytest.mark.parametrize("error", [PermissionError("shared images are read-only"),
                                  OSError(errno.EROFS, "read-only filesystem")])
def test_link_to_read_only_shared_images_keeps_records_project_local(project, recipe_data, tmp_path, monkeypatch, error):
    image = tmp_path / "images/shared.sif"
    image.write_bytes(SIF)
    real_mkdir = Path.mkdir

    def readonly_mkdir(path, *args, **kwargs):
        if path.is_relative_to(tmp_path / "images/tools"):
            raise error
        return real_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", readonly_mkdir)
    recipe = Recipe.model_validate(recipe_data)
    result = install_recipe(recipe, project_path=project, local_assets={"image": image},
                            text_settings={}, link_only=True)
    assert Path(result["installation"]).is_relative_to(project.parent / ".bindocracy/tools")
    assert image.read_bytes() == SIF
    assets, _ = discover_assets(recipe, project.parent / ".bindocracy/tools", {})
    assert assets == {"image": image}
    with pytest.raises(type(error)):
        install_recipe(recipe, project_path=project, local_assets={"image": image}, text_settings={},
                       link_only=True, root=tmp_path / "images/tools")


def test_unrelated_io_failure_does_not_redirect_link_records(project, recipe_data, tmp_path):
    image = tmp_path / "external.sif"
    image.write_bytes(SIF)
    root = tmp_path / "images/tools"
    root.write_text("not a directory")
    with pytest.raises((FileExistsError, NotADirectoryError)):
        install_recipe(Recipe.model_validate(recipe_data), project_path=project, local_assets={"image": image},
                       text_settings={}, link_only=True)
    assert not (project.parent / ".bindocracy/tools").exists()


def test_installation_lock_prevents_concurrent_publication(project, recipe_data, tmp_path, monkeypatch):
    recipe = Recipe.model_validate(recipe_data)
    root = tmp_path / "library"
    tool_root = root / recipe.tool
    tool_root.mkdir(parents=True)
    calls = mock_download(monkeypatch)
    before = project.read_bytes()
    with install._lock(tool_root, ".boltzgen-test-1.lock"), pytest.raises(ValueError, match="Another installation"):
        install_recipe(recipe, project_path=project, local_assets={}, text_settings={}, root=root)
    assert not calls and project.read_bytes() == before
    assert not managed_content(recipe, root).parent.exists()


def test_registration_lock_retains_complete_receipt_for_retry(project, recipe_data, tmp_path):
    image = tmp_path / "external.sif"
    image.write_bytes(SIF)
    recipe = Recipe.model_validate(recipe_data)
    before = project.read_bytes()
    with install._lock(project.parent, ".tools-install.lock"), pytest.raises(ValueError, match="Another installation"):
        install_recipe(recipe, project_path=project, local_assets={"image": image}, text_settings={}, link_only=True)
    assert project.read_bytes() == before
    result = install_recipe(recipe, project_path=project, local_assets={"image": image}, text_settings={}, link_only=True)
    assert result["reused"] and Path(result["receipt"]).is_file()


def test_incomplete_staging_is_never_discoverable(project, recipe_data, tmp_path):
    root = tmp_path / "library"
    stage = root / "boltzgen/.stage-abandoned"
    stage.mkdir(parents=True)
    recipe = Recipe.model_validate(recipe_data)
    (stage / "installation.json").write_text(json.dumps({"recipe": recipe.model_dump(mode="json"),
        "settings": {"runtime": {"container": "/unpublished/image.sif"}}}))
    with pytest.raises(ValueError, match="image: not found"):
        discover_assets(recipe, root, {})
