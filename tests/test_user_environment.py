"""Real CLI/static services; tiny SIF headers are not runtime-qualified images."""
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.onboarding.environment import initialize, link_environment, user_config_path
from bindocracy.onboarding.project import find_project, load_project
from bindocracy.provisioning.gpu_test import gpu_test_plan

SIF = bytes(32) + b"SIF_MAGIC\0" + b"test-only"


@pytest.fixture(autouse=True)
def isolated_user(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("BINDOCRACY_CONFIG", raising=False)
    monkeypatch.delenv("BINDOCRACY_CACHE", raising=False)
    monkeypatch.chdir(tmp_path)


def invoke(*args):
    return CliRunner().invoke(app, ["--json", "tools", *map(str, args)])


def external_environment(tmp_path, *, image_bytes=SIF):
    root = tmp_path / "shared"
    images = root / "images"
    images.mkdir(parents=True)
    image = images / "boltzgen.sif"
    image.write_bytes(image_bytes)
    source = root / "bindocracy.yaml"
    source.write_text(yaml.safe_dump({
        "project_dir": str(root), "images_dir": "images",
        "tools": {"boltzgen": {"runtime": {"container": "images/boltzgen.sif",
                                              "node_tmp_root": "/foreign/user/scratch"},
                                "sampling": {"num_designs": 3}}},
    }))
    return source, image


def test_fresh_public_cli_initializes_and_lists_without_scheduler(tmp_path):
    before = invoke("list")
    assert before.exit_code == 0, before.output
    assert json.loads(before.stdout)["result"]["project"] is None
    result = invoke("init", "--cache", tmp_path / "cache")
    assert result.exit_code == 0, result.output
    config = user_config_path()
    saved = yaml.safe_load(config.read_text())
    assert saved["cluster"] is None and saved["site"] is None
    assert saved["images_dir"] == str(tmp_path / "cache")
    assert config.stat().st_mode & 0o077 == 0
    listed = invoke("list")
    assert listed.exit_code == 0, listed.output
    value = json.loads(listed.stdout)["result"]
    assert value["project"] == str(config)
    assert value["tools"] == []
    assert value["installations"] == {}
    assert not (tmp_path / "bindocracy.yaml").exists()


def test_config_and_cache_environment_precedence_and_legacy_paths(tmp_path, monkeypatch):
    destination = tmp_path / "private/config.yaml"
    monkeypatch.setenv("BINDOCRACY_CONFIG", str(destination))
    _, config = initialize(tmp_path / "saved-cache")
    assert config == destination
    monkeypatch.setenv("BINDOCRACY_CACHE", str(tmp_path / "runtime-cache"))
    loaded, _ = load_project(validate_installation=False)
    assert loaded.images_dir == tmp_path / "runtime-cache"
    assert yaml.safe_load(config.read_text())["images_dir"] == str(tmp_path / "saved-cache")
    source, _ = external_environment(tmp_path)
    explicit, _ = load_project(source)
    assert explicit.images_dir == source.parent / "images"
    nested = source.parent / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    assert find_project() == source
    assert load_project()[0].images_dir == explicit.images_dir
    with pytest.raises(FileNotFoundError):
        load_project(tmp_path / "missing.yaml")


def test_scheduler_overrides_populate_previously_unconfigured_environment(tmp_path):
    initialize(tmp_path / "cache")
    project, config = initialize(config=user_config_path(), overrides={
        "cluster.account": "actual-workers",
        "cluster.default_partition": "actual-gpu",
        "site.controller.account": "actual-controller",
        "site.controller.partition": "actual-cpu",
        "site.controller.cpus": 2,
        "site.controller.memory_gb": 4,
        "site.controller.walltime": "00:10:00",
        "site.max_workers": 2,
        "site.max_total_gpus": 2,
    })
    project.require_execution()
    assert config == user_config_path()
    assert project.cluster.account == "actual-workers"
    assert project.site.controller.partition == "actual-cpu"
    assert project.images_dir == tmp_path / "cache"


def test_init_cache_environment_wins_over_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("BINDOCRACY_CACHE", str(tmp_path / "env-cache"))
    project, _ = initialize(tmp_path / "flag-cache")
    assert project.images_dir == tmp_path / "env-cache"
    assert not (tmp_path / "flag-cache").exists()


def test_yaml_paths_resolve_at_source_and_settings_are_native(tmp_path):
    source, image = external_environment(tmp_path)
    result = invoke("init", "--cache", tmp_path / "cache", "--config", source)
    assert result.exit_code == 0, result.output
    loaded, config = load_project()
    assert loaded.project_dir == config.parent == user_config_path().parent
    assert loaded.tools["boltzgen"]["runtime"]["container"] == str(image)
    assert loaded.tools["boltzgen"]["sampling"]["num_designs"] == 3
    assert loaded.images_dir == tmp_path / "cache"
    with pytest.raises(ValueError, match="actual Slurm"):
        loaded.require_execution()
    with pytest.raises(ValueError, match="actual Slurm"):
        gpu_test_plan("boltzgen")


def test_shared_read_only_environment_link_only_writes_private_config(tmp_path):
    source, image = external_environment(tmp_path)
    before_config = source.read_bytes()
    before_image = image.stat()
    source.chmod(0o444)
    image.chmod(0o444)
    source.parent.chmod(0o555)
    image.parent.chmod(0o555)
    try:
        result = invoke("link", source.parent)
        assert result.exit_code == 0, result.output
        project, _ = load_project()
        assert project.tools["boltzgen"]["runtime"]["container"] == str(image)
        assert "node_tmp_root" not in project.tools["boltzgen"]["runtime"]
        assert source.read_bytes() == before_config
        assert image.stat().st_ino == before_image.st_ino
        assert image.stat().st_mtime_ns == before_image.st_mtime_ns
        assert not list(project.images_dir.rglob("*.sif"))
        assert sorted(path.name for path in source.parent.iterdir()) == ["bindocracy.yaml", "images"]
        validation = invoke("validate", "boltzgen")
        assert validation.exit_code == 0, validation.output
        value = json.loads(validation.stdout)["result"]
        assert value["valid"] and not value["runtime_qualified"]
        assert not value["model_inference_qualified"]
    finally:
        source.parent.chmod(0o755)
        image.parent.chmod(0o755)


@pytest.mark.parametrize("broken", ["missing", "invalid"])
def test_link_missing_invalid_assets_never_publishes_config(tmp_path, broken):
    source, image = external_environment(tmp_path)
    if broken == "missing":
        image.unlink()
    else:
        image.write_bytes(b"not an image")
    result = invoke("link", source.parent)
    assert result.exit_code != 0
    assert ("readable file" if broken == "missing" else "Not a SIF") in result.output
    assert not user_config_path().exists()


def test_validate_catches_removed_assets_without_changing_registration(tmp_path):
    source, image = external_environment(tmp_path)
    _, config = link_environment(source.parent)
    before = config.read_bytes()
    image.unlink()
    result = invoke("validate")
    assert result.exit_code != 0 and "readable file" in result.output
    assert config.read_bytes() == before
    listed = invoke("list")
    assert listed.exit_code == 0, listed.output
    installation = json.loads(listed.stdout)["result"]["installations"]["boltzgen"]
    assert installation["configured"] and not installation["paths_valid"]


def test_recipe_link_registers_globally_preserving_cache_override_and_license(tmp_path, monkeypatch):
    initialize(tmp_path / "persisted-cache")
    monkeypatch.setenv("BINDOCRACY_CACHE", str(tmp_path / "invocation-cache"))
    image = tmp_path / "model.sif"
    image.write_bytes(SIF)
    recipe = tmp_path / "local-recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "schema_version": 1, "id": "boltzgen", "version": "test", "tool": "boltzgen",
        "description": "Fixture, not runtime qualified",
        "license": {"name": "Fixture", "url": "https://example.invalid/terms", "acceptance_required": True},
        "assets": [{"id": "image", "type": "local", "kind": "sif"}],
        "bindings": {"runtime.container": "image"},
    }))
    original = user_config_path().read_bytes()
    refused = invoke("link", recipe, "--asset", f"image={image}")
    assert refused.exit_code != 0 and "License acceptance" in refused.output
    assert user_config_path().read_bytes() == original
    linked = invoke("link", recipe, "--asset", f"image={image}", "--accept-license")
    assert linked.exit_code == 0, linked.output
    saved = yaml.safe_load(user_config_path().read_text())
    assert saved["images_dir"] == str(tmp_path / "persisted-cache")
    assert saved["tools"]["boltzgen"]["runtime"]["container"] == str(image)
    installation = json.loads(linked.stdout)["result"]
    assert Path(installation["installation"]).is_relative_to(tmp_path / "invocation-cache")
    repeated = invoke("link", recipe, "--asset", f"image={image}", "--accept-license")
    assert repeated.exit_code == 0, repeated.output
    assert json.loads(repeated.stdout)["result"]["reused"]


def test_terminal_menu_uses_persistent_initialization_and_listing(tmp_path, monkeypatch):
    from bindocracy.onboarding import environment_cli

    # Only the terminal capability is simulated, not the services or public CLI.
    monkeypatch.setattr(environment_cli, "can_prompt", lambda: True)
    cache = tmp_path / "menu-cache"
    result = CliRunner().invoke(app, ["tools"], input=f"{cache}\nlist\nquit\n")
    assert result.exit_code == 0, result.output
    project, config = load_project()
    assert config == user_config_path() and project.images_dir == cache
    assert project.cluster is None and project.site is None
    assert "No configured tools passed filesystem validation." in result.output


@pytest.mark.parametrize("operation", ["initialize", "link"])
def test_environment_changes_respect_tool_registration_lock(tmp_path, operation):
    from bindocracy.provisioning.install import _lock

    initialize(tmp_path / "cache")
    source, _ = external_environment(tmp_path)
    before = user_config_path().read_bytes()
    with (_lock(user_config_path().parent, ".tools-install.lock"),
          pytest.raises(ValueError, match="Another installation")):
        if operation == "initialize":
            initialize(tmp_path / "new-cache")
        else:
            link_environment(source)
    assert user_config_path().read_bytes() == before


def test_invalid_reconfiguration_preserves_saved_environment(tmp_path):
    initialize(tmp_path / "cache")
    before = user_config_path().read_bytes()
    source, image = external_environment(tmp_path)
    image.unlink()
    result = invoke("init", "--config", source)
    assert result.exit_code != 0 and "readable file" in result.output
    assert user_config_path().read_bytes() == before


def test_invalid_user_config_is_not_an_empty_inventory(tmp_path):
    config = user_config_path()
    config.parent.mkdir()
    config.write_text("tools: [invalid]\n")
    result = invoke("list")
    assert result.exit_code != 0
    assert "tools" in result.output


def test_link_does_not_require_the_sources_unused_cache(tmp_path):
    source, image = external_environment(tmp_path)
    data = yaml.safe_load(source.read_text())
    data["images_dir"] = str(tmp_path / "removed-source-cache")
    source.write_text(yaml.safe_dump(data))
    result = invoke("link", source.parent)
    assert result.exit_code == 0, result.output
    project, config = load_project()
    assert project.tools["boltzgen"]["runtime"]["container"] == str(image)
    assert project.images_dir == Path.home() / ".cache/bindocracy"
    assert project.cluster is None and project.site is None
    assert config == user_config_path()
    assert not (tmp_path / "removed-source-cache").exists()


def test_link_still_rejects_missing_msa_database(tmp_path):
    source, image = external_environment(tmp_path)
    data = yaml.safe_load(source.read_text())
    cache = tmp_path / "alignments"
    cache.mkdir()
    data["msa"] = {"container": str(image), "database": str(tmp_path / "missing-db"),
                   "cache": str(cache)}
    source.write_text(yaml.safe_dump(data))
    result = invoke("link", source.parent)
    assert result.exit_code != 0 and "database" in result.output.lower()
    assert not user_config_path().exists()


@pytest.mark.parametrize("filename", ["bindocracy.yaml", "config.yaml", ".bindocracy/config.yaml"])
@pytest.mark.parametrize("exact", [False, True])
def test_recipe_link_reads_user_and_legacy_environment_sources(tmp_path, filename, exact):
    original, image = external_environment(tmp_path)
    data = yaml.safe_load(original.read_text())
    data["images_dir"] = str(tmp_path / "removed-source-cache")
    data["tools"]["boltzgen"]["runtime"]["container"] = str(image)
    original.unlink()
    source = original.parent / filename
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(yaml.safe_dump(data))
    before = source.read_bytes()
    initialize(tmp_path / "private-cache")
    result = invoke("link", "boltzgen-local", "--directory",
                    source if exact else original.parent)
    assert result.exit_code == 0, result.output
    project, config = load_project()
    assert project.tools["boltzgen"]["runtime"]["container"] == str(image)
    assert "node_tmp_root" not in project.tools["boltzgen"]["runtime"]
    assert config == user_config_path()
    assert source.read_bytes() == before
    assert not (tmp_path / "removed-source-cache").exists()


def test_recipe_link_ambiguous_environment_requires_exact_yaml(tmp_path):
    source, image = external_environment(tmp_path)
    alternate = source.parent / "config.yaml"
    alternate.write_bytes(source.read_bytes())
    initialize(tmp_path / "private-cache")
    before = user_config_path().read_bytes()
    refused = invoke("link", "boltzgen-local", "--directory", source.parent)
    assert refused.exit_code != 0 and "exact YAML path" in refused.output
    assert user_config_path().read_bytes() == before
    result = invoke("link", "boltzgen-local", "--directory", alternate)
    assert result.exit_code == 0, result.output
    assert load_project()[0].tools["boltzgen"]["runtime"]["container"] == str(image)


def test_recipe_link_ignores_unrelated_tool_configuration(tmp_path):
    _, image = external_environment(tmp_path)
    (image.parent / "config.yaml").write_text("sampling:\n  seed: 42\n")
    initialize(tmp_path / "private-cache")
    result = invoke("link", "boltzgen-local", "--directory", image.parent)
    assert result.exit_code == 0, result.output
    assert load_project()[0].tools["boltzgen"]["runtime"]["container"] == str(image)


def test_link_conflict_requires_explicit_replacement(tmp_path):
    source, image = external_environment(tmp_path)
    _, config = link_environment(source.parent)
    previous = config.read_bytes()
    alternate = image.parent / "alternate.sif"
    alternate.write_bytes(SIF)
    data = yaml.safe_load(source.read_text())
    data["tools"]["boltzgen"]["runtime"]["container"] = str(alternate)
    source.write_text(yaml.safe_dump(data))
    refused = invoke("link", source.parent)
    assert refused.exit_code != 0 and config.read_bytes() == previous
    updated = invoke("link", source.parent, "--replace-registration")
    assert updated.exit_code == 0, updated.output
    assert load_project()[0].tools["boltzgen"]["runtime"]["container"] == str(alternate)
