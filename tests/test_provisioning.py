"""Tiny local fixtures only: never download real assets, run containers or submit jobs."""
import copy
import hashlib
import io
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.provisioning import install
from bindocracy.provisioning.schema import Recipe, load_recipe

SIF = bytes(32) + b"SIF_MAGIC\0" + b"fixture-only"
REVISION = "a" * 40


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project with spaces"
    root.mkdir()
    images = tmp_path / "images"
    images.mkdir()
    config = root / "bindocracy.yaml"
    config.write_text(yaml.safe_dump({
        "schema_version": 1, "project_dir": str(root), "images_dir": str(images),
        "cluster": {"executor": "slurm", "account": "workers", "default_partition": "gpu"},
        "site": {"controller": {"account": "controllers", "partition": "cpu", "cpus": 1,
                                "memory_gb": 2, "walltime": "00:10:00", "gpus": 0},
                 "max_workers": 1, "max_total_gpus": 1},
        "resources": {"gpus": 1, "cpus": 4, "memory_gb": 32, "walltime": "00:30:00"},
        "tools": {},
    }))
    return config


@pytest.fixture
def recipe_data():
    return {"schema_version": 1, "id": "boltzgen", "version": "test-1", "tool": "boltzgen",
            "description": "Test-only installation fixture",
            "license": {"name": "Fixture terms", "url": "https://example.invalid/terms", "acceptance_required": False},
            "assets": [{"id": "image", "type": "download", "kind": "sif", "path": "images/model.sif",
                        "url": "https://example.invalid/model.sif", "sha256": hashlib.sha256(SIF).hexdigest()}],
            "bindings": {"runtime.container": "image"}}


def invoke(*args):
    return CliRunner().invoke(app, ["--json", *map(str, args)])


def mock_download(monkeypatch, data=SIF, *, length=None, interrupt=False):
    calls = []

    class Stream(io.BytesIO):
        def read(self, size=-1):
            if interrupt:
                raise KeyboardInterrupt()
            return super().read(size)

    class Opener:
        def open(self, url, timeout):
            calls.append(url)
            stream = Stream(data)
            stream.headers = {"Content-Length": str(len(data) if length is None else length)}
            return stream

    monkeypatch.setattr(install, "build_opener", lambda *handlers: Opener())
    return calls


def provision(recipe, project, **kwargs):
    return install.provision(recipe, project_path=project, local_assets={}, text_settings={}, **kwargs)


def test_unchanged_download_reuses_receipt_from_before_executable_field(project, recipe_data, monkeypatch):
    calls = mock_download(monkeypatch)
    recipe = Recipe.model_validate(recipe_data)
    result = provision(recipe, project)
    receipt_path = Path(result["receipt"])
    saved = json.loads(receipt_path.read_text())
    for asset in saved["recipe"]["assets"]:
        asset.pop("executable", None)
    identity = {key: saved[key] for key in ("recipe", "local_assets", "text_settings", "builder", "fakeroot")}
    saved["fingerprint"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    receipt_path.write_text(json.dumps(saved))
    assert provision(recipe, project)["reused"]
    assert len(calls) == 1


def test_verified_download_registers_first_tool_and_reuses_without_network(project, recipe_data, monkeypatch):
    calls = mock_download(monkeypatch)
    recipe = Recipe.model_validate(recipe_data)
    first = provision(recipe, project)
    saved = project.read_bytes()
    container = Path(first["assets"]["image"])
    assert container.read_bytes() == SIF
    config = yaml.safe_load(saved)
    assert config["tools"]["boltzgen"]["runtime"]["container"] == str(container)
    assert config["resources"]["cpus"] == 4
    assert config["site"]["controller"]["account"] == "controllers"
    repeated = provision(recipe, project)
    assert repeated["reused"] and project.read_bytes() == saved
    assert calls == [recipe_data["assets"][0]["url"]]
    assert first["runtime_qualified"] is False


@pytest.mark.parametrize("data,length,checksum", [(SIF, len(SIF) + 1, None), (b"wrong", None, None), (b"", 0, None),
                                                   (b"not-a-sif", None, hashlib.sha256(b"not-a-sif").hexdigest())])
def test_download_failure_leaves_project_and_user_assets_unchanged(project, recipe_data, monkeypatch, tmp_path, data, length, checksum):
    if checksum:
        recipe_data["assets"][0]["sha256"] = checksum
    root = tmp_path / "managed"
    root.mkdir()
    user_file = root / "user.sif"
    user_file.write_bytes(b"mine")
    before = project.read_bytes()
    mock_download(monkeypatch, data, length=length)
    with pytest.raises(ValueError):
        provision(Recipe.model_validate(recipe_data), project, root=root)
    assert project.read_bytes() == before and user_file.read_bytes() == b"mine"
    assert not list((root / "boltzgen").glob(".stage-*"))
    assert not (root / "boltzgen/boltzgen-test-1").exists()


def test_interruption_cleans_private_stage(project, recipe_data, monkeypatch, tmp_path):
    mock_download(monkeypatch, interrupt=True)
    root = tmp_path / "managed"
    before = project.read_bytes()
    with pytest.raises(KeyboardInterrupt):
        provision(Recipe.model_validate(recipe_data), project, root=root)
    assert not list((root / "boltzgen").glob(".stage-*")) and project.read_bytes() == before


def test_local_link_uses_original_path_without_copying(project, recipe_data, tmp_path, monkeypatch):
    image = tmp_path / "existing shared image.sif"
    image.write_bytes(SIF)
    before = image.stat()
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe_data))
    monkeypatch.chdir(tmp_path)
    response = invoke("tools", "link", "recipe.yaml", "--project", project, "--asset", "image=existing shared image.sif")
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)["result"]
    assert result["mode"] == "link" and result["assets"]["image"] == str(image)
    assert image.stat().st_ino == before.st_ino and image.stat().st_mtime_ns == before.st_mtime_ns
    receipt = json.loads(Path(result["receipt"]).read_text())
    assert receipt["assets"] == {"image": str(image)}
    assert receipt["source"]["mode"] == "link"
    assert not list(Path(result["installation"]).rglob("*.sif"))
    assert yaml.safe_load(project.read_text())["tools"]["boltzgen"]["runtime"]["container"] == str(image)


def test_link_conflict_never_changes_user_config(project, recipe_data, tmp_path):
    original = tmp_path / "original.sif"
    other = tmp_path / "replacement.sif"
    original.write_bytes(SIF)
    other.write_bytes(SIF + b"other")
    recipe = Recipe.model_validate(recipe_data)
    install.provision(recipe, project_path=project, local_assets={"image": original}, text_settings={}, link_only=True)
    before = project.read_bytes()
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        install.provision(recipe, project_path=project, local_assets={"image": other}, text_settings={}, link_only=True)
    assert project.read_bytes() == before and original.read_bytes() == SIF


def test_install_conflict_and_modified_bytes_preserve_existing_install(project, recipe_data, monkeypatch):
    mock_download(monkeypatch)
    recipe = Recipe.model_validate(recipe_data)
    first = provision(recipe, project)
    image = Path(first["assets"]["image"])
    image.write_bytes(SIF + b"user-change")
    before = project.read_bytes()
    with pytest.raises(ValueError, match="Installed asset changed"):
        provision(recipe, project)
    assert image.read_bytes() == SIF + b"user-change" and project.read_bytes() == before


def test_registration_failure_keeps_verified_assets_for_retry(project, recipe_data, monkeypatch):
    from bindocracy.onboarding import project as project_module

    calls = mock_download(monkeypatch)
    original_setup = project_module.setup
    monkeypatch.setattr(project_module, "setup", lambda **kwargs: (_ for _ in ()).throw(ValueError("registration refused")))
    recipe = Recipe.model_validate(recipe_data)
    before = project.read_bytes()
    with pytest.raises(ValueError, match="Verified assets remain"):
        provision(recipe, project)
    assert project.read_bytes() == before
    monkeypatch.setattr(project_module, "setup", original_setup)
    result = provision(recipe, project)
    assert result["reused"] and len(calls) == 1


@pytest.mark.parametrize("occupied", ["empty", "symlink"])
def test_interrupted_or_user_destination_is_never_overwritten(project, recipe_data, tmp_path, occupied):
    root = tmp_path / "managed"
    root.mkdir()
    target = root / "boltzgen/boltzgen-test-1"
    target.parent.mkdir()
    if occupied == "empty":
        target.mkdir()
    else:
        target.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="Unrecognized or interrupted"):
        provision(Recipe.model_validate(recipe_data), project, root=root)
    assert target.is_symlink() if occupied == "symlink" else target.is_dir()


@pytest.mark.parametrize("local_build", [False, True])
def test_pinned_build_requires_approval_then_dispatches_exact_revision(project, recipe_data, monkeypatch, local_build):
    recipe_data["assets"] = [{"id": "image", "type": "build", "path": "built.sif",
                              "repository": "https://example.invalid/source.git", "revision": REVISION,
                              "definition": "container.def"}]
    recipe = Recipe.model_validate(recipe_data)
    with pytest.raises(ValueError, match="--allow-build"):
        provision(recipe, project, local_build=local_build)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="allocated Slurm"):
        provision(recipe, project, allow_build=True)
    if not local_build:
        monkeypatch.setenv("SLURM_JOB_ID", "fixture-not-a-real-job")
    commands = []

    def run(args, *, cwd, env, capture=False):
        commands.append(args)
        if "checkout" in args:
            (cwd / "container.def").write_text("Bootstrap: scratch\n")
        if "rev-parse" in args:
            return REVISION
        if args[0] == "apptainer":
            Path(args[-2]).write_bytes(SIF)
        return ""

    monkeypatch.setattr(install, "_run", run)
    result = provision(recipe, project, allow_build=True, builder="apptainer", fakeroot=True, local_build=local_build)
    assert Path(result["assets"]["image"]).read_bytes() == SIF
    fetch = next(command for command in commands if "fetch" in command)
    assert fetch[-1] == REVISION and "--depth=1" in fetch
    builder = commands[-1]
    assert builder[:3] == ["apptainer", "build", "--fakeroot"]
    assert not any("sbatch" in command for command in commands)


@pytest.mark.parametrize("path", ["../escape.sif", "/tmp/escape.sif", "a/../../escape.sif", "a//b", "C:\\escape", "installation.json"])
def test_bad_recipe_paths_are_rejected(recipe_data, path):
    recipe_data["assets"][0]["path"] = path
    with pytest.raises(ValueError):
        Recipe.model_validate(recipe_data)


def test_unknown_plugin_and_unpinned_build_are_rejected(recipe_data):
    bad = copy.deepcopy(recipe_data)
    bad["tool"] = "does-not-exist"
    with pytest.raises(ValueError, match="Unknown plugin"):
        Recipe.model_validate(bad)
    bad = copy.deepcopy(recipe_data)
    bad["assets"] = [{"id": "image", "type": "build", "path": "image.sif", "repository": "https://example.invalid/repo",
                      "revision": "main", "definition": "container.def"}]
    with pytest.raises(ValueError):
        Recipe.model_validate(bad)


@pytest.mark.parametrize("url", ["http://example.invalid/image", "https://user:TOPSECRET@example.invalid/image",
                                "https://example.invalid/image?token=TOPSECRET", "file:///tmp/image"])
def test_unsafe_urls_are_rejected_without_echoing_credentials(recipe_data, tmp_path, url):
    recipe_data["assets"][0]["url"] = url
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe_data))
    with pytest.raises(ValueError) as error:
        load_recipe(path)
    assert "TOPSECRET" not in str(error.value)
    response = invoke("tools", "catalog", path)
    assert response.exit_code != 0 and "TOPSECRET" not in response.output


def test_license_gate_precedes_network_and_writes(project, recipe_data, monkeypatch):
    recipe_data["license"]["acceptance_required"] = True
    calls = mock_download(monkeypatch)
    before = project.read_bytes()
    with pytest.raises(ValueError, match="License acceptance required"):
        provision(Recipe.model_validate(recipe_data), project)
    assert not calls and project.read_bytes() == before
    provision(Recipe.model_validate(recipe_data), project, accept_license=True)
    assert len(calls) == 1


def test_direct_download_never_deletes_preexisting_destination(recipe_data, monkeypatch, tmp_path):
    mock_download(monkeypatch)
    target = tmp_path / "mine"
    target.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        install.download(Recipe.model_validate(recipe_data).assets[0], target)
    assert target.read_bytes() == b"keep"


def test_shipped_scorer_recipe_links_license_gated_assets(project, tmp_path):
    image = tmp_path / "scorer.sif"
    image.write_bytes(SIF)
    weights = tmp_path / "weights"
    weights.mkdir()
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text("#!/bin/sh\nexit 0\n")
    wrapper.chmod(0o700)
    response = invoke("tools", "link", "scorer-local", "--project", project,
                      "--asset", f"image={image}", "--asset", f"weights={weights}", "--asset", f"wrapper={wrapper}",
                      "--set", "runtime.scratch=/tmp/scoring-fixture", "--accept-license")
    assert response.exit_code == 0, response.output
    runtime = yaml.safe_load(project.read_text())["tools"]["scorer"]["runtime"]
    assert runtime["container"] == str(image) and runtime["weights"] == str(weights)
    assert runtime["exec_wrapper"] == str(wrapper) and runtime["scratch"] == "/tmp/scoring-fixture"


def test_catalog_exposes_schema_and_honest_link_only_capabilities():
    response = invoke("tools", "catalog")
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)["result"]
    assert "registered_plugins" in result
    assert all(not row["runtime_qualified"] for row in result["recipes"])
    recipes = {row["id"]: row for row in result["recipes"]}
    assert recipes["scorer-local"]["link_only"]
    assert not recipes["rfd4-weights"]["link_only"]
    assert not recipes["rfd4-cu13"]["link_only"]
    assert set(recipes) >= {"scorer-local", "chai1-0.6.1", "rfd4-local"}
    schema = invoke("tools", "catalog", "--schema")
    assert schema.exit_code == 0, schema.output
    assert json.loads(schema.stdout)["result"]["additionalProperties"] is False


def test_grouped_weight_downloads_register_directory_binding(project, recipe_data, monkeypatch, tmp_path):
    recipe_data["tool"] = "af3"
    recipe_data["id"] = "af3-fixture"
    recipe_data["assets"] = [
        {"id": "image", "type": "local", "kind": "sif"},
        {"id": "weights", "type": "download", "kind": "file", "path": "models/weights.bin",
         "url": "https://example.invalid/weights.bin", "sha256": hashlib.sha256(b"weights").hexdigest()},
    ]
    recipe_data["bindings"] = {"runtime.container": "image", "runtime.model_dir": {"directory": "models"}}
    image = tmp_path / "af3.sif"
    image.write_bytes(SIF)
    mock_download(monkeypatch, b"weights")
    result = install.provision(Recipe.model_validate(recipe_data), project_path=project,
                               local_assets={"image": image}, text_settings={"runtime.work_root": "/tmp/af3-fixture"})
    runtime = yaml.safe_load(project.read_text())["tools"]["af3"]["runtime"]
    assert Path(runtime["model_dir"]) / "weights.bin" == Path(result["assets"]["weights"])
    assert (Path(runtime["model_dir"]) / "weights.bin").read_bytes() == b"weights"
    assert runtime["container"] == str(image)


@pytest.fixture
def grouped_assets(tmp_path, recipe_data):
    recipe_data.update(
        id="af3-grouped", tool="af3",
        assets=[
            {"id": "image", "type": "local", "kind": "sif", "locations": ["image.sif"]},
            {"id": "checkpoint", "type": "download", "kind": "file", "path": "models/checkpoint",
             "url": "https://example.invalid/checkpoint", "sha256": hashlib.sha256(b"weights").hexdigest()},
            {"id": "extra", "type": "download", "kind": "file", "path": "models/nested/extra",
             "url": "https://example.invalid/extra", "sha256": hashlib.sha256(b"weights").hexdigest()},
        ],
        bindings={"runtime.container": "image", "runtime.model_dir": {"directory": "models"}},
    )
    directory = tmp_path / "grouped"
    (directory / "models/nested").mkdir(parents=True)
    (directory / "image.sif").write_bytes(SIF)
    for name in ("checkpoint", "nested/extra"):
        (directory / "models" / name).write_bytes(b"weights")
    recipe = tmp_path / "grouped.yaml"
    recipe.write_text(yaml.safe_dump(recipe_data))
    return recipe, directory


@pytest.mark.parametrize("source", ["directory", "project"])
def test_grouped_assets_link_without_download_or_foreign_work_root(project, grouped_assets, tmp_path, source):
    recipe, assets = grouped_assets
    source_directory = assets
    if source == "project":
        source_directory = tmp_path / "previous"
        source_directory.mkdir()
        prior = yaml.safe_load(project.read_text())
        prior["project_dir"] = str(source_directory)
        prior["tools"] = {"af3": {"runtime": {
            "container": str(assets / "image.sif"), "model_dir": str(assets / "models"),
            "work_root": "/old/project/work",
        }}}
        (source_directory / "bindocracy.yaml").write_text(yaml.safe_dump(prior))
    response = invoke("tools", "link", recipe, "--project", project, "--directory", source_directory,
                      "--set", "runtime.work_root=/tmp/new-af3")
    assert response.exit_code == 0, response.output
    runtime = yaml.safe_load(project.read_text())["tools"]["af3"]["runtime"]
    assert runtime["model_dir"] == str(assets / "models")
    assert (Path(runtime["model_dir"]) / "nested/extra").read_bytes() == b"weights"
    assert runtime["work_root"] == "/tmp/new-af3"
    images = Path(yaml.safe_load(project.read_text())["images_dir"])
    assert not (images / ".bindocracy-installed").exists()


@pytest.mark.parametrize("layout", ["renamed", "split"])
def test_grouped_link_refuses_incompatible_paths_without_registering(project, grouped_assets, tmp_path, layout):
    recipe, assets = grouped_assets
    extra = tmp_path / ("elsewhere/nested/extra" if layout == "split" else "different-name")
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_bytes(b"weights")
    before = project.read_bytes()
    response = invoke("tools", "link", recipe, "--project", project, "--directory", assets,
                      "--asset", f"extra={extra}", "--set", "runtime.work_root=/tmp/new-af3")
    assert response.exit_code != 0 and "Grouped asset" in response.output
    assert project.read_bytes() == before


def test_redirect_rejects_credentials_and_https_downgrade():
    from urllib.request import Request

    request = Request("https://example.invalid/image")
    for destination in ("http://example.invalid/image", "https://user:password@example.invalid/image",
                        "https://example.invalid/image#fragment"):
        with pytest.raises(ValueError, match="URLs must use HTTPS"):
            install.SecureRedirect().redirect_request(request, None, 302, "", {}, destination)


def test_build_rejects_definition_symlink_outside_checkout(project, recipe_data, monkeypatch, tmp_path):
    recipe_data["assets"] = [{"id": "image", "type": "build", "path": "built.sif",
                              "repository": "https://example.invalid/source.git", "revision": REVISION,
                              "definition": "container.def"}]
    outside = tmp_path / "outside.def"
    outside.write_text("unapproved bytes")
    commands = []

    def run(args, *, cwd, env, capture=False):
        commands.append(args)
        if "checkout" in args:
            (cwd / "container.def").symlink_to(outside)
        return REVISION if capture else ""

    monkeypatch.setattr(install, "_run", run)
    with pytest.raises(ValueError, match="inside the pinned checkout"):
        provision(Recipe.model_validate(recipe_data), project, allow_build=True, local_build=True)
    assert not any(command[0] == "singularity" for command in commands)
    assert outside.read_text() == "unapproved bytes"


def test_signed_https_download_redirects_are_allowed_but_not_recipe_queries(recipe_data):
    from urllib.request import Request

    destination = "https://cdn.example.invalid/image?Signature=signed-value&Expires=100"
    redirected = install.SecureRedirect().redirect_request(
        Request("https://example.invalid/image"), None, 302, "", {}, destination,
    )
    assert redirected.full_url == destination
    recipe_data["assets"][0]["url"] = destination
    with pytest.raises(ValueError, match="recipe URLs cannot contain queries"):
        Recipe.model_validate(recipe_data)


def test_directory_link_discovers_scorer_and_defaults_private_scratch(project, tmp_path):
    assets = tmp_path / "shared"
    (assets / "weights").mkdir(parents=True)
    (assets / "mosaic.sif").write_bytes(SIF)
    (assets / "mosaic-exec.sh").write_text("#!/bin/sh\n")
    response = invoke("tools", "link", "scorer-local", "--project", project,
                      "--directory", assets, "--accept-license")
    assert response.exit_code == 0, response.output
    runtime = yaml.safe_load(project.read_text())["tools"]["scorer"]["runtime"]
    assert runtime["container"] == str(assets / "mosaic.sif")
    assert runtime["weights"] == str(assets / "weights")
    assert runtime["exec_wrapper"] == str(assets / "mosaic-exec.sh")
    assert runtime["scratch"] == str(project.parent / ".bindocracy/scratch/scorer")
    assert Path(runtime["scratch"]).parent.is_dir()


def test_explicit_node_local_scratch_is_not_created_on_submit_host(project, tmp_path):
    image = tmp_path / "chai1.sif"
    image.write_bytes(SIF)
    scratch = tmp_path / "node-only/scratch"
    response = invoke("tools", "link", "chai1-0.6.1", "--project", project,
                      "--asset", f"image={image}", "--set", f"runtime.scratch={scratch}")
    assert response.exit_code == 0, response.output
    assert not scratch.parent.exists()


def test_directory_link_ambiguity_and_explicit_override_do_not_guess(project, tmp_path):
    assets = tmp_path / "shared"
    assets.mkdir()
    (assets / "chai1.sif").write_bytes(SIF)
    (assets / "images").mkdir()
    (assets / "images/chai1.sif").write_bytes(SIF)
    original = project.read_bytes()
    failed = invoke("tools", "link", "chai1-0.6.1", "--project", project, "--directory", assets)
    assert failed.exit_code != 0 and "ambiguous" in failed.output
    assert project.read_bytes() == original
    chosen = invoke("tools", "link", "chai1-0.6.1", "--project", project, "--directory", assets,
                    "--asset", f"image={assets / 'chai1.sif'}")
    assert chosen.exit_code == 0, chosen.output
    assert yaml.safe_load(project.read_text())["tools"]["chai1"]["runtime"]["container"] == str(assets / "chai1.sif")


def test_directory_link_deduplicates_shared_symlinks(project, tmp_path):
    assets = tmp_path / "shared"
    (assets / "images").mkdir(parents=True)
    image = assets / "chai1.sif"
    image.write_bytes(SIF)
    (assets / "images/chai1.sif").symlink_to(image)
    response = invoke("tools", "link", "chai1-0.6.1", "--project", project, "--directory", assets)
    assert response.exit_code == 0, response.output
    assert yaml.safe_load(project.read_text())["tools"]["chai1"]["runtime"]["container"] == str(image)


def test_directory_link_missing_or_invalid_assets_never_register(project, tmp_path):
    assets = tmp_path / "shared"
    assets.mkdir()
    original = project.read_bytes()
    missing = invoke("tools", "link", "chai1-0.6.1", "--project", project, "--directory", assets)
    assert missing.exit_code != 0 and "--asset image=PATH" in missing.output
    (assets / "chai1.sif").write_text("not a container")
    invalid = invoke("tools", "link", "chai1-0.6.1", "--project", project, "--directory", assets)
    assert invalid.exit_code != 0 and "SIF" in invalid.output
    assert project.read_bytes() == original


def test_previous_project_links_assets_without_reusing_its_scratch(project, tmp_path):
    assets = tmp_path / "previous"
    assets.mkdir()
    image = assets / "chai1.sif"
    image.write_bytes(SIF)
    prior = yaml.safe_load(project.read_text())
    prior["project_dir"] = str(assets)
    prior["tools"] = {"chai1": {"runtime": {"container": str(image), "scratch": "/old/project/scratch"}}}
    (assets / "bindocracy.yaml").write_text(yaml.safe_dump(prior))
    response = invoke("tools", "link", "chai1-0.6.1", "--project", project, "--directory", assets)
    assert response.exit_code == 0, response.output
    runtime = yaml.safe_load(project.read_text())["tools"]["chai1"]["runtime"]
    assert runtime["container"] == str(image)
    assert runtime["scratch"] == str(project.parent / ".bindocracy/scratch/chai1")


def test_previous_project_never_supplies_foreign_work_root(project, tmp_path, recipe_data):
    from bindocracy.provisioning.discovery import discover_assets

    previous = tmp_path / "previous"
    previous.mkdir()
    image = previous / "af3.sif"
    image.write_bytes(SIF)
    prior = yaml.safe_load(project.read_text())
    prior["project_dir"] = str(previous)
    prior["tools"] = {"af3": {"runtime": {
        "container": str(image), "work_root": "/old/project/work",
    }}}
    (previous / "bindocracy.yaml").write_text(yaml.safe_dump(prior))
    recipe_data.update(
        tool="af3",
        assets=[{"id": "image", "type": "local", "kind": "sif", "locations": ["af3.sif"]}],
    )
    assets, settings = discover_assets(Recipe.model_validate(recipe_data), previous, {})
    assert assets == {"image": image}
    assert "runtime.work_root" not in settings


def test_recipe_discovery_locations_cannot_traverse(recipe_data):
    recipe_data["assets"] = [{"id": "image", "type": "local", "kind": "sif", "locations": ["../outside.sif"]}]
    with pytest.raises(ValueError, match="without traversal"):
        Recipe.model_validate(recipe_data)


@pytest.fixture
def bundled_recipe(tmp_path, recipe_data, monkeypatch):
    from bindocracy import paths

    package = tmp_path / "package"
    checkout = tmp_path / "checkout"
    driver = checkout / "drivers/freebindcraft/run_freebindcraft.py"
    driver.parent.mkdir(parents=True)
    driver.write_text("# fixture companion\n")
    profile = package / "tools/freebindcraft/defaults/advanced.json"
    profile.parent.mkdir(parents=True)
    profile.write_text("{}")
    monkeypatch.setattr(paths, "PACKAGE_ROOT", package)
    monkeypatch.setattr(paths, "HARNESS_ROOT", checkout)
    recipe_data.update(
        tool="freebindcraft",
        assets=[
            {"id": "image", "type": "local", "kind": "sif", "locations": ["freebindcraft.sif"]},
            {"id": "driver", "type": "local", "kind": "file",
             "locations": ["overlays/driver.py"],
             "bundled": "drivers/freebindcraft/run_freebindcraft.py"},
            {"id": "advanced", "type": "local", "kind": "file",
             "bundled": "tools/freebindcraft/defaults/advanced.json"},
        ],
        bindings={"runtime.container": "image", "driver.script": "driver", "advanced.template": "advanced"},
    )
    return Recipe.model_validate(recipe_data), driver, profile


@pytest.mark.parametrize("link", [False, True])
def test_direct_provision_supplies_bundled_companions(project, tmp_path, bundled_recipe, link):
    recipe, driver, profile = bundled_recipe
    image = tmp_path / "selected.sif"
    image.write_bytes(SIF)
    result = install.provision(recipe, project_path=project, local_assets={"image": image},
                               text_settings={}, link_only=link)
    assert result["assets"] == {"image": str(image), "driver": str(driver), "advanced": str(profile)}
    receipt = json.loads(Path(result["receipt"]).read_text())
    assert receipt["sha256"]["driver"] == hashlib.sha256(driver.read_bytes()).hexdigest()
    runtime = yaml.safe_load(project.read_text())["tools"]["freebindcraft"]
    assert runtime["advanced"]["template"] == str(profile)


def test_link_companion_content_change_gets_new_receipt_identity(project, tmp_path, bundled_recipe):
    recipe, driver, _ = bundled_recipe
    image = tmp_path / "selected.sif"
    image.write_bytes(SIF)
    kwargs = {"project_path": project, "local_assets": {"image": image},
              "text_settings": {}, "link_only": True}
    first = install.provision(recipe, **kwargs)
    driver.write_text("# changed fixture companion\n")
    second = install.provision(recipe, **kwargs)
    assert first["receipt"] != second["receipt"]
    assert not second["reused"]
    assert json.loads(Path(first["receipt"]).read_text())["sha256"]["driver"] != hashlib.sha256(driver.read_bytes()).hexdigest()


def test_explicit_and_registered_custom_companions_survive_defaults(project, tmp_path, bundled_recipe):
    recipe, driver, _ = bundled_recipe
    image = tmp_path / "selected.sif"
    image.write_bytes(SIF)
    custom = tmp_path / "custom.py"
    custom.write_text("# custom fixture\n")
    driver.unlink()  # An explicit override does not depend on the packaged file.
    first = install.provision(recipe, project_path=project, local_assets={"image": image, "driver": custom},
                              text_settings={}, link_only=True)
    second = install.provision(recipe, project_path=project, local_assets={"image": image},
                               text_settings={}, link_only=True)
    assert first["assets"]["driver"] == second["assets"]["driver"] == str(custom)
    assert second["reused"]


@pytest.mark.parametrize("direct", [False, True])
def test_discovery_supplies_package_defaults_without_companion_prompts(tmp_path, bundled_recipe, direct):
    from bindocracy.provisioning.discovery import discover_assets

    recipe, driver, profile = bundled_recipe
    directory = tmp_path / "selected"
    directory.mkdir()
    image = directory / ("arbitrary-name.sif" if direct else "freebindcraft.sif")
    image.write_bytes(SIF)

    def unexpected_prompt(*args):
        pytest.fail("Bundled companions must not prompt for external paths")

    assets, _ = discover_assets(recipe, image if direct else directory, {}, choose=unexpected_prompt)
    assert assets == {"image": image, "driver": driver, "advanced": profile}


@pytest.mark.parametrize("direct", [False, True])
def test_tools_link_accepts_exact_image_and_bundled_defaults(project, tmp_path, bundled_recipe, direct):
    recipe, driver, _ = bundled_recipe
    image = tmp_path / ("custom-selected.sif" if direct else "freebindcraft.sif")
    image.write_bytes(SIF)
    document = tmp_path / "recipe.yaml"
    document.write_text(yaml.safe_dump(recipe.model_dump(mode="json")))
    response = invoke("tools", "link", document, "--project", project, "--directory", image if direct else tmp_path)
    assert response.exit_code == 0, response.output
    assert yaml.safe_load(project.read_text())["tools"]["freebindcraft"]["driver"]["script"] == str(driver)


@pytest.mark.parametrize("selected", ["images", "other"])
def test_only_literal_images_directory_looks_in_parent_for_companions(tmp_path, bundled_recipe, selected):
    from bindocracy.provisioning.discovery import discover_assets

    recipe, driver, _ = bundled_recipe
    repository = tmp_path / "repository"
    root = repository / selected
    root.mkdir(parents=True)
    image = root / "freebindcraft.sif"
    image.write_bytes(SIF)
    custom = repository / "overlays/driver.py"
    custom.parent.mkdir()
    custom.write_text("# local override\n")
    assets, _ = discover_assets(recipe, image, {})
    assert assets["driver"] == (custom if selected == "images" else driver)


def test_companion_local_locations_do_not_guess_between_two_roots(tmp_path, bundled_recipe):
    from bindocracy.provisioning.discovery import AssetDiscoveryError, discover_assets

    recipe, _, _ = bundled_recipe
    root = tmp_path / "images"
    root.mkdir()
    image = root / "freebindcraft.sif"
    image.write_bytes(SIF)
    for base in (root, root.parent):
        custom = base / "overlays/driver.py"
        custom.parent.mkdir()
        custom.write_text("# local override\n")
    with pytest.raises(AssetDiscoveryError, match="ambiguous paths"):
        discover_assets(recipe, root, {})


def test_direct_image_validates_header_and_requires_single_image(tmp_path, bundled_recipe):
    from bindocracy.provisioning.discovery import discover_assets

    recipe, _, _ = bundled_recipe
    image = tmp_path / "selected.sif"
    image.write_text("not a container")
    with pytest.raises(ValueError, match="SIF"):
        discover_assets(recipe, image, {})
    image.write_bytes(SIF)
    duplicate = recipe.assets[0].model_copy(update={"id": "other_image"})
    multiple = recipe.model_copy(update={"assets": [*recipe.assets, duplicate]})
    with pytest.raises(ValueError, match="exactly one image"):
        discover_assets(multiple, image, {})
    with pytest.raises(ValueError, match="Conflicting image"):
        discover_assets(recipe, image, {"image": tmp_path / "other.sif"})


def test_arbitrary_directory_image_is_not_implicitly_identified(tmp_path, bundled_recipe):
    from bindocracy.provisioning.discovery import AssetDiscoveryError, discover_assets

    recipe, _, _ = bundled_recipe
    (tmp_path / "different-tool.sif").write_bytes(SIF)
    with pytest.raises(AssetDiscoveryError, match="unrecognized image"):
        discover_assets(recipe, tmp_path, {})


@pytest.mark.parametrize("relative", ["", "/absolute", "../escape", "a/../b", "a//b", "./a",
                                      "a\\b", "C:asset", "a\0b"])
def test_malformed_bundled_paths_are_rejected(recipe_data, relative):
    from bindocracy.paths import bundled_asset

    recipe_data["assets"] = [{"id": "image", "type": "local", "kind": "sif", "bundled": relative}]
    with pytest.raises(ValueError, match="without traversal"):
        Recipe.model_validate(recipe_data)
    with pytest.raises(ValueError, match="without traversal"):
        bundled_asset(relative)


def test_bundled_resources_resolve_inside_installed_package(tmp_path, monkeypatch):
    from bindocracy import paths

    package = tmp_path / "installed-package"
    driver = package / "drivers/freebindcraft/run_freebindcraft.py"
    driver.parent.mkdir(parents=True)
    driver.write_text("# installed driver\n")
    profile = package / "tools/freebindcraft/defaults/advanced.json"
    profile.parent.mkdir(parents=True)
    profile.write_text("{}")
    monkeypatch.setattr(paths, "HARNESS_ROOT", package)
    monkeypatch.setattr(paths, "PACKAGE_ROOT", package)
    assert paths.bundled_asset("drivers/freebindcraft/run_freebindcraft.py") == driver
    assert paths.bundled_asset("tools/freebindcraft/defaults/advanced.json") == profile


def test_bundled_resource_rejects_missing_and_escaping_symlink(tmp_path, bundled_recipe):
    from bindocracy.paths import bundled_asset

    _, driver, _ = bundled_recipe
    driver.unlink()
    with pytest.raises(ValueError, match="missing from"):
        bundled_asset("drivers/freebindcraft/run_freebindcraft.py")
    outside = tmp_path / "outside.py"
    outside.write_text("# outside package\n")
    driver.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes its package"):
        bundled_asset("drivers/freebindcraft/run_freebindcraft.py")


def test_bundled_directory_wrong_kind_does_not_fall_back(tmp_path, bundled_recipe):
    from bindocracy.provisioning.discovery import AssetDiscoveryError, discover_assets

    recipe, _, _ = bundled_recipe
    image = tmp_path / "freebindcraft.sif"
    image.write_bytes(SIF)
    (tmp_path / "overlays/driver.py").mkdir(parents=True)
    with pytest.raises(AssetDiscoveryError, match="expected a readable file"):
        discover_assets(recipe, image, {})


def test_missing_external_weights_remain_required_with_bundled_drivers(project, tmp_path):
    from bindocracy.provisioning.cli import _recipe
    from bindocracy.provisioning.discovery import AssetDiscoveryError, discover_assets

    image = tmp_path / "mosaic.sif"
    image.write_bytes(SIF)
    recipe = _recipe("mosaic-local")
    with pytest.raises(AssetDiscoveryError) as caught:
        discover_assets(recipe, image, {})
    assert set(caught.value.issues) == {"weights"}
    assert {"image", "driver", "wrapper"} <= caught.value.assets.keys()
    before = project.read_bytes()
    with pytest.raises(ValueError, match="weights"):
        install.provision(recipe, project_path=project, local_assets={"image": image},
                          text_settings={}, link_only=True)
    assert project.read_bytes() == before
