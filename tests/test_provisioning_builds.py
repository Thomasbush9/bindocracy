"""Build-definition boundaries only; no network, container execution or scheduler."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from bindocracy.provisioning import install
from bindocracy.provisioning.schema import BuildAsset, Recipe

REVISION = "a" * 40
SIF = bytes(32) + b"SIF_MAGIC\0" + b"fixture-only"
DEFINITION = "Bootstrap: scratch\n\n%post\n    printf 'public runtime\\n'\n"


def asset(**changes):
    return BuildAsset.model_validate({
        "id": "image", "type": "build", "path": "model.sif",
        "repository": "https://example.invalid/source.git", "revision": REVISION,
        "definition": "generated/container.def", "definition_contents": DEFINITION,
        **changes,
    })


def runner(monkeypatch, prepare, inspect):
    def run(args, *, cwd, env, capture=False):
        if "checkout" in args:
            prepare(cwd)
        if "rev-parse" in args:
            return REVISION
        if args[0] == "apptainer":
            inspect(args, cwd)
            Path(args[-2]).write_bytes(SIF)
        return ""

    monkeypatch.setattr(install, "_run", run)


def test_inline_definition_reaches_builder_only_in_private_checkout(tmp_path, monkeypatch):
    checkouts = []

    def prepare(cwd):
        (cwd / "upstream.def").write_text("upstream content\n")
        checkouts.append(cwd)

    def inspect(args, cwd):
        assert args[:3] == ["apptainer", "build", "--fakeroot"]
        definition = Path(args[-1])
        assert definition == cwd / "generated/container.def"
        assert definition.read_text() == DEFINITION
        assert (cwd / "upstream.def").read_text() == "upstream content\n"
        assert cwd.parent.parent == tmp_path

    runner(monkeypatch, prepare, inspect)
    destination = tmp_path / "image.sif"
    digest = install.build(asset(), destination, builder="apptainer", fakeroot=True)
    assert destination.read_bytes() == SIF
    assert digest == hashlib.sha256(SIF).hexdigest()
    assert len(checkouts) == 1 and not checkouts[0].exists()
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("occupied", ["file", "directory", "dangling", "inside-parent", "outside-parent"])
def test_inline_definition_rejects_collisions_and_symlink_parents(tmp_path, monkeypatch, occupied):
    outside = tmp_path / "outside"
    outside.mkdir()
    protected = outside / "protected"
    protected.write_text("user data")

    def prepare(cwd):
        parent = cwd / "generated"
        if occupied.endswith("parent"):
            target = outside if occupied == "outside-parent" else cwd / "real"
            target.mkdir(exist_ok=True)
            parent.symlink_to(target, target_is_directory=True)
        else:
            parent.mkdir()
            path = parent / "container.def"
            if occupied == "file":
                path.write_text("upstream definition")
            elif occupied == "directory":
                path.mkdir()
            else:
                path.symlink_to(parent / "missing")

    def inspect(args, cwd):
        pytest.fail("builder must not run for an unsafe inline definition")

    runner(monkeypatch, prepare, inspect)
    destination = tmp_path / "image.sif"
    with pytest.raises(ValueError, match="collides|symlinks|inside the pinned checkout"):
        install.build(asset(), destination, builder="apptainer", fakeroot=False)
    assert not destination.exists()
    assert protected.read_text() == "user data"
    assert not (outside / "container.def").exists()


@pytest.mark.parametrize("definition", ["../escape.def", "/tmp/escape.def", "a/../escape.def", "a//b.def", "a\\b.def"])
def test_inline_definition_path_validation(definition):
    with pytest.raises(ValueError, match="relative POSIX path"):
        asset(definition=definition)


def test_inline_definition_cannot_be_empty():
    with pytest.raises(ValueError):
        asset(definition_contents="")


@pytest.fixture
def build_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    config = project / "bindocracy.yaml"
    config.write_text(yaml.safe_dump({
        "schema_version": 1, "project_dir": str(project), "images_dir": str(tmp_path / "images"),
        "cluster": {"executor": "slurm", "account": "workers", "default_partition": "gpu"},
        "site": {"controller": {"account": "controllers", "partition": "cpu", "cpus": 1,
                                "memory_gb": 2, "walltime": "00:10:00", "gpus": 0},
                 "max_workers": 1, "max_total_gpus": 1},
        "resources": {"gpus": 1, "cpus": 4, "memory_gb": 32, "walltime": "00:30:00"},
        "tools": {},
    }))
    return config


def recipe(build_asset):
    return Recipe.model_validate({
        "schema_version": 1, "id": "boltzgen", "version": "build-fixture", "tool": "boltzgen",
        "description": "Build fixture",
        "license": {"name": "Fixture", "url": "https://example.invalid/terms", "acceptance_required": False},
        "assets": [build_asset], "bindings": {"runtime.container": "image"},
    })


def provision(build_recipe, project):
    return install.provision(build_recipe, project_path=project, local_assets={}, text_settings={},
                             allow_build=True, local_build=True, builder="apptainer")


def test_pre_inline_field_receipt_reuses_without_rebuilding(build_project, monkeypatch):
    build_recipe = recipe(asset(definition_contents=None))

    def prepare(cwd):
        definition = cwd / build_recipe.assets[0].definition
        definition.parent.mkdir()
        definition.write_text(DEFINITION)

    runner(monkeypatch, prepare, lambda args, cwd: None)
    first = provision(build_recipe, build_project)
    receipt_path = Path(first["assets"]["image"]).parent / "installation.json"
    receipt = json.loads(receipt_path.read_text())
    # Reconstruct the identity emitted before definition_contents existed,
    # independently of the new serializer's output.
    receipt["recipe"]["assets"][0].pop("definition_contents", None)
    identity = {key: receipt[key] for key in ("recipe", "local_assets", "text_settings", "builder", "fakeroot")}
    receipt["fingerprint"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    receipt_path.write_text(json.dumps(receipt))

    def unexpected(*args, **kwargs):
        pytest.fail("unchanged legacy installation must not rebuild")

    monkeypatch.setattr(install, "_run", unexpected)
    assert provision(build_recipe, build_project)["reused"]


def test_inline_contents_change_conflicts_with_existing_installation(build_project, monkeypatch):
    build_recipe = recipe(asset())
    runner(monkeypatch, lambda cwd: None, lambda args, cwd: None)
    first = provision(build_recipe, build_project)
    image = Path(first["assets"]["image"])
    build_recipe.assets[0].definition_contents = DEFINITION + "# revised trusted definition\n"
    with pytest.raises(ValueError, match="Installation identity conflicts"):
        provision(build_recipe, build_project)
    assert image.read_bytes() == SIF
