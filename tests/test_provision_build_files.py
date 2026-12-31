"""Build-only package resources never overwrite fetched source or escape checkout."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from test_provisioning import REVISION, SIF, invoke
from test_provisioning import project as project  # noqa: PLC0414
from test_provisioning import recipe_data as recipe_data  # noqa: PLC0414

from bindocracy.provisioning import install
from bindocracy.provisioning.schema import Recipe


@pytest.fixture
def build_context(recipe_data, tmp_path, monkeypatch):
    resource = tmp_path / "helper.sh"
    resource.write_text("#!/bin/sh\nprintf 'real bundled helper'\n")
    resource.chmod(0o755)
    monkeypatch.setattr(install, "bundled_asset", lambda path: resource)
    recipe_data["assets"] = [{
        "id": "image", "type": "build", "path": "runtime.sif",
        "repository": "https://example.invalid/source.git", "revision": REVISION,
        "definition": "bindocracy-build/container.def",
        "definition_contents": "Bootstrap: scratch\n",
        "build_files": {"bindocracy-build/helper.sh": "provisioning/build_resources/helper.sh"},
    }]
    return recipe_data, resource


def run_install(data, project):
    return install.provision(Recipe.model_validate(data), project_path=project,
                             local_assets={}, text_settings={}, allow_build=True, local_build=True)


def test_stages_executable_resource_and_rejects_changed_build_context(build_context, project, monkeypatch):
    data, resource = build_context
    builds = []

    def run(args, *, cwd, env, capture=False):
        if args[0] == "singularity":
            helper = cwd / "bindocracy-build/helper.sh"
            assert helper.read_bytes() == resource.read_bytes()
            assert helper.stat().st_mode & 0o111 == 0o111
            builds.append(cwd)
            Path(args[-2]).write_bytes(SIF)
        return REVISION if capture else ""

    monkeypatch.setattr(install, "_run", run)
    result = run_install(data, project)
    receipt = json.loads(Path(result["receipt"]).read_text())
    assert receipt["build_files_sha256"]["image"]["bindocracy-build/helper.sh"] == hashlib.sha256(resource.read_bytes()).hexdigest()
    assert run_install(data, project)["reused"]
    assert len(builds) == 1
    original = project.read_bytes()
    resource.write_text("changed build context\n")
    with pytest.raises(ValueError, match="Installation identity conflicts"):
        run_install(data, project)
    assert len(builds) == 1 and project.read_bytes() == original


@pytest.mark.parametrize("collision", ["file", "symlink", "parent-symlink"])
def test_build_context_never_overwrites_checkout_or_follows_links(build_context, project, monkeypatch, tmp_path, collision):
    data, _ = build_context
    outside = tmp_path / "outside"
    outside.mkdir()
    protected = outside / "helper.sh"
    protected.write_text("keep this")
    builds = []

    def run(args, *, cwd, env, capture=False):
        if "checkout" in args:
            root = cwd / "bindocracy-build"
            if collision == "parent-symlink":
                root.symlink_to(outside, target_is_directory=True)
            else:
                root.mkdir()
                if collision == "symlink":
                    (root / "helper.sh").symlink_to(protected)
                else:
                    (root / "helper.sh").write_text("fetched source")
        if args[0] == "singularity":
            builds.append(args)
        return REVISION if capture else ""

    monkeypatch.setattr(install, "_run", run)
    original = project.read_bytes()
    with pytest.raises(ValueError, match="Bundled build file"):
        run_install(data, project)
    assert not builds and project.read_bytes() == original
    assert protected.read_text() == "keep this"


@pytest.mark.parametrize("destination,resource", [
    ("../escape", "resource"), ("/tmp/escape", "resource"),
    (".git/config", "resource"), ("nested/.git/hooks/run", "resource"),
    ("helper", "../outside"), ("helper", "/outside"),
])
def test_build_context_rejects_unsafe_recipe_paths(build_context, destination, resource):
    data, _ = build_context
    data["assets"][0]["build_files"] = {destination: resource}
    with pytest.raises(ValueError):
        Recipe.model_validate(data)


def test_public_install_supplies_bundled_driver_before_compute_snapshot(
        recipe_data, project, monkeypatch, tmp_path):
    from bindocracy.provisioning import compute

    recipe_data.update(
        tool="protein_hunter",
        assets=[
            {"id": "image", "type": "build", "path": "runtime.sif",
             "repository": "https://example.invalid/source.git", "revision": REVISION,
             "definition": "container.def"},
            {"id": "driver", "type": "local", "kind": "file", "locations": [],
             "bundled": "drivers/protein_hunter/run_boltz_design.py"},
        ],
        bindings={"runtime.container": "image", "driver.script": "driver"},
    )
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe_data))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)

    def scheduled(recipe, **kwargs):
        assert set(kwargs["local_assets"]) == {"driver"}
        for key in ("build_cpus", "build_memory_gb", "build_walltime"):
            kwargs.pop(key)
        return install.provision(recipe, allow_build=True, local_build=True, **kwargs)

    def build(asset, destination, **kwargs):
        destination.write_bytes(SIF)
        return hashlib.sha256(SIF).hexdigest()

    monkeypatch.setattr(compute, "install_on_compute", scheduled)
    monkeypatch.setattr(install, "build", build)
    result = invoke("tools", "install", recipe_path, "--project", project, "--allow-build")
    assert result.exit_code == 0, result.output
    installed = yaml.safe_load(project.read_text())["tools"]["protein_hunter"]
    assert Path(installed["driver"]["script"]).name == "run_boltz_design.py"
    assert Path(installed["runtime"]["container"]).read_bytes() == SIF
