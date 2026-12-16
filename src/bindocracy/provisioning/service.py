"""One installation path for setup and explicit provisioning commands."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from bindocracy import __version__
from bindocracy.onboarding.project import load_project

from .discovery import discover_assets
from .install import provision
from .schema import Recipe


def install_recipe(recipe: Recipe, *, project_path: Path | None,
                   local_assets: dict[str, Path], text_settings: dict[str, str],
                   root: Path | None = None, directory: Path | None = None,
                   link_only: bool = False, accept_license: bool = False,
                   allow_build: bool = False, builder: str = "singularity",
                   fakeroot: bool = False, local_build: bool = False,
                   build_cpus: int = 8, build_memory_gb: int = 16,
                   build_walltime: str = "02:00:00") -> dict:
    """Validate/resolve inputs once; approved source builds allocate CPU resources."""
    project, config = load_project(project_path, validate_installation=False)
    inherited = {}
    if link_only and (directory is not None or not local_assets):
        local_assets, inherited = discover_assets(recipe, directory or project.images_dir, local_assets)
    settings = {**inherited, **text_settings}
    building = not link_only and any(asset.type == "build" for asset in recipe.assets)
    if recipe.license.acceptance_required and not accept_license:
        raise ValueError(f"License acceptance required: {recipe.license.name} ({recipe.license.url}); "
                         "review the terms and pass --accept-license. Acceptance does not grant access.")
    if building and not allow_build:
        raise ValueError("Recipe builds execute trusted code; review tools-catalog RECIPE, then pass --allow-build")
    if building and not local_build and not os.environ.get("SLURM_JOB_ID"):
        from .compute import install_on_compute

        result = install_on_compute(
            recipe, project_path=config, local_assets=local_assets, text_settings=settings,
            root=root, accept_license=accept_license, builder=builder, fakeroot=fakeroot,
            build_cpus=build_cpus, build_memory_gb=build_memory_gb, build_walltime=build_walltime,
        )
    else:
        result = provision(
            recipe, project_path=config, local_assets=local_assets, text_settings=settings,
            root=root, link_only=link_only, accept_license=accept_license,
            allow_build=allow_build, builder=builder, fakeroot=fakeroot, local_build=local_build,
        )
    result["adapter"] = {"kind": "bundled", "bindocracy_version": __version__}
    # A project-local registration receipt also covers linked installations. It is
    # provenance, not a substitute for validation or a claim of GPU qualification.
    receipts = project.project_dir / ".bindocracy" / "tool-installations"
    receipts.mkdir(parents=True, exist_ok=True)
    destination = receipts / f"{recipe.tool}.json"
    with tempfile.NamedTemporaryFile(mode="w", prefix=".registration-", dir=receipts, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump({"schema_version": 1, "recipe": recipe.model_dump(mode="json"),
                       "registration": result}, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return result
