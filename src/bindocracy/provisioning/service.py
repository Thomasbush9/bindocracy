"""One installation path for setup and explicit provisioning commands."""
from __future__ import annotations

import os
from pathlib import Path

from bindocracy.onboarding.project import load_project

from .discovery import discover_assets, resolve_bundled_assets
from .install import provision
from .resources import build_resources as resolve_build_resources
from .schema import Recipe


def install_recipe(recipe: Recipe, *, project_path: Path | None,
                   local_assets: dict[str, Path], text_settings: dict[str, str],
                   root: Path | None = None, directory: Path | None = None,
                   link_only: bool = False, accept_license: bool = False,
                   allow_build: bool = False, builder: str = "singularity",
                   fakeroot: bool = False, local_build: bool = False,
                   build_cpus: int | None = None, build_memory_gb: int | None = None,
                   build_walltime: str | None = None, replace: bool = False) -> dict:
    """Validate/resolve inputs once; approved source builds allocate CPU resources."""
    project, config = load_project(project_path, validate_installation=False)
    inherited = {}
    if link_only and (directory is not None or not local_assets):
        local_assets, inherited = discover_assets(
            recipe, directory or project.images_dir, local_assets,
            registered=project.tools.get(recipe.tool, {}))
    local_assets = resolve_bundled_assets(recipe, local_assets, project.images_dir,
                                          project.tools.get(recipe.tool, {}))
    settings = {**inherited, **text_settings}
    building = not link_only and any(asset.type == "build" for asset in recipe.assets)
    resources = resolve_build_resources(recipe, cpus=build_cpus, memory_gb=build_memory_gb,
                                        walltime=build_walltime)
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
            build_cpus=resources.cpus, build_memory_gb=resources.memory_gb, build_walltime=resources.walltime,
            replace=replace,
        )
    else:
        result = provision(
            recipe, project_path=config, local_assets=local_assets, text_settings=settings,
            root=root, link_only=link_only, accept_license=accept_license,
            allow_build=allow_build, builder=builder, fakeroot=fakeroot, local_build=local_build,
            replace=replace,
        )
    return result
