"""Explicit recipe-based installation commands registered by assets."""
from __future__ import annotations

import json
import subprocess
from http.client import HTTPException
from importlib.resources import files
from pathlib import Path
from typing import Annotated

import typer
import yaml

from bindocracy.cli_output import emit, fail
from bindocracy.tools import registered_tools

from .discovery import discover_assets
from .install import provision
from .schema import Recipe, load_recipe

Project = Annotated[Path | None, typer.Option("--project", help="Existing project directory or bindocracy.yaml.")]
Assets = Annotated[list[str] | None, typer.Option("--asset", help="Repeat ID=PATH for each local asset; paths are relative to the current directory, never copied.")]
Settings = Annotated[list[str] | None, typer.Option("--set", help="Repeat RUNTIME.FIELD=TEXT for declared runtime text settings (for example runtime.scratch=/scratch).")]
Root = Annotated[Path | None, typer.Option("--root", envvar="BINDOCRACY_IMAGE_ROOT", help="Managed installation root (default: project images_dir/.bindocracy-installed).")]
Accept = Annotated[bool, typer.Option("--accept-license", help="Acknowledge the recipe's license terms; does not grant authorization or bypass restricted access.")]


def _recipes() -> dict[str, Recipe]:
    return {path.name.removesuffix(".yaml"): Recipe.model_validate(yaml.safe_load(path.read_text()))
            for path in files("bindocracy.provisioning").joinpath("recipes").iterdir()
            if path.name.endswith(".yaml")}


def _recipe(value: str) -> Recipe:
    path = Path(value).expanduser()
    if path.is_file():
        return load_recipe(path)
    recipes = _recipes()
    if value not in recipes:
        raise ValueError("Recipe must name a local YAML file or an ID from tools-catalog; URLs are not accepted")
    return recipes[value]


def _pairs(values: list[str] | None) -> dict[str, str]:
    result = {}
    for value in values or []:
        key, separator, text = value.partition("=")
        if not separator or not key or not text or key in result:
            raise ValueError("Expected unique, nonempty KEY=VALUE arguments")
        result[key] = text
    return result


def tools_catalog(
    recipe: Annotated[str | None, typer.Argument(help="Optional shipped recipe ID or local recipe YAML to inspect.")] = None,
    schema: Annotated[bool, typer.Option("--schema", help="Print the complete versioned recipe JSON Schema.")] = False,
) -> None:
    """List trusted recipe capabilities, not installed assets. No downloads or runtime probes."""
    try:
        if schema:
            value = Recipe.model_json_schema()
            emit(value, text=json.dumps(value, indent=2))
            return
        if recipe is not None:
            value = _recipe(recipe).model_dump(mode="json")
            emit(value, text=yaml.safe_dump(value, sort_keys=False))
            return
        recipes = _recipes()
        rows = [{"id": name, "tool": recipe.tool, "version": recipe.version,
                 "capabilities": sorted({asset.type for asset in recipe.assets}),
                 "link_only": all(asset.type == "local" for asset in recipe.assets),
                 "description": recipe.description, "license": recipe.license.model_dump(),
                 "runtime_qualified": False} for name, recipe in sorted(recipes.items())]
        note = ("Recipes link existing assets, download SHA-256-verified files, or build pinned sources. "
                "Builds need explicit approval and a supported build machine; pinned sources do not imply bit-reproducible images. "
                "A plugin/recipe is not an installed or runtime-qualified tool. "
                "Use tools-list and check-install for local state; tools-catalog RECIPE shows requirements.")
        emit({"registered_plugins": list(registered_tools()), "recipes": rows, "note": note},
             text="\n".join([note, *[f"{row['id']}: {row['tool']} ({', '.join(row['capabilities'])}); "
                                     f"license {row['license']['name']} — {row['license']['url']}" for row in rows]]))
    except (OSError, ValueError) as error:
        fail(error)


def _execute(recipe: str, project: Path | None, asset: list[str] | None, settings: list[str] | None,
             root: Path | None, accept_license: bool, *, link_only: bool = False,
             allow_build: bool = False, builder: str = "singularity", fakeroot: bool = False,
             local_build: bool = False, directory: Path | None = None) -> None:
    try:
        selected = _recipe(recipe)
        supplied = {key: Path(value) for key, value in _pairs(asset).items()}
        inherited = {}
        if link_only and (directory is not None or not supplied):
            if directory is None:
                from bindocracy.onboarding.project import load_project

                configured, _ = load_project(project, validate_installation=False)
                directory = configured.images_dir
            supplied, inherited = discover_assets(selected, directory, supplied)
        result = provision(selected, project_path=project,
                           local_assets=supplied,
                           text_settings={**inherited, **_pairs(settings)}, root=root, link_only=link_only,
                           accept_license=accept_license, allow_build=allow_build, builder=builder, fakeroot=fakeroot,
                           local_build=local_build)
        emit(result, text=f"Registered {result['tool']} in {result['project']} ({result['mode']}).\n"
                          f"License: {result['license']['name']} — {result['license']['url']}\n"
                          + result["qualification"])
    except (OSError, HTTPException, ValueError, subprocess.SubprocessError) as error:
        fail(error)


def tools_install(
    recipe: Annotated[str, typer.Argument(help="Reviewed local recipe YAML or shipped tools-catalog ID.")],
    project: Project = None, asset: Assets = None, settings: Settings = None, root: Root = None,
    accept_license: Accept = False,
    allow_build: Annotated[bool, typer.Option("--allow-build", help="Approve executing the pinned definition as trusted code; requires Slurm allocation or --local-build.")] = False,
    local_build: Annotated[bool, typer.Option("--local-build", help="Explicitly authorize this non-Slurm build machine, together with --allow-build. Permission is not isolation; this does not enable local campaign execution.")] = False,
    builder: Annotated[str, typer.Option("--builder", help="singularity (default) or apptainer.")] = "singularity",
    fakeroot: Annotated[bool, typer.Option("--fakeroot", help="Pass --fakeroot to the explicitly approved container build.")] = False,
) -> None:
    """Verify assets, then add missing project settings; never replace existing settings/assets.

    Prefer reviewed prebuilt images. Downloads require HTTPS and SHA-256. Builds
    require a full git commit, explicit approval and an allocated Slurm job (or
    explicit --local-build permission on a user-designated build machine).
    Neither approval nor the allocation check isolates trusted build code.
    Normal failure/interruption removes private staging. A hard kill may leave
    .stage-* directories: inspect/remove only those abandoned stages. An interrupted
    destination is refused, never repaired by overwriting; inspect/move it aside.
    Completed assets survive registration failures and may be reused by repeating.
    """
    _execute(recipe, project, asset, settings, root, accept_license,
             allow_build=allow_build, builder=builder, fakeroot=fakeroot, local_build=local_build)


def tools_link(
    recipe: Annotated[str, typer.Argument(help="Reviewed recipe YAML or shipped tools-catalog ID.")],
    project: Project = None, asset: Assets = None, settings: Settings = None,
    directory: Annotated[Path | None, typer.Option(help="Asset directory or previous project; defaults to images_dir when no --asset is supplied.")] = None,
    accept_license: Accept = False,
) -> None:
    """Link declared asset paths without copying, downloading or recursively searching.

    Use --directory for conventional layouts or a previous project's registered
    paths. Ambiguous/missing assets require an explicit --asset ID=PATH.
    Scratch defaults to a private project directory. Existing settings are
    preserved; conflicting replacements are refused. Static path checks do not
    verify an existing image's model provenance or runtime compatibility.
    """
    _execute(recipe, project, asset, settings, None, accept_license, link_only=True,
             directory=directory)
