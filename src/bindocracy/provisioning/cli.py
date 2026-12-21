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

from .catalog import catalog_report, render_catalog, render_tool_details
from .schema import Recipe, load_recipe
from .service import install_recipe

Project = Annotated[Path | None, typer.Option("--project", help="Existing project directory or bindocracy.yaml.")]
Assets = Annotated[list[str] | None, typer.Option("--asset", help="Repeat ID=PATH for each local asset; paths are relative to the current directory, never copied.")]
Settings = Annotated[list[str] | None, typer.Option("--set", help="Repeat RUNTIME.FIELD=TEXT for declared runtime text settings (for example runtime.scratch=/scratch).")]
Root = Annotated[Path | None, typer.Option("--root", envvar="BINDOCRACY_IMAGE_ROOT", help="Installation library root (default: project images_dir/tools); link records reference external assets without changing them.")]
Replace = Annotated[bool, typer.Option("--replace-registration", help="Replace this tool's installation settings only; preserve scientific defaults, other tools and all existing assets.")]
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
    project: Project = None,
    definition: Annotated[bool, typer.Option("--definition", help="Show the exact recipe YAML for review, including pinned build definitions.")] = False,
) -> None:
    """Browse categorized recipes, requirements and registered tool health."""
    try:
        if schema:
            value = Recipe.model_json_schema()
            emit(value, text=json.dumps(value, indent=2))
            return
        if definition and recipe is None:
            raise ValueError("--definition requires a recipe ID or YAML path")
        if recipe is not None:
            selected = _recipe(recipe)
            value = selected.model_dump(mode="json")
            if definition:
                emit(value, text=yaml.safe_dump(value, sort_keys=False))
            else:
                report = catalog_report(project)
                rows = [row for row in report["recipes"] if row["id"] == selected.id]
                if rows:
                    report["recipes"] = rows
                    report["tools"] = [row for row in report["tools"] if row["id"] == selected.tool]
                    text = render_tool_details(report, selected.tool)
                else:
                    text = f"{selected.id} ({selected.version}) — {selected.tool}\n{selected.description}"
                builds = [asset for asset in selected.assets if asset.type == "build"]
                text += "".join(f"\nBuild source: {asset.repository}@{asset.revision}\nDefinition: {asset.definition}"
                                for asset in builds)
                text += f"\nExact acquisition recipe: bindocracy tools-catalog {recipe} --definition"
                emit(value, text=text)
            return
        report = catalog_report(project)
        emit(report, text=render_catalog(report))
    except (OSError, ValueError) as error:
        fail(error)


def _execute(recipe: str, project: Path | None, asset: list[str] | None, settings: list[str] | None,
             root: Path | None, accept_license: bool, *, link_only: bool = False,
             allow_build: bool = False, builder: str = "singularity", fakeroot: bool = False,
             local_build: bool = False, directory: Path | None = None,
             build_cpus: int | None = None, build_memory_gb: int | None = None,
             build_walltime: str | None = None, replace: bool = False) -> None:
    try:
        selected = _recipe(recipe)
        supplied = {key: Path(value) for key, value in _pairs(asset).items()}
        result = install_recipe(selected, project_path=project, local_assets=supplied,
                                text_settings=_pairs(settings), root=root, link_only=link_only,
                                directory=directory, accept_license=accept_license, allow_build=allow_build,
                                builder=builder, fakeroot=fakeroot, local_build=local_build,
                                build_cpus=build_cpus, build_memory_gb=build_memory_gb,
                                build_walltime=build_walltime, replace=replace)
        emit(result, text=f"Registered {result['tool']} in {result['project']} ({result['mode']}).\n"
                          f"License: {result['license']['name']} — {result['license']['url']}\n"
                          + result["qualification"]
                          + f"\nOptional GPU-runtime test: bindocracy tools-test {result['tool']} "
                            "(preview only; --approve submits). Model inference remains untested.")
    except (OSError, HTTPException, ValueError, subprocess.SubprocessError) as error:
        fail(error)


def tools_install(
    recipe: Annotated[str, typer.Argument(help="Reviewed local recipe YAML or shipped tools-catalog ID.")],
    project: Project = None, asset: Assets = None, settings: Settings = None, root: Root = None,
    accept_license: Accept = False,
    replace_registration: Replace = False,
    allow_build: Annotated[bool, typer.Option("--allow-build", help="Approve trusted source build; Bindocracy requests a CPU Slurm allocation when needed.")] = False,
    local_build: Annotated[bool, typer.Option("--local-build", help="Explicitly authorize this non-Slurm build machine, together with --allow-build. Permission is not isolation; this does not enable local campaign execution.")] = False,
    builder: Annotated[str, typer.Option("--builder", help="singularity (default) or apptainer.")] = "singularity",
    fakeroot: Annotated[bool, typer.Option("--fakeroot", help="Pass --fakeroot to the explicitly approved container build.")] = False,
    build_cpus: Annotated[int | None, typer.Option(min=1, help="Build CPUs; default: recipe recommendation.")] = None,
    build_memory_gb: Annotated[int | None, typer.Option(min=1, help="Build RAM in GiB; default: recipe recommendation.")] = None,
    build_walltime: Annotated[str | None, typer.Option(help="Build time limit; default: recipe recommendation.")] = None,
) -> None:
    """Verify assets, then register; replacing tool settings requires explicit approval.

    Prefer reviewed prebuilt images. Downloads require HTTPS and SHA-256. Builds
    require a full git commit and explicit approval. Outside an existing Slurm
    allocation, Bindocracy requests a CPU allocation using the project's CPU
    controller account/partition. --local-build explicitly selects this machine.
    Neither approval nor the allocation check isolates trusted build code.
    Normal failure/interruption removes private staging. A hard kill may leave
    .stage-* directories: inspect/remove only those abandoned stages. An interrupted
    destination is refused, never repaired by overwriting; inspect/move it aside.
    Completed assets survive registration failures and may be reused by repeating.
    """
    _execute(recipe, project, asset, settings, root, accept_license,
             allow_build=allow_build, builder=builder, fakeroot=fakeroot, local_build=local_build,
             build_cpus=build_cpus, build_memory_gb=build_memory_gb, build_walltime=build_walltime,
             replace=replace_registration)


def tools_link(
    recipe: Annotated[str, typer.Argument(help="Reviewed recipe YAML or shipped tools-catalog ID.")],
    project: Project = None, asset: Assets = None, settings: Settings = None, root: Root = None,
    directory: Annotated[Path | None, typer.Option(help="Exact SIF file, installation library, tool/version directory, asset directory or previous project; defaults to images_dir when no --asset is supplied. Bundled companions are supplied automatically.")] = None,
    accept_license: Accept = False,
    replace_registration: Replace = False,
) -> None:
    """Link declared asset paths without copying, downloading or recursively searching.

    Use --directory for an exact SIF, conventional layouts or a previous project's
    registered paths. Ambiguous/missing external assets require --asset ID=PATH.
    Bindocracy supplies bundled companions unless an existing override is selected.
    Scratch defaults to a private project directory. Existing settings are
    preserved unless --replace-registration is supplied. Static path checks do not
    verify an existing image's model provenance or runtime compatibility.
    """
    _execute(recipe, project, asset, settings, root, accept_license, link_only=True,
             directory=directory, replace=replace_registration)
