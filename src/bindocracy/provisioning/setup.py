"""Repeatable human setup and its explicit, noninteractive equivalent."""
from __future__ import annotations

from pathlib import Path

import typer

from bindocracy.cli_output import human_style
from bindocracy.onboarding.project import load_project
from bindocracy.onboarding.templates import lookup, runtime_fields

from .catalog import catalog_report, render_catalog
from .discovery import discover_assets
from .schema import Recipe
from .service import install_recipe


def _choose_asset(asset, candidates: list[Path], root: Path) -> Path:
    if candidates:
        typer.echo(f"{asset.id}: multiple installations found; select the intended path:\n"
                   + "\n".join(f"  {path}" for path in candidates))
    else:
        typer.echo(f"{asset.id}: no recognized {asset.kind} in {root}")
    return Path(typer.prompt(f"Existing {asset.id} ({asset.kind})")).expanduser().absolute()


def _selection(answer: str, rows: list[dict]) -> list[str]:
    selected = []
    for item in answer.split(","):
        value = item.strip()
        if value.isdigit() and 1 <= int(value) <= len(rows):
            value = rows[int(value) - 1]["id"]
        if value not in {row["id"] for row in rows}:
            raise ValueError(f"Unknown recipe selection: {item}; choose a listed ID or number")
        if value not in selected:
            selected.append(value)
    return selected


def _prepare_inputs(recipe: Recipe, project_path: Path, *, link: bool, directory: Path | None,
                    assets: dict[str, Path], settings: dict[str, str], interactive: bool):
    project, _ = load_project(project_path, validate_installation=False)
    inherited = {}
    if link:
        assets, inherited = discover_assets(recipe, directory or project.images_dir, assets,
                                             choose=_choose_asset if interactive else None)
    elif interactive:
        assets = dict(assets)
        for asset in recipe.assets:
            if asset.type == "local" and asset.id not in assets:
                assets[asset.id] = _choose_asset(asset, [], directory or project.images_dir)
    values = {**inherited, **settings}
    if interactive:
        existing = project.tools.get(recipe.tool, {})
        for field in runtime_fields(recipe.tool):
            if (field.kind == "text" and field.required and field.path != "runtime.scratch"
                    and field.path not in values and field.path not in recipe.settings
                    and lookup(existing, field.path) in (None, "")):
                values[field.path] = typer.prompt(f"{recipe.tool}: {field.path}")
    return assets, values


def setup_tools(project_path: Path, *, links: list[str] | None = None,
                installs: list[str] | None = None, directory: Path | None = None,
                root: Path | None = None, assets: list[str] | None = None,
                settings: list[str] | None = None, interactive: bool = False,
                accept_license: bool = False, allow_build: bool = False,
                builder: str = "singularity", fakeroot: bool = False,
                build_cpus: int = 8, build_memory_gb: int = 16,
                build_walltime: str = "02:00:00") -> list[dict]:
    from .cli import _pairs, _recipe

    actions = [(value, True) for value in links or []] + [(value, False) for value in installs or []]
    if (assets or settings) and len(actions) != 1:
        raise ValueError("--asset/--set require exactly one --link or --install recipe; "
                         "run setup again for other tools")
    # Validate all explicit selections before any installation; one runtime per
    # plugin is registered in a project, never silently choose the last recipe.
    resolved = [(_recipe(value), link) for value, link in actions]
    tools = [recipe.tool for recipe, _ in resolved]
    if len(set(tools)) != len(tools):
        raise ValueError("Choose one installation per tool; conflicting recipe selections are not applied")
    supplied = {key: Path(value) for key, value in _pairs(assets).items()}
    supplied_settings = _pairs(settings)
    completed = []
    while True:
        if not resolved:
            if not interactive:
                break
            report = catalog_report(project_path)
            typer.echo(render_catalog(report))
            action = typer.prompt("Tool action (link/install/done)", default="done").strip().lower()
            if action == "done":
                break
            if action not in {"link", "install"}:
                typer.echo("Choose link, install, or done.")
                continue
            try:
                choices = _selection(typer.prompt("Recipe IDs or numbers (comma-separated)"), report["recipes"])
                resolved = [(_recipe(value), action == "link") for value in choices]
                if len({recipe.tool for recipe, _ in resolved}) != len(resolved):
                    raise ValueError("Choose one recipe per tool")
            except ValueError as error:
                typer.echo(str(error), err=True)
                resolved = []
                continue
            project, _ = load_project(project_path, validate_installation=False)
            if action == "link":
                directory = Path(typer.prompt("Existing project, repository or assets directory",
                                              default=str(directory or project.images_dir)))
            else:
                root = Path(typer.prompt("Installation directory",
                                         default=str(root or project.images_dir / ".bindocracy-installed")))
        for recipe, link in resolved:
            if not link and all(asset.type == "local" for asset in recipe.assets):
                raise ValueError(f"{recipe.id} links existing assets only; choose link, or an installable recipe")
            license_approved = accept_license
            build_approved = allow_build
            use_fakeroot = fakeroot
            if interactive:
                typer.echo(human_style(f"{'Link' if link else 'Install'} {recipe.id} ({recipe.version})", bold=True))
                typer.echo(f"{recipe.description}\nLicense: {recipe.license.name} — {recipe.license.url}")
                if recipe.license.acceptance_required and not license_approved:
                    license_approved = typer.confirm("Have you reviewed and accepted the required license terms?", default=False)
                    if not license_approved:
                        typer.echo("Skipped; license not accepted.")
                        continue
                if not link and any(asset.type == "build" for asset in recipe.assets):
                    if not build_approved:
                        build_approved = typer.confirm("Allow the pinned source/container build to execute trusted code?", default=False)
                    if not build_approved:
                        typer.echo("Skipped; build not approved.")
                        continue
                    if not use_fakeroot:
                        use_fakeroot = typer.confirm("Use the builder's unprivileged --fakeroot mode?", default=True)
            local, text = _prepare_inputs(recipe, project_path, link=link, directory=directory,
                                          assets=supplied, settings=supplied_settings, interactive=interactive)
            result = install_recipe(
                recipe, project_path=project_path, local_assets=local, text_settings=text,
                root=root, link_only=link, accept_license=license_approved,
                allow_build=build_approved, builder=builder, fakeroot=use_fakeroot,
                build_cpus=build_cpus, build_memory_gb=build_memory_gb, build_walltime=build_walltime,
            )
            completed.append(result)
            if interactive:
                typer.echo(human_style(f"Registered {recipe.tool}: paths validated; GPU execution not tested.",
                                       fg=typer.colors.GREEN))
        if actions:  # Explicit selections do not open an additional wizard afterward.
            break
        resolved = []
    return completed
