"""Repeatable human setup and its explicit, noninteractive equivalent."""
from __future__ import annotations

import subprocess
from http.client import HTTPException
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from bindocracy.onboarding.project import load_project
from bindocracy.onboarding.templates import lookup, runtime_fields

from .catalog import catalog_report, render_catalog, render_tool_details
from .discovery import discover_assets, resolve_bundled_assets
from .layout import installation_root, managed_content
from .schema import DirectoryBinding, Recipe
from .service import install_recipe


class _DownloadRequested(Exception):
    """An explicit request to select acquisition instead of linking missing assets."""

    def __init__(self, assets: dict[str, Path] | None = None):
        self.assets = assets or {}
        super().__init__()


def _prompt(label: str, *, default: str | None = None) -> str:
    value = typer.prompt(label, default=default).strip()
    if value.lower() in {"cancel", "quit"}:
        raise typer.Abort()
    return value


def _choose_asset(asset, candidates: list[Path], root: Path) -> Path:
    if candidates:
        typer.echo(f"{asset.id}: multiple installations found; select the intended path:\n"
                   + "\n".join(f"  {path}" for path in candidates))
    else:
        typer.echo(f"{asset.id}: no recognized {asset.kind} in {root}. "
                   "Enter an existing path, or 'download' to select a supported acquisition recipe.")
    value = _prompt(f"Existing {asset.id} ({asset.kind}; cancel to stop)")
    if value.lower() == "download":
        raise _DownloadRequested()
    return Path(value).expanduser().absolute()


def _selection(answer: str, rows: list[dict]) -> list[str]:
    selected = []
    ids = {row["id"] for row in rows}
    for item in answer.split(","):
        value = item.strip()
        if value.isdigit() and 1 <= int(value) <= len(rows):
            value = rows[int(value) - 1]["id"]
        if value not in ids:
            raise ValueError(f"Unknown selection: {item}; choose a listed ID or number")
        if value not in selected:
            selected.append(value)
    return selected


def _prepare_inputs(recipe: Recipe, project_path: Path, *, link: bool, directory: Path | None,
                    assets: dict[str, Path], settings: dict[str, str], interactive: bool):
    project, _ = load_project(project_path, validate_installation=False)
    inherited = {}
    selected = dict(assets)

    def choose(asset, candidates, root):
        try:
            selected[asset.id] = _choose_asset(asset, candidates, root)
        except _DownloadRequested as error:
            raise _DownloadRequested(selected) from error
        return selected[asset.id]

    if link:
        assets, inherited = discover_assets(recipe, directory or project.images_dir, assets,
                                             choose=choose if interactive else None,
                                             registered=project.tools.get(recipe.tool, {}))
    elif interactive:
        assets = dict(assets)
        local = [asset for asset in recipe.assets if asset.type == "local"]
        if local:
            # Discover only user-supplied inputs, never prompt for assets that the
            # chosen recipe acquires. Do not infer model provenance from an image.
            local_ids = {asset.id for asset in local}
            local_recipe = recipe.model_copy(update={
                "assets": local,
                "bindings": {key: value for key, value in recipe.bindings.items()
                             if isinstance(value, str) and value in local_ids},
            })
            assets, _ = discover_assets(local_recipe, directory or project.images_dir, assets,
                                        choose=choose, registered=project.tools.get(recipe.tool, {}))
    assets = resolve_bundled_assets(recipe, assets, directory or project.images_dir,
                                    project.tools.get(recipe.tool, {}))
    values = {**inherited, **settings}
    if interactive:
        existing = project.tools.get(recipe.tool, {})
        for field in runtime_fields(recipe.tool):
            if (field.kind == "text" and field.required and field.path != "runtime.scratch"
                    and field.path not in values and field.path not in recipe.settings
                    and lookup(existing, field.path) in (None, "")):
                values[field.path] = _prompt(f"{recipe.tool}: {field.path} (cancel to stop)")
    return assets, values


def _choose_recipe(report: dict, tool: str, *, link: bool, download: bool = False) -> Recipe:
    from .cli import _recipe

    rows = [row for row in report["recipes"] if row["tool"] == tool
            and (link or not row["link_only"])
            and (not download or "download" in row["install_methods"])]
    if not rows:
        raise ValueError(f"No supported {'download' if download else 'acquisition'} recipe for {tool}.")
    local = [row for row in rows if row["link_only"]]
    if link and len(local) == 1:
        typer.echo(f"Using local link recipe: {local[0]['id']}")
        return _recipe(local[0]["id"])
    table = Table(title="Choose a reviewed recipe", box=None)
    table.add_column("#")
    table.add_column("Recipe")
    table.add_column("Methods")
    table.add_column("Description")
    for number, row in enumerate(rows, 1):
        table.add_row(str(number), row["id"], ", ".join(row["install_methods"]), row["description"])
    Console(markup=False, highlight=False).print(table)
    choices = _selection(_prompt("Recipe ID or number (cancel to stop)"), rows)
    if len(choices) != 1:
        raise ValueError("Choose exactly one recipe for this tool")
    return _recipe(choices[0])


def _summary(recipe: Recipe, project_path: Path, *, link: bool, root: Path | None,
             assets: dict[str, Path], settings: dict[str, str], builder: str,
             fakeroot: bool, build_cpus: int, build_memory_gb: int, build_walltime: str) -> None:
    from .install import _linked_directory

    project, _ = load_project(project_path, validate_installation=False)
    console = Console(markup=False, highlight=False)
    console.print("Registration summary", style="bold cyan")
    console.print(f"Project: {project_path}\nTool: {recipe.tool}\nRecipe: {recipe.id} ({recipe.version})",
                  soft_wrap=True)
    console.print(f"Action: {'link existing assets (no copying or download)' if link else 'install and register'}")
    content = managed_content(recipe, installation_root(project, root))
    paths = {key: value.expanduser().resolve() for key, value in assets.items()}
    if not link:
        console.print(f"Installation destination: {content}", soft_wrap=True)
    for asset in recipe.assets:
        path = paths.get(asset.id)
        if path is None:
            path = content / asset.path
        origin = "existing" if asset.id in paths else asset.type
        if getattr(asset, "bundled", None):
            from bindocracy.paths import bundled_asset

            try:
                packaged = bundled_asset(asset.bundled)
            except ValueError:
                packaged = None  # An explicit override need not use a package resource.
            if path == packaged:
                origin = "Bundled by Bindocracy"
        console.print(f"  {asset.id}: {path} ({origin})", soft_wrap=True)
        if asset.id not in paths and asset.type in {"download", "archive"}:
            console.print(f"    URL: {asset.url}\n    SHA-256: {asset.sha256}", soft_wrap=True)
        if not link and asset.type == "build":
            console.print(f"    Build: {asset.repository}@{asset.revision}; {asset.definition}", soft_wrap=True)
    values = {field.path: lookup(project.tools.get(recipe.tool, {}), field.path)
              for field in runtime_fields(recipe.tool)}
    for field, binding in recipe.bindings.items():
        if isinstance(binding, DirectoryBinding):
            values[field] = _linked_directory(recipe, binding, paths) if link else content / binding.directory
        else:
            asset = next(asset for asset in recipe.assets if asset.id == binding)
            values[field] = paths[binding] if binding in paths else content / asset.path
    values.update(recipe.settings)
    values.update(settings)
    if "runtime.scratch" in values and not values["runtime.scratch"]:
        values["runtime.scratch"] = project.project_dir / ".bindocracy" / "scratch" / recipe.tool
    for field, value in values.items():
        if value is not None:
            console.print(f"  {field}: {value}", soft_wrap=True)
    console.print(f"License: {recipe.license.name} — {recipe.license.url}", soft_wrap=True)
    if not link and any(asset.type == "build" for asset in recipe.assets):
        console.print(f"Build: {builder}; fakeroot={fakeroot}; CPU allocation {build_cpus} CPUs, "
                      f"{build_memory_gb} GiB, {build_walltime}", soft_wrap=True)
    console.print("Static registration only: image/model compatibility and GPU execution are NOT verified.",
                  soft_wrap=True)
    console.print("Existing conflicting project settings will not be overwritten.", soft_wrap=True)


def setup_tools(project_path: Path, *, links: list[str] | None = None,
                installs: list[str] | None = None, directory: Path | None = None,
                root: Path | None = None, assets: list[str] | None = None,
                settings: list[str] | None = None, interactive: bool = False,
                accept_license: bool = False, allow_build: bool = False,
                builder: str = "singularity", fakeroot: bool = False,
                build_cpus: int | None = None, build_memory_gb: int | None = None,
                build_walltime: str | None = None) -> list[dict]:
    from .cli import _pairs, _recipe
    from .resources import build_resources

    actions = [(value, True) for value in links or []] + [(value, False) for value in installs or []]
    if (assets or settings) and len(actions) != 1:
        raise ValueError("--asset/--set require exactly one --link or --install recipe; "
                         "run setup again for other tools")
    resolved = [(_recipe(value), link) for value, link in actions]
    tools = [recipe.tool for recipe, _ in resolved]
    if len(set(tools)) != len(tools):
        raise ValueError("Choose one installation per tool; conflicting recipe selections are not applied")
    supplied = {key: Path(value) for key, value in _pairs(assets).items()}
    supplied_settings = _pairs(settings)
    completed = []
    while True:
        try:
            if resolved:
                selections = [(recipe.tool, recipe, link) for recipe, link in resolved]
            elif interactive:
                report = catalog_report(project_path)
                typer.echo(render_catalog(report))
                answer = _prompt("Tool IDs or numbers (comma-separated), or done", default="done")
                if answer.lower() == "done":
                    break
                selections = [(tool, None, None) for tool in _selection(answer, report["tools"])]
            else:
                break
        except typer.Abort:
            typer.echo("Cancelled; no further tools registered.")
            break
        except ValueError as error:
            typer.echo(str(error), err=True)
            continue
        for tool, recipe, link in selections:
            try:
                selected_directory, selected_root = directory, root
                selected_assets = supplied
                if recipe is None:
                    typer.echo(render_tool_details(report, tool))
                    action = _prompt("Use existing assets or install? (existing/install/back)", default="existing").lower()
                    if action == "back":
                        continue
                    if action not in {"existing", "link", "install"}:
                        raise ValueError("Choose existing, install, or back")
                    link = action != "install"
                    recipe = _choose_recipe(report, tool, link=link)
                    project, _ = load_project(project_path, validate_installation=False)
                    if link:
                        selected_directory = Path(_prompt("Existing SIF, project, repository or assets directory",
                                                          default=str(directory or project.images_dir)))
                    else:
                        selected_root = Path(_prompt("Installation directory",
                                                     default=str(installation_root(project, root))))
                while True:
                    if not link and all(asset.type == "local" for asset in recipe.assets):
                        raise ValueError(f"{recipe.id} links existing assets only; choose link, or an installable recipe")
                    license_approved, build_approved, use_fakeroot = accept_license, allow_build, fakeroot
                    if interactive:
                        typer.echo(f"{'Link' if link else 'Install'} {recipe.id} ({recipe.version})\n{recipe.description}")
                        typer.echo(f"License: {recipe.license.name} — {recipe.license.url}")
                        if recipe.license.acceptance_required and not license_approved:
                            license_approved = typer.confirm("Have you reviewed and accepted the required license terms?", default=False)
                            if not license_approved:
                                typer.echo("Skipped; license not accepted.")
                                break
                        if not link and any(asset.type == "build" for asset in recipe.assets):
                            if not build_approved:
                                build_approved = typer.confirm("Allow the pinned source/container build to execute trusted code?", default=False)
                            if not build_approved:
                                typer.echo("Skipped; build not approved.")
                                break
                            if not use_fakeroot:
                                use_fakeroot = typer.confirm("Use the builder's unprivileged --fakeroot mode?", default=True)
                    try:
                        local, text = _prepare_inputs(recipe, project_path, link=link, directory=selected_directory,
                                                      assets=selected_assets, settings=supplied_settings, interactive=interactive)
                    except _DownloadRequested as request:
                        typer.echo("Select a supported download recipe explicitly. An existing image does not prove "
                                   "checkpoint compatibility; review the recipe's pinned model before approval.")
                        recipe = _choose_recipe(catalog_report(project_path), tool, link=False, download=True)
                        selected_assets = {asset.id: request.assets[asset.id] for asset in recipe.assets
                                           if asset.type == "local" and asset.id in request.assets}
                        link = False
                        project, _ = load_project(project_path, validate_installation=False)
                        selected_root = Path(_prompt("Installation directory",
                                                     default=str(installation_root(project, root))))
                        continue
                    resources = build_resources(recipe, cpus=build_cpus, memory_gb=build_memory_gb,
                                                walltime=build_walltime)
                    if interactive:
                        _summary(recipe, project_path, link=link, root=selected_root, assets=local, settings=text,
                                 builder=builder, fakeroot=use_fakeroot, build_cpus=resources.cpus,
                                 build_memory_gb=resources.memory_gb, build_walltime=resources.walltime)
                        if not link and any(asset.type == "build" for asset in recipe.assets):
                            typer.echo(resources.note)
                        approval = ("Approve registration of these existing assets?" if link
                                    else "Approve installation and registration?")
                        if not typer.confirm(approval, default=False):
                            typer.echo("Skipped; registration not approved.")
                            break
                    result = install_recipe(
                        recipe, project_path=project_path, local_assets=local, text_settings=text,
                        root=selected_root, link_only=link, accept_license=license_approved,
                        allow_build=build_approved, builder=builder, fakeroot=use_fakeroot,
                        build_cpus=build_cpus, build_memory_gb=build_memory_gb, build_walltime=build_walltime,
                    )
                    completed.append(result)
                    if interactive:
                        Console(markup=False).print(f"Registered {recipe.tool}: paths validated; GPU execution not tested.",
                                                    style="green")
                        typer.echo(f"Optional: bindocracy tools-test {recipe.tool} (preview; --approve submits).")
                    break
            except typer.Abort:
                typer.echo("Cancelled; no further tools registered.")
                return completed
            except (OSError, ValueError, HTTPException, subprocess.SubprocessError) as error:
                if not interactive:
                    raise
                typer.echo(f"Could not register {tool}: {error}", err=True)
        if actions:
            break
        resolved = []
    return completed
