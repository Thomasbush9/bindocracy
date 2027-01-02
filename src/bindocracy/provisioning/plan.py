"""Review a tool link/install before anything is written, downloaded or built.

``plan_tool`` is the single description of what a request would do. The CLI's
``--dry-run`` prints it, and the terminal manager renders it and then launches
``plan["command"]`` unchanged, so no interface re-derives the resolution rules.
Planning only reads: it resolves declared paths and checks file headers.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from bindocracy.onboarding import project as project_api
from bindocracy.onboarding.templates import lookup, runtime_fields

from .discovery import AssetDiscoveryError, discover_assets
from .install import _check_asset, _linked_directory, _merge_missing, _put
from .layout import installation_root, managed_content
from .resources import build_resources
from .schema import DirectoryBinding, Recipe
from .storage import estimate_storage

_ASSET_LABELS = {"image": "Container image", "weights": "Model weights", "model": "Model checkpoint",
                 "config": "Model configuration", "wrapper": "Execution wrapper"}
_SETTING_LABELS = {"runtime.checkpoint_revision": "Checkpoint revision", "runtime.scratch": "Scratch directory"}


@dataclass(frozen=True)
class ToolRequest:
    recipe: str                      # shipped recipe ID or local recipe YAML
    project: Path | None = None
    link: bool = True
    directory: Path | None = None    # link: SIF, asset folder or previous project
    assets: dict[str, Path] = field(default_factory=dict)
    settings: dict[str, str] = field(default_factory=dict)
    root: Path | None = None         # install destination library
    replace: bool = False
    builder: str = "singularity"
    fakeroot: bool = False
    local_build: bool = False
    build_cpus: int | None = None
    build_memory_gb: int | None = None
    build_walltime: str | None = None


def asset_label(asset_id: str) -> str:
    return _ASSET_LABELS.get(asset_id, asset_id.replace("_", " ").capitalize())


def setting_label(path: str) -> str:
    return _SETTING_LABELS.get(path, path.split(".")[-1].replace("_", " ").capitalize())


def _size(value: int | None) -> str:
    if value is None:
        return "unknown"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def _resolve(recipe: Recipe, config: Path, request: ToolRequest):
    assets = {key: Path(value).expanduser().absolute() for key, value in request.assets.items()}
    if request.link:
        from .setup import _prepare_inputs

        return _prepare_inputs(recipe, config, link=True, directory=request.directory, assets=assets,
                               settings=dict(request.settings), interactive=False)
    # Installation discovers only local prerequisites; it never substitutes a local
    # checkpoint for a pinned download or inherits provenance from a partial match.
    local = [asset for asset in recipe.assets if asset.type == "local"]
    local_ids = {asset.id for asset in local}
    supplied = {key: value for key, value in assets.items() if key in local_ids}
    if local_ids - supplied.keys():
        project, _ = project_api.load_project(config, validate_installation=False)
        prerequisites = recipe.model_copy(update={
            "assets": local,
            "bindings": {key: value for key, value in recipe.bindings.items()
                         if isinstance(value, str) and value in local_ids},
            "settings": {},
        })
        supplied, _ = discover_assets(prerequisites, request.directory or project.images_dir, supplied,
                                      registered=project.tools.get(recipe.tool, {}))
    return supplied, dict(request.settings)


def plan_tool(request: ToolRequest, recipe: Recipe | None = None) -> dict:
    """Resolve and check a request. ``ok`` is False while any field needs attention."""
    from .cli import _recipe

    recipe = recipe or _recipe(request.recipe)
    project, config = project_api.load_project(request.project, validate_installation=False)
    link = request.link
    building = not link and any(asset.type == "build" for asset in recipe.assets)
    issues: dict[str, str] = {}
    problems: list[str] = []
    assets: dict[str, Path] = {}
    settings: dict[str, str] = dict(request.settings)
    try:
        assets, settings = _resolve(recipe, config, request)
    except AssetDiscoveryError as error:
        assets = dict(error.assets)
        issues.update(error.issues)
    except (OSError, ValueError) as error:
        problems.append(str(error))
    for asset in recipe.assets:
        if asset.id in assets and asset.id not in issues:
            try:
                _check_asset(assets[asset.id], asset.kind)
            except (OSError, ValueError) as error:
                issues[asset.id] = str(error)
    fields = runtime_fields(recipe.tool)
    text_fields = [item for item in fields if item.kind == "text"]
    for item in text_fields:
        if (item.required and item.path != "runtime.scratch" and not settings.get(item.path)
                and not recipe.settings.get(item.path)
                and not lookup(project.tools.get(recipe.tool, {}), item.path)):
            issues[item.path] = "Required: the actual source value; it cannot be inferred from the image name."

    destination = installation_root(project, request.root)
    content = managed_content(recipe, destination)
    previous = project.tools.get(recipe.tool, {})
    changes = []
    conflict = False
    if not issues and not problems:
        # The same plugin checks used by registration, without writing or acquiring files.
        combined: dict = {}
        for target, binding in recipe.bindings.items():
            if isinstance(binding, DirectoryBinding):
                value = _linked_directory(recipe, binding, assets) if link else content / binding.directory
            else:
                declared = next(item for item in recipe.assets if item.id == binding)
                value = assets.get(binding) or content / declared.path
            _put(combined, target, str(value))
        for target, value in {**recipe.settings, **settings}.items():
            _put(combined, target, value)
        if (any(item.path == "runtime.scratch" for item in fields)
                and not lookup(combined, "runtime.scratch") and not lookup(previous, "runtime.scratch")):
            _put(combined, "runtime.scratch", str(project.project_dir / ".bindocracy/scratch" / recipe.tool))
        try:
            merged = _merge_missing(previous, combined, replace=request.replace)
        except ValueError:
            # Shown as a change that needs its own approval, never applied silently.
            merged, conflict = _merge_missing(previous, combined, replace=True), True
        combined = merged
        try:
            found = project_api.validate_tool_settings(recipe.tool, combined, validate_installation=link)
        except (OSError, ValueError) as error:
            found = [str(error)]
        for message in found:
            owner = next((item.path for item in text_fields if item.path in message), None)
            if owner:
                issues[owner] = message
            else:
                problems.append(message)
        if previous:
            for target in dict.fromkeys([*(item.path for item in fields), *recipe.bindings,
                                         *recipe.settings, *settings]):
                old, new = lookup(previous, target), lookup(combined, target)
                if old != new:
                    changes.append({"field": target, "old": None if old is None else str(old),
                                    "new": None if new is None else str(new)})
    resources = build_resources(recipe, cpus=request.build_cpus, memory_gb=request.build_memory_gb,
                                walltime=request.build_walltime)
    build = None
    if building:
        if request.builder not in {"singularity", "apptainer"}:
            problems.append("Builder must be singularity or apptainer.")
        where = "this machine" if request.local_build else "Slurm (not configured)"
        if not request.local_build:
            try:
                project.require_execution()
                where = f"Slurm {project.site.controller.account}/{project.site.controller.partition}"
            except ValueError as error:
                problems.append(str(error))
        build = {"where": where, "cpus": resources.cpus, "memory_gb": resources.memory_gb,
                 "walltime": resources.walltime, "builder": request.builder, "fakeroot": request.fakeroot,
                 "controller": (project.site.controller.model_dump(mode="json")
                                if project.site is not None and not request.local_build else None)}
    storage = None if link else estimate_storage(recipes=(recipe,), directory=destination)

    rows = []
    for asset in recipe.assets:
        acquired = not link and asset.type != "local"
        path = assets.get(asset.id)
        rows.append({
            "id": asset.id, "label": asset_label(asset.id), "kind": asset.kind,
            "action": ("build" if asset.type == "build" else "download") if acquired else "use",
            "path": str(content / asset.path) if acquired else (str(path) if path else None),
            "bundled": bool(getattr(asset, "bundled", None)),
            "source": (f"{asset.repository} @ {asset.revision[:12]}" if asset.type == "build"
                       else str(asset.url) if asset.type in ("download", "archive") else None),
            "issue": None if acquired else issues.get(asset.id) or (
                None if path else "Not found. Give its path."),
        })
    setting_rows = [{
        "path": item.path, "label": setting_label(item.path),
        "value": settings.get(item.path) or recipe.settings.get(item.path) or lookup(previous, item.path),
        "required": bool(item.required and item.path != "runtime.scratch"),
        "issue": issues.get(item.path),
    } for item in text_fields]
    approvals = []
    if recipe.license.acceptance_required:
        approvals.append({"id": "license", "flag": "--accept-license",
                          "text": f"License: {recipe.license.name} — {recipe.license.url}"})
    if building:
        approvals.append({"id": "build", "flag": "--allow-build",
                          "text": f"Run this source build on {build['where']} (executes upstream code)"})
    if conflict:
        approvals.append({"id": "replace", "flag": "--replace-registration",
                          "text": f"Replace the current {recipe.tool} registration (old files stay untouched)"})
    ok = not problems and all(row["issue"] is None for row in (*rows, *setting_rows))

    command = [sys.executable, "-m", "bindocracy.cli", "--json", "tools", "link" if link else "install",
               request.recipe, "--project", str(config)]
    for row in rows:
        if row["action"] == "use" and row["path"]:
            command += ["--asset", f"{row['id']}={row['path']}"]
    for key, value in settings.items():
        command += ["--set", f"{key}={value}"]
    if request.replace:
        command.append("--replace-registration")
    if request.root is not None and (not link or destination != installation_root(project)):
        command += ["--root", str(Path(request.root).expanduser())]
    if not link:
        command += ["--builder", request.builder, "--build-cpus", str(resources.cpus),
                    "--build-memory-gb", str(resources.memory_gb), "--build-walltime", resources.walltime]
        command += [flag for flag, on in (("--fakeroot", request.fakeroot), ("--local-build", request.local_build)) if on]
    return {
        "tool": recipe.tool, "recipe": request.recipe, "mode": "link" if link else "install",
        "project": str(config), "ok": ok, "problems": problems, "assets": rows, "settings": setting_rows,
        "registered": bool(previous), "replace": request.replace, "changes": changes,
        "destination": None if link else str(content), "build": build,
        "download": None if storage is None else {
            "bytes": storage["known_download_bytes"], "complete": storage["download_complete"],
            "free_bytes": storage["free_bytes"],
            "text": (_size(storage["known_download_bytes"]) if storage["download_complete"]
                     else f"≥ {_size(storage['known_download_bytes'])}" if storage["known_download_bytes"]
                     else "unknown"),
            "free_text": _size(storage["free_bytes"]),
        },
        "license": recipe.license.model_dump(mode="json"), "approvals": approvals,
        "recipe_definition": recipe.model_dump(mode="json"), "command": command,
    }


def plan_command(plan: dict, approved: set[str]) -> list[str]:
    """The exact CLI invocation for a reviewed plan; refuses missing approvals."""
    if not plan["ok"]:
        raise ValueError("This plan still needs attention; nothing started.")
    missing = [item["text"] for item in plan["approvals"] if item["id"] not in approved]
    if missing:
        raise ValueError("Approval required: " + "; ".join(missing))
    return [*plan["command"], *(item["flag"] for item in plan["approvals"])]


def recheck_plan(plan: dict) -> None:
    """Refuse to start when the reviewed recipe or build resources changed meanwhile."""
    from .cli import _recipe

    if _recipe(plan["recipe"]).model_dump(mode="json") != plan["recipe_definition"]:
        raise ValueError("Recipe changed since review. Review and queue it again.")
    controller = (plan["build"] or {}).get("controller")
    if controller is not None:
        project, _ = project_api.load_project(Path(plan["project"]), validate_installation=False)
        project.require_execution()
        if project.site.controller.model_dump(mode="json") != controller:
            raise ValueError("Build resources changed since review. Review and queue the tool again.")


def confirm_registration(plan: dict, result: dict) -> None:
    """A success envelope is not success until the tool is registered and valid."""
    project, _ = project_api.load_project(Path(plan["project"]), validate_installation=False)
    if result.get("tool") != plan["tool"] or plan["tool"] not in project.tools:
        raise ValueError("CLI result does not match a registered tool")
    found = project_api.validate_tool_settings(plan["tool"], project.tools[plan["tool"]])
    if found:
        raise ValueError("Registration validation failed: " + "; ".join(found))


def render_plan(plan: dict) -> str:
    """Plain-text review for ``--dry-run``."""
    lines = [f"{'Link' if plan['mode'] == 'link' else 'Install'} {plan['tool']} ({plan['recipe']}) — "
             + ("ready" if plan["ok"] else "needs attention")]
    for row in plan["assets"]:
        mark = "✗" if row["issue"] else "✓" if row["action"] == "use" else "↓"
        lines.append(f"  {mark} {row['label']:<20} {row['action']:<9} {row['issue'] or row['path']}")
    for row in plan["settings"]:
        if row["value"] or row["issue"]:
            lines.append(f"  {'✗' if row['issue'] else '✓'} {row['label']:<20} {'setting':<9} {row['issue'] or row['value']}")
    for change in plan["changes"]:
        lines.append(f"  change {change['field']}: {change['old']} → {change['new']}")
    if plan["download"]:
        lines.append(f"  into {plan['destination']} · download {plan['download']['text']} · "
                     f"{plan['download']['free_text']} free")
    if plan["build"]:
        build = plan["build"]
        lines.append(f"  build on {build['where']} · {build['cpus']} CPU · {build['memory_gb']} GiB · {build['walltime']}")
    lines += [f"  problem: {text}" for text in plan["problems"]]
    lines += [f"  needs {item['flag']}: {item['text']}" for item in plan["approvals"]]
    lines.append("Nothing was changed.")
    return "\n".join(lines)
