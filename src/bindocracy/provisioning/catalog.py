"""Read-only tool-store presentation and bounded project path checks.

Presentation metadata is deliberately separate from acquisition recipes: changing
labels or requirements must not invalidate historical installation receipts.
"""
from __future__ import annotations

import sys
from importlib.resources import files
from pathlib import Path

import typer
import yaml

from bindocracy import __version__
from bindocracy.cli_output import human_style
from bindocracy.onboarding.project import find_project, load_project, validate_tool_settings
from bindocracy.tools import registered_tools

from .schema import Recipe

_NOTE = (
    "Available means a recipe or adapter is listed, not installed. Registered valid means "
    "declared paths and SIF headers passed local checks, not GPU qualification. "
    "A registered runtime is not matched to any particular recipe. "
    "Requirements are unknown unless an explicitly tested profile is recorded; "
    "tested profiles are not minimums. No downloads, hashing, recursive scans or execution."
)


def _metadata() -> dict:
    return yaml.safe_load(files("bindocracy.provisioning").joinpath("catalog.yaml").read_text())


def _recipe_info(recipe_id: str, metadata: dict) -> dict:
    entry = metadata["recipes"].get(recipe_id)
    if entry is None:
        raise ValueError(f"Unknown store recipe: {recipe_id}")
    recipe = Recipe.model_validate(yaml.safe_load(
        files("bindocracy.provisioning").joinpath("recipes", f"{recipe_id}.yaml").read_text()
    ))
    presentation = {**metadata["tools"][recipe.tool], **entry}
    capabilities = sorted({asset.type for asset in recipe.assets})
    return {
        "id": recipe_id,
        "tool": recipe.tool,
        "version": recipe.version,
        "category": presentation["category"],
        "display_name": presentation["display_name"],
        "description": presentation["description"],
        "repository_url": presentation["repository_url"],
        "documentation_url": presentation["documentation_url"],
        "requirements": presentation.get("requirements", metadata["requirements"]),
        "install_methods": presentation["install_methods"],
        "capabilities": capabilities,
        "link_only": capabilities == ["local"],
        "license": recipe.license.model_dump(mode="json"),
        "runtime_qualified": False,
    }


def recipe_info(recipe_id: str) -> dict:
    """Return presentation metadata for a shipped CLI recipe ID, without local probes."""
    return _recipe_info(recipe_id, _metadata())


def catalog_report(project_path: Path | None = None) -> dict:
    """List store choices and validate only explicitly registered project paths.

    With no explicit path, use normal project discovery; absence of a project is
    valid. An explicitly missing or malformed project is an error, not an empty
    inventory. Local validation never verifies recipe identity or runs a model.
    """
    metadata = _metadata()
    recipes = [
        _recipe_info(path.name.removesuffix(".yaml"), metadata)
        for path in files("bindocracy.provisioning").joinpath("recipes").iterdir()
        if path.name.endswith(".yaml")
    ]
    recipes.sort(key=lambda row: (row["category"], row["display_name"], row["id"]))
    config = find_project(project_path)
    project = load_project(config, validate_installation=False)[0] if config else None
    names = registered_tools()
    tools = []
    for name in names:
        presentation = metadata["tools"].get(name, {
            "category": "Other adapters",
            "display_name": name,
            "description": "Registered plugin; no store installation recipe is provided.",
        })
        configured = project is not None and name in project.tools
        settings = project.tools[name] if configured else {}
        issues = validate_tool_settings(name, settings) if configured else []
        recipe_ids = [recipe["id"] for recipe in recipes if recipe["tool"] == name]
        tools.append({
            "id": name,
            "category": presentation["category"],
            "display_name": presentation["display_name"],
            "description": presentation["description"],
            "recipe_ids": recipe_ids,
            "installable": bool(recipe_ids),
            "status": ("invalid" if issues else "registered valid") if configured else "available",
            "configured": configured,
            "paths_valid": not issues if configured else None,
            "issues": issues,
            "settings": settings,
            "runtime_qualified": False,
        })
    tools.sort(key=lambda row: (row["category"], row["display_name"], row["id"]))
    return {
        "project": str(config) if config else None,
        "registered_plugins": list(names),
        "recipes": recipes,
        "tools": tools,
        "adapter_compatibility": {
            **metadata["adapter_compatibility"],
            "bindocracy_version": __version__,
        },
        "note": _NOTE,
    }


def _style(text: str, *, fg: str = typer.colors.CYAN, bold: bool = False) -> str:
    return human_style(text, fg=fg, bold=bold) if sys.stdout.isatty() else text


def _requirements_text(requirements: dict) -> str:
    values = []
    for key, label in (("cpu_ram", "CPU RAM"), ("gpu_vram", "GPU VRAM"), ("storage", "Storage")):
        requirement = requirements[key]
        detail = "unknown"
        if requirement["status"] == "tested_profile":
            detail = f"tested profile {requirement['value']} (not a minimum; {requirement['evidence']})"
        values.append(f"{label}: {detail}")
    return "; ".join(values)


def render_catalog(report: dict) -> str:
    """Render numbered acquisition choices separately from registered runtime state."""
    compatibility = report["adapter_compatibility"]
    lines = [
        _style("Bindocracy tool store", bold=True),
        f"Project: {report['project'] or 'none — browsing without a project'}",
        f"Bundled adapters: Bindocracy {compatibility['bindocracy_version']}",
        compatibility["note"],
        report["note"],
    ]
    category = None
    for number, recipe in enumerate(report["recipes"], 1):
        if recipe["category"] != category:
            category = recipe["category"]
            lines.extend(["", _style(f"{category} recipes", bold=True)])
        methods = f"Methods: {', '.join(recipe['install_methods'])}. Link uses existing assets."
        if "build" in recipe["install_methods"]:
            methods += " Build needs explicit approval."
        lines.extend([
            f"  {number}. {recipe['display_name']} [{recipe['id']}]",
            f"     {recipe['description']}",
            f"     {methods}",
            f"     {_requirements_text(recipe['requirements'])}",
            f"     Repository: {recipe['repository_url']}",
            f"     Docs: {recipe['documentation_url']}",
        ])
        license_info = recipe["license"]
        if license_info["acceptance_required"]:
            lines.append(f"     License acknowledgment required: {license_info['name']} — "
                         f"{license_info['url']}")
    lines.extend(["", _style("Local registration inventory", bold=True)])
    category = None
    for tool in report["tools"]:
        if tool["category"] != category:
            category = tool["category"]
            lines.append(_style(f"  {category}", bold=True))
        availability = "store recipes available" if tool["installable"] else (
            "adapter only — not yet installable from the store"
        )
        color = {
            "available": typer.colors.CYAN,
            "registered valid": typer.colors.GREEN,
            "invalid": typer.colors.RED,
        }[tool["status"]]
        state = _style(tool["status"], fg=color)
        lines.append(f"  {tool['display_name']} [{tool['id']}]: {state}; {availability}")
        if not tool["installable"]:
            lines.append(f"    {tool['description']}")
        container = tool["settings"].get("runtime", {}).get("container")
        if container:
            lines.append(f"    Registered image: {container}")
        lines.extend(f"    {issue}" for issue in tool["issues"])
    lines.extend([
        "",
        "Next: bindocracy setup, or bindocracy tools-install RECIPE / tools-link RECIPE.",
        "Local checks do not establish image/model compatibility or GPU execution readiness.",
    ])
    return "\n".join(lines)
