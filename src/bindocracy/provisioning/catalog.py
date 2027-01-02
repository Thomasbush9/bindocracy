"""Read-only tool-store presentation and bounded project path checks.

Presentation metadata is deliberately separate from acquisition recipes: changing
labels or requirements must not invalidate historical installation receipts.
"""
from __future__ import annotations

import sys
from importlib.resources import files
from io import StringIO
from pathlib import Path

import yaml
from rich.console import Console
from rich.table import Table
from rich.text import Text

from bindocracy import __version__
from bindocracy.onboarding.project import find_project, load_project, validate_tool_settings
from bindocracy.onboarding.templates import runtime_fields
from bindocracy.tools import registered_tools

from .readiness import SCOPE
from .readiness import report as readiness_report
from .resources import build_resources
from .schema import Recipe
from .storage import estimate_storage, format_storage_estimate

_NOTE = (
    "Available means listed, not installed. Files valid means registered paths and SIF headers passed checks. "
    "GPU runtime OK means an explicit arithmetic test passed for this installation and cluster, not model inference. "
    "A registered runtime is not matched to any particular recipe. "
    "Requirements are unknown unless an explicitly tested profile is recorded; "
    "tested profiles are not minimums. Browsing performs no downloads, asset hashing, recursive scans or execution."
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
        "build_resources": build_resources(recipe).model_dump() if "build" in capabilities else None,
        "storage_estimate": estimate_storage(recipes=(recipe,)),
        "assets": [asset.model_dump(mode="json") for asset in recipe.assets],
        "bindings": recipe.model_dump(mode="json")["bindings"],
        "settings": recipe.settings,
        "source": recipe.source.model_dump(mode="json") if recipe.source else None,
        "required_metadata": [field.path for field in runtime_fields(recipe.tool)
                              if field.required and field.kind == "text"
                              and field.path != "runtime.scratch" and field.path not in recipe.settings],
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
        readiness = readiness_report(name, project, config, paths_valid=not issues if configured else None)
        tools.append({
            "id": name,
            "category": presentation["category"],
            "display_name": presentation["display_name"],
            "description": presentation["description"],
            "recipe_ids": recipe_ids,
            "installable": bool(recipe_ids),
            "status": readiness["label"],
            "readiness": readiness,
            "configured": configured,
            "paths_valid": not issues if configured else None,
            "issues": issues,
            "settings": settings,
            "runtime_qualified": readiness["runtime_qualified"],
            "model_inference_qualified": False,
            "requirements": presentation.get("requirements", metadata["requirements"]),
            "repository_url": presentation.get("repository_url"),
            "documentation_url": presentation.get("documentation_url"),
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


def _console() -> tuple[Console, StringIO]:
    stream = StringIO()
    terminal = sys.stdout.isatty()
    return Console(file=stream, force_terminal=terminal, width=None if terminal else 80,
                   markup=False, highlight=False), stream


def requirements_text(requirements: dict) -> str:
    values = []
    for key, label in (("cpu_ram", "CPU RAM"), ("gpu_vram", "GPU VRAM"), ("storage", "Storage")):
        requirement = requirements[key]
        detail = "unknown"
        if requirement["status"] == "tested_profile":
            detail = f"tested profile {requirement['value']} (not a minimum; {requirement['evidence']})"
        values.append(f"{label}: {detail}")
    return "; ".join(values)


def render_catalog(report: dict) -> str:
    """Render one selectable inventory row per tool, never per recipe."""
    console, stream = _console()
    console.print("Bindocracy tool store", style="bold cyan")
    console.print(f"Project: {report['project'] or 'none — browsing without a project'}", soft_wrap=True)
    console.print(f"Bundled adapters: Bindocracy {report['adapter_compatibility']['bindocracy_version']}")
    table = Table(box=None, padding=(0, 1), collapse_padding=True)
    for heading in ("#", "Category", "Tool ID", "Readiness", "Acquisition"):
        table.add_column(heading, no_wrap=True)
    category = None
    for number, tool in enumerate(report["tools"], 1):
        methods = sorted({method for recipe in report["recipes"] if recipe["tool"] == tool["id"]
                          for method in recipe["install_methods"]})
        group = tool["category"] if tool["category"] != category else ""
        if group and category is not None:
            table.add_section()
        category = tool["category"]
        state = Text(tool["status"], style={"invalid": "red", "files valid": "cyan",
                                           "GPU runtime OK": "green", "GPU failed": "red",
                                           "GPU test stale": "yellow", "GPU pending": "yellow",
                                           "GPU cancelled": "yellow"}.get(tool["status"], "cyan"))
        table.add_row(str(number), group, tool["id"], state,
                      ", ".join(methods) if methods else "adapter only")
    console.print(table)
    console.print(report["adapter_compatibility"]["note"], soft_wrap=True)
    console.print(report["note"], soft_wrap=True)
    console.print("Resources: unknown unless a tested profile is documented in tool details.", soft_wrap=True)
    console.print("Next: bindocracy tools install TOOL · bindocracy tools link TOOL --directory DIR · "
                  "bindocracy tools --tui", soft_wrap=True)
    return stream.getvalue().rstrip()


def render_tool_details(report: dict, tool_id: str) -> str:
    """Show selected-tool requirements, acquisition choices and static registration."""
    tool = next((row for row in report["tools"] if row["id"] == tool_id), None)
    if tool is None:
        raise ValueError(f"Unknown tool: {tool_id}")
    console, stream = _console()
    console.print(f"{tool['display_name']} [{tool_id}]", style="bold cyan", soft_wrap=True)
    console.print(tool["description"], soft_wrap=True)
    console.print(f"Readiness: {tool['status']}. {tool['readiness']['message']}", soft_wrap=True)
    console.print(SCOPE, soft_wrap=True)
    if tool["readiness"]["receipt"]:
        console.print(f"GPU receipt: {tool['readiness']['receipt']}", soft_wrap=True)
    if tool["paths_valid"]:
        console.print(f"Optional test: bindocracy tools test {tool_id} (preview; --approve submits).",
                      soft_wrap=True)
    console.print("Static path/header checks do not establish image/model compatibility.", soft_wrap=True)

    def settings_lines(settings: dict, prefix: str = "") -> None:
        for key, value in settings.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                settings_lines(value, path)
            else:
                console.print(f"  {path}: {value}", soft_wrap=True)

    if tool["settings"]:
        console.print("Registered paths and settings:", style="bold")
        settings_lines(tool["settings"])
    for issue in tool["issues"]:
        console.print(f"Error: {issue}", style="red", soft_wrap=True)
    requirements = tool.get("requirements")
    if requirements:
        console.print(requirements_text(requirements), soft_wrap=True)
    links = set()
    for key, label in (("repository_url", "Repository"), ("documentation_url", "Docs")):
        if tool.get(key):
            links.add((label, tool[key]))
    recipes = [row for row in report["recipes"] if row["tool"] == tool_id]
    if not recipes:
        console.print("Adapter only — not yet installable from the store.", soft_wrap=True)
    for recipe in recipes:
        console.print(f"\n{recipe['id']} ({recipe['version']})", style="bold", soft_wrap=True)
        console.print(recipe["description"], soft_wrap=True)
        console.print(f"Methods: {', '.join(recipe['install_methods'])}. Link uses existing assets.",
                      soft_wrap=True)
        console.print(requirements_text(recipe["requirements"]), soft_wrap=True)
        console.print(format_storage_estimate(recipe["storage_estimate"]), soft_wrap=True)
        license_info = recipe["license"]
        approval = " (acknowledgment required)" if license_info["acceptance_required"] else ""
        console.print(f"License{approval}: {license_info['name']} — {license_info['url']}", soft_wrap=True)
        if "build" in recipe["install_methods"]:
            console.print("Build executes trusted code and requires explicit approval.", soft_wrap=True)
            resources = recipe["build_resources"]
            console.print(f"Recommended build allocation: {resources['cpus']} CPUs, "
                          f"{resources['memory_gb']} GiB, {resources['walltime']}. {resources['note']}",
                          soft_wrap=True)
        for asset in recipe.get("assets", []):
            locations = ", ".join(asset.get("locations", [])) or asset.get("path", "explicit path")
            console.print(f"Required asset {asset['id']}: {asset['kind']}, {asset['type']}; {locations}",
                          soft_wrap=True)
        for key, value in recipe.get("bindings", {}).items():
            console.print(f"  {key} <- {value}", soft_wrap=True)
        for key, value in recipe.get("settings", {}).items():
            console.print(f"  {key}: {value}", soft_wrap=True)
        for field in recipe.get("required_metadata", []):
            console.print(f"Required metadata (supply or inherit): {field}", soft_wrap=True)
        if recipe.get("source"):
            source = recipe["source"]
            console.print(f"Source: {source['url']}@{source['revision']}\nEvidence: {source['evidence']}",
                          soft_wrap=True)
        for key, label in (("repository_url", "Repository"), ("documentation_url", "Docs")):
            if recipe.get(key):
                links.add((label, recipe[key]))
    for label, url in sorted(links):
        console.print(f"{label}: {url}", soft_wrap=True)
    return stream.getvalue().rstrip()
