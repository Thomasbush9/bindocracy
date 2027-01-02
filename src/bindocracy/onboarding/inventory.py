"""Read-only installed inventory; the acquisition catalog remains separate."""
from __future__ import annotations

import sys
from importlib.resources import files
from io import StringIO
from pathlib import Path

import yaml
from rich.console import Console
from rich.text import Text

from bindocracy.provisioning.readiness import report as readiness_report
from bindocracy.runs.msa import validate_msa_installation

from .model_inventory import scorer_models
from .project import _node_local, find_project, load_project, validate_tool_settings
from .templates import generator_tools, lookup, runtime_fields

_QUALIFICATION = "Local files checked; GPU and model inference not tested."
_SCORER_SCOPE = "Listed weights have required files; integrity and runtime compatibility not tested."


def inventory_report(project_path: Path | None = None) -> dict:
    """Validate only configured paths and fixed MSA assets, without cache scans."""
    config = find_project(project_path)
    installations = {}
    if config is not None:
        project, _ = load_project(config, validate_installation=False)
        metadata = yaml.safe_load(
            files("bindocracy.provisioning").joinpath("catalog.yaml").read_text()
        )["tools"]
        generators = generator_tools()
        for name, settings in project.tools.items():
            issues = validate_tool_settings(name, settings)
            locations = {
                field.path: str(value)
                for field in runtime_fields(name)
                if field.kind != "text" and not _node_local(field.path)
                and (value := lookup(settings, field.path)) is not None
            }
            readiness = readiness_report(name, project, config, paths_valid=not issues)
            installations[name] = {
                "configured": True,
                "paths_valid": not issues,
                "issues": issues,
                "generator_template": name in generators,
                "display_name": metadata.get(name, {}).get("display_name", name),
                "locations": locations,
                "settings": settings,
                "status": "installed" if not issues else "invalid",
                "readiness": readiness,
                "runtime_qualified": readiness["runtime_qualified"],
                "model_inference_qualified": False,
            }
            if name == "scorer":
                installations[name]["models"] = scorer_models(settings["runtime"]) if not issues else []
                installations[name]["model_assets_checked"] = not issues
                installations[name]["model_assets_verified"] = False
                installations[name]["qualification"] = _SCORER_SCOPE
        if project.msa is not None:
            issues = []
            try:
                validate_msa_installation(project.msa)
            except (OSError, ValueError) as error:
                issues.append(str(error))
            installations["msa"] = {
                "configured": True,
                "paths_valid": not issues,
                "issues": issues,
                "generator_template": False,
                "display_name": "Local MSA (ColabFold)",
                "locations": {name: str(getattr(project.msa, name))
                              for name in ("container", "database", "cache")},
                "settings": project.msa.model_dump(mode="json"),
                "status": "installed" if not issues else "invalid",
                "runtime_qualified": False,
                "model_inference_qualified": False,
            }
    valid = sorted(name for name, row in installations.items() if row["paths_valid"])
    invalid = sorted(name for name, row in installations.items() if not row["paths_valid"])
    warnings = []
    if invalid:
        warnings.append(
            f"{len(invalid)} configured entry/entries failed filesystem validation: "
            + ", ".join(invalid)
            + ". Not included in the validated table; run bindocracy tools validate"
            + (f" --project {str(config)!r}" if project_path is not None else "") + "."
        )
    return {"project": str(config) if config else None, "tools": valid,
            "installations": installations, "invalid_tools": invalid,
            "invalid_count": len(invalid), "warnings": warnings,
            "qualification": _QUALIFICATION}


STATES = {  # glyph, label, style
    "ready": ("✓", "ready", "green"),
    "installed": ("●", "installed", "green"),
    "needs_fix": ("▲", "needs fix", "yellow"),
    "not_installed": ("○", "not installed", "dim"),
}
_CATEGORIES = ("Generation", "Scoring", "Utilities", "Setup")


def inventory_rows(report: dict) -> list[dict]:
    """One row per tool, installed or not, in the vocabulary shared with the tool manager."""
    from bindocracy.tools import registered_tools

    metadata = yaml.safe_load(files("bindocracy.provisioning").joinpath("catalog.yaml").read_text())
    rows = []
    for name, entry in report["installations"].items():
        readiness = entry.get("readiness", {}).get("state")
        if not entry["paths_valid"]:
            state = "needs_fix"
            note = (entry["issues"][0].splitlines()[0] if entry["issues"] else "files or settings invalid")
        elif readiness == "gpu_passed":
            state, note = "ready", "GPU tested"
        elif readiness == "gpu_failed":
            state, note = "needs_fix", "GPU test failed"
        else:
            state = "installed"
            note = ("files checked" if name == "msa" else
                    {"gpu_stale": "GPU test stale", "gpu_running": "GPU test running"}.get(readiness, "GPU untested"))
        rows.append({"id": name, "name": entry["display_name"], "state": state, "note": note,
                     "category": "Setup" if name == "msa" else metadata["tools"].get(name, {}).get("category", "Other"),
                     "locations": entry["locations"],
                     "weights": [model["name"] + (f" ({', '.join(model['variants'])})" if model["variants"] else "")
                                 for model in entry.get("models", [])] if state != "needs_fix" else None})
    for name in registered_tools():
        if name in report["installations"]:
            continue
        recipes = [(key, recipe["install_methods"]) for key, recipe in metadata["recipes"].items()
                   if recipe["tool"] == name]
        installable = [key for key, methods in recipes if {"build", "download"} & set(methods)]
        note = (f"install {installable[0]}" + (f" (+{len(installable) - 1} more)" if len(installable) > 1 else "")
                if installable else "link existing files" if recipes else "bundled adapter")
        presentation = metadata["tools"].get(name, {})
        rows.append({"id": name, "name": presentation.get("display_name", name), "state": "not_installed",
                     "note": note, "category": presentation.get("category", "Other"), "locations": {},
                     "weights": None})
    order = {category: index for index, category in enumerate(_CATEGORIES)}
    rows.sort(key=lambda row: (order.get(row["category"], len(order)), row["category"],
                               list(STATES).index(row["state"]), row["name"]))
    return rows


def render_inventory(report: dict, *, show_all: bool = False, paths: bool = False) -> str:
    """Installed tools by default; --all adds the rest. Same statuses as the tool manager."""
    stream = StringIO()
    terminal = sys.stdout.isatty()
    console = Console(file=stream, force_terminal=terminal, width=None if terminal else 80,
                      markup=False, highlight=False)
    rows = inventory_rows(report)
    counts = {state: sum(row["state"] == state for row in rows) for state in STATES}
    shown = [row for row in rows if show_all or row["state"] != "not_installed"]
    title = Text("Tools", style="bold")
    title.append(f"  {report['project'] or 'no configuration yet — bindocracy tools init'}", style="dim")
    title.overflow, title.no_wrap = "ellipsis", True
    console.print(title)
    if not shown:
        console.print("\nNo tools installed yet.")
    name_width = min(18, max((len(row["name"]) for row in shown), default=0))
    id_width = max((len(row["id"]) for row in shown), default=0)
    category = None
    for row in shown:
        if row["category"] != category:
            category = row["category"]
            console.print(Text(f"\n{category.upper()}", style="dim"))
        glyph, label, style = STATES[row["state"]]
        name = row["name"] if len(row["name"]) <= name_width else row["name"][:name_width - 1] + "…"
        line = Text(f"  {glyph} ", style=style)
        line.append(f"{row['id']:<{id_width}}  ", style="bold")
        line.append(f"{name:<{name_width}}  ", style="dim")
        if row["state"] == "not_installed":  # the glyph says it; show how to get it instead
            line.append(row["note"], style="dim")
        else:
            line.append(label, style=style)
            line.append(f" · {row['note']}", style="yellow" if row["state"] == "needs_fix" else "dim")
        console.print(line)
        if row["id"] == "scorer" and row["weights"] is not None:
            console.print(Text("      weights: " + ("; ".join(row["weights"]) or "no complete model assets"),
                               style="dim"))
        if paths:
            for key, value in row["locations"].items():
                console.print(Text(f"      {key}: {value}", style="dim"), soft_wrap=True)
    summary = [f"{counts['ready'] + counts['installed']} installed"]
    if counts["ready"]:
        summary.append(f"{counts['ready']} GPU tested")
    if counts["needs_fix"]:
        summary.append(f"{counts['needs_fix']} needs fix")
    summary.append(f"{counts['not_installed']} not installed")
    console.print("\n" + " · ".join(summary))
    hints = []
    if show_all and counts["not_installed"]:
        hints.append("Get:   bindocracy tools install RECIPE  ·  bindocracy tools link DIRECTORY")
    if counts["needs_fix"]:
        hints.append("Fix:   bindocracy tools validate")
    if counts["not_installed"] and not show_all:
        hints.append("More:  bindocracy tools list --all")
    if shown and not paths and any(row["locations"] for row in shown):
        hints.append("Paths: bindocracy tools list --paths")
    for hint in hints:
        console.print(Text(hint, style="dim"))
    console.print(Text("● files checked · ✓ GPU smoke test passed · ○ not installed · model inference is never tested here",
                       style="dim"))
    if any(row["id"] == "scorer" and row["weights"] for row in shown):
        console.print(Text(_SCORER_SCOPE, style="dim"))
    return stream.getvalue().rstrip()
