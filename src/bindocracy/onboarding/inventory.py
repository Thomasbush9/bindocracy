"""Read-only installed inventory; the acquisition catalog remains separate."""
from __future__ import annotations

import sys
from importlib.resources import files
from io import StringIO
from pathlib import Path

import yaml
from rich import box
from rich.console import Console
from rich.table import Table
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


def render_inventory(report: dict) -> str:
    """Keep uninstalled choices out of the default installed-tool table."""
    stream = StringIO()
    terminal = sys.stdout.isatty()
    console = Console(file=stream, force_terminal=terminal, width=None if terminal else 80,
                      markup=False, highlight=False)
    console.print("Installed tools", style="bold cyan")
    console.print(Text(f"Configuration: {report['project'] or 'none'}",
                       style="dim", overflow="ellipsis", no_wrap=True))
    if report["tools"]:
        table = Table(box=box.SIMPLE, padding=(0, 1), collapse_padding=True,
                      header_style="bold", expand=False)
        table.add_column("Tool", style="bold cyan", overflow="fold")
        table.add_column("Status", no_wrap=True)
        table.add_column("Local scorer weights", overflow="fold")
        for name in report["tools"]:
            row = report["installations"][name]
            models = row.get("models", [])
            weights = "; ".join(
                model["name"] + (f" ({', '.join(model['variants'])})" if model["variants"] else "")
                for model in models
            )
            table.add_row(name, Text("INSTALLED", style="bold green"),
                          weights or ("No complete model assets" if name == "scorer" else "—"))
        console.print(table)
    else:
        console.print("No configured tools passed filesystem validation.")
    for warning in report["warnings"]:
        console.print("Warning: " + warning, style="yellow")
    console.print(report["qualification"])
    if "scorer" in report["tools"]:
        console.print(_SCORER_SCOPE)
    console.print("Find installable tools: bindocracy tools catalog")
    return stream.getvalue().rstrip()
