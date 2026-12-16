"""Discover the same typed configuration and plugin interfaces used to execute."""

import json
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer

from bindocracy.benchmark.models import (
    AttemptRecord,
    EnvironmentManifest,
    TaskSpec,
    WorkspaceManifest,
)
from bindocracy.campaign.models import Site
from bindocracy.cli_output import emit, fail, human_style
from bindocracy.config.load import load_yaml, read_tool_name
from bindocracy.config.models import GeneralConfig
from bindocracy.filters.config import FilterConfig
from bindocracy.functions.run import FunctionRunConfig
from bindocracy.kits.models import KIT_MANIFEST_ADAPTER
from bindocracy.kits.resolve import KitLock
from bindocracy.onboarding.project import (
    Project,
    find_project,
    load_project,
    validate_tool_settings,
)
from bindocracy.onboarding.templates import generator_tools
from bindocracy.ranking.models import RankingPolicy
from bindocracy.runs.index import WorkflowIndex
from bindocracy.store.query import DesignQuery
from bindocracy.tools import load_configs, plugin_for, registered_tools


class SchemaKind(str, Enum):
    GENERAL = "general"
    SITE = "site"
    INDEX = "index"
    FILTER = "filter"
    RANK = "rank"
    QUERY = "query"
    FUNCTION = "function"
    KIT = "kit"
    KIT_LOCK = "kit-lock"
    ENVIRONMENT = "environment"
    TASK = "task"
    WORKSPACE = "workspace"
    ATTEMPT = "attempt"
    PROJECT = "project"


_SCHEMAS = {
    SchemaKind.GENERAL: GeneralConfig,
    SchemaKind.SITE: Site,
    SchemaKind.INDEX: WorkflowIndex,
    SchemaKind.FILTER: FilterConfig,
    SchemaKind.RANK: RankingPolicy,
    SchemaKind.QUERY: DesignQuery,
    SchemaKind.FUNCTION: FunctionRunConfig,
    SchemaKind.KIT: KIT_MANIFEST_ADAPTER,
    SchemaKind.KIT_LOCK: KitLock,
    SchemaKind.ENVIRONMENT: EnvironmentManifest,
    SchemaKind.TASK: TaskSpec,
    SchemaKind.WORKSPACE: WorkspaceManifest,
    SchemaKind.ATTEMPT: AttemptRecord,
    SchemaKind.PROJECT: Project,
}


def register(app: typer.Typer, config_app: typer.Typer) -> None:
    app.command("tools-list")(list_tools)
    app.command("tools-describe")(describe_tool)
    config_app.command("schema")(config_schema)
    config_app.command("check")(check_config)


# Historical inventory, not a source of executable plugins or site installation state.
_LEGACY_IMAGES = {"rfdiffusion": "rfd.sif"}


def list_tools(
    project: Annotated[Path | None, typer.Option(help="Project directory or config; otherwise discover from here.")] = None,
) -> None:
    """Show registered plugins, generator templates and configured installation paths."""
    names = registered_tools()
    try:
        project_path = find_project(project)
        settings = load_project(project_path, validate_installation=False)[0] if project_path else None
        generators = generator_tools()
        installations = {}
        rows = []
        for name in names:
            configured = settings is not None and name in settings.tools
            issues = validate_tool_settings(name, settings.tools[name]) if configured else []
            installations[name] = {
                "configured": configured,
                "paths_valid": not issues if configured else None,
                "issues": issues,
                "generator_template": name in generators,
            }
            state = "paths checked" if configured and not issues else (
                "missing/invalid paths" if configured else "not configured"
            )
            rows.append(f"{name:<20} {'generator' if name in generators else 'evaluation/utility':<20} {state}")
            rows.extend(f"  {issue}" for issue in issues)
    except (ValueError, OSError, KeyError) as error:
        fail(error, code="project_error")
    legacy = {name: image for name, image in _LEGACY_IMAGES.items() if name not in names}
    legacy_lines = (
        ["", human_style("Legacy tools (no registered plugin):", fg=typer.colors.YELLOW),
         *(f"{name} — historical image: {image}" for name, image in legacy.items())]
        if legacy else []
    )
    emit({"tools": names, "legacy_images": legacy, "project": project_path,
          "installations": installations}, text="\n".join([
        human_style(f"Registered tool plugins ({len(names)})", bold=True),
        "These names are valid choices for the tool: field in a run configuration.",
        "Project checks cover declared paths and SIF headers, not model execution or Slurm access.",
        "",
        f"Project: {project_path or 'none — run bindocracy setup'}",
        f"{'Tool':<20} {'Template role':<20} Project installation",
        *rows,
        *legacy_lines,
        "",
        "Inspect a plugin's configuration:  bindocracy tools-describe NAME",
        "Find container files on your site: bindocracy assets list --root DIRECTORY",
        "Configure paths and Slurm defaults: bindocracy setup --config setup.yaml",
        "Create a generator campaign:       bindocracy new-campaign",
        "CPU-only installation smoke test:  bindocracy experiment init --help",
    ]))


def describe_tool(tool: str) -> None:
    """Describe a registered plugin or identify a historical image without a plugin."""
    try:
        plugin = plugin_for(tool)
    except KeyError as error:
        if tool not in _LEGACY_IMAGES:
            fail(error, code="unknown_tool")
        image = _LEGACY_IMAGES[tool]
        emit(
            {"tool": tool, "availability": "legacy", "historical_image": image,
             "launchability": "no_registered_plugin"},
            text=human_style(f"{tool}: legacy tool", fg=typer.colors.YELLOW)
                 + f"\nHistorical image: {image}\n"
                   "No registered plugin. This tool cannot be selected in a campaign.",
        )
        return
    schema = plugin.config_type.model_json_schema()
    emit(
        {
            "tool": tool,
            "availability": "registered",
            "config_schema": schema,
            "launchability": "requires_preflight",
        },
        text=_describe_text(tool, schema),
    )


def _schema_type(field: dict) -> str:
    if "$ref" in field:
        return field["$ref"].rsplit("/", 1)[-1]
    if "anyOf" in field:
        return " | ".join(_schema_type(option) for option in field["anyOf"])
    if field.get("type") == "array":
        return f"list[{_schema_type(field.get('items', {}))}]"
    return field.get("format", field.get("type", "value"))


def _field_rows(schema: dict, definitions: dict, prefix: str = "", refs: tuple = ()):
    """Expand typed sections, retaining required/default distinctions from JSON Schema."""
    for name, field in schema.get("properties", {}).items():
        path = f"{prefix}.{name}" if prefix else name
        ref = field.get("$ref")
        detail = definitions[ref.rsplit("/", 1)[-1]] if ref else field
        if "const" in detail:
            value = "fixed: " + json.dumps(detail["const"])
        elif "default" in field:
            value = "default: " + json.dumps(field["default"])
        else:
            value = "required" if name in schema.get("required", ()) else "optional"
        if len(value) > 70:
            value = value[:67] + "..."
        if detail.get("properties") and ref not in refs:
            yield path, "section", value
            yield from _field_rows(detail, definitions, path, (*refs, ref))
        else:
            yield path, _schema_type(detail), value


def _describe_text(tool: str, schema: dict) -> str:
    rows = list(_field_rows(schema, schema.get("$defs", {})))
    width = max(len("Field"), *(len(row[0]) for row in rows))
    type_width = max(len("Type"), *(len(row[1]) for row in rows))
    lines = [
        human_style(tool, bold=True),
        human_style("Registered plugin", fg=typer.colors.GREEN),
        "Installation: not checked. Validate your config before submitting a job.",
        "",
        human_style("Configuration fields", bold=True),
        "Required/optional applies within each section; defaults are not a runnable config.",
        f"{'Field':<{width}}  {'Type':<{type_width}}  Requirement / default",
        f"{'-' * width}  {'-' * type_width}  {'-' * 21}",
        *(f"{name:<{width}}  {kind:<{type_width}}  {value}" for name, kind, value in rows),
        "",
        human_style("Next steps", bold=True),
        "  Create a target-scoped campaign with new-campaign.",
        "  Edit launches/NAME/config.yaml; target and campaign budgets are in campaign.yaml.",
        "  bindocracy launch-check NAME",
        "  bindocracy run NAME",
        "",
        f"Full schema:  bindocracy config schema --tool {tool}",
        f"Agent output: bindocracy --json tools-describe {tool}",
    ]
    return "\n".join(lines)


def config_schema(
    tool: Annotated[
        str | None, typer.Option("--tool", help="Registered tool configuration.")
    ] = None,
    kind: Annotated[
        SchemaKind | None, typer.Option("--kind", help="Shared configuration type.")
    ] = None,
) -> None:
    """Export JSON Schema directly from the models used by validation."""
    if tool is not None and kind is not None:
        fail("Choose --tool or --kind, not both", code="invalid_arguments")
    try:
        model = (
            plugin_for(tool).config_type
            if tool is not None
            else _SCHEMAS[kind or SchemaKind.GENERAL]
        )
    except KeyError as error:
        fail(error, code="unknown_tool")
    emit(
        model.json_schema()
        if model is KIT_MANIFEST_ADAPTER
        else model.model_json_schema()
    )


def check_config(
    general: Annotated[Path, typer.Option("--general", help="General campaign YAML.")],
    model: Annotated[Path, typer.Option("--model", help="Tool configuration YAML.")],
    preflight: Annotated[
        bool,
        typer.Option(
            "--preflight/--no-preflight",
            help="Check declared files and target compatibility, not just schema.",
        ),
    ] = True,
) -> None:
    """Validate a configuration pair without creating plans or writing database rows."""
    try:
        if preflight:
            loaded = load_configs(general, model)
            record = loaded.to_record()
            result = {
                "valid": True,
                "preflight": True,
                "tool": loaded.tool,
                "general_config_id": record.general_config_id,
                "model_config_id": record.model_config_id,
            }
        else:
            load_yaml(general, GeneralConfig)
            tool = read_tool_name(model)
            load_yaml(model, plugin_for(tool).config_type)
            # Preflight/resolve can change the stored config, so schema-only
            # checks must not advertise an execution/config identity.
            result = {"valid": True, "preflight": False, "tool": tool}
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        fail(error)
    emit(
        result,
        text=f"Valid {result['tool']} configuration ({'preflight' if preflight else 'schema only'})",
    )
