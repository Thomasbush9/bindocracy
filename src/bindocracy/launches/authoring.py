"""Publish editable launches without retaining generated target-native inputs."""
from __future__ import annotations

import copy
import os
import tempfile
from functools import cache
from pathlib import Path

import yaml
from pydantic import create_model

from bindocracy.config.models import CPUResourceConfig, GeneralConfig, TargetConfig
from bindocracy.launches.models import CampaignDocument, LaunchConfig, normalize_hotspots, safe_name
from bindocracy.onboarding.project import (
    _model_paths,
    _read_yaml,
    load_project,
    validate_tool_settings,
)
from bindocracy.onboarding.templates import EVALUATOR_TOOLS, generator_tools, merge, render_template
from bindocracy.publication import publish_directory
from bindocracy.tools import plugin_for

EVALUATORS = frozenset(EVALUATOR_TOOLS)
_NATIVE = {
    "rfd4_proteina": "spec", "boltzgen": "spec", "pxdesign": "spec",
    "bindcraft2": "settings", "freebindcraft": "target",
    "proteina_complexa": "registry", "genie3": "experiment",
}


def find_campaign(directory: Path) -> Path:
    directory = Path(directory).expanduser().absolute()
    if directory.is_file():
        directory = directory.parent
    for root in (directory, *directory.parents):
        path = root / "campaign.yaml"
        if os.path.lexists(path):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Campaign document must be a regular file: {path}")
            return root.resolve()
    raise ValueError(f"No campaign.yaml found at or above {directory}.")


def load_campaign(directory: Path) -> tuple[CampaignDocument, Path]:
    root = find_campaign(directory)
    raw = _read_yaml(root / "campaign.yaml")
    _model_paths(CampaignDocument, raw, root)
    campaign = CampaignDocument.model_validate(raw)
    if (campaign.cluster is None or campaign.site is None) and campaign.project_config.is_file():
        project, _ = load_project(campaign.project_config, validate_installation=False)
        campaign = campaign.model_copy(update={
            "cluster": campaign.cluster or project.cluster,
            "site": campaign.site or project.site,
        })
    tools = {}
    for tool, settings in campaign.tools.items():
        settings = copy.deepcopy(settings)
        _model_paths(plugin_for(tool).config_type, settings, root)
        tools[tool] = settings
    return campaign.model_copy(update={"tools": tools}), root


def _launch_directory(root: Path, name: str) -> Path:
    safe_name(name)
    launches = root / "launches"
    if launches.is_symlink():
        raise ValueError(f"Launch directory must not be a symlink: {launches}")
    path = launches / name
    if path.is_symlink():
        raise ValueError(f"Launch must not be a symlink: {path}")
    return path


def _inherited_settings(campaign: CampaignDocument, tool: str) -> dict:
    inherited = campaign.tools.get(tool, {})
    if campaign.project_config.is_file():
        project, _ = load_project(campaign.project_config, validate_installation=False)
        inherited = merge(project.tools.get(tool, {}), inherited)
    return inherited


def load_launch(directory: Path, name: str) -> LaunchConfig:
    campaign, root = load_campaign(directory)
    path = _launch_directory(root, name) / "config.yaml"
    if path.is_symlink():
        raise ValueError(f"Launch config must not be a symlink: {path}")
    launch = LaunchConfig.model_validate(_read_yaml(path))
    stage = _stage(launch.tool)
    if launch.stage != stage:
        raise ValueError(f"{launch.tool} requires stage={stage}.")
    settings = copy.deepcopy(launch.settings)
    _model_paths(plugin_for(launch.tool).config_type, settings, path.parent)
    settings = merge(_inherited_settings(campaign, launch.tool), settings)
    settings = authoring_settings(launch.tool, settings, campaign.target)
    return launch.model_copy(update={"settings": settings})


def effective_target(
    campaign: CampaignDocument, launch: LaunchConfig, *, source_target: TargetConfig | None = None,
) -> TargetConfig:
    """Resolve a launch epitope, or preserve the exact source context for scoring."""
    target = source_target if source_target is not None else campaign.target
    hotspots = target.hotspots if source_target is not None or launch.hotspots is None else launch.hotspots
    normalized = normalize_hotspots(hotspots, chain_id=target.chain_id)
    return target if normalized == target.hotspots else target.model_copy(update={"hotspots": normalized})


def _stage(tool: str) -> str:
    if tool in generator_tools():
        return "design"
    if tool in EVALUATORS:
        return "score"
    raise ValueError(f"{tool!r} is not a supported generator or evaluator launch tool.")


def _drop(mapping: dict, *paths: str) -> None:
    for path in paths:
        parts = path.split(".")
        section = mapping
        for part in parts[:-1]:
            section = section.get(part, {})
            if not isinstance(section, dict):
                break
        if isinstance(section, dict):
            section.pop(parts[-1], None)


def _prune(mapping: dict) -> dict:
    """Remove empty nested override sections, not scientific scalar/list values."""
    return {key: cleaned for key, value in mapping.items()
            if (cleaned := _prune(value) if isinstance(value, dict) else value) != {}}


def authoring_settings(tool: str, settings: dict, target: TargetConfig) -> dict:
    """Retain knobs/protocols while campaign target and launch length own geometry.

    Explicit native files are read once into scientific overrides. Generated native
    target fields are removed, so subsequent edits cannot leave stale hotspots or
    lengths behind. Runtime and sampling overrides are retained verbatim.
    """
    settings = copy.deepcopy(settings)
    for key in ("name", "tool", "resources", "schema_version", "design_set", "database"):
        settings.pop(key, None)
    if tool in EVALUATORS:
        return settings
    _drop(settings, "sampling.binder_length", "sampling.min_binder_length", "sampling.max_binder_length")
    key = _NATIVE.get(tool)
    supplied = settings.get(key) if key else None
    if supplied is None:
        return settings
    if not isinstance(supplied, dict):
        raise ValueError(f"{tool}.{key} must be a mapping")  # noqa: TRY004 - invalid YAML, not a Python API type error
    unknown = set(supplied) - {"template", "contents", "task_name"}
    if unknown:
        raise ValueError(f"Unknown {key} fields: {', '.join(sorted(unknown))}")
    native = _read_yaml(Path(supplied["template"])) if supplied.get("template") else {}
    contents = supplied.get("contents", {})
    if not isinstance(contents, dict):
        raise ValueError(f"{key}.contents must be a mapping")  # noqa: TRY004 - invalid YAML
    native = merge(native, contents)
    if tool == "rfd4_proteina":
        if len(native) > 1:
            raise ValueError("RFD4 launch settings must describe exactly one target example.")
        if native:
            example = next(iter(native.values()))
            if not isinstance(example, dict):
                raise ValueError("RFD4 target example must be a mapping")
            _drop(example, "input", "contig", "conditions.C_HOT", "conditions.C_CRDGRP", "conditions.C_SEQ")
            native = {target.name: example}
    elif tool == "boltzgen":
        _drop(native, "entities")
    elif tool == "bindcraft2":
        _drop(native, "binder_lengths")
    elif tool == "freebindcraft":
        _drop(native, "binder_name", "starting_pdb", "chains", "lengths", "target_hotspot_residues")
    elif tool == "pxdesign":
        _drop(native, "task_name", "binder_length", "target")
    elif tool == "proteina_complexa":
        entries = native.get("target_dict_cfg", {})
        if not isinstance(entries, dict) or len(entries) > 1:
            raise ValueError("Proteina-Complexa launch settings must describe one target entry.")
        if entries:
            entry = next(iter(entries.values()))
            if not isinstance(entry, dict):
                raise ValueError("Proteina-Complexa target entry must be a mapping")
            _drop(entry, "source", "target_filename", "target_path", "target_input", "hotspot_residues", "binder_length", "pdb_id")
            native["target_dict_cfg"] = {supplied.get("task_name") or target.name: entry}
    elif tool == "genie3":
        # Prepared datasets duplicate target geometry, lengths and hotspot masks.
        # Always regenerate them; keep the sampler/evaluation protocol overrides.
        _drop(native, "experiment.name", "paths.dataset", "generation.dataset", "runtime.num_devices")
    native = _prune(native)
    document = {"contents": native} if native else {}
    if supplied.get("task_name") is not None:
        document["task_name"] = supplied["task_name"]
    if document:
        settings[key] = document
    else:
        settings.pop(key, None)
    return settings


def _write(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    elif isinstance(content, str):
        path.write_text(content)
    else:
        # JSON is also YAML, but JSON-native filenames must contain JSON.
        if path.suffix == ".json":
            import json
            path.write_text(json.dumps(content, indent=2) + "\n")
        else:
            path.write_text(yaml.safe_dump(content, sort_keys=False))


@cache
def _evaluator_authoring_model(config_type):
    """Validate a real protocol before a source run supplies its candidate set."""
    return create_model(
        f"{config_type.__name__}Authoring",
        __base__=config_type,
        design_set=(Path | None, None),
    )


def prepare_launch(
    campaign: CampaignDocument, tool: str, *, binder_length: int | None = None,
    hotspots: tuple[str, ...] | None = None,
    config: Path | None = None, resource_override: dict | None = None,
    account: str | None = None, partition: str | None = None,
) -> tuple[LaunchConfig, tuple[str, ...]]:
    """Resolve precedence and statically validate in disposable native inputs."""
    campaign.require_execution()
    stage = _stage(tool)
    plugin = plugin_for(tool)
    settings = copy.deepcopy(_inherited_settings(campaign, tool))
    imported = None
    if config is not None:
        config = config.expanduser().resolve()
        imported = _read_yaml(config)
        if imported.get("tool", tool) != tool:
            raise ValueError(f"Imported model tool does not match {tool}.")
        _model_paths(plugin.config_type, imported, config.parent)
        settings = merge(settings, imported)
    if stage == "score" and imported is None:
        raise ValueError("Evaluator launches require --config with an explicit model protocol.")
    resources = CPUResourceConfig.model_validate(merge(
        merge(campaign.resources.model_dump(mode="json"), settings.get("resources", {})),
        resource_override or {},
    ))
    if resources.gpus > campaign.site.max_total_gpus:
        raise ValueError(f"{tool}: {resources.gpus} GPUs per worker exceeds max_total_gpus={campaign.site.max_total_gpus}")
    cluster = campaign.cluster.model_dump(mode="json")
    if account is not None:
        cluster["account"] = account
    if partition is not None:
        cluster["default_partition"] = partition
    settings = authoring_settings(tool, settings, campaign.target)
    launch = LaunchConfig.model_validate({
        "tool": tool, "stage": stage, "binder_length": binder_length, "hotspots": hotspots,
        "cluster": cluster, "resources": resources, "settings": settings,
    })
    target = effective_target(campaign, launch)
    if stage == "score":
        # Validate all protocol/resource rules; source-run selection is a later
        # execution input, not a required or fabricated authoring path.
        protocol = {
            "schema_version": 1, "name": f"{campaign.name}-{tool}", "tool": tool,
            **settings,
        }
        model = _evaluator_authoring_model(plugin.config_type).model_validate({
            **protocol, "resources": resources.model_dump(mode="json"),
        })
        settings = authoring_settings(tool, model.model_dump(mode="json"), campaign.target)
        return launch.model_copy(update={"settings": settings}), ()
    problems = validate_tool_settings(tool, settings)
    if problems:
        raise ValueError("\n".join(problems))
    with tempfile.TemporaryDirectory(prefix="bindocracy-authoring-") as temporary:
        root = Path(temporary)
        rendered, files, warnings = render_template(
            tool, target, settings, root, resources.model_dump(mode="json"), binder_length,
        )
        for name, contents in files.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe generated input path: {name}")
            _write(root / relative, contents)
        general = GeneralConfig.model_validate({
            "schema_version": 1, "campaign": {"name": campaign.name},
            "target": target, "cluster": launch.cluster,
        })
        plugin.preflight(general, plugin.config_type.model_validate(rendered))
        # Show editable typed defaults, never render-native documents or temp paths.
        defaults = {key: value for key, value in rendered.items()
                    if not isinstance(value, dict) or "template" not in value}
        defaults = authoring_settings(tool, defaults, campaign.target)
        for section, values in tuple(defaults.items()):
            if isinstance(values, dict):
                defaults[section] = {key: value for key, value in values.items()
                                     if not isinstance(value, str) or not value.startswith(str(root) + "/")}
        settings = merge(defaults, settings)
    return launch.model_copy(update={"settings": settings}), warnings


def add_launch(
    directory: Path, name: str, tool: str, *, binder_length: int | None = None,
    hotspots: tuple[str, ...] | None = None,
    config: Path | None = None, resource_override: dict | None = None,
    account: str | None = None, partition: str | None = None,
) -> dict:
    campaign, root = load_campaign(directory)
    destination = _launch_directory(root, name)
    if os.path.lexists(destination):
        raise ValueError(f"{destination} already exists; choose a new launch name.")
    launch, warnings = prepare_launch(
        campaign, tool, binder_length=binder_length, hotspots=hotspots, config=config,
        resource_override=resource_override, account=account, partition=partition,
    )
    publish_launch(destination, launch)
    return {"directory": destination, "config": destination / "config.yaml", "tool": tool,
            "stage": launch.stage, "warnings": warnings}


def publish_launch(
    destination: Path, launch: LaunchConfig, *, files: dict[str, str] | None = None,
) -> None:
    """Publish an editable configuration and scripts atomically; never replace edits."""
    files = files or {}
    for name in files:
        if Path(name).name != name or name in {"", ".", "..", "config.yaml"}:
            raise ValueError(f"Launch attachment must be a distinct, plain filename: {name!r}")
    destination.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bindocracy-", dir=destination.parent) as staging:
        _write(Path(staging) / "config.yaml", launch.model_dump(mode="json", exclude_none=True))
        for name, content in files.items():
            (Path(staging) / name).write_text(content, encoding="utf-8")
        publish_directory(Path(staging), destination)
