"""Persistent user installations, using the native Project and plugin schemas."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import yaml

from .project import (
    CONFIG_NAME,
    Project,
    _node_local,
    _overlay,
    _prepare,
    _put,
    _read_yaml,
    _setup_paths,
    load_project,
    validate_tool_settings,
)


def user_config_path() -> Path:
    """BINDOCRACY_CONFIG selects the user config, never an ancestor project."""
    return Path(os.environ.get("BINDOCRACY_CONFIG", "~/.bindocracy/config.yaml")).expanduser().absolute()


def cache_path(configured: Path | None = None) -> Path:
    """BINDOCRACY_CACHE wins over the saved cache, then the user cache default."""
    return Path(os.environ.get("BINDOCRACY_CACHE") or configured or "~/.cache/bindocracy").expanduser().resolve()


def save_environment(data: dict, destination: Path, *, expected: bytes | None) -> None:
    """Publish a private config atomically without replacing concurrent edits."""
    if destination.is_symlink():
        raise ValueError(f"Refusing user configuration symlink: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", prefix=".environment-", dir=destination.parent,
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yaml.safe_dump(data, stream, sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
            if expected is None:
                # Atomic exclusive publication; never replace another initializer.
                os.link(temporary, destination)
            else:
                if destination.read_bytes() != expected:
                    raise ValueError("User environment changed; review it and retry")
                os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def initialize(cache: Path | None = None, config: Path | None = None, *,
               overrides: dict | None = None) -> tuple[Project, Path]:
    """Initialize/update private settings; YAML paths are relative to their source."""
    destination = user_config_path()
    before = destination.read_bytes() if os.path.lexists(destination) else None
    data = _setup_paths(_read_yaml(destination), destination.parent) if before is not None else {}
    if config is not None:
        source = config.expanduser().resolve()
        data = _overlay(data, _setup_paths(_read_yaml(source), source.parent))
    for field, value in (overrides or {}).items():
        section = field.split(".", 1)[0]
        if "." in field and section in {"cluster", "site"} and data.get(section) is None:
            data[section] = {}
        _put(data, field, value)
    # The user owns registration and receipts, even when assets live on shared storage.
    data["project_dir"] = destination.parent
    saved_cache = Path(data["images_dir"]) if data.get("images_dir") else None
    data["images_dir"] = cache_path(cache or saved_cache)
    project = _prepare(data, destination.parent, interactive=False, validate_installation=False)
    errors = [error for tool, settings in project.tools.items()
              for error in validate_tool_settings(tool, settings)]
    if project.msa is not None:
        from bindocracy.runs.msa import validate_msa_installation

        validate_msa_installation(project.msa)
    if errors:
        raise ValueError("Installation requires attention:\n- " + "\n- ".join(errors))
    project.images_dir.mkdir(parents=True, exist_ok=True)
    from bindocracy.provisioning.install import _lock

    destination.parent.mkdir(parents=True, exist_ok=True)
    with _lock(destination.parent, ".tools-install.lock"):
        save_environment(project.model_dump(mode="json"), destination, expected=before)
    return project, destination


def link_environment(directory: Path, *, replace: bool = False) -> tuple[Project, Path]:
    """Register validated external paths privately; never write the source library."""
    source = directory.expanduser().absolute()
    if source.is_dir():
        candidates = [source / CONFIG_NAME, source / "config.yaml", source / ".bindocracy/config.yaml"]
        candidates = [path for path in candidates if path.is_file()]
        if len(candidates) != 1:
            raise ValueError("Expected one Bindocracy configuration in the source directory; "
                             "pass its exact YAML path when missing or ambiguous")
        source = candidates[0]
    # The source cache is not imported; validate the merged installation inputs below.
    linked, _ = load_project(source, validate_installation=False)
    if not linked.tools:
        raise ValueError("The source environment has no configured tools to link")
    destination = user_config_path()
    if source.resolve() == destination.resolve():
        raise ValueError("Source is already the user environment")
    before = destination.read_bytes() if os.path.lexists(destination) else None
    if before is None:
        data = {"project_dir": str(destination.parent), "images_dir": str(cache_path()), "tools": {}}
    else:
        data = _setup_paths(_read_yaml(destination), destination.parent)
    from bindocracy.provisioning.install import _merge_missing

    from .templates import runtime_fields

    def without_scratch(settings: dict) -> dict:
        return {key: without_scratch(value) if isinstance(value, dict) else value
                for key, value in settings.items() if not _node_local(key)}

    # Shared installations must not import another user's writable work roots.
    incoming_tools = {}
    for tool, settings in linked.tools.items():
        incoming = without_scratch(settings)
        for field in runtime_fields(tool):
            if field.path == "runtime.scratch" and field.required:
                _put(incoming, field.path, str(destination.parent / ".bindocracy/scratch" / tool))
        incoming_tools[tool] = incoming
    data["tools"] = _merge_missing(data.get("tools", {}), incoming_tools, "tools.", replace=replace)
    # Installation inputs can be shared; scheduler identity always remains the user's.
    if linked.msa is not None:
        incoming = linked.msa.model_dump(mode="json")
        data["msa"] = _merge_missing(data.get("msa") or {}, incoming, "msa.", replace=replace)
    project = _prepare(data, destination.parent, interactive=False, validate_installation=False)
    errors = [error for tool, settings in project.tools.items()
              for error in validate_tool_settings(tool, settings)]
    if project.msa is not None:
        from bindocracy.runs.msa import validate_msa_installation

        validate_msa_installation(project.msa)
    if errors:
        raise ValueError("Installation requires attention:\n- " + "\n- ".join(errors))
    project.images_dir.mkdir(parents=True, exist_ok=True)
    from bindocracy.provisioning.install import _lock

    destination.parent.mkdir(parents=True, exist_ok=True)
    with _lock(destination.parent, ".tools-install.lock"):
        save_environment(project.model_dump(mode="json"), destination, expected=before)
    return project, destination


def validate_environment(tool: str | None = None, project_path: Path | None = None) -> dict:
    """Explicit static validation; no downloads, job submission or runtime claims."""
    project, config = load_project(project_path, validate_installation=False)
    msa_selected = tool in (None, "msa") and project.msa is not None
    if tool is not None and tool not in project.tools and not msa_selected:
        raise ValueError(f"{tool} is not configured; use bindocracy tools install or tools link")
    if tool is None:
        selected = project.tools
    elif tool == "msa":
        selected = {}
    else:
        selected = {tool: project.tools[tool]}
    results = {name: validate_tool_settings(name, settings) for name, settings in selected.items()}
    if not selected and not msa_selected:
        raise ValueError("No tools are configured; use bindocracy tools install or tools link")
    issues = [issue for errors in results.values() for issue in errors]
    if msa_selected:
        from bindocracy.runs.msa import validate_msa_installation

        try:
            validate_msa_installation(project.msa)
        except (OSError, ValueError) as error:
            issues.append(str(error))
    if issues:
        raise ValueError("Installation requires attention:\n- " + "\n- ".join(issues))
    names = [*selected, *(["msa"] if msa_selected else [])]
    return {"project": str(config), "tools": names, "valid": True,
            "runtime_qualified": False, "model_inference_qualified": False,
            "qualification": "Static paths and SIF headers only; GPU execution and model inference are not tested."}
