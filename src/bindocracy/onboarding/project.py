"""Offline, project-local installation and Slurm defaults."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Literal, get_args

import typer
import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator

from bindocracy.assets import _check_sif
from bindocracy.campaign.models import Site
from bindocracy.config.load import ConfigLoadError
from bindocracy.config.models import ClusterConfig, ConfigModel, ResourceConfig
from bindocracy.runs.msa import MsaConfig, validate_msa_installation
from bindocracy.tools import plugin_for

CONFIG_NAME = "bindocracy.yaml"


class Project(ConfigModel):
    schema_version: Literal[1] = 1
    project_dir: Path
    images_dir: Path
    cluster: ClusterConfig | None = None
    site: Site | None = None
    resources: ResourceConfig = ResourceConfig(gpus=1, cpus=8, memory_gb=64, walltime="01:00:00")
    tools: dict[str, dict[str, Any]] = Field(default_factory=dict)
    msa: MsaConfig | None = None

    @field_validator("project_dir", "images_dir")
    @classmethod
    def absolute_directory(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("must be an absolute path")
        return value

    @field_validator("site")
    @classmethod
    def cpu_controller(cls, value: Site | None) -> Site | None:
        if value is not None and value.controller.gpus != 0:
            raise ValueError("site.controller.gpus must be 0: the controller is CPU-only")
        return value

    def require_execution(self) -> None:
        """Require real scheduler settings only when execution is requested."""
        if self.cluster is None or self.site is None:
            raise ValueError(
                "Execution requires cluster and site settings with actual Slurm accounts, "
                "partitions and resource limits; configure them with bindocracy tools init --config YAML"
            )


def _read_yaml(path: Path) -> dict:
    try:
        value = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigLoadError(f"Expected a YAML mapping in {path}")
    return value


def _get(data: dict, dotted: str) -> Any:
    value: Any = data
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _put(data: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for key in keys[:-1]:
        if key not in data:
            data[key] = {}
        if not isinstance(data[key], dict):
            raise ConfigLoadError(f"{key} must be a mapping")
        data = data[key]
    data[keys[-1]] = value


def _can_put(data: dict, dotted: str) -> bool:
    for key in dotted.split(".")[:-1]:
        value = data.get(key, {})
        if not isinstance(value, dict):
            return False
        data = value
    return True


def _missing(value: Any) -> bool:
    return value is None or isinstance(value, str) and not value.strip()


def _path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _node_local(path: str) -> bool:
    return "scratch" in path or path.endswith(("node_tmp_root", "work_root"))


def _model_paths(model: type[BaseModel], data: dict, base: Path, prefix: str = "") -> None:
    """Resolve supplied path fields without manufacturing scientific defaults."""
    for name, field in model.model_fields.items():
        if name not in data or data[name] is None:
            continue
        annotation = field.annotation
        choices = (annotation, *get_args(annotation))
        dotted = f"{prefix}{name}"
        if Path in choices and isinstance(data[name], (str, Path)):
            value = Path(data[name]).expanduser()
            if _node_local(name) and not value.is_absolute():
                raise ValueError(f"{dotted} must be an absolute node-local scratch path")
            # Node-local paths are lexical; never resolve/check them on the login host.
            data[name] = str(value if _node_local(name) else _path(value, base))
        elif isinstance(data[name], dict):
            nested = next((kind for kind in choices if isinstance(kind, type) and issubclass(kind, BaseModel)), None)
            if nested is not None:
                _model_paths(nested, data[name], base, dotted + ".")


def _tool_paths(tool: str, settings: dict, base: Path) -> None:
    from .templates import runtime_fields

    _model_paths(plugin_for(tool).config_type, settings, base)
    for field in runtime_fields(tool):
        value = _get(settings, field.path)
        if (field.kind in {"file", "directory"} and isinstance(value, (str, Path))
                and not _missing(value) and not _node_local(field.path)):
            _put(settings, field.path, str(_path(value, base)))


def _setup_paths(data: dict, base: Path) -> dict:
    """Resolve each partial document before combining documents from different directories."""
    from .templates import installation_tools

    for field in ("project_dir", "images_dir"):
        if isinstance(data.get(field), (str, Path)) and not _missing(data[field]):
            data[field] = _path(data[field], base)
    if isinstance(data.get("tools"), dict):
        for tool, settings in data["tools"].items():
            if tool in installation_tools() and isinstance(settings, dict):
                _tool_paths(tool, settings, base)
    if isinstance(data.get("msa"), dict):
        _model_paths(MsaConfig, data["msa"], base)
    return data


def _overlay(base: dict, updates: dict) -> dict:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _overlay(base[key], value)
        else:
            base[key] = value
    return base


def _validation_errors(error: ValidationError, *, ignore_missing: bool = False) -> list[str]:
    return [f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()
            if not (ignore_missing and item["type"] == "missing")]


def validate_tool_settings(tool: str, settings: dict, *, validate_installation: bool = True) -> list[str]:
    """Check declared installation inputs, never execute or inspect model weights."""
    from .templates import installation_tools, runtime_fields

    if tool not in installation_tools():
        return [f"tools.{tool}: unsupported tool; choose from {', '.join(installation_tools())}"]
    if not isinstance(settings, dict):
        return [f"tools.{tool}: expected a mapping"]
    errors = []
    try:
        plugin_for(tool).config_type.model_validate(settings)
    except ValidationError as error:
        errors.extend(_validation_errors(error, ignore_missing=True))
    for section, values in settings.items():
        if isinstance(values, dict):
            for name, value in values.items():
                if _node_local(name) and isinstance(value, (str, Path)) and not Path(value).expanduser().is_absolute():
                    errors.append(f"{section}.{name}: node-local scratch must be absolute")
    for field in runtime_fields(tool) if validate_installation else ():
        value = _get(settings, field.path)
        if _missing(value):
            if field.required:
                errors.append(f"{field.path}: required installation setting is missing")
            continue
        if field.kind == "text":
            if not isinstance(value, str):
                errors.append(f"{field.path}: expected text")
            elif _node_local(field.path) and not Path(value).expanduser().is_absolute():
                errors.append(f"{field.path}: node-local scratch must be absolute")
            continue
        if not isinstance(value, (str, Path)):
            errors.append(f"{field.path}: expected a path")
            continue
        path = Path(value)
        if _node_local(field.path):
            if not path.is_absolute():
                errors.append(f"{field.path}: node-local scratch must be absolute")
            continue
        try:
            valid = path.is_file() if field.kind == "file" else path.is_dir()
            if not valid or not os.access(path, os.R_OK):
                errors.append(f"{field.path}: expected a readable {field.kind}: {path}")
            elif field.kind == "file" and (field.path.endswith("container") or path.suffix.lower() == ".sif"):
                with path.open("rb") as stream:
                    _check_sif(stream.read(42))
        except (OSError, ValueError) as error:
            errors.append(f"{field.path}: {error}")
    return [f"tools.{tool}.{error}" for error in errors]


def find_project(path: Path | None = None) -> Path | None:
    """Find configuration without confusing an invalid project with an absent one."""
    if path is not None:
        candidate = Path(path).expanduser().absolute()
        if candidate.is_dir():
            candidate /= CONFIG_NAME
        if not candidate.is_file():
            raise FileNotFoundError(f"Project configuration not found: {candidate}; run bindocracy setup")
        return candidate
    cwd = Path.cwd()
    local = next((parent / CONFIG_NAME for parent in (cwd, *cwd.parents)
                  if os.path.lexists(parent / CONFIG_NAME)), None)
    if local is not None:
        return local
    from .environment import user_config_path

    global_config = user_config_path()
    return global_config if os.path.lexists(global_config) else None


def _prepare(data: dict, base: Path, *, interactive: bool, validate_installation: bool = True,
             setup_defaults: bool = False) -> Project:
    from .templates import installation_tools, runtime_fields

    new_images = setup_defaults and _missing(data.get("images_dir"))
    if setup_defaults:
        if _missing(data.get("project_dir")):
            data["project_dir"] = base
        if new_images and isinstance(data["project_dir"], (str, Path)):
            data["images_dir"] = _path(data["project_dir"], base) / "images"
        data.setdefault("tools", {})
        if isinstance(data.setdefault("site", {}), dict):
            data["site"].setdefault("max_workers", 1)
            data["site"].setdefault("max_total_gpus", 1)
            controller = data["site"].setdefault("controller", {})
            if isinstance(controller, dict):
                for key, value in {"cpus": 1, "memory_gb": 2, "walltime": "02:00:00"}.items():
                    controller.setdefault(key, value)
    data.setdefault("schema_version", 1)
    if isinstance(data.get("resources", {}), dict):
        data["resources"] = {
            **Project.model_fields["resources"].default.model_dump(mode="json"),
            **data.get("resources", {}),
        }
    if setup_defaults:
        data.setdefault("cluster", {})
        data.setdefault("site", {})
    if isinstance(data.get("cluster"), dict):
        data["cluster"].setdefault("executor", "slurm")
    if isinstance(data.get("site"), dict):
        controller = data["site"].setdefault("controller", {})
        if isinstance(controller, dict):
            controller.setdefault("gpus", 0)
    required = ("project_dir", "images_dir", "cluster.account", "cluster.default_partition",
                "site.controller.account", "site.controller.partition", "site.controller.cpus",
                "site.controller.memory_gb", "site.controller.walltime", "site.max_workers", "site.max_total_gpus")
    for field in required:
        if (setup_defaults and field == "site.controller.account"
                and _can_put(data, field) and _missing(_get(data, field))):
            _put(data, field, _get(data, "cluster.account"))
        if interactive and _can_put(data, field) and _missing(_get(data, field)):
            kind = int if field.endswith((".cpus", ".memory_gb", ".max_workers", ".max_total_gpus")) else str
            _put(data, field, typer.prompt(field, type=kind))
    if interactive and "tools" not in data:
        selected = typer.prompt("Tools (comma-separated): " + ", ".join(installation_tools()))
        data["tools"] = {name.strip(): {} for name in selected.split(",") if name.strip()}
    errors = []
    for field in ("project_dir", "images_dir"):
        if isinstance(data.get(field), (str, Path)) and not _missing(data[field]):
            data[field] = _path(data[field], base)
    tools = data.get("tools", {})
    if isinstance(tools, dict):
        for tool, settings in tools.items():
            if tool not in installation_tools() or not isinstance(settings, dict):
                errors.extend(validate_tool_settings(tool, settings))
                continue
            for field in runtime_fields(tool):
                if not _can_put(settings, field.path):
                    continue
                value = _get(settings, field.path)
                if validate_installation and _missing(value) and field.path.endswith("container") and isinstance(data.get("images_dir"), Path):
                    root = data["images_dir"]
                    matches = {p.resolve() for p in (root / f"{tool}.sif", root / tool / f"{tool}.sif") if p.is_file()}
                    if len(matches) == 1:
                        _put(settings, field.path, str(matches.pop()))
                    elif len(matches) > 1 and not interactive:
                        errors.append(f"tools.{tool}.{field.path}: ambiguous canonical images: "
                                      + ", ".join(str(path) for path in sorted(matches))
                                      + "; supply an explicit path")
                if interactive and field.required and _missing(_get(settings, field.path)):
                    _put(settings, field.path, typer.prompt(f"tools.{tool}.{field.path}"))
            try:
                _tool_paths(tool, settings, base)
            except ValueError as error:
                errors.append(f"tools.{tool}: {error}")
            errors.extend(validate_tool_settings(tool, settings, validate_installation=validate_installation))
    try:
        if isinstance(data.get("msa"), dict):
            _model_paths(MsaConfig, data["msa"], base)
        project = Project.model_validate(data)
        if validate_installation and project.msa is not None:
            validate_msa_installation(project.msa)
    except ValueError as error:
        errors.extend(_validation_errors(error) if isinstance(error, ValidationError) else [str(error)])
        project = None
    images = data.get("images_dir")
    if (validate_installation and isinstance(images, Path)
            and not (setup_defaults and not os.path.lexists(images))
            and (not images.is_dir() or not os.access(images, os.R_OK))):
        errors.append(f"images_dir: expected a readable existing directory: {images}")
    destination = data.get("project_dir")
    if isinstance(destination, Path) and destination.exists() and not destination.is_dir():
        errors.append(f"project_dir: expected a directory: {destination}")
    if errors:
        raise ValueError("Project setup requires attention:\n- " + "\n- ".join(dict.fromkeys(errors)))
    assert project is not None
    return project


def load_project(path: Path | None = None, *, validate_installation: bool = True) -> tuple[Project, Path]:
    config = find_project(path)
    if config is None:
        raise FileNotFoundError("No project or user environment; run bindocracy tools init --cache PATH")
    data = _read_yaml(config)
    from .environment import user_config_path

    if config.resolve() == user_config_path().resolve() and os.environ.get("BINDOCRACY_CACHE"):
        data["images_dir"] = Path(os.environ["BINDOCRACY_CACHE"]).expanduser().resolve()
    return _prepare(data, config.parent, interactive=False,
                    validate_installation=validate_installation), config


def setup(config: Path | None = None, project_dir: Path | None = None,
          interactive: bool = False, overrides: dict | None = None) -> tuple[Project, Path]:
    source = Path(config).expanduser().resolve() if config is not None else None
    if source is None:
        existing = find_project(project_dir) if project_dir is not None and (Path(project_dir).expanduser() / CONFIG_NAME).is_file() else (find_project() if project_dir is None else None)
        if existing is not None:
            if not overrides:
                return load_project(existing)
            source = existing
    base = source.parent if source is not None else Path.cwd()
    data = _setup_paths(_read_yaml(source), base) if source is not None else {}
    if project_dir is not None:
        data["project_dir"] = Path(project_dir).expanduser().absolute()
    for field, value in (overrides or {}).items():
        _put(data, field, value)
    destination_dir = data.get("project_dir", base)
    if isinstance(destination_dir, (str, Path)):
        existing = _path(destination_dir, base) / CONFIG_NAME
        if existing.is_file() and existing != source:
            previous = _setup_paths(_read_yaml(existing), existing.parent)
            data = _overlay(previous, data)
            if source is None:
                source = existing
    project = _prepare(data, base, interactive=interactive, setup_defaults=True)
    destination = project.project_dir / CONFIG_NAME
    if destination.is_symlink():
        raise FileExistsError(f"Refusing project configuration symlink: {destination}")
    if os.path.lexists(destination) and source is None:
        raise FileExistsError(f"Refusing to replace {destination}; pass --config explicitly to reconfigure")
    project.project_dir.mkdir(parents=True, exist_ok=True)
    project.images_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=project.project_dir, prefix=".setup-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yaml.safe_dump(project.model_dump(mode="json"), stream, sort_keys=False)
            stream.flush()
            os.fsync(stream.fileno())
            if source is None:
                os.link(temporary, destination)
            else:
                temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return project, destination
