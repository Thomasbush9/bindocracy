"""Create target-scoped campaigns with independent editable launch directories."""
from __future__ import annotations

import copy
import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from pydantic import Field

from bindocracy.config.models import ConfigModel
from bindocracy.launches.authoring import _write, authoring_settings, prepare_launch
from bindocracy.launches.models import CampaignDocument, safe_name
from bindocracy.onboarding.project import Project, _model_paths, _read_yaml
from bindocracy.onboarding.targets import load_target
from bindocracy.onboarding.templates import generator_tools, merge
from bindocracy.publication import publish_directory
from bindocracy.store import create_database
from bindocracy.tools import plugin_for


class CampaignOverrides(ConfigModel):
    """Partial values merged with the project's validated defaults."""

    target: str | None = None
    cluster: dict = Field(default_factory=dict)
    site: dict = Field(default_factory=dict)
    resources: dict = Field(default_factory=dict)
    tools: dict[str, dict] = Field(default_factory=dict)


def read_overrides(path: Path | None) -> CampaignOverrides:
    if path is None:
        return CampaignOverrides()
    path = path.expanduser().resolve()
    overrides = CampaignOverrides.model_validate(_read_yaml(path))
    for tool, settings in overrides.tools.items():
        _model_paths(plugin_for(tool).config_type, settings, path.parent)
    return overrides


@contextmanager
def _registration(project_dir: Path, directory: Path):
    """Serialize registry updates and stage bytes before publishing the campaign."""
    state = project_dir / ".bindocracy"
    if state.is_symlink():
        raise ValueError(f"Project registration directory must not be a symlink: {state}")
    state.mkdir(exist_ok=True)
    registry = state / "campaigns.json"
    lock = state / "campaigns.lock"
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    with os.fdopen(os.open(lock, flags, 0o600), "a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        if registry.is_symlink():
            raise ValueError(f"Campaign registry must not be a symlink: {registry}")
        roots = json.loads(registry.read_text()) if registry.exists() else []
        if not isinstance(roots, list) or any(not isinstance(root, str) or not Path(root).is_absolute() for root in roots):
            raise ValueError(f"Campaign registry must contain a JSON list of absolute roots: {registry}")
        if str(directory) not in roots:
            roots.append(str(directory))
        descriptor, filename = tempfile.mkstemp(prefix=".campaigns-", dir=state)
        pending = Path(filename)
        try:
            with os.fdopen(descriptor, "w") as destination:
                json.dump(roots, destination, indent=2)
                destination.write("\n")
                destination.flush()
                os.fsync(destination.fileno())
            yield
            os.replace(pending, registry)
        finally:
            pending.unlink(missing_ok=True)


def create_campaign(
    project: Project,
    project_path: Path,
    directory: Path,
    target_name: str,
    tools: tuple[str, ...] = (),
    binder_length: int | None = None,
    *,
    hotspots: tuple[str | int, ...] | None = None,
    overrides: CampaignOverrides | None = None,
    account: str | None = None,
    partition: str | None = None,
    site_override: dict | None = None,
    resource_override: dict | None = None,
) -> dict:
    """Publish a target-scoped database, run directory and optional launch configs."""
    directory = directory.expanduser().absolute()
    directory = directory.parent.resolve() / directory.name
    if os.path.lexists(directory):
        raise ValueError(f"{directory} already exists; choose a new campaign directory.")
    safe_name(directory.name)
    if len(set(tools)) != len(tools):
        raise ValueError("Select generators without duplicates.")
    unsupported = set(tools) - set(generator_tools())
    unconfigured = set(tools) - set(project.tools)
    if unsupported or unconfigured:
        raise ValueError(
            f"Unsupported generators: {', '.join(sorted(unsupported)) or 'none'}; "
            f"not configured by setup: {', '.join(sorted(unconfigured)) or 'none'}. "
            "Use bindocracy tools to configure tools, or bindocracy tools list."
        )
    if binder_length is not None and (type(binder_length) is not int or binder_length < 1):
        raise ValueError("binder_length must be a positive integer.")
    if tools and binder_length is None:
        raise ValueError("Selected generators require --binder-length.")
    overrides = overrides or CampaignOverrides()
    unknown = set(overrides.tools) - set(project.tools)
    if unknown:
        raise ValueError("Overrides refer to unconfigured tools: " + ", ".join(sorted(unknown)))
    target = load_target(project, target_name).model_dump(mode="json")
    if hotspots is not None:
        target["hotspots"] = hotspots
    cluster = merge(project.cluster.model_dump(mode="json") if project.cluster else {}, overrides.cluster)
    if account is not None:
        cluster["account"] = account
    if partition is not None:
        cluster["default_partition"] = partition
    common_resources = merge(project.resources.model_dump(mode="json"), overrides.resources)
    campaign = CampaignDocument.model_validate({
        "name": directory.name, "target": target, "project_config": project_path.resolve(),
        "cluster": cluster or None,
        "site": merge(merge(project.site.model_dump(mode="json") if project.site else {},
                            overrides.site), site_override or {}) or None,
        "resources": merge(common_resources, resource_override or {}),
    })
    snapshot = {}
    for tool, defaults in project.tools.items():
        settings = merge(copy.deepcopy(defaults), overrides.tools.get(tool, {}))
        resources = merge(project.resources.model_dump(mode="json"), defaults.get("resources", {}))
        resources = merge(resources, overrides.resources)
        resources = merge(resources, overrides.tools.get(tool, {}).get("resources", {}))
        resources = merge(resources, resource_override or {})
        cleaned = authoring_settings(tool, settings, campaign.target)
        base_resources = campaign.resources.model_dump(mode="json")
        specific = {key: value for key, value in resources.items() if base_resources.get(key) != value}
        if specific:
            cleaned["resources"] = specific
        snapshot[tool] = cleaned
    campaign = campaign.model_copy(update={"tools": snapshot})
    launches = {}
    warnings = []
    for tool in tools:
        launch, notes = prepare_launch(campaign, tool, binder_length=binder_length)
        launches[tool] = launch
        warnings.extend(f"{tool}: {note}" for note in notes)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bindocracy-", dir=directory.parent) as staging:
        root = Path(staging)
        _write(root / "campaign.yaml", campaign.model_dump(mode="json", exclude_none=True))
        (root / "launches").mkdir()
        (root / "runs").mkdir()
        create_database(root / "campaign.duckdb")
        for tool, launch in launches.items():
            _write(root / "launches" / tool / "config.yaml", launch.model_dump(mode="json", exclude_none=True))
        with _registration(project.project_dir, directory):
            publish_directory(root, directory)
    return {
        "directory": directory, "campaign": directory / "campaign.yaml",
        "database": directory / "campaign.duckdb", "runs": directory / "runs",
        "launches": {tool: directory / "launches" / tool / "config.yaml" for tool in launches},
        "tools": tools, "target": target_name, "source_project": project_path,
        "warnings": warnings,
        "readiness": {"static_status": "ready", "scheduler_status": "unknown",
                      "runs": [{"name": tool, "status": "ready", "checks": []} for tool in launches],
                      "checks": []},
    }
