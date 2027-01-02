"""Authored campaign runs over the existing persistent native pipeline controller."""
from __future__ import annotations

import copy
import fcntl
import json
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, field_validator, model_validator

from bindocracy.campaign import control
from bindocracy.config.models import ConfigModel
from bindocracy.launches.authoring import (
    _inherited_settings,
    authoring_settings,
    effective_target,
    load_campaign,
    prepare_launch,
    publish_launch,
)
from bindocracy.launches.execution import completed_run
from bindocracy.launches.models import LaunchConfig, safe_name
from bindocracy.launches.run_budget import resolve_budget
from bindocracy.onboarding.model_inventory import scorer_models
from bindocracy.onboarding.project import _model_paths, _read_yaml, validate_tool_settings
from bindocracy.onboarding.scorers import PRESETS, preset_settings, validate_protocol
from bindocracy.onboarding.templates import EVALUATOR_TOOLS, generator_tools, merge
from bindocracy.pipelines.execution import pipeline_status, submit_pipeline
from bindocracy.pipelines.models import Pipeline
from bindocracy.pipelines.planning import (
    _document,
    _publish,
    current_plan,
    load_pipeline,
    plan_pipeline,
)
from bindocracy.pipelines.wiring import wire
from bindocracy.store.records import canonical_json, sha256_text
from bindocracy.tools import plugin_for


class RunDocument(ConfigModel):
    schema_version: Literal[1] = 1
    name: str
    enabled: bool = True
    generators: dict[str, str] = Field(min_length=1)
    scorers: dict[str, str] = Field(min_length=1)
    orchestration: dict = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def name_valid(cls, value):
        safe_name(value)
        if value == "all" or re.fullmatch(r"r[0-9]{4,}", value):
            raise ValueError("Run names cannot be 'all' or reserved native rNNNN identities")
        return value

    @model_validator(mode="after")
    def distinct_tools(self):
        if self.generators.keys() & self.scorers.keys():
            raise ValueError("Generator and scorer stage names must be distinct")
        for name, filename in {**self.generators, **self.scorers}.items():
            safe_name(name)
            if name == "source":
                raise ValueError("Stage name 'source' is reserved")
            path = Path(filename)
            if path.name != filename or path.suffix not in {".yaml", ".yml"} or filename == "run.yaml":
                raise ValueError("Per-tool configurations must be YAML files directly inside the run")
        if len({*self.generators.values(), *self.scorers.values()}) != len(self.generators) + len(self.scorers):
            raise ValueError("Each stage requires its own tool YAML")
        return self


@contextmanager
def authored_lock(root):
    folder = root / ".bindocracy"
    folder.mkdir(exist_ok=True)
    with (folder / "authored.lock").open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def _directory(root, name):
    safe_name(name)
    base = root / "runs" / name
    if base.is_symlink() or base.parent.is_symlink():
        raise ValueError("Authored run directories must not be symlinks")
    return base


def installed_tools(directory):
    campaign, root = load_campaign(directory)
    roles = {"generators": generator_tools(), "scorers": EVALUATOR_TOOLS}
    inherited = {
        tool: _inherited_settings(campaign, tool)
        for tools in roles.values() for tool in tools
    }
    result = {
        role: [tool for tool in tools
               if tool == "function" or not validate_tool_settings(tool, inherited[tool])]
        for role, tools in roles.items()
    }
    inventories = {}

    def models(settings):
        runtime = settings.get("runtime", {})
        weights = str(runtime.get("weights", ""))
        if weights not in inventories:
            inventories[weights] = {row["name"]: row for row in scorer_models(runtime)}
        return inventories[weights]

    def selectable(tool, settings):
        if tool != "scorer":
            return True
        model = settings.get("model", {})
        row = models(settings).get(model.get("name"))
        # The scorer driver uses mini when a legacy Protenix protocol omits variant.
        return row is not None and (
            row["name"] != "protenix" or (model.get("variant") or "mini") in row["variants"]
        )

    result["scorer_models"] = (
        list(models(inherited["scorer"]).values()) if "scorer" in result["scorers"] else []
    )
    choices = []
    local_names = set()
    for path in sorted((root / "scorers").glob("*/config.yaml")):
        local_names.add(path.parent.name)
        launch = LaunchConfig.model_validate(_read_yaml(path))
        if launch.tool not in EVALUATOR_TOOLS or launch.stage != "score":
            continue
        settings = copy.deepcopy(launch.settings)
        _model_paths(plugin_for(launch.tool).config_type, settings, path.parent)
        settings = merge(inherited[launch.tool], settings)
        if not validate_tool_settings(launch.tool, settings) and selectable(launch.tool, settings):
            choices.append(path.parent.name)
    for preset in PRESETS:
        if preset in local_names:
            continue
        tool, settings = preset_settings(preset)
        if tool in result["scorers"] and selectable(tool, merge(inherited[tool], settings)):
            choices.append(preset)
    result["scorer_choices"] = choices
    return result


def _launch(campaign, value, stage, base, *, binder_length=None):
    """Resolve every path relative to the document that supplied it, once."""
    if isinstance(value, str):
        path = base / value
        if stage == "score" and value in PRESETS:
            tool, settings = preset_settings(value)
            value = {"tool": tool, "settings": settings}
            if tool == "function":
                value["resources"] = {"gpus": 0, "cpus": 1, "memory_gb": 1, "walltime": "00:10:00"}
        elif path.is_file():
            base = path.resolve().parent
            value = _read_yaml(path)
        else:
            value = {"tool": value}
    if not isinstance(value, dict):
        raise ValueError("Each tool must be a configuration mapping, YAML path or installed tool name")  # noqa: TRY004 -- malformed YAML is a user configuration error
    value = copy.deepcopy(value)
    if "settings" in value:
        unknown = set(value) - LaunchConfig.model_fields.keys()
        if unknown:
            raise ValueError(f"Unknown launch configuration fields: {', '.join(sorted(unknown))}")
        if value.get("schema_version", 1) != 1:
            raise ValueError("Unsupported launch schema_version")
    tool = value.get("tool")
    choices = generator_tools() if stage == "design" else EVALUATOR_TOOLS
    if tool not in choices:
        raise ValueError(f"{tool!r} is not a {stage} tool; choose from {', '.join(choices)}")
    if value.get("stage", stage) != stage:
        raise ValueError(f"{tool}: stage must be {stage}")
    settings = value.get("settings")
    if settings is None:
        settings = {key: val for key, val in value.items()
                    if key not in {"stage", "binder_length", "hotspots", "cluster", "enabled"}}
    _model_paths(plugin_for(tool).config_type, settings, base)
    inherited = merge(_inherited_settings(campaign, tool), settings)
    problems = validate_tool_settings(tool, inherited)
    if problems:
        raise ValueError(f"{tool} is not installed/configured for this run. Use bindocracy tools: " + "; ".join(problems))
    cluster = value.get("cluster", {})
    with tempfile.TemporaryDirectory(prefix="bindocracy-run-tool-") as temporary:
        supplied = Path(temporary) / "tool.yaml"
        supplied.write_text(yaml.safe_dump(settings, sort_keys=False))
        launch, _ = prepare_launch(
            campaign, tool, config=supplied,
            binder_length=value.get("binder_length", binder_length) if stage == "design" else None,
            hotspots=value.get("hotspots"), resource_override=value.get("resources"),
            account=cluster.get("account"), partition=cluster.get("default_partition"),
        )
    if value.get("cluster"):
        launch = LaunchConfig.model_validate({**launch.model_dump(mode="json"),
                                              "cluster": merge(launch.cluster.model_dump(mode="json"), value["cluster"])})
    if stage == "score":
        validate_protocol(tool, launch.settings, launch.resources)
    return launch


def _scorer_value(root, name):
    path = root / "scorers" / safe_name(name) / "config.yaml"
    return str(path) if path.is_file() else name


def new_run(directory, name, *, config=None, generators=(), scorers=(), binder_length=None):
    from bindocracy.launches.run_configuration import _save_configuration

    _, root = load_campaign(directory)
    if len(set(generators)) != len(generators) or len(set(scorers)) != len(scorers):
        raise ValueError("Repeated tool selections need distinct named entries in --config RUN.yaml")
    raw = config if config is not None else {
        "generators": {tool: {"tool": tool, "binder_length": binder_length} for tool in generators},
        "scorers": {scorer: _scorer_value(root, scorer) for scorer in scorers},
    }
    return _save_configuration(root, name, raw, binder_length=binder_length)


def _prepare_run(campaign, name, raw, path_base, *, binder_length=None):
    campaign.require_execution()
    if raw.get("name", name) != name:
        raise ValueError("Run name differs from the requested directory")
    if set(raw) - {"schema_version", "name", "enabled", "generators", "scorers", "orchestration"}:
        raise ValueError("Unknown run configuration fields")
    resolved = {}
    groups = {}
    for role, stage in (("generators", "design"), ("scorers", "score")):
        values = raw.get(role, {})
        if not isinstance(values, dict) or not values:
            raise ValueError("A run requires at least one generator and one scorer")
        groups[role] = {}
        for label, value in values.items():
            safe_name(label)
            if label in resolved:
                raise ValueError("Generator and scorer stage names must be distinct")
            resolved[label] = _launch(campaign, value, stage, path_base, binder_length=binder_length)
            groups[role][label] = label + ".yaml"
    document = RunDocument.model_validate({
        **{key: value for key, value in raw.items() if key not in {"generators", "scorers"}},
        "name": name, **groups,
    })
    # Populate editable dependencies as well as per-tool defaults; ambiguity is
    # rejected before publication rather than silently choosing a scientific input.
    document = document.model_copy(update={"orchestration": _pipeline(campaign, document, resolved, name)})
    return document, resolved


def _pipeline(campaign, document, launches, name):
    groups = {}
    stages = []
    for label in document.generators:
        stages.append({"name": label, "launch": label, "source": None})
        key = canonical_json(effective_target(campaign, launches[label]).model_dump(mode="json"))
        groups.setdefault(key, []).append(label)
    for index, sources in enumerate(groups.values(), 1):
        for label in document.scorers:
            stage_name = label if len(groups) == 1 else f"{label}-context{index}"
            stages.append({"name": stage_name, "launch": label,
                           "source": sources[0] if len(sources) == 1 else None,
                           "sources": sources if len(sources) > 1 else [],
                           "after": list(document.generators)})
    native = _document(campaign, name, stages)
    native.update(copy.deepcopy(document.orchestration))
    native.setdefault("deadline_mode", "auto")
    native.setdefault("queue_buffer_seconds", 3600)
    native["name"] = name
    if native.get("source_run") or native.get("selection_name"):
        raise ValueError("Authored generator/scorer runs cannot replace their candidate sources")
    if {stage["launch"] for stage in native["stages"]} != launches.keys():
        raise ValueError("Orchestration must use every configured generator and scorer")
    by_name = {stage["name"]: launches[stage["launch"]] for stage in native["stages"]}
    if native["deadline_mode"] == "auto":
        # Editor stages need not carry stale, manually copied deadline fields.
        native, _ = resolve_budget(campaign, native, by_name)
    wired = wire(native, by_name)
    resolved, _ = resolve_budget(campaign, wired, by_name)
    Pipeline.model_validate(resolved)
    return resolved


def load_run(directory, name):
    campaign, root = load_campaign(directory)
    base = _directory(root, name)
    path = base / "run.yaml"
    if path.is_symlink():
        raise ValueError("Run configuration must not be a symlink")
    document = RunDocument.model_validate(_read_yaml(path))
    if document.name != name:
        raise ValueError("Run name differs from its directory")
    launches = {}
    for role, expected in ((document.generators, "design"), (document.scorers, "score")):
        for label, filename in role.items():
            source = base / filename
            if source.is_symlink():
                raise ValueError("Tool configuration must not be a symlink")
            launch = LaunchConfig.model_validate(_read_yaml(source))
            if launch.stage != expected:
                raise ValueError(f"{label}: expected {expected} stage")
            settings = copy.deepcopy(launch.settings)
            _model_paths(plugin_for(launch.tool).config_type, settings, source.parent)
            settings = authoring_settings(launch.tool, merge(_inherited_settings(campaign, launch.tool), settings), campaign.target)
            launches[label] = launch.model_copy(update={"settings": settings})
    return campaign, root, base, document, launches


def _fingerprint(document, launches):
    # Enablement controls admission, not the scientific identity of an execution.
    return sha256_text(canonical_json({"run": document.model_dump(mode="json", exclude={"enabled"}),
                                      "tools": {key: val.model_dump(mode="json") for key, val in launches.items()}}))


def publish_native(root, name, document, launches):
    """Idempotently publish generated native inputs; never overwrite any differing file."""
    native = copy.deepcopy(document)
    native["name"] = name
    for stage in native["stages"]:
        label = stage["launch"]
        stage["launch"] = f"{name}-{label}"
        destination = root / "launches" / stage["launch"]
        if destination.exists():
            if LaunchConfig.model_validate(_read_yaml(destination / "config.yaml")) != launches[label]:
                raise ValueError("Generated native launch differs from its frozen authored inputs")
        else:
            publish_launch(destination, launches[label])
    base = root / "pipelines" / name
    if base.exists():
        if Pipeline.model_validate(_read_yaml(base / "pipeline.yaml")) != Pipeline.model_validate(native):
            raise ValueError("Generated native pipeline differs from its frozen authored inputs")
    else:
        _publish(base, native)
    if (base / "current.json").exists():
        return current_plan(root, name)
    plan = plan_pipeline(root, name)
    return Path(plan["plan_dir"]) / "plan.json"


def dispatch_pipeline(path, *, scheduler=None):
    plan = load_pipeline(path)
    status = pipeline_status(path, scheduler=scheduler)
    # The native controller resumes only its own recorded stage identities.
    # Failed science/unknown submissions are never replaced by another job.
    if status["state"] in {"BLOCKED", "FAILED", "DEADLINE", "PREPARATION_FAILED", "UNKNOWN"}:
        return status
    return submit_pipeline(path, plan["digest"], resume=status["state"] == "STOPPED", scheduler=scheduler)


def _completion_state(root, observed):
    # A controller journal or a hand-written DONE file is not ingestion proof.
    done = bool(observed["stages"])
    for stage in observed["stages"]:
        if stage["state"] != "COMPLETED" or not stage.get("run_id"):
            done = False
            continue
        try:
            identity = completed_run(root, stage["run_id"])
            if stage.get("database_run_id") != identity["database_run_id"]:
                raise ValueError("Native stage database identity differs from its ingestion")
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            done = False
            stage.update(state="BLOCKED", error=str(error))
            observed["state"] = "BLOCKED"
    return "DONE" if done else observed["state"]


def run_authored(directory, name, *, scheduler=None):
    _, root = load_campaign(directory)
    with authored_lock(root):
        campaign, root, base, document, launches = load_run(root, name)
        if not document.enabled:
            return {"name": name, "state": "DISABLED", "stages": [], "submitted": False}
        campaign.require_execution()
        fingerprint = _fingerprint(document, launches)
        receipt = base / "execution.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["fingerprint"] != fingerprint:
                raise ValueError(f"Run {name} changed after dispatch; restore its YAML or author a new run name")
            path = Path(saved["plan"])
        else:
            native = _pipeline(campaign, document, launches, name)
            native_name = "run-" + fingerprint.removeprefix("sha256:")[:24]
            path = publish_native(root, native_name, native, launches)
            control._atomic(receipt, {"name": name, "fingerprint": fingerprint, "plan": str(path)})
        result = dispatch_pipeline(path, scheduler=scheduler)
        observed = pipeline_status(path, scheduler=scheduler)
        return {**result, "name": name, "state": _completion_state(root, observed),
                "stages": observed["stages"], "config": str(base / "run.yaml")}


def run_campaign(directory, name, *, scheduler=None):
    _, root = load_campaign(directory)
    names = [name] if name != "all" else sorted(path.parent.name for path in (root / "runs").glob("*/run.yaml"))
    if not names:
        raise ValueError("No authored runs. Create one with bindocracy new-run NAME")
    return {"runs": [run_authored(root, value, scheduler=scheduler) for value in names]}


def add_campaign_scorer(directory, name, *, config=None, preset=None):
    campaign, root = load_campaign(directory)
    campaign.require_execution()
    safe_name(name)
    if (config is None) == (preset is None):
        raise ValueError("Choose --config TOOL.yaml or an explicit --preset")
    source = Path(config).expanduser().resolve() if config else None
    launch = _launch(campaign, str(source) if source else preset, "score", root)
    destination = root / "scorers" / name
    if destination.parent.is_symlink() or destination.is_symlink():
        raise ValueError("Scorer directories must not be symlinks")
    publish_launch(destination, launch)
    return {"name": name, "tool": launch.tool, "config": str(destination / "config.yaml"), "submitted": False}


def load_scorer(directory, name):
    campaign, root = load_campaign(directory)
    path = root / "scorers" / safe_name(name) / "config.yaml"
    if path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink():
        raise ValueError("Scorer configurations must not be symlinks")
    return _launch(campaign, str(path), "score", root)
