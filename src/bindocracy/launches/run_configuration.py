"""Inlined run authoring documents; saving never prepares or submits an execution."""
from __future__ import annotations

import copy
import os
import tempfile
from pathlib import Path
from types import UnionType
from typing import Union, get_args, get_origin

import yaml
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from bindocracy.launches.authoring import (
    _inherited_settings,
    authoring_settings,
    effective_target,
    load_campaign,
)
from bindocracy.launches.models import LaunchConfig, safe_name
from bindocracy.launches.runs import (
    RunDocument,
    _directory,
    _prepare_run,
    _scorer_value,
    authored_lock,
    load_run,
)
from bindocracy.onboarding.project import _model_paths, _read_yaml
from bindocracy.onboarding.scorers import PRESETS, preset_settings
from bindocracy.onboarding.templates import EVALUATOR_TOOLS, generator_tools, merge
from bindocracy.pipelines.planning import _document
from bindocracy.publication import publish_directory


def _model_defaults(model, supplied):
    """Expose typed native defaults without validating science before editing."""
    result = {}
    for name, field in model.model_fields.items():
        if not field.is_required():
            result[name] = to_jsonable_python(field.get_default(call_default_factory=True))
        choices = (get_args(field.annotation) if get_origin(field.annotation) in (Union, UnionType)
                   else (field.annotation,))
        nested = next((kind for kind in choices if isinstance(kind, type) and issubclass(kind, BaseModel)), None)
        if nested is not None and (field.is_required() or isinstance(supplied.get(name), dict)):
            result[name] = _model_defaults(nested, supplied.get(name, {}))
    return result


def _without_generated_paths(value, directory):
    if isinstance(value, dict):
        return {key: _without_generated_paths(item, directory) for key, item in value.items()
                if not isinstance(item, (str, Path)) or not str(item).startswith(str(directory) + "/")}
    if isinstance(value, list):
        return [_without_generated_paths(item, directory) for item in value
                if not isinstance(item, (str, Path)) or not str(item).startswith(str(directory) + "/")]
    return value


def _settings_defaults(campaign, launch):
    from bindocracy.tools import plugin_for

    tool = launch["tool"]
    plugin = plugin_for(tool)
    settings = authoring_settings(tool, launch["settings"], campaign.target)
    defaults = _model_defaults(plugin.config_type, settings)
    if launch["stage"] == "design":
        # Use each tool's actual renderer for native sampling/scientific defaults,
        # but leave resource/model validation and heavy preflight to Save.
        target = effective_target(campaign, LaunchConfig.model_construct(**launch))
        with tempfile.TemporaryDirectory(prefix="bindocracy-editor-") as temporary:
            directory = Path(temporary)
            rendered, _, _ = plugin.authoring.render(
                target, settings, directory, launch["resources"], launch["binder_length"],
            )
            defaults = _without_generated_paths(merge(defaults, rendered), directory)
    return authoring_settings(tool, merge(defaults, settings), campaign.target)


def _default_launch(campaign, root, value, stage, binder_length):
    from bindocracy.tools import plugin_for

    base = root
    if isinstance(value, str):
        path = root / value
        if stage == "score" and value in PRESETS:
            tool, settings = preset_settings(value)
            value = {"tool": tool, "settings": settings}
            if tool == "function":
                value["resources"] = {"gpus": 0, "cpus": 1, "memory_gb": 1, "walltime": "00:10:00"}
        elif path.is_file():
            if path.is_symlink():
                raise ValueError("Tool configuration must not be a symlink")
            base = path.resolve().parent
            value = _read_yaml(path)
        else:
            value = {"tool": value}
    value = copy.deepcopy(value)
    tool = value["tool"]
    if tool not in (generator_tools() if stage == "design" else EVALUATOR_TOOLS):
        raise ValueError(f"{tool!r} is not a {stage} tool")
    supplied = value.get("settings", {})
    _model_paths(plugin_for(tool).config_type, supplied, base)
    inherited = merge(_inherited_settings(campaign, tool), supplied)
    launch = {
        "schema_version": 1, "tool": tool, "stage": stage,
        "binder_length": value.get("binder_length", binder_length) if stage == "design" else None,
        "hotspots": value.get("hotspots"),
        "cluster": merge(campaign.cluster.model_dump(mode="json"), value.get("cluster", {})),
        "resources": merge(merge(campaign.resources.model_dump(mode="json"), inherited.get("resources", {})),
                           value.get("resources", {})),
        "settings": inherited,
    }
    launch["settings"] = _settings_defaults(campaign, launch)
    return launch


def new_configuration(directory, name, *, generators=(), scorers=(), binder_length=None) -> dict:
    """Assemble editable native defaults without publishing or running preflight."""
    campaign, root = load_campaign(directory)
    campaign.require_execution()
    RunDocument.name_valid(name)
    if os.path.lexists(_directory(root, name)):
        raise ValueError(f"Run {name!r} already exists; choose a new name")
    if len(set(generators)) != len(generators) or len(set(scorers)) != len(scorers):
        raise ValueError("Repeated tool selections need distinct named entries")
    if set(generators) & set(scorers):
        raise ValueError("Generator and scorer stage names must be distinct")
    if generators and (type(binder_length) is not int or binder_length < 1):
        raise ValueError("binder_length must be an explicitly supplied positive integer")
    document = {"schema_version": 1, "name": name, "enabled": True, "generators": {}, "scorers": {}}
    for role, stage, selections in (("generators", "design", generators), ("scorers", "score", scorers)):
        for label in selections:
            safe_name(label)
            value = _scorer_value(root, label) if stage == "score" else label
            document[role][label] = _default_launch(campaign, root, value, stage, binder_length)
    document["orchestration"] = {key: value for key, value in _document(campaign, name, []).items()
                                 if key not in {"name", "source_run", "stages"}}
    document["orchestration"].update(deadline_mode="auto", queue_buffer_seconds=3600)
    return document


def _read_configuration(directory, name):
    campaign, _, _, document, launches = load_run(directory, name)
    result = document.model_dump(mode="json")
    for role in ("generators", "scorers"):
        result[role] = {label: launches[label].model_dump(mode="json") for label in getattr(document, role)}
        for launch in result[role].values():
            launch["settings"] = _settings_defaults(campaign, launch)
    return result, document


def read_configuration(directory, name) -> dict:
    """Read a resolved, inlined snapshot suitable for editing and stale checks."""
    _, root = load_campaign(directory)
    with authored_lock(root):
        base = _directory(root, name)
        if os.path.lexists(base / "execution.json"):
            raise ValueError("Submitted/executed runs cannot be edited; create a new named run")
        return _read_configuration(root, name)[0]


def save_configuration(directory, name, document: dict | Path, *, original=None) -> dict:
    """Create a run or replace an unexecuted draft after validating every input.

    Mapping paths are campaign-relative; a YAML path keeps its own document base.
    ``original`` is the unmodified snapshot returned by ``read_configuration``.
    """
    return _save_configuration(directory, name, document, original=original)


def _save_configuration(directory, name, document, *, original=None, binder_length=None):
    campaign, root = load_campaign(directory)
    base = _directory(root, name)
    if isinstance(document, dict):
        raw, path_base = copy.deepcopy(document), root
    else:
        source = Path(document).expanduser().resolve()
        raw, path_base = _read_yaml(source), source.parent
    with authored_lock(root):
        base = _directory(root, name)
        # Refuse even failed, incomplete or dangling-symlink execution receipts.
        if os.path.lexists(base / "execution.json"):
            raise ValueError("Submitted/executed runs cannot be edited; create a new named run")
        previous = None
        if original is None:
            if os.path.lexists(base):
                raise ValueError(f"Run {name!r} already exists; edit its YAML or choose a new name")
        else:
            current, previous = _read_configuration(root, name)
            if current != original:
                raise ValueError("Run configuration changed since it was opened; reopen before saving")
        prepared, launches = _prepare_run(campaign, name, raw, path_base, binder_length=binder_length)
        old_files = {"run.yaml", *previous.generators.values(), *previous.scorers.values()} if previous else set()
        files = {**{filename: launches[label].model_dump(mode="json")
                    for role in (prepared.generators, prepared.scorers) for label, filename in role.items()},
                 "run.yaml": prepared.model_dump(mode="json")}
        # Check the entire write set before replacing any file. Never claim an
        # unrelated user file when a newly named stage happens to collide with it.
        for filename in old_files | files.keys():
            path = base / filename
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f"Run configuration must be a regular file: {filename}")
            if filename not in old_files and os.path.lexists(path):
                raise ValueError(f"Refusing to replace unrelated run file: {filename}")
        serialized = {filename: yaml.safe_dump(value, sort_keys=False) for filename, value in files.items()}
        base.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".run-", dir=base.parent) as temporary:
            staging = Path(temporary)
            for filename, contents in serialized.items():
                with (staging / filename).open("w") as stream:
                    stream.write(contents)
                    stream.flush()
                    os.fsync(stream.fileno())
            if previous is None:
                publish_directory(staging, base)
            else:
                for filename in serialized:
                    os.replace(staging / filename, base / filename)
                for filename in old_files - files.keys():
                    (base / filename).unlink()
                directory_fd = os.open(base, os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
    return {"name": name, "config": str(base / "run.yaml"),
            "state": "EDITABLE" if prepared.enabled else "DISABLED", "submitted": False}
