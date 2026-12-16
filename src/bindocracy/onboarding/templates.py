"""Generator-owned campaign authoring, without launching or downloading anything."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml

from bindocracy.config.load import ConfigLoadError
from bindocracy.config.models import ResourceConfig, TargetConfig
from bindocracy.config.preflight import parse_hotspots, read_single_fasta


@dataclass(frozen=True)
class RuntimeField:
    path: str
    kind: str
    required: bool = True


class GeneratorTemplate(Protocol):
    runtime_fields: tuple[RuntimeField, ...]

    def render(
        self, target: TargetConfig, settings: dict, directory: Path,
        resources: dict, binder_length: int,
    ) -> tuple[dict, dict[str, Any], tuple[str, ...]]: ...


def generator_tools() -> tuple[str, ...]:
    from bindocracy.tools import plugin_for, registered_tools

    return tuple(tool for tool in registered_tools() if plugin_for(tool).authoring is not None)


def _authoring(tool: str) -> GeneratorTemplate:
    from bindocracy.tools import plugin_for

    authoring = plugin_for(tool).authoring
    if authoring is None:
        raise ValueError(f"{tool} is not a campaign-authoring binder generator")
    return authoring


EVALUATOR_TOOLS = ("scorer", "af3", "chai1", "of3_upstream", "function")


def installation_tools() -> tuple[str, ...]:
    """Tools whose installation settings can be registered by project setup."""
    return (*generator_tools(), *EVALUATOR_TOOLS)


def runtime_fields(tool: str) -> tuple[RuntimeField, ...]:
    if tool in EVALUATOR_TOOLS:
        from .scorers import evaluator_runtime_fields

        return evaluator_runtime_fields(tool)
    return _authoring(tool).runtime_fields


def lookup(mapping: dict, path: str) -> Any:
    current: Any = mapping
    for key in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def merge(base: dict, override: dict) -> dict:
    """Merge mappings without mutating either caller-owned document."""
    if not isinstance(base, dict) or not isinstance(override, dict):
        raise ConfigLoadError("Configuration sections must be mappings")
    result = dict(base)
    for key, value in override.items():
        previous = result.get(key)
        result[key] = merge(previous, value) if isinstance(previous, dict) and isinstance(value, dict) else value
    return result


def require_settings(settings: dict, *paths: str) -> None:
    missing = [path for path in paths if lookup(settings, path) in (None, "")]
    if missing:
        raise ValueError("Missing required settings: " + ", ".join(missing))


def render_template(
    tool: str, target: TargetConfig, settings: dict, directory: Path,
    resources: dict, binder_length: int,
) -> tuple[dict, dict[str, Any], tuple[str, ...]]:
    from bindocracy.tools import plugin_for

    authoring = _authoring(tool)
    if type(binder_length) is not int or binder_length < 1:
        raise ValueError("binder_length must be an explicitly supplied positive integer")
    if not directory.is_absolute():
        raise ValueError("campaign directory must be absolute")
    if not isinstance(settings, dict):
        raise ConfigLoadError(f"{tool} settings must be a mapping")
    require_settings(settings, *(field.path for field in authoring.runtime_fields if field.required))
    problems = []
    for field in authoring.runtime_fields:
        value = lookup(settings, field.path)
        if value is None:
            continue
        if field.kind == "text":
            if not isinstance(value, str) or not value.strip():
                problems.append(f"{field.path} must be nonempty text")
            continue
        if not isinstance(value, (str, Path)):
            problems.append(f"{field.path} must be a {field.kind} path")
            continue
        path = Path(value)
        if not path.is_absolute():
            problems.append(f"{field.path} must be absolute: {path}")
        elif field.kind == "file" and not path.is_file():
            problems.append(f"{field.path} is not an existing file: {path}")
        elif field.kind == "directory" and not path.is_dir():
            problems.append(f"{field.path} is not an existing directory: {path}")
    if problems:
        raise ValueError("\n".join(problems))
    # The caller has resolved project, tool, campaign and CLI precedence.
    effective_resources = ResourceConfig.model_validate(resources)
    defaults, files, warnings = authoring.render(
        target, settings, directory, effective_resources.model_dump(mode="json"), binder_length,
    )
    config = merge(defaults, settings)
    # Native documents have already incorporated supplied science. Their final
    # paths and contents must not be replaced by the source document references.
    for key, value in defaults.items():
        if isinstance(value, dict) and "template" in value:
            config[key] = merge(config[key], value)
    config["resources"] = effective_resources.model_dump(mode="json")
    model = plugin_for(tool).config_type.model_validate(config)
    return model.model_dump(mode="json"), files, warnings


def base_config(tool: str, target: TargetConfig, sampling: dict, resources: dict, *, version: int = 1) -> dict:
    return {"schema_version": version, "name": f"{target.name}-{tool}", "tool": tool,
            "sampling": sampling, "resources": resources}


def structure(target: TargetConfig, representation: str) -> Path:
    path = getattr(target, f"structure_{representation}")
    if path is None or not path.is_file():
        raise ValueError(f"target.structure_{representation} must name an existing {representation.upper()} structure")
    if not path.is_absolute():
        raise ValueError(f"target.structure_{representation} must be absolute")
    return path


def hotspot_numbers(target: TargetConfig) -> tuple[int, ...]:
    spots = parse_hotspots(target.hotspots)
    wrong = sorted({spot.chain for spot in spots if spot.chain and spot.chain != target.chain_id.upper()})
    if wrong:
        raise ValueError(f"target hotspots name other chains: {', '.join(wrong)}")
    return tuple(sorted({spot.number for spot in spots}))


def require_label_chain(target: TargetConfig) -> None:
    """Refuse ambiguous author-chain versus label-chain selection."""
    from biotite.structure.io import pdbx

    site = pdbx.CIFFile.read(structure(target, "cif")).block["atom_site"]
    if "auth_asym_id" not in site or "label_asym_id" not in site:
        raise ValueError("Target mmCIF needs author and label chain identifiers")
    chains = {
        str(label)
        for author, label in zip(
            site["auth_asym_id"].as_array(str),
            site["label_asym_id"].as_array(str),
            strict=True,
        )
        if str(author) == target.chain_id
    }
    if chains != {target.chain_id}:
        raise ValueError(
            f"Target author chain {target.chain_id!r} maps to label chain(s) {sorted(chains)}; "
            "this generator requires matching chain identifiers. Register a canonical "
            "target and explicitly remapped hotspots."
        )


def label_hotspots(target: TargetConfig, *, identity_required: bool = False) -> tuple[int, ...]:
    from bindocracy.tools.rfd4_proteina.preflight import _label_numbering

    numbers = hotspot_numbers(target)
    if not numbers:
        return ()
    mapping = _label_numbering(structure(target, "cif"), target.chain_id.upper())
    missing = sorted(set(numbers) - mapping.keys())
    if missing:
        raise ValueError(f"target hotspots absent from mmCIF author numbering: {missing}")
    labels = tuple(sorted(mapping[number] for number in numbers))
    if identity_required and any(mapping[number] != number for number in numbers):
        raise ValueError("This generator's existing preflight requires identical author and label hotspot numbering; register a canonical target with explicitly remapped hotspots, or use RFD4-Proteina, which maps author numbering.")
    return labels


def sequence(target: TargetConfig) -> str:
    return read_single_fasta(target.sequence_fasta)


def document(
    tool: str, key: str, default: dict, settings: dict, directory: Path,
    *, suffix: str = "yaml",
) -> tuple[dict, dict[str, Any]]:
    """Materialize supplied native science alongside target-derived defaults."""
    supplied = settings.get(key, {})
    if not isinstance(supplied, dict):
        raise ConfigLoadError(f"{key} must be a mapping")
    unknown = set(supplied) - {"template", "contents", "task_name"}
    if unknown:
        raise ValueError(f"Unknown {key} fields: {', '.join(sorted(unknown))}")
    native = default
    if supplied.get("template") is not None:
        source = Path(supplied["template"])
        if not source.is_file():
            raise ValueError(f"{key}.template is not an existing file: {source}")
        loaded = yaml.safe_load(source.read_text())
        if not isinstance(loaded, dict):
            raise ValueError(f"{key}.template must contain a mapping: {source}")
        native = merge(native, loaded)
    if supplied.get("contents") is not None:
        if not isinstance(supplied["contents"], dict):
            raise ValueError(f"{key}.contents must be a mapping")
        native = merge(native, supplied["contents"])
    filename = f"{tool}/{key}.{suffix}"
    return {"template": str(directory / filename), "contents": native}, {filename: native}


def require_value(actual: Any, expected: Any, field: str) -> None:
    if actual != expected:
        raise ValueError(f"{field} conflicts with the selected target or explicit binder_length: expected {expected!r}, got {actual!r}")
