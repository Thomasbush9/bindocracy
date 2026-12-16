"""Editable project scoring protocols, authored without downloading or submitting."""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path

from pydantic import ValidationError

from bindocracy.config.models import CPUResourceConfig
from bindocracy.launches.authoring import (
    _evaluator_authoring_model,
    _launch_directory,
    authoring_settings,
    load_campaign,
    load_launch,
    publish_launch,
)
from bindocracy.launches.models import LaunchConfig, safe_name
from bindocracy.onboarding.project import (
    _model_paths,
    _read_yaml,
    load_project,
    validate_tool_settings,
)
from bindocracy.onboarding.templates import EVALUATOR_TOOLS, RuntimeField, merge
from bindocracy.paths import DRIVER_ROOT
from bindocracy.tools import plugin_for

PRESETS = (
    "sequence", "boltz2-smoke", "boltz1-smoke", "af2-smoke", "esmfold2-smoke",
    "protenix-mini-smoke", "protenix-base-smoke", "promera-smoke",
    "chai1-smoke", "of3-upstream-smoke", "epitope", "weighted-objective",
)


_EVALUATOR_RUNTIME_FIELDS = {
    "scorer": (
        RuntimeField("runtime.container", "file"),
        RuntimeField("runtime.weights", "directory"),
        RuntimeField("runtime.exec_wrapper", "file"),
        RuntimeField("runtime.scratch", "text"),
        RuntimeField("runtime.dev_source", "directory", False),
        RuntimeField("driver.script", "file", False),
    ),
    "af3": (
        RuntimeField("runtime.container", "file"),
        RuntimeField("runtime.model_dir", "directory"),
        RuntimeField("runtime.work_root", "text"),
        RuntimeField("driver_script", "file", False),
    ),
    "chai1": (
        RuntimeField("runtime.container", "file"),
        RuntimeField("runtime.scratch", "text"),
        RuntimeField("runtime.msa_directory", "directory", False),
        RuntimeField("driver_script", "file", False),
    ),
    "of3_upstream": (
        RuntimeField("runtime.container", "file"),
        RuntimeField("runtime.checkpoint", "file"),
        RuntimeField("runtime.work_root", "text"),
        RuntimeField("driver_script", "file", False),
    ),
    "function": (
        RuntimeField("function.script", "file", False),
        RuntimeField("function.container", "file", False),
        RuntimeField("function.kit_lock", "file", False),
    ),
}


def evaluator_runtime_fields(tool: str) -> tuple[RuntimeField, ...]:
    """Installation inputs only; scratch/work roots are lexical node-local paths."""
    return _EVALUATOR_RUNTIME_FIELDS[tool]


def preset_settings(preset: str) -> tuple[str, dict]:
    """Smoke protocols are explicit authoring choices, never submission defaults."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown scoring preset {preset!r}; choose from {', '.join(PRESETS)}")
    if preset in {"sequence", "epitope"}:
        return "function", {"builtin": preset, "metric_inputs": {}, "missing_metrics": "error"}
    if preset == "weighted-objective":
        return "function", {
            "function": {
                "name": "weighted_objective",
                "script": str(DRIVER_ROOT / "functions/weighted_objective.py"),
                "inputs": [], "required_metrics": [],
                "metrics": {"objective_loss": {
                    "direction": "min",
                    "description": "User-weighted sum of explicitly bound metric inputs.",
                }},
            },
            "metric_inputs": {}, "missing_metrics": "error",
        }
    common = {"readers": {"complex": True}, "sharding": {"jobs": 1}}
    if preset == "chai1-smoke":
        return "chai1", {**common, "protocol": {
            "num_trunk_recycles": 3, "num_diffn_timesteps": 200,
            "num_diffn_samples": 1, "num_trunk_samples": 1,
            "recycle_msa_subsample": 0, "seed": 42, "use_esm_embeddings": True,
            "use_target_msa": False, "low_memory": True,
        }}
    if preset == "of3-upstream-smoke":
        return "of3_upstream", {**common, "protocol": {
            "num_diffusion_samples": 1, "seed": 42,
            "use_target_msa": False, "use_msa_server": False,
        }}
    name = preset.removesuffix("-smoke")
    variant = None
    if name.startswith("protenix-"):
        name, variant = name.split("-", 1)
    model = {"name": name, "recycling_steps": 3, "num_samples": 1,
             "seed": 42, "use_target_msa": False}
    if name != "af2":
        model["sampling_steps"] = 25
    if variant is not None:
        model["variant"] = variant
    return "scorer", {
        **common, "model": model, "save_structures": True, "allow_deprecated": False,
        "readers": {"complex": True, "monomer": False, "epitope": False, "inverse_folding": False},
    }


def validate_protocol(tool: str, settings: dict, resources: CPUResourceConfig) -> None:
    """Require all science now; absent installation settings may be supplied later."""
    if tool not in EVALUATOR_TOOLS:
        raise ValueError(f"{tool!r} is not a scoring tool; choose from {', '.join(EVALUATOR_TOOLS)}")
    if tool != "function" and resources.gpus < 1:
        raise ValueError(f"{tool} folds structures and requires at least one GPU per worker")
    payload = {
        "schema_version": 1, "name": "scoring-protocol", "tool": tool,
        **settings, "resources": resources.model_dump(mode="json"),
    }
    errors = validate_tool_settings(tool, payload, validate_installation=False)
    if errors:
        raise ValueError("\n".join(errors))
    try:
        _evaluator_authoring_model(plugin_for(tool).config_type).model_validate(payload)
    except ValidationError as error:
        issues = [item for item in error.errors()
                  if not (item["type"] == "missing" and item["loc"][:1] == ("runtime",))]
        if issues:
            raise ValueError("Invalid scoring protocol:\n- " + "\n- ".join(
                f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in issues
            )) from error


def _preset_directory(root: Path, name: str) -> Path:
    safe_name(name)
    directory = root / "scorers"
    if directory.is_symlink():
        raise ValueError(f"Scorer directory must not be a symlink: {directory}")
    path = directory / name
    if path.is_symlink():
        raise ValueError(f"Scorer preset must not be a symlink: {path}")
    return path


def add_scorer(
    name: str, *, project: Path | None = None, preset: str | None = None,
    config: Path | None = None, resource_override: dict | None = None,
    account: str | None = None, partition: str | None = None,
    conditions: list[str] | None = None, custom_loss: bool = False,
    terms: list[str] | None = None,
) -> dict:
    """Save a project protocol; leave inherited installation paths in the project."""
    if (preset is None) == (config is None):
        raise ValueError("Choose exactly one of --preset or --config; scientific protocols are never guessed.")
    project_settings, project_path = load_project(project, validate_installation=False)
    destination = _preset_directory(project_settings.project_dir, name)
    if os.path.lexists(destination):
        raise ValueError(f"{destination} already exists; edit its config.yaml or choose a new scorer name.")
    if config is None:
        tool, supplied = preset_settings(preset)
    else:
        config = config.expanduser().resolve()
        supplied = _read_yaml(config)
        tool = supplied.get("tool")
        if tool not in EVALUATOR_TOOLS:
            raise ValueError(f"Scorer --config must name an evaluator tool: {', '.join(EVALUATOR_TOOLS)}")
        _model_paths(plugin_for(tool).config_type, supplied, config.parent)
    files = {}
    if terms and preset != "weighted-objective":
        raise ValueError("--term is only for --preset weighted-objective.")
    if preset == "weighted-objective":
        if not terms:
            raise ValueError("weighted-objective requires --term ALIAS=WEIGHT (repeatable).")
        weights = {}
        for term in terms:
            alias, separator, value = term.partition("=")
            try:
                weight = float(value)
            except ValueError as error:
                raise ValueError(f"Invalid objective term {term!r}; use ALIAS=WEIGHT.") from error
            if not separator or not alias.strip() or alias != alias.strip() or not math.isfinite(weight):
                raise ValueError(f"Invalid objective term {term!r}; use ALIAS=finite-WEIGHT.")
            if alias in weights:
                raise ValueError(f"Duplicate objective metric alias: {alias}")
            weights[alias] = weight
        function = supplied["function"]
        function["args"] = [argument for alias, weight in weights.items()
                            for argument in ("--term", f"{alias}={weight}")]
        function["required_metrics"] = list(weights)
        files["objective.py"] = Path(function["script"]).read_text(encoding="utf-8")
        function["script"] = str(destination / "objective.py")
    if conditions:
        if tool != "scorer":
            raise ValueError("--condition is supported by Mosaic scorer presets only.")
        if len(set(conditions)) != len(conditions) or set(conditions) - {"complex", "monomer"}:
            raise ValueError("--condition must be complex or monomer, each at most once.")
        supplied.setdefault("readers", {}).update(
            complex="complex" in conditions, monomer="monomer" in conditions,
        )
    if custom_loss:
        if tool != "scorer" or "objective" in supplied:
            raise ValueError("--custom-loss requires a Mosaic scorer without an existing objective.")
        if not supplied.get("readers", {}).get("complex", True):
            raise ValueError("The custom-loss example requires the complex condition.")
        from bindocracy.tools.scorer import objective_example

        files["objective.py"] = Path(objective_example.__file__).read_text(encoding="utf-8")
        supplied["objective"] = {
            "script": str(destination / "objective.py"),
            "parameters": {"pae_weight": 0.05},
            "metrics": {
                "loss": {"direction": "min", "description": "Custom Mosaic loss."},
                "interface_confidence": {"direction": "max", "description": "Interface pTM."},
            },
            "conditions": ["complex"],
        }
    inherited = project_settings.tools.get(tool, {})
    resources = merge(project_settings.resources.model_dump(mode="json"), inherited.get("resources", {}))
    if preset in {"sequence", "epitope", "weighted-objective"}:
        resources = {"gpus": 0, "cpus": 1, "memory_gb": 1, "walltime": "00:10:00"}
    resources = CPUResourceConfig.model_validate(merge(
        merge(resources, supplied.get("resources", {})), resource_override or {},
    ))
    if resources.gpus > project_settings.site.max_total_gpus:
        raise ValueError(f"{resources.gpus} GPUs per worker exceeds max_total_gpus={project_settings.site.max_total_gpus}")
    cluster = project_settings.cluster.model_dump(mode="json")
    if preset in {"sequence", "epitope", "weighted-objective"}:
        cluster.update(account=project_settings.site.controller.account,
                       default_partition=project_settings.site.controller.partition)
    if account is not None:
        cluster["account"] = account
    if partition is not None:
        cluster["default_partition"] = partition
    # Identity, candidate selection and resources belong to the launch/run, not its protocol.
    supplied = copy.deepcopy(supplied)
    for key in ("schema_version", "name", "tool", "resources", "design_set", "database"):
        supplied.pop(key, None)
    resolved = merge(inherited, supplied)
    validate_protocol(tool, resolved, resources)
    launch = LaunchConfig(tool=tool, stage="score", cluster=cluster, resources=resources, settings=supplied)
    publish_launch(destination, launch, files=files)
    return {
        "name": name, "preset": preset, "tool": tool, "config": destination / "config.yaml",
        "project": project_path, "resources": resources.model_dump(mode="json"), "cluster": cluster,
        "protocol": supplied,
        "installation_issues": validate_tool_settings(tool, resolved),
        "submitted": False,
    }


def materialize_scorer(directory: Path, name: str) -> dict:
    """Copy a named preset once; subsequent calls always preserve campaign edits."""
    campaign, root = load_campaign(directory)
    destination = _launch_directory(root, name)
    if os.path.lexists(destination):
        launch = load_launch(root, name)
        if launch.stage != "score":
            raise ValueError(f"{name!r} is a design launch, not a scorer")
        return {"config": destination / "config.yaml", "created": False, "tool": launch.tool}
    project, _ = load_project(campaign.project_config, validate_installation=False)
    source = _preset_directory(project.project_dir, name) / "config.yaml"
    if source.is_symlink():
        raise ValueError(f"Scorer config must not be a symlink: {source}")
    if not source.is_file():
        raise ValueError(f"No scorer launch or project preset {name!r}. Create one with "
                         f"bindocracy add scorer {name} --preset PRESET --project {campaign.project_config}")
    preset = LaunchConfig.model_validate(_read_yaml(source))
    if preset.stage != "score":
        raise ValueError(f"Project scorer {name!r} must have stage=score")
    settings = copy.deepcopy(preset.settings)
    _model_paths(plugin_for(preset.tool).config_type, settings, source.parent)
    settings = merge(merge(project.tools.get(preset.tool, {}), campaign.tools.get(preset.tool, {})), settings)
    settings = authoring_settings(preset.tool, settings, campaign.target)
    validate_protocol(preset.tool, settings, preset.resources)
    if preset.resources.gpus > campaign.site.max_total_gpus:
        raise ValueError(f"{preset.resources.gpus} GPUs per worker exceeds max_total_gpus={campaign.site.max_total_gpus}")
    files = {}
    for section in ("objective", "function"):
        block = settings.get(section)
        if not isinstance(block, dict) or not block.get("script") or block.get("kit_lock"):
            continue
        script = Path(block["script"])
        if script.parent == source.parent:
            filename = f"{section}.py"
            files[filename] = script.read_text(encoding="utf-8")
            block["script"] = str(destination / filename)
    launch = preset.model_copy(update={"settings": settings})
    publish_launch(destination, launch, files=files)
    return {"config": destination / "config.yaml", "source": source, "created": True, "tool": launch.tool,
            "installation_issues": validate_tool_settings(launch.tool, settings)}
