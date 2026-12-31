"""Author readable pipelines and freeze approval inputs without scheduling jobs."""
from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import yaml

from bindocracy.campaign import control
from bindocracy.campaign.plan import _asset, _tree
from bindocracy.config.load import sha256_file
from bindocracy.config.models import GeneralConfig, slurm_walltime_seconds
from bindocracy.launches.authoring import (
    _evaluator_authoring_model,
    _launch_directory,
    effective_target,
    load_campaign,
    load_launch,
    publish_launch,
)
from bindocracy.launches.execution import check_launch
from bindocracy.launches.models import LaunchConfig, safe_name
from bindocracy.onboarding.project import load_project, validate_tool_settings
from bindocracy.onboarding.scorers import (
    PRESETS,
    materialize_scorer,
    preset_settings,
    validate_protocol,
)
from bindocracy.onboarding.templates import merge
from bindocracy.paths import DRIVER_ROOT, IO_HELPER, PACKAGE_ROOT
from bindocracy.pipelines.models import Pipeline
from bindocracy.pipelines.wiring import candidate_source, wire
from bindocracy.runs.manifest import RunManifest
from bindocracy.store.records import canonical_json, sha256_text
from bindocracy.tools import plugin_for


def location(directory: Path, name: str) -> tuple[Path, Path]:
    _, root = load_campaign(directory)
    safe_name(name)
    base = root / "pipelines" / name
    if (root / "pipelines").is_symlink() or base.is_symlink():
        raise ValueError("Pipeline directories must not be symlinks")
    return root, base


def _document(campaign, name, stages, source_run=None):
    campaign.require_execution()
    deadline = max(1, slurm_walltime_seconds(campaign.site.controller.walltime) - 30)
    return {
        "name": name, "source_run": source_run, "concurrency": campaign.site.max_workers,
        "deadline_seconds": deadline, "poll_seconds": 15,
        "controller": campaign.site.controller.model_dump(mode="json"),
        "stages": [{"structures_from": None, "metric_inputs": {}, "deadline_seconds": deadline,
                    **stage} for stage in stages],
    }


def _publish(base, document):
    from bindocracy.publication import publish_directory

    document = Pipeline.model_validate(document)
    base.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pipeline-", dir=base.parent) as temporary:
        staging = Path(temporary)
        (staging / "pipeline.yaml").write_text(yaml.safe_dump(document.model_dump(mode="json"), sort_keys=False))
        publish_directory(staging, base)
    return {"name": document.name, "config": str(base / "pipeline.yaml"),
            "state": "EDITABLE", "submitted": False}


def _source_target(root, source_run):
    from bindocracy.launches.execution import completed_run

    identity = completed_run(root, source_run)
    if identity["stage"] != "design":
        raise ValueError("--source-run must name a design run, not a scoring run")
    manifest = RunManifest.read(Path(identity["result_directory"]) / "run.json")
    return GeneralConfig.model_validate(manifest.config.general_config_json).target, identity


def _preset_scorers(campaign, root, name, preset, *, design, source_run):
    if preset not in PRESETS or not preset.endswith("-smoke"):
        choices = ", ".join(value for value in PRESETS if value.endswith("-smoke"))
        raise ValueError(f"Pipeline --preset must be a model smoke preset: {choices}")
    target = campaign.target
    if design:
        target = effective_target(campaign, load_launch(root, design))
    elif source_run:
        target, _ = _source_target(root, source_run)
    project, _ = load_project(campaign.project_config, validate_installation=False)
    definitions = [(f"{name}-prediction", preset)]
    if target.hotspots:
        definitions.append((f"{name}-geometry", "epitope"))
    definitions.append((f"{name}-ranking", "weighted-objective"))
    for launch_name, scorer_preset in definitions:
        destination = _launch_directory(root, launch_name)
        if destination.exists():
            if load_launch(root, launch_name).stage != "score":
                raise ValueError(f"{launch_name} must be a scorer; choose a different pipeline name")
            continue  # Never replace a user-edited scorer, including its weights.
        tool, settings = preset_settings(scorer_preset)
        if scorer_preset == "weighted-objective":
            weights = {"confidence": -1.0}
            if target.hotspots:
                weights.update(coverage=-1.0, distance=0.01)
            settings["function"].update(
                args=[argument for alias, weight in weights.items() for argument in ("--term", f"{alias}={weight}")],
                required_metrics=list(weights),
            )
            settings["function"]["metrics"]["objective_loss"]["description"] = (
                "Smoke ranking only; explicit illustrative weights, not a validated scientific objective."
                if target.hotspots else
                "Confidence-only smoke ranking; no epitope or distance term, not evidence of binding."
            )
        resources = campaign.resources.model_dump(mode="json")
        cluster = campaign.cluster.model_dump(mode="json")
        if tool == "function":
            resources = {"gpus": 0, "cpus": 1, "memory_gb": 1, "walltime": "00:10:00"}
            cluster.update(account=campaign.site.controller.account,
                           default_partition=campaign.site.controller.partition)
        launch = LaunchConfig(tool=tool, stage="score", settings=settings, resources=resources, cluster=cluster)
        inherited = merge(project.tools.get(tool, {}), campaign.tools.get(tool, {}))
        validate_protocol(tool, merge(inherited, settings), launch.resources)
        publish_launch(destination, launch)
    return [launch_name for launch_name, _ in definitions]


def init_pipeline(directory: Path, name: str, scorers: list[str], *,
                  design: str | list[str] | None = None, source_run: str | None = None,
                  preset: str | None = None, metrics=(), structures=()) -> dict:
    campaign, root = load_campaign(directory)
    _, base = location(root, name)
    if base.exists():
        raise ValueError(f"Pipeline already exists; complete missing bindings with bindocracy pipeline-repair {name} --directory {root}")
    designs = [design] if isinstance(design, str) else list(design or [])
    if designs and source_run:
        raise ValueError("Choose --design or --source-run, not both")
    if len(set(designs)) != len(designs) or any(value == "source" for value in designs):
        raise ValueError("Supply unique generator launch names, excluding 'source'")
    if preset and scorers:
        raise ValueError("Choose --preset or repeated --scorer, not both")
    if not preset and not scorers:
        raise ValueError("Supply --scorer NAME or --preset boltz2-smoke")
    if len(set(scorers)) != len(scorers) or any(value in {"source", "design"} for value in scorers):
        raise ValueError("Scorer stage names must be unique and not 'source' or 'design'")
    # Keep a scientific context per hotspot/target representation. Combining
    # different contexts into one predictor input would silently change the loss.
    groups = {}
    stages = []
    for generator in designs:
        launch = load_launch(root, generator)
        if launch.stage != "design":
            raise ValueError("--design must name an existing generator launch")
        stage_name = "design" if len(designs) == 1 else generator
        if stage_name in scorers:
            raise ValueError(f"Generator/scorer stage name collision: {stage_name}")
        stages.append({"name": stage_name, "launch": generator, "source": None})
        context = canonical_json(effective_target(campaign, launch).model_dump(mode="json"))
        groups.setdefault(context, []).append((stage_name, generator))
    generator_names = [stage["name"] for stage in stages]
    contexts = list(groups.values()) or [[]]
    for index, group in enumerate(contexts, 1):
        suffix = f"-context{index}" if len(contexts) > 1 else ""
        selected_scorers = (_preset_scorers(
            campaign, root, name + suffix, preset,
            design=group[0][1] if group else None, source_run=source_run,
        ) if preset else scorers)
        for scorer in selected_scorers:
            materialize_scorer(root, scorer)
            stage_name = scorer + (suffix if not preset else "")
            if stage_name in generator_names:
                raise ValueError(f"Generator/scorer stage name collision: {stage_name}")
            sources = [item[0] for item in group]
            stages.append({
                "name": stage_name, "launch": scorer,
                "source": sources[0] if len(sources) == 1 else ("source" if not sources else None),
                "sources": sources if len(sources) > 1 else [],
                "after": generator_names,
            })
    document = _document(campaign, name, stages, source_run)
    launches = {stage["name"]: load_launch(root, stage["launch"]) for stage in stages}
    # Publish an editable, explicitly unwired document on ambiguity so the
    # reported repair command can be used directly; never submit or guess.
    try:
        wired = wire(copy.deepcopy(document), launches, metrics=metrics, structures=structures, directory=root)
    except ValueError:
        _publish(base, document)
        raise
    return _publish(base, wired)


def generator_launches(directory: Path) -> list[str]:
    """List campaign generator configurations, excluding evaluator launches."""
    _, root = load_campaign(directory)
    return sorted(
        path.parent.name for path in (root / "launches").glob("*/config.yaml")
        if load_launch(root, path.parent.name).stage == "design"
    )


def init_generation_pipeline(directory: Path, name: str, launches: list[str]) -> dict:
    """Author independent generators for the same durable, globally admitted executor."""
    campaign, root = load_campaign(directory)
    _, base = location(root, name)
    if base.exists():
        raise ValueError(f"Pipeline already exists: {base}; choose a new pipeline name")
    if not launches or len(set(launches)) != len(launches) or "source" in launches:
        raise ValueError("Supply unique generator launch names, excluding the reserved name 'source'")
    for launch in launches:
        if load_launch(root, launch).stage != "design":
            raise ValueError(f"{launch}: generation batches accept only generator launches")
    return _publish(base, _document(campaign, name, [
        {"name": launch, "launch": launch, "source": None} for launch in launches
    ]))


def _read_document(root, base, name):
    path = base / "pipeline.yaml"
    if path.is_symlink():
        raise ValueError("Pipeline config must not be a symlink")
    if not path.is_file():
        raise ValueError(
            f"Pipeline {name!r} is missing. Create it with bindocracy pipeline-init {name} "
            f"--preset boltz2-smoke --source-run rNNNN --directory {root}"
        )
    document = yaml.safe_load(path.read_text())
    if not isinstance(document, dict):
        raise TypeError("Pipeline YAML must contain a mapping")
    return document


def repair_pipeline(directory: Path, name: str, *, metrics=(), structures=()) -> dict:
    """Complete only missing inputs in an unfrozen pipeline, preserving user fields."""
    from bindocracy.launches.execution import _locked

    _, root = load_campaign(directory)
    _, base = location(root, name)
    with _locked(root):
        raw = _read_document(root, base, name)
        if (base / "current.json").exists() or any((base / "plans").iterdir() if (base / "plans").exists() else ()):
            raise ValueError(
                f"Pipeline {name} is frozen or active; it cannot be repaired in place. "
                f"Inspect bindocracy pipeline-status {name} --directory {root}; "
                f"create a new pipeline with bindocracy pipeline-init {name}-reconfigured --scorer NAME --directory {root}"
            )
        launches = {stage["name"]: load_launch(root, stage["launch"]) for stage in raw["stages"]}
        wire(raw, launches, metrics=metrics, structures=structures, directory=root)
        path = base / "pipeline.yaml"
        temporary = base / f".pipeline-{uuid4().hex}.yaml"
        try:
            temporary.write_text(yaml.safe_dump(raw, sort_keys=False))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return {"name": name, "config": str(path), "state": "EDITABLE", "submitted": False}


def _identity(plan: dict) -> str:
    return sha256_text(canonical_json({key: value for key, value in plan.items() if key != "digest"}))


def _inputs(value, *, key=""):
    """Existing explicit path inputs; mutable scratch/output directories are not inputs."""
    if isinstance(value, dict):
        for field, item in value.items():
            if field not in {"scratch", "work_root", "node_tmp_root", "cache_dir", "database", "design_set"}:
                yield from _inputs(item, key=field)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _inputs(item, key=key)
    elif isinstance(value, (str, Path)):
        path = Path(value)
        if path.is_absolute() and path.exists() and not (path.is_dir() and key in {"dev_source", "kit", "kit_dir"}):
            yield path, key


def plan_pipeline(directory: Path, name: str, *, source_run: str | None = None) -> dict:
    from bindocracy.launches.execution import _locked

    _, root = load_campaign(directory)
    with _locked(root):
        return _plan_pipeline(root, name, source_run=source_run)


def _plan_pipeline(directory: Path, name: str, *, source_run: str | None = None) -> dict:
    campaign, root = load_campaign(directory)
    campaign.require_execution()
    _, base = location(root, name)
    config = base / "pipeline.yaml"
    raw = _read_document(root, base, name)
    if source_run is not None:
        raw["source_run"] = source_run
    document = Pipeline.model_validate(raw)
    if document.name != name:
        raise ValueError("Pipeline name differs from its directory")
    launches = {}
    by_name = {}
    protocols = {}
    source = document.source_run
    source_target, source_identity = _source_target(root, source) if source else (None, None)
    if document.selection_name:
        from bindocracy.launches.selections import load_frozen_selection, selection_target
        selection = load_frozen_selection(root, document.selection_name)
        source_target = selection_target(selection)
    targets = {}
    task_counts = {}
    levels = {}
    stages_by_name = {stage.name: stage for stage in document.stages}
    for stage in document.stages:
        if not (root / "launches" / stage.launch / "config.yaml").exists():
            materialize_scorer(root, stage.launch)
        launch = load_launch(root, stage.launch)
        launches[stage.name] = launch.model_dump(mode="json")
        if launch.resources.gpus > campaign.site.max_total_gpus:
            raise ValueError(f"Stage {stage.name} exceeds campaign GPU ceiling")
        if launch.stage == "design":
            if stage.source or stage.sources or stage.structures_from or stage.metric_inputs:
                raise ValueError("A generator must have source=None and no scorer dependencies")
            targets[stage.name] = effective_target(campaign, launch)
            task_counts[stage.name] = check_launch(root, stage.launch)["tasks"]
        else:
            references = list(candidate_source(stage.model_dump(mode="json")))
            if not references:
                raise ValueError(f"Stage {stage.name}: source must reference an exact generator stage or source")
            if references == ["source"]:
                if not source and not document.selection_name:
                    raise ValueError(f"Supply a design run: bindocracy pipeline-plan {name} --source-run rNNNN --directory {root}")
                context = source_target
            else:
                if any(value not in by_name or by_name[value].stage != "design" for value in references):
                    raise ValueError(f"Stage {stage.name}: sources must reference exact generator stages")
                context = targets[references[0]]
                if any(targets[value] != context for value in references):
                    raise ValueError(f"Stage {stage.name}: source contexts differ; use separate scorer branches per hotspot")
            targets[stage.name] = effective_target(campaign, launch, source_target=context)
            validate_protocol(launch.tool, launch.settings, launch.resources)
            problems = validate_tool_settings(launch.tool, launch.settings)
            if problems:
                next_command = (
                    "bindocracy tools link scorer-local --directory PATH --accept-license"
                    if launch.tool == "scorer" else "bindocracy tools list"
                )
                raise ValueError(
                    f"Stage {stage.name}: scorer installation is incomplete. Run {next_command}; "
                    f"see bindocracy tools list, then retry bindocracy pipeline-plan {name} --directory {root}. "
                    "Details: " + "; ".join(problems)
                )
            protocols[stage.name] = _evaluator_authoring_model(plugin_for(launch.tool).config_type).model_validate({
                "schema_version": 1, "tool": launch.tool, "name": stage.name,
                **launch.settings, "resources": launch.resources.model_dump(mode="json"),
            })
            if launch.tool != "function" and (stage.structures_from or stage.metric_inputs):
                raise ValueError("Structure and metric dependencies apply only to function stages")
            if launch.tool == "function":
                if not document.selection_name and (launch.settings.get("structures_from") or launch.settings.get("metric_inputs")):
                    raise ValueError(f"Stage {stage.name}: declare all dependencies in pipeline.yaml, not scorer run IDs")
                required = set((launch.settings.get("function") or {}).get("required_metrics", ()))
                external_metrics = launch.settings.get("metric_inputs", {}) if document.selection_name else {}
                missing = required - stage.metric_inputs.keys() - external_metrics.keys()
                if missing:
                    raise ValueError(
                        f"Stage {stage.name}: missing required metric aliases: {', '.join(sorted(missing))}. "
                        f"Run bindocracy pipeline-repair {name} --directory {root}"
                    )
                inputs = (launch.settings.get("function") or {}).get("inputs", ())
                if (("structure" in inputs or launch.settings.get("builtin") == "epitope")
                        and not stage.structures_from
                        and not (document.selection_name and launch.settings.get("structures_from"))):
                    raise ValueError(
                        f"Stage {stage.name}: structure input requires structures_from. "
                        f"Run bindocracy pipeline-repair {name} --directory {root}"
                    )
                if launch.settings.get("builtin") == "epitope" and not targets[stage.name].hotspots:
                    raise ValueError(f"Stage {stage.name}: epitope requires source target hotspots")
            if stage.structures_from:
                dependency = by_name.get(stage.structures_from)
                if dependency is None or dependency.stage != "score" or dependency.tool == "function":
                    raise ValueError("structures_from must reference an earlier prediction stage")
                protocol = protocols[stage.structures_from]
                if not protocol.readers.complex or not getattr(protocol, "save_structures", True):
                    raise ValueError(
                        f"Stage {stage.name}: structures_from requires complex predictions with save_structures enabled"
                    )
            for binding in stage.metric_inputs.values():
                dependency = by_name.get(binding.stage)
                if dependency is None or dependency.stage != "score":
                    raise ValueError("metric_inputs must reference an earlier prediction/function stage")
            for reference in {stage.structures_from, *(binding.stage for binding in stage.metric_inputs.values())} - {None}:
                if (candidate_source(stages_by_name[reference].model_dump(mode="json"))
                        != candidate_source(stage.model_dump(mode="json"))
                        or targets[reference] != targets[stage.name]):
                    raise ValueError(
                        f"Stage {stage.name}: dependency {reference} has a different source target or design set; "
                        "all structure/metric inputs must score the exact same frozen source selection"
                    )
        by_name[stage.name] = launch
        dependencies = {stage.source, *stage.sources, *stage.after, stage.structures_from,
                        *(binding.stage for binding in stage.metric_inputs.values())} - {None, "source"}
        levels[stage.name] = 1 + max((levels[value] for value in dependencies), default=-1)
    # Freeze fair worker shares by dependency layer. Admission still accounts for
    # all active campaign work, including other pipelines and standalone runs.
    stage_workers = {}
    for stage in document.stages:
        peers = [other for other in document.stages if levels[other.name] == levels[stage.name]]
        simultaneous = min(document.concurrency, len(peers), campaign.site.max_workers)
        share = max(1, campaign.site.max_workers // simultaneous)
        launch = by_name[stage.name]
        if launch.resources.gpus:
            # A common worker share must fit heterogeneous GPU costs too:
            # a 3-GPU launch plus a 1-GPU launch fits a four-GPU budget at
            # one worker each, not one and two workers respectively.
            gpu_cost = sum(sorted(
                (by_name[other.name].resources.gpus for other in peers), reverse=True,
            )[:simultaneous])
            share = min(share, max(1, campaign.site.max_total_gpus // gpu_cost))
        stage_workers[stage.name] = min(share, task_counts.get(stage.name, share))
    # Every revision has a distinct directory. An old approval never addresses a
    # newly authored revision, even if another terminal plans at the same time.
    revision = base / "plans" / uuid4().hex
    revision.mkdir(parents=True)
    originals = {}
    snapshots = {}
    assets = {}

    def capture(path):
        path = Path(path).absolute()
        if str(path) in originals:
            return
        destination = revision / "inputs" / f"{len(originals):04d}-{path.name}"
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, destination)
        digest = sha256_file(destination)
        if sha256_file(path) != digest:
            raise ValueError(f"Input changed during pipeline planning: {path}")
        originals[str(path)] = digest
        snapshots[str(destination)] = digest

    for path in (config, root / "campaign.yaml", campaign.project_config, IO_HELPER):
        if path.is_file():
            capture(path)
    if document.selection_name:
        for path in (root / "selections" / document.selection_name).rglob("*"):
            if path.is_file():
                capture(path)
    if source_identity:
        result = Path(source_identity["result_directory"])
        for path in (root / "runs" / source / "manifest.json", result / "run.json", result / "ingested.json"):
            capture(path)
    for target in (campaign.target, *targets.values()):
        for field in ("sequence_fasta", "structure_cif", "structure_pdb", "msa"):
            if path := getattr(target, field):
                capture(path)
    for stage in document.stages:
        capture(root / "launches" / stage.launch / "config.yaml")
        launch = launches[stage.name]
        for path, field in _inputs(launch["settings"]):
            # Scripts/configs are content-addressed and copied; model assets are
            # stat-pinned here and undergo the ordinary stage's full preflight.
            if path.is_file() and (
                field in {"script", "kit_lock", "template", "exec_wrapper"}
                or path.suffix in {".py", ".sh", ".json", ".yaml", ".yml", ".csv", ".fasta", ".pdb", ".cif"}
            ):
                capture(path)
            else:
                assets[str(path)] = _asset(path)
        function = launch["settings"].get("function")
        if function and function.get("kit_lock"):
            from bindocracy.functions.models import CustomFunction
            from bindocracy.kits.scoring import validate_function_lock
            lock = validate_function_lock(CustomFunction.model_validate(function))
            for relative in lock.files:
                capture(lock.kit_root / relative)
    trees = {str(PACKAGE_ROOT): _tree(PACKAGE_ROOT)}
    if not DRIVER_ROOT.is_relative_to(PACKAGE_ROOT):
        trees[str(DRIVER_ROOT)] = _tree(DRIVER_ROOT)
    for launch in launches.values():
        for section in ("runtime", "function"):
            source = (launch["settings"].get(section) or {}).get("dev_source")
            if source:
                trees[source] = _tree(Path(source))
                for relative in trees[source]:
                    capture(Path(source) / relative)
    plan = {
        "schema_version": 1, "name": name, "campaign_directory": str(root),
        "campaign": campaign.name, "target": campaign.target.name,
        "plan_dir": str(revision), "python": str(Path(sys.executable).absolute()),
        "pipeline": document.model_dump(mode="json"), "launches": launches,
        "stage_workers": stage_workers, "task_counts": task_counts,
        "source_identity": source_identity,
        "targets": {name: target.model_dump(mode="json") for name, target in targets.items()},
        "site": {**campaign.site.model_dump(mode="json"),
                 "controller": document.controller.model_dump(mode="json")},
        "originals": originals, "snapshots": snapshots, "assets": assets, "trees": trees,
        "verification_limits": ["No model inference or scheduler access tested.",
            "Prediction/function inputs are bound only after upstream collection and database ingestion.",
            "Runtime asset files and directory inventories are stat-pinned, not content-hashed; each stage also preflights its assets.",
            "Approval-to-deadline includes queue wait; downstream queue waits consume controller walltime."],
    }
    plan["digest"] = _identity(plan)
    control._atomic(revision / "plan.json", plan)
    control._atomic(base / "current.json", {"plan": str(revision / "plan.json"), "digest": plan["digest"]})
    return plan


def load_pipeline(path: Path, *, verify: bool = True) -> dict:
    plan = json.loads(Path(path).read_text())
    if plan.get("schema_version") != 1 or plan.get("digest") != _identity(plan):
        raise ValueError("Frozen pipeline digest does not match its contents")
    if Path(plan["plan_dir"]) / "plan.json" != Path(path).absolute():
        raise ValueError("Frozen pipeline was moved; its approved paths no longer match")
    if verify:
        for group in ("originals", "snapshots"):
            for source, digest in plan[group].items():
                if sha256_file(Path(source)) != digest:
                    raise ValueError(f"Frozen pipeline input drift: {source}. Create and approve a new plan.")
        for source, expected in plan["assets"].items():
            if _asset(Path(source)) != expected:
                raise ValueError(f"Frozen pipeline asset drift: {source}")
        for source, expected in plan["trees"].items():
            if _tree(Path(source)) != expected:
                raise ValueError(f"Installed execution code drift: {source}; create and approve a new plan")
        for stage in plan["pipeline"]["stages"]:
            if load_launch(Path(plan["campaign_directory"]), stage["launch"]).model_dump(mode="json") != plan["launches"][stage["name"]]:
                raise ValueError(f"Effective scorer configuration drift: {stage['name']}")
    return plan


def current_plan(directory: Path, name: str, *, approve: str | None = None) -> Path:
    _, base = location(directory, name)
    if approve is not None:
        for path in (base / "plans").glob("*/plan.json"):
            if load_pipeline(path, verify=False)["digest"] == approve:
                return path
        raise ValueError("--approve must exactly match a frozen pipeline digest")
    _read_document(Path(directory), base, name)
    if not (base / "current.json").is_file():
        raise ValueError(f"Pipeline {name} has no frozen plan. Run bindocracy pipeline-plan {name} --directory {directory}")
    return Path(json.loads((base / "current.json").read_text())["plan"])
