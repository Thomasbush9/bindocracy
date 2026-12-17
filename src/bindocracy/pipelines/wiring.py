"""Resolve only standard, unambiguous inputs; retain exact explicit bindings."""
from __future__ import annotations

from bindocracy.functions.models import builtin
from bindocracy.pipelines.models import Pipeline
from bindocracy.tools import plugin_for
from bindocracy.tools.scorer.config import ScorerConfig, ScoringModel


def prediction_prefix(launch) -> str | None:
    if launch.stage != "score" or launch.tool == "function":
        return None
    if not launch.settings.get("readers", {}).get("complex", True):
        return None
    if launch.tool == "scorer":
        return ScorerConfig.model_construct(
            model=ScoringModel.model_validate(launch.settings["model"]),
        ).metric_prefix
    return plugin_for(launch.tool).config_type.model_construct().metric_prefix


def candidate_source(stage: dict) -> tuple[str, ...]:
    """One canonical source identity for inference and dependency checks."""
    return tuple(sorted(stage.get("sources") or ([stage["source"]] if stage.get("source") else [])))


def _choose(candidates, *, stage, field, command):
    if len(candidates) != 1:
        choices = ", ".join(candidates) or "none"
        raise ValueError(
            f"Stage {stage}: cannot automatically bind {field}; eligible producers: {choices}. "
            f"Choose an exact input with {command}; add a compatible producer if none exists."
        )
    return candidates[0]


def wire(document: dict, launches: dict, *, metrics=(), structures=(), directory=None) -> dict:
    """Fill missing bindings and topologically order stages, without replacing edits.

    Explicit CLI bindings use STAGE:ALIAS=PRODUCER:METRIC[:REPLICATE] and
    STAGE=PRODUCER. An existing different binding is never silently replaced.
    """
    stages = {stage["name"]: stage for stage in document["stages"]}
    if len(stages) != len(document["stages"]):
        raise ValueError("Pipeline stage names must be unique")
    command = f"bindocracy pipeline-repair {document['name']}"
    if directory is not None:
        import shlex
        command += f" --directory {shlex.quote(str(directory))}"
    for stage in stages.values():
        stage.setdefault("metric_inputs", {})
        stage.setdefault("structures_from", None)
    for value in structures:
        consumer, separator, producer = value.partition("=")
        if not separator or consumer not in stages or producer not in stages:
            raise ValueError("Use --structures STAGE=PRODUCER with existing pipeline stages")
        previous = stages[consumer]["structures_from"]
        if previous is not None and previous != producer:
            raise ValueError(f"Stage {consumer}: structures_from is already bound to {previous}; not overwritten")
        stages[consumer]["structures_from"] = producer
    for value in metrics:
        consumer_alias, separator, source = value.partition("=")
        consumer, colon, alias = consumer_alias.partition(":")
        parts = source.split(":")
        if not separator or not colon or not alias or consumer not in stages or len(parts) not in {2, 3} or parts[0] not in stages:
            raise ValueError("Use --metric STAGE:ALIAS=PRODUCER:METRIC[:REPLICATE] with existing pipeline stages")
        try:
            replicate = int(parts[2]) if len(parts) == 3 else 0
        except ValueError as error:
            raise ValueError("Metric replicate must be a nonnegative integer") from error
        binding = {"stage": parts[0], "metric": parts[1], "replicate": replicate}
        previous = stages[consumer]["metric_inputs"].get(alias)
        if previous is not None and {"replicate": 0, **previous} != binding:
            raise ValueError(f"Stage {consumer}: alias {alias} is already bound; not overwritten")
        stages[consumer]["metric_inputs"][alias] = binding
    prefixes = {name: prefix for name, launch in launches.items()
                if (prefix := prediction_prefix(launch)) is not None}
    for name, stage in stages.items():
        launch = launches[name]
        if launch.tool != "function":
            continue
        function = launch.settings.get("function") or {}
        needs_structure = launch.settings.get("builtin") == "epitope" or "structure" in function.get("inputs", ())
        if needs_structure and not stage["structures_from"]:
            candidates = [producer for producer in prefixes if producer != name
                          and candidate_source(stages[producer]) == candidate_source(stage)
                          and launches[producer].settings.get("save_structures", True)]
            stage["structures_from"] = _choose(
                candidates, stage=name, field="structures_from",
                command=f"{command} --structures {name}=PRODUCER",
            )
    # Only metrics with a defined producer and emitted prefix enter inference.
    outputs = {name: {"confidence": f"{prefix}_iptm"} for name, prefix in prefixes.items()}
    semantic_producers = set(prefixes)
    for name, stage in stages.items():
        launch = launches[name]
        if launch.tool != "function":
            continue
        if launch.settings.get("builtin") == "epitope":
            prefix = prefixes.get(stage["structures_from"])
            if prefix:
                semantic_producers.add(name)
                outputs[name] = {"coverage": f"{prefix}_epitope_coverage",
                                 "distance": f"{prefix}_epitope_offset"}
        elif launch.settings.get("builtin"):
            function = builtin(launch.settings["builtin"])
            outputs[name] = {key: f"{function.name}_{key}" for key in function.specs}
        else:
            function = launch.settings.get("function") or {}
            prefix = (prefixes.get(stage["structures_from"]) if function.get("prefix") == "source_model"
                      else function.get("name"))
            if prefix:
                outputs[name] = {key: f"{prefix}_{key}" for key in function.get("metrics", {})}
    for name, stage in stages.items():
        function = launches[name].settings.get("function") or {}
        for alias in function.get("required_metrics", ()):
            if alias in stage["metric_inputs"]:
                continue
            candidates = {}
            for producer, emitted in outputs.items():
                if producer == name or candidate_source(stages[producer]) != candidate_source(stage):
                    continue
                # No fuzzy alias/name matching: only standard semantics or the
                # exact stored metric name are safe to infer.
                metric = (emitted.get(alias) if producer in semantic_producers
                          and alias in {"confidence", "coverage", "distance"} else None)
                if alias in emitted.values():
                    metric = alias
                if metric is not None:
                    candidates[producer] = metric
            producer = _choose(
                list(candidates), stage=name, field=f"metric alias {alias!r}",
                command=f"{command} --metric {name}:{alias}=PRODUCER:METRIC:0",
            )
            stage["metric_inputs"][alias] = {"stage": producer, "metric": candidates[producer], "replicate": 0}
    # Preserve relative order among independent stages, including generators.
    pending = list(stages.values())
    ordered = []
    seen = {"source"}
    while pending:
        for index, stage in enumerate(pending):
            references = {stage.get("source"), *stage.get("sources", ()), *stage.get("after", ()),
                          stage["structures_from"],
                          *(binding["stage"] for binding in stage["metric_inputs"].values())} - {None}
            if references <= seen:
                ordered.append(pending.pop(index))
                seen.add(stage["name"])
                break
        else:
            raise ValueError("Pipeline dependencies contain a cycle or an unknown stage; choose exact earlier producers")
    document["stages"] = ordered
    Pipeline.model_validate(document)
    return document
