"""Read-only worker allocation and bounded wall-clock budgets for authored runs."""
from __future__ import annotations

import copy

from bindocracy.config.models import slurm_walltime_seconds

QUEUE_BUFFER_SECONDS = 3600


def _integer(value, name, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _launches(launches):
    return {name: launch.model_dump(mode="json") if hasattr(launch, "model_dump") else launch
            for name, launch in launches.items()}


def _jobs(launch):
    if launch["tool"] == "function":
        return 1
    section = "sampling" if launch["stage"] == "design" else "sharding"
    return _integer(launch.get("settings", {}).get(section, {}).get("jobs", 1), f"{section}.jobs")


def _dependencies(stage):
    return {stage.get("source"), *stage.get("sources", ()), *stage.get("after", ()),
            stage.get("structures_from"),
            *(binding["stage"] for binding in stage.get("metric_inputs", {}).values())} - {None, "source"}


def _layers(stages):
    pending = {stage["name"]: stage for stage in stages}
    if len(pending) != len(stages):
        raise ValueError("Pipeline stage names must be unique")
    levels = {}
    while pending:
        ready = [name for name, stage in pending.items() if _dependencies(stage) <= levels.keys()]
        if not ready:
            raise ValueError("Pipeline dependencies contain a cycle or an unknown stage")
        for name in ready:
            levels[name] = 1 + max((levels[value] for value in _dependencies(pending.pop(name))), default=-1)
    return [[stage for stage in stages if levels[stage["name"]] == level]
            for level in range(max(levels.values(), default=-1) + 1)]


def _width(peers, launches, site, concurrency):
    width = min(concurrency, len(peers), site.max_workers)
    costs = sorted((launches[stage["name"]]["resources"]["gpus"] for stage in peers), reverse=True)
    while width > 1 and sum(costs[:width]) > site.max_total_gpus:
        width -= 1
    return width


def allocate_workers(stages, launches, site, concurrency, *, task_counts=None):
    """Freeze the same bounded, fair shares used by preview and execution planning."""
    concurrency = _integer(concurrency, "orchestration.concurrency")
    launches = _launches(launches)
    counts = task_counts or {}
    workers = {}
    for stage in stages:
        name = stage["name"]
        gpus = _integer(launches[name]["resources"]["gpus"], f"Stage {name} resources.gpus", minimum=0)
        if gpus > site.max_total_gpus:
            raise ValueError(f"Stage {name} needs {gpus} GPUs per worker, exceeding campaign "
                             f"max_total_gpus={site.max_total_gpus}; reduce its resources.gpus "
                             "or explicitly change campaign settings")
    for peers in _layers(stages):
        width = _width(peers, launches, site, concurrency)
        share = max(1, site.max_workers // width)
        gpu_cost = sum(sorted((launches[stage["name"]]["resources"]["gpus"] for stage in peers),
                              reverse=True)[:width])
        for stage in peers:
            name = stage["name"]
            launch = launches[name]
            limit = min(share, max(1, site.max_total_gpus // gpu_cost)) if launch["resources"]["gpus"] else share
            workers[name] = min(limit, _integer(counts.get(name, _jobs(launch)), f"Stage {name} jobs"))
    return workers


def _walltime(seconds):
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def resolve_budget(campaign, document, launches, *, task_counts=None, validate_manual=True):
    """Resolve an auto pipeline, or check authored manual limits without changing them.

    Queue allowance is finite: once for the main controller and once per stage,
    shared by that stage's controller and all worker waves. Scientific walltimes
    are upper bounds, not throughput estimates. Layer waves conservatively cover
    local admission waits, which also consume a ready stage's deadline.
    """
    native = copy.deepcopy(document)
    mode = native.setdefault("deadline_mode", "auto")
    if mode not in ("auto", "manual"):
        raise ValueError("orchestration.deadline_mode must be 'auto' or 'manual'")
    queue = _integer(native.setdefault("queue_buffer_seconds", QUEUE_BUFFER_SECONDS),
                     "orchestration.queue_buffer_seconds", minimum=0)
    concurrency = _integer(native.get("concurrency", campaign.site.max_workers), "orchestration.concurrency")
    native["concurrency"] = concurrency
    poll = _integer(native.get("poll_seconds", 15), "orchestration.poll_seconds")
    margin = max(30, 2 * poll, campaign.site.latency_wait)
    launches = _launches(launches)
    stages = native.get("stages", [])
    counts = task_counts or {}
    workers = allocate_workers(stages, launches, campaign.site, concurrency, task_counts=counts)
    durations = {}
    warnings = []
    for stage in stages:
        name = stage["name"]
        launch = launches[name]
        jobs = counts.get(name, _jobs(launch))
        walltime = slurm_walltime_seconds(launch["resources"]["walltime"])
        if walltime <= 0:
            raise ValueError(f"Stage {name} resources.walltime must be positive")
        waves = (jobs + workers[name] - 1) // workers[name]
        durations[name] = waves * walltime + queue + margin
        if waves > 1:
            warnings.append(f"Stage {name}: {jobs} jobs / {workers[name]} workers require {waves} serial waves.")
    # A layer cannot always occupy all concurrency slots (e.g. 3-GPU + 1-GPU
    # stages under a 3-GPU cap). The same width governs allocation and timing.
    # Sum the largest durations for each possible wave, not optimistic averages.
    required = {}
    total = 0
    previous = set()
    by_name = {stage["name"]: stage for stage in stages}
    for peers in _layers(stages):
        width = _width(peers, launches, campaign.site, concurrency)
        if width < min(concurrency, len(peers)):
            warnings.append(f"Stages {', '.join(stage['name'] for stage in peers)}: campaign worker/GPU caps "
                            f"allow {width} concurrent stages, below orchestration.concurrency={concurrency}.")
        waves = (len(peers) + width - 1) // width
        layer_seconds = sum(sorted((durations[stage["name"]] for stage in peers), reverse=True)[:waves])
        for stage in peers:
            name = stage["name"]
            ancestors = set(_dependencies(stage))
            pending = list(ancestors)
            while pending:
                for dependency in _dependencies(by_name[pending.pop()]):
                    if dependency not in ancestors:
                        ancestors.add(dependency)
                        pending.append(dependency)
            # If earlier layers are not a dependency barrier, they can still
            # occupy campaign admission slots after this stage becomes ready.
            overlap = total if not previous <= ancestors else 0
            required[name] = (durations[name] if waves == 1 else layer_seconds) + overlap
        total += layer_seconds
        previous.update(stage["name"] for stage in peers)
    deadline = max(1, total + queue)
    controller_seconds = deadline + margin
    if mode == "auto":
        native["deadline_seconds"] = deadline
        native["controller"] = {**native["controller"], "walltime": _walltime(controller_seconds)}
        for stage in stages:
            stage["deadline_seconds"] = required[stage["name"]]
    else:
        actual = _integer(native.get("deadline_seconds"), "orchestration.deadline_seconds")
        problems = []
        if actual < deadline:
            problems.append(f"orchestration.deadline_seconds={actual} needs at least {deadline}s "
                            "for effective worker waves, dependencies and queue allowances")
        controller = slurm_walltime_seconds(native["controller"]["walltime"])
        if controller < max(controller_seconds, actual + margin):
            problems.append("orchestration.controller.walltime needs at least "
                            f"{_walltime(max(controller_seconds, actual + margin))} for main and stage controllers")
        for stage in stages:
            value = _integer(stage.get("deadline_seconds"), f"Stage {stage['name']} deadline_seconds")
            if value < required[stage["name"]]:
                problems.append(f"Stage {stage['name']} deadline_seconds={value} needs at least "
                                f"{required[stage['name']]}s")
        if problems and validate_manual:
            raise ValueError("Manual run budget is too short: " + "; ".join(problems)
                             + ". Increase these limits or set orchestration.deadline_mode='auto'.")
        warnings.extend(problems)
    warnings.append(f"Queue allowance: {queue}s for the main controller plus {queue}s per stage "
                    "(shared by its controller and worker waves); queue delays beyond this remain bounded by deadlines.")
    if concurrency > campaign.site.max_workers:
        warnings.append(f"concurrency={concurrency} is limited by campaign max_workers={campaign.site.max_workers}.")
    return native, {
        "max_workers": campaign.site.max_workers, "max_total_gpus": campaign.site.max_total_gpus,
        "concurrency": concurrency, "stage_workers": workers,
        "stage_seconds": {stage["name"]: stage["deadline_seconds"] for stage in stages},
        "deadline_seconds": native["deadline_seconds"], "controller_walltime": native["controller"]["walltime"],
        "warnings": warnings,
    }


def preview_budget(directory, document: dict) -> dict:
    """Preview an inlined editor document without preflight, writes or scheduler IO."""
    from bindocracy.launches.authoring import load_campaign
    from bindocracy.launches.models import normalize_hotspots
    from bindocracy.onboarding.templates import merge
    from bindocracy.pipelines.planning import _document

    campaign, _ = load_campaign(directory)
    campaign.require_execution()
    launches = {}
    groups = {}
    for role, kind in (("generators", "design"), ("scorers", "score")):
        for label, value in document.get(role, {}).items():
            if not isinstance(value, dict):
                raise TypeError("Budget preview requires inlined tool configuration mappings")
            launches[label] = {**value, "stage": kind,
                               "resources": merge(campaign.resources.model_dump(mode="json"), value.get("resources", {}))}
            if kind == "design":
                hotspots = value.get("hotspots")
                key = normalize_hotspots(campaign.target.hotspots if hotspots is None else hotspots,
                                         chain_id=campaign.target.chain_id)
                groups.setdefault(key, []).append(label)
    stages = [{"name": name, "launch": name} for name in document.get("generators", {})]
    for index, sources in enumerate(groups.values(), 1):
        for label in document.get("scorers", {}):
            stages.append({"name": label if len(groups) == 1 else f"{label}-context{index}",
                           "launch": label, "sources": sources, "after": list(document.get("generators", {}))})
    native = _document(campaign, document.get("name", "preview"), stages)
    native.update(copy.deepcopy(document.get("orchestration", {})))
    by_name = {}
    for stage in native["stages"]:
        label = stage["launch"]
        if label not in launches:
            raise ValueError(f"Stage {stage['name']}: launch {label!r} is no longer configured; update orchestration.stages")
        by_name[stage["name"]] = launches[label]
        if launches[label]["stage"] == "score":
            if not stage.get("source") and not stage.get("sources"):
                stage["sources"] = list(document.get("generators", {}))
            stage.setdefault("after", list(document.get("generators", {})))
    # Wiring can require scientific choices that are intentionally unfinished in
    # the editor. Fall back conservatively to serial scorer dependencies rather
    # than forcing those choices or hiding the useful resource preview.
    from bindocracy.launches.models import LaunchConfig
    from bindocracy.pipelines.wiring import wire

    preliminary, _ = resolve_budget(campaign, native, by_name, validate_manual=False)
    wiring_warnings = []
    try:
        wired = wire(copy.deepcopy(preliminary), {
            name: LaunchConfig.model_construct(**launch) for name, launch in by_name.items()
        })
    except (ValueError, KeyError) as error:
        wired = preliminary
        wiring_warnings.append(f"Dependencies need review: {error}")
        previous = []
        for peers in _layers(wired["stages"]):
            for stage in peers:
                if by_name[stage["name"]]["stage"] == "score":
                    stage["after"] = list(dict.fromkeys([*stage.get("after", ()), *previous]))
                    previous.append(stage["name"])
    _, summary = resolve_budget(campaign, wired, by_name, validate_manual=False)
    summary["warnings"].extend(wiring_warnings)
    return summary
