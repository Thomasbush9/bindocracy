"""Audited native Bindocracy actions with frozen admission and durable ownership.

This is an execution gateway, not an OS sandbox. Scientific configurations retain
all registered plugin fields; only submission routes and filesystem scope narrow.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import math
import re
from pathlib import Path

from bindocracy.campaign import control
from bindocracy.config.models import slurm_walltime_seconds

# Exact command/option inventory. New CLI options are NOT implicitly authorized.
_RESOURCE = "account partition gpus cpus memory-gb walltime"
_QUERY = "source-run tool hotspot evaluator metric replicate min-score max-score min-length max-length sequences-only order"
_SAFE = {
    "version": "",
    "tools list": "project",
    "tools describe": "",
    "tools catalog": "project schema definition",
    "config schema": "tool kind",
    "config check": "general model preflight no-preflight",
    "launch-add": "directory tool binder-length hotspots config " + _RESOURCE,
    "launch-check": "directory source-run selection",
    "launch-plan": "directory source-run selection",  # never --on-compute
    "scorer-add": "project preset config condition custom-loss term " + _RESOURCE,
    "pipeline-init": "directory scorer preset metric structures design source-run all-generators",
    "pipeline-repair": "directory metric structures",
    "pipeline-plan": "directory source-run",
    "pipeline-status": "directory digest",
    "pipeline-results": "directory stage metric replicate descending ascending output digest",
    "status": "directory campaign target tool config",
    "campaign-status": "directory campaign target tool config",
    "results": "directory design limit offset " + _QUERY,
    "results-select": "directory design review-only " + _QUERY,
    "selection-show": "directory",
    "selection-freeze": "directory approve",
}
_PRIVILEGED = {
    "pipeline-run": "directory approve source-run",
    "launch-run": "directory",
    "launch-submit": "directory approve",
    "score-run": "directory scorer selection plan-only author-only",
    "target-msa": "project output cpus memory-gb walltime account partition",
    "tools install": "project asset set root accept-license replace-registration allow-build builder fakeroot build-cpus build-memory-gb build-walltime",
    "tools link": "project asset set root directory accept-license replace-registration",
}
_CAMPAIGN = {key for key, value in {**_SAFE, **_PRIVILEGED}.items() if "directory" in value.split()} - {"tools link"}
_PROJECT = {key for key, value in {**_SAFE, **_PRIVILEGED}.items() if "project" in value.split()}
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class PreflightRejected(ValueError):
    """A new action failed admission before any scientific submission."""


def _preflight(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except (ValueError, FileNotFoundError) as error:
        raise PreflightRejected(str(error)) from error


def instructions(config: dict) -> str:
    """Expose the exact admission grammar to every role, not just validators."""
    usage = {
        "tools-describe": "TOOL", "tools-catalog": "[RECIPE_ID]",
        "launch-add": "NAME --tool TOOL [--config MODEL_YAML]",
        "launch-check": "NAME", "launch-plan": "NAME", "launch-run": "NAME",
        "launch-submit": "RUN_ID --approve DIGEST",
        "scorer-add": "NAME (--config MODEL_YAML | --preset PRESET)",
        "pipeline-init": "NAME (--design LAUNCH | --source-run RUN_ID) [--scorer SCORER]",
        "pipeline-repair": "NAME", "pipeline-plan": "NAME", "pipeline-run": "NAME",
        "pipeline-status": "NAME", "pipeline-results": "NAME --stage STAGE --metric METRIC",
        "results-select": "NAME", "selection-show": "NAME",
        "selection-freeze": "NAME --approve DIGEST",
        "score-run": "[SOURCE_RUN] --scorer SCORER [--selection SELECTION]",
        "target-msa": "TARGET_NAME", "tools-install": "RECIPE_ID", "tools-link": "RECIPE_ID",
        "config check": "--general GENERAL_YAML --model MODEL_YAML",
    }
    rows = [
        "Managed native actions: return action='native', command=[argv tokens WITHOUT executable].",
        f"Project: {config['project']}; campaign: {config['campaign']}.",
        "No shell, subprocess, sbatch, --on-compute, --local-build, controller --resume, or hidden flags.",
        "Scientific --project/--directory select these exact scopes; explicit alternatives are refused.",
        "Scientific config/output paths must be in this project, campaign, or run work directory.",
        "Provisioning --asset/--root/--directory may name existing external shared assets; native",
        "install/link permission and collision/replace rules apply. Shared assets need not be copied.",
        "Discover every registered plugin with tools catalog/tools describe or config schema --tool TOOL.",
        "Use tools list for configured installations whose required files validate.",
        "Author full upstream YAML settings; plugin/scorer/metric choices are not restricted by this adapter.",
        "Scoring path: scorer-add NAME --config FILE; score-run --scorer NAME --author-only;",
        "then pipeline-init NAME --source-run RUN_ID --scorer NAME, or review results-select,",
        "selection-freeze --approve REVIEW_DIGEST, then score-run --scorer NAME --selection SELECTION.",
        "Pipeline-run/launch-run/score-run freeze native plans automatically and reserve actual worst-case compute.",
        "Pipeline-run can instead consume an exact existing --approve digest; launch-submit requires it.",
        "score-run --author-only and --plan-only never submit. launch-plan/pipeline-plan never submit.",
        "Polling is code-only. Ambiguous submissions are never replayed; terminal jobs require native ingestion evidence.",
        "Install/link use shipped recipe IDs only. install_tools permission is required for both;",
        "source builds also require allow_build permission and --allow-build. Agents cannot accept legal terms;",
        "accepted_licenses must already contain the recipe ID or exact license name. --accept-license cannot grant consent.",
        "Installs run as durable CPU-only jobs with recipe/--build-* walltime budgets; no readiness smoke tests.",
        "Available commands and their ONLY allowed options (repeatable flags follow upstream CLI schemas):",
    ]
    from typer.main import get_command

    from bindocracy.cli import app
    commands = get_command(app)
    for key, options in {**_SAFE, **_PRIVILEGED}.items():
        rows.append(f"  {key} {usage.get(key, '')}; options: " + (", ".join("--" + option for option in options.split()) or "none"))
        leaf = commands
        for name in key.split():
            leaf = leaf.commands[name]
        allowed = {"--" + option for option in options.split()}
        for parameter in leaf.params:
            names = allowed.intersection(getattr(parameter, "opts", ()))
            if names and getattr(parameter, "help", None):
                repeated = " (repeatable)" if getattr(parameter, "multiple", False) else ""
                rows.append("    " + "/".join(sorted(names)) + repeated + ": " + parameter.help)
    rows.append("Current permissions: " + json.dumps(config["permissions"], sort_keys=True))
    return "\n".join(rows)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _inside(path, roots):
    path = Path(path).expanduser()
    path = (path if path.is_absolute() else roots[-1] / path).resolve()
    if not any(path.is_relative_to(root) for root in roots):
        raise ValueError(f"Path is outside the research project/campaign/work scope: {path}")
    return path


def _scope(config, work):
    from bindocracy.launches.authoring import load_campaign
    from bindocracy.onboarding.project import load_project
    project, project_path = load_project(Path(config["project"]), validate_installation=False)
    campaign, root = load_campaign(Path(config["campaign"]))
    if Path(campaign.project_config).resolve() != project_path.resolve():
        raise ValueError("Campaign belongs to a different project")
    return project_path.resolve(), root.resolve(), (project.project_dir.resolve(), root.resolve(), Path(work).resolve())


def _parse(command, config, work):
    """Parse with the upstream CLI but invoke nothing; reject ambiguous aliases."""
    from typer.main import get_command

    from bindocracy.cli import app
    if (not isinstance(command, list) or not command or not command[0]
            or any(not isinstance(arg, str) or "\0" in arg or "\n" in arg for arg in command)):
        raise ValueError("native command must be a nonempty argv list without an executable")
    key = " ".join(command[:2]) if command[0] in {"config", "tools"} else command[0]
    allowed = {**_SAFE, **_PRIVILEGED}
    if key not in allowed:
        raise ValueError(f"Unsupported managed native command: {key}; executable/shell/direct scheduler commands are forbidden")
    prefix = key.split()
    argv = command[len(prefix):]
    options = {"--" + value for value in allowed[key].split()}
    for token in argv:
        if token == "--" or (token.startswith("-") and not re.fullmatch(r"-\d+(?:\.\d+)?", token)
                             and token.split("=", 1)[0] not in options):
            raise ValueError(f"Option is not authorized for {key}: {token}")
    leaf = get_command(app)
    for name in prefix:
        leaf = leaf.commands[name]
    # Click silently accepts duplicate singleton flags; reject instead.
    for parameter in leaf.params:
        if not getattr(parameter, "multiple", False):
            aliases = set(getattr(parameter, "opts", ())) | set(getattr(parameter, "secondary_opts", ()))
            if sum(token.split("=", 1)[0] in aliases for token in argv) > 1:
                raise ValueError(f"Duplicate native option: {parameter.name}")
    try:
        context = leaf.make_context(key, argv)
    except Exception as error:
        raise ValueError(f"Invalid native arguments for {key}: {error}") from error
    params = context.params
    project, campaign, roots = _scope(config, work)
    if key in _CAMPAIGN:
        requested = params.get("directory", Path("."))
        if Path(requested) != Path(".") and Path(requested).resolve() != campaign:
            raise ValueError("--directory must name this research campaign")
        params["directory"] = campaign
    if key in _PROJECT:
        requested = params.get("project")
        if requested is not None and Path(requested).resolve() not in {project, project.parent}:
            raise ValueError("--project must name this research project")
        params["project"] = project
    # Typer converts CLI path strings only inside its callback wrapper. Privileged
    # adapters call native APIs directly, so normalize using the parser's schema.
    for parameter in leaf.params:
        name = parameter.name
        value = params.get(name)
        if value is not None and getattr(parameter.type, "name", None) == "path" and name not in {"directory", "project"}:
            params[name] = _asset_path(value, work) if key in {"tools install", "tools link"} else _inside(value, roots)
    if key == "tools link" and params.get("directory") is not None:
        params["directory"] = _asset_path(params["directory"], work)
    for field in ("name", "source_run", "selection_name", "run_id", "scorer", "design"):
        value = params.get(field)
        for identity in value if isinstance(value, (list, tuple)) else (value,):
            if identity is not None and (not _NAME.fullmatch(identity) or identity in {".", ".."}):
                raise ValueError(f"Invalid native identity {field}: {identity}")
    if key == "tools catalog" and params.get("recipe") is not None:
        _registered_recipe(params["recipe"])
    return key, leaf, context


def _asset_path(value, work):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(work) / path).resolve()


def _registered_recipe(name):
    from bindocracy.provisioning.cli import _recipes
    recipes = _recipes()
    if name not in recipes:
        raise ValueError("Managed provisioning accepts only registered tools catalog recipe IDs, not executable local recipes")
    return recipes[name]


def _install_permissions(params, config, recipe):
    permissions = config["permissions"]
    if not permissions["install_tools"]:
        raise ValueError("Research permission install_tools is disabled (including linking)")
    accepted = permissions["accepted_licenses"]
    consent = recipe.id in accepted or recipe.license.name in accepted
    if recipe.license.acceptance_required and not consent:
        raise ValueError(f"License requires prior user acceptance: {recipe.id} / {recipe.license.name}")
    if params.get("accept_license") and not consent:
        raise ValueError("An agent cannot accept a license; add the reviewed recipe ID or license name to accepted_licenses")
    if params.get("allow_build") and not permissions["allow_build"]:
        raise ValueError("Research permission allow_build is disabled")
    return consent


def _resource_cost(resources, seconds, *, gpu="gpus", cpu="cpus"):
    values = (resources[gpu], resources[cpu], seconds)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Native resources must be finite and nonnegative")
    return {"gpu_hours": resources[gpu] * seconds / 3600,
            "cpu_hours": resources[cpu] * seconds / 3600}


def _add(total, value):
    for key in total:
        total[key] += value[key]
    return total


def pipeline_costs(plan):
    """Bound every worker plus all controllers, including last admitted job tails.

    Stage candidate counts may only become known after upstream ingestion. In
    that case use the actual frozen admission cap and deadline, not model claims.
    """
    controller = plan["pipeline"]["controller"]
    total = _resource_cost(controller, slurm_walltime_seconds(controller["walltime"]))
    for stage in plan["pipeline"]["stages"]:
        resources = plan["launches"][stage["name"]]["resources"]
        # Native Slurm runtime resolution rounds worker walltime up to minutes.
        wall = math.ceil(slurm_walltime_seconds(resources["walltime"]) / 60) * 60
        workers = plan["stage_workers"][stage["name"]]
        # A pipeline deadline closes downstream admission, not an already-running
        # stage controller. Bound its actual allocation plus the final job tail.
        duration = workers * (slurm_walltime_seconds(controller["walltime"]) + wall)
        if stage["name"] in plan["task_counts"]:
            duration = min(duration, plan["task_counts"][stage["name"]] * wall)
        _add(total, _resource_cost(resources, duration))
        _add(total, _resource_cost(controller, slurm_walltime_seconds(controller["walltime"])))
    return total


def launch_costs(plan):
    controller = plan["site"]["controller"]
    total = _resource_cost(controller, slurm_walltime_seconds(controller["walltime"]))
    for run in plan["runs"]:
        resources = run["resources"]
        _add(total, _resource_cost(resources, run["tasks"] * resources["runtime"] * 60,
                                   gpu="gpu", cpu="cpus_per_task"))
    return total


@contextlib.contextmanager
def _locked(work, action_id):
    if (not isinstance(action_id, (str, int)) or isinstance(action_id, bool)
            or not _NAME.fullmatch(str(action_id)) or str(action_id) in {".", ".."}):
        raise ValueError("Action id must be a simple numeric or UUID identity")
    root = Path(work).resolve()
    directory = root / "actions" / str(action_id)
    if directory.is_symlink() or (root / "actions").is_symlink():
        raise ValueError("Action journal cannot be a symlink")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield directory


def prepare(action: dict, config: dict, work: Path) -> dict:
    """Validate and freeze the actual native plan. Never submit or install."""
    with _locked(work, action["id"]) as directory:
        saved = directory / "prepared.json"
        request = _digest(action)
        if saved.exists():
            prepared = json.loads(saved.read_text())
            if prepared["request_digest"] != request:
                raise ValueError("Action id already belongs to another request")
            return prepared
        key, _, context = _preflight(_parse, action.get("command"), config, work)
        p = context.params
        campaign = Path(config["campaign"]).resolve()
        prepared = {"id": str(action["id"]), "command": action["command"], "kind": "cli",
                    "request_digest": request, "costs": {"gpu_hours": 0.0, "cpu_hours": 0.0},
                    "project": str(Path(config["project"]).resolve()), "campaign": str(campaign)}
        if key == "pipeline-run":
            from bindocracy.pipelines.planning import current_plan, load_pipeline, plan_pipeline
            if p.get("approve"):
                if p.get("source_run"):
                    raise PreflightRejected("A frozen pipeline approval cannot change source_run")
                path = current_plan(campaign, p["name"], approve=p["approve"])
                plan = load_pipeline(path)
            else:
                plan = _preflight(plan_pipeline, campaign, p["name"], source_run=p.get("source_run"))
                path = Path(plan["plan_dir"]) / "plan.json"
            if Path(plan["campaign_directory"]).resolve() != campaign:
                raise ValueError("Native pipeline belongs to another campaign")
            prepared.update(kind="pipeline", plan=str(path), digest=plan["digest"], costs=pipeline_costs(plan))
        elif key in {"launch-run", "launch-submit"} or (key == "score-run" and not p["author_only"] and not p["plan_only"]):
            from bindocracy.campaign.plan import load_plan
            from bindocracy.launches.execution import prepare_launch, read_record
            if key == "launch-submit":
                record = read_record(campaign, p["run_id"])
            else:
                if key == "score-run":
                    from bindocracy.onboarding.scorers import materialize_scorer
                    if bool(p.get("source_run")) == bool(p.get("selection_name")):
                        raise PreflightRejected("Choose exactly one scoring source_run or --selection")
                    _preflight(materialize_scorer, campaign, p["scorer"])
                preparation_key = f"research:{Path(work).resolve()}:{action['id']}"
                reservation = campaign / ".bindocracy/preparations" / (hashlib.sha256(preparation_key.encode()).hexdigest() + ".json")
                # Existing reservation recovery must not be classified as a
                # fresh validation failure: its identity is already durable.
                operation = prepare_launch if reservation.exists() else lambda *args, **kwargs: _preflight(prepare_launch, *args, **kwargs)
                record = operation(campaign, p.get("scorer") or p["name"],
                                   source_run=p.get("source_run"), selection_name=p.get("selection_name"),
                                   preparation_key=preparation_key)
            plan = load_plan(Path(record["plan"]))
            if p.get("approve") and p["approve"] != plan["digest"]:
                raise ValueError("Launch approval digest differs from the frozen native plan")
            prepared.update(kind="launch", plan=str(record["plan"]), run_id=record["run_id"],
                            digest=plan["digest"], costs=launch_costs(plan))
        elif key == "target-msa":
            from bindocracy.onboarding.msa import prepare_project_msa
            native = _preflight(prepare_project_msa, **{name: value for name, value in p.items() if name != "dry_run"})
            prepared.update(kind="msa", native=native, costs=native["costs"])
        elif key in {"tools install", "tools link"}:
            from bindocracy.provisioning.cli import _pairs
            recipe = _preflight(_registered_recipe, p["recipe"])
            consent = _preflight(_install_permissions, p, config, recipe)
            assets = {name: str(_asset_path(path, work)) for name, path in _preflight(_pairs, p.get("asset")).items()}
            settings = _preflight(_pairs, p.get("settings"))
            kwargs = {"project_path": Path(prepared["project"]), "local_assets": {name: Path(value) for name, value in assets.items()},
                      "text_settings": settings, "root": p.get("root"), "accept_license": consent,
                      "replace": p["replace_registration"]}
            if key == "tools install":
                from bindocracy.provisioning.compute import prepare_install_job
                building = any(asset.type == "build" for asset in recipe.assets)
                if building and (not config["permissions"]["allow_build"] or not p["allow_build"]):
                    raise PreflightRejected("Source build requires user allow_build permission and --allow-build")
                native = _preflight(prepare_install_job, recipe, **kwargs, allow_build=p["allow_build"],
                    builder=p["builder"], fakeroot=p["fakeroot"], build_cpus=p["build_cpus"],
                    build_memory_gb=p["build_memory_gb"], build_walltime=p["build_walltime"])
                prepared.update(kind="install", native=native, costs=native["costs"])
            else:
                prepared.update(kind="link", recipe=recipe.model_dump(mode="json"), assets=assets, settings=settings,
                                root=str(p["root"]) if p["root"] else None,
                                directory=str(p["directory"]) if p["directory"] else None,
                                accept_license=consent, replace=p["replace_registration"])
        elif key == "score-run" and p["author_only"] and p["plan_only"]:
            raise PreflightRejected("Choose --author-only or --plan-only")
        for value in prepared["costs"].values():
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid native reservation cost")
        if prepared["kind"] in {"install", "link"}:
            before = Path(prepared["project"]).read_text()
            prepared["project_before"] = before
            prepared["registration_tool"] = (prepared["native"]["recipe"] if prepared["kind"] == "install" else prepared["recipe"])["tool"]
        prepared["integrity"] = _digest(prepared)
        control._atomic(saved, prepared)
        return prepared


def _invoke_cli(leaf, context):
    from bindocracy.cli_output import _MACHINE
    stdout, stderr = io.StringIO(), io.StringIO()
    token = _MACHINE.set(True)
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), context:
            leaf.invoke(context)
        envelope = json.loads(stdout.getvalue())
        if envelope.get("ok") is not True:
            raise ValueError(envelope)
        return envelope["result"]
    except Exception as error:
        raise ValueError(f"Native command failed: {stderr.getvalue() or stdout.getvalue() or str(error)}") from error
    finally:
        _MACHINE.reset(token)


def _measurements(key, result):
    """Normalize observed values only, retaining native protocol/run identities."""
    values = []
    if key == "pipeline-results":
        for row in result.get("rows", []):
            if row.get("status") == "ok" and isinstance(row.get("value"), (int, float)) and math.isfinite(row["value"]):
                values.append({"metric": row["metric"], "value": row["value"], "candidate_id": row["design_id"],
                               "run_id": row["run_id"], "evaluator": row["database_run_id"],
                               "replicate": row["replicate"]})
    elif key == "results":
        query = result.get("query", {})
        for candidate in result.get("candidates", []):
            for score in candidate.get("scores", []):
                if score.get("status") == "ok" and isinstance(score.get("value"), (int, float)) and math.isfinite(score["value"]):
                    values.append({"metric": score["name"], "value": score["value"],
                                   "candidate_id": candidate["design_id"], "run_id": score["run_id"],
                                   "evaluator": score["run_id"], "replicate": score["replicate"],
                                   "model_config_id": score["model_config_id"]})
            if (not candidate.get("scores") and query.get("evaluator") and query.get("metric")
                    and candidate.get("metric_status") == "ok"
                    and isinstance(candidate.get("metric_value"), (int, float))
                    and math.isfinite(candidate["metric_value"])):
                values.append({"metric": query["metric"], "value": candidate["metric_value"],
                               "candidate_id": candidate["design_id"], "run_id": query["evaluator"],
                               "evaluator": query["evaluator"], "replicate": query["replicate"]})
    return {**result, "measurements": values} if values else result


def _project_update(prepared, directory):
    import copy

    import yaml
    before = prepared["project_before"]
    path = Path(prepared["project"])
    after = path.read_text()
    if before == after:
        return []
    original, updated = yaml.safe_load(before), yaml.safe_load(after)
    comparison = copy.deepcopy(updated)
    tool = prepared["registration_tool"]
    original_tools = original.get("tools", {})
    tools = comparison.setdefault("tools", {})
    if tool in original_tools:
        tools[tool] = original_tools[tool]
    else:
        tools.pop(tool, None)
    if not tools and "tools" not in original:
        comparison.pop("tools")
    if comparison != original:
        raise ValueError("Project changed outside this native tool registration; immutable input seal cannot be updated")
    # Retain both documents, but report only hashes/path, never tool credentials.
    (directory / "project-before.yaml").write_text(before)
    (directory / "project-after.yaml").write_text(after)
    return [{"path": str(path), "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
             "after_sha256": hashlib.sha256(after.encode()).hexdigest(),
             "operation": "native-tool-registration", "tool": tool}]


def _pipeline_state(result):
    stages = result.get("stages", [])
    if result["state"] == "UNKNOWN" or any(stage.get("execution_state") == "UNKNOWN" for stage in stages):
        return "unknown"
    if result.get("outstanding"):
        return "running"
    if result["state"] == "COMPLETED":
        if not stages or any(stage.get("state") != "COMPLETED" or not stage.get("database_run_id") for stage in stages):
            return "unknown"
        return "completed"
    if result["state"] in {"BLOCKED", "FAILED", "DEADLINE", "PREPARATION_FAILED", "STOPPED"}:
        return "failed"
    return "running"


def _monitor_launch(prepared):
    from bindocracy.launches.execution import completed_run
    from bindocracy.launches.status import status_report
    report = status_report(Path(prepared["campaign"]), include_pipelines=False)
    row = next((row for row in report["runs"] if row["run_id"] == prepared["run_id"]), None)
    if row is None:
        return {"state": "unknown", "result": {"error": "Owned launch is absent from native status", "run_id": prepared["run_id"]}}
    state = row["state"]
    if state == "COMPLETED":
        return {"state": "completed", "result": {**row, "completion": completed_run(Path(prepared["campaign"]), prepared["run_id"])}}
    if state in {"UNKNOWN", "WAITING"}:
        return {"state": "unknown", "result": row}
    if state in control._TERMINAL | {"BLOCKED", "PREPARATION_FAILED"}:
        return {"state": "failed", "result": row}
    return {"state": "running", "result": row}


def advance(prepared: dict, config: dict, work: Path) -> dict:
    """Execute once or monitor only. An ambiguous prior intent never means retry."""
    with _locked(work, prepared["id"]) as directory:
        if prepared.get("integrity") != _digest({key: value for key, value in prepared.items() if key != "integrity"}):
            raise ValueError("Prepared native action integrity changed")
        if json.loads((directory / "prepared.json").read_text()) != prepared:
            raise ValueError("Prepared native action differs from its persisted approval")
        key, leaf, context = _parse(prepared["command"], config, work)
        if prepared["project"] != str(Path(config["project"]).resolve()) or prepared["campaign"] != str(Path(config["campaign"]).resolve()):
            raise ValueError("Prepared action belongs to another research scope")
        if prepared["kind"] in {"install", "link"}:
            _install_permissions(context.params, config, _registered_recipe(context.params["recipe"]))
        journal_path = directory / "journal.json"
        journal = json.loads(journal_path.read_text()) if journal_path.exists() else None
        if journal and journal["state"] in {"completed", "failed"}:
            return {key: journal[key] for key in ("state", "result", "input_updates") if key in journal}
        first = journal is None
        if first:
            journal = {"state": "unknown", "phase": "intent", "integrity": prepared["integrity"]}
            control._atomic(journal_path, journal)
        try:
            kind = prepared["kind"]
            if kind == "pipeline":
                from bindocracy.pipelines.execution import pipeline_status, submit_pipeline
                from bindocracy.pipelines.planning import load_pipeline
                plan = load_pipeline(Path(prepared["plan"]), verify=first)
                if plan["digest"] != prepared["digest"]:
                    raise ValueError("Native pipeline approval changed")
                if first:
                    submit_pipeline(Path(prepared["plan"]), prepared["digest"])
                result = pipeline_status(Path(prepared["plan"]))
                # A crash before the native submission intent is ambiguous locally;
                # never create a new controller in a monitoring call.
                state = _pipeline_state(result) if result.get("attempts") else "unknown"
                outcome = {"state": state, "result": result}
            elif kind == "launch":
                if first:
                    from bindocracy.launches.execution import submit_launch
                    submit_launch(Path(prepared["campaign"]), prepared["run_id"], prepared["digest"])
                outcome = _monitor_launch(prepared)
            elif kind == "msa":
                from bindocracy.onboarding.msa import advance_project_msa
                outcome = advance_project_msa(prepared["native"])
            elif kind == "install":
                from bindocracy.provisioning.compute import advance_install_job
                outcome = advance_install_job(prepared["native"])
            elif not first:
                outcome = {"state": "unknown", "result": {"error": "Interrupted native authoring/link operation; inspect artifacts, not automatically replayed"}}
            elif kind == "link":
                from bindocracy.provisioning.schema import Recipe
                from bindocracy.provisioning.service import install_recipe
                value = install_recipe(Recipe.model_validate(prepared["recipe"]), project_path=Path(prepared["project"]),
                    local_assets={key: Path(value) for key, value in prepared["assets"].items()}, text_settings=prepared["settings"],
                    root=Path(prepared["root"]) if prepared["root"] else None,
                    directory=Path(prepared["directory"]) if prepared["directory"] else None,
                    link_only=True, accept_license=prepared["accept_license"], replace=prepared["replace"])
                outcome = {"state": "completed", "result": value}
            else:
                outcome = {"state": "completed", "result": _measurements(key, _invoke_cli(leaf, context))}
            if outcome["state"] == "completed" and prepared["kind"] in {"install", "link"}:
                outcome["input_updates"] = _project_update(prepared, directory)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            # Native durable journals retain scheduler IDs and exact tags even
            # when submission raised. The next advance only reconciles them.
            outcome = {"state": "unknown" if prepared["kind"] in {"pipeline", "launch", "msa", "install"} else "failed",
                       "result": {"error": str(error), "kind": prepared["kind"], "plan": prepared.get("plan"),
                                  "run_id": prepared.get("run_id"), "action_directory": str(directory)}}
        control._atomic(journal_path, {**journal, **outcome, "phase": "observed"})
        return outcome
