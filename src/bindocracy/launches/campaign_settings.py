"""Explicit campaign-wide admission ceilings; saving never prepares or submits work."""
from __future__ import annotations

import os
import tempfile
from contextlib import ExitStack
from itertools import chain
from pathlib import Path

import yaml
from pydantic import Field

from bindocracy.campaign import control
from bindocracy.campaign.models import Site
from bindocracy.config.models import ConfigModel
from bindocracy.launches.authoring import find_campaign, load_campaign
from bindocracy.launches.execution import _locked
from bindocracy.launches.runs import authored_lock
from bindocracy.launches.status import status_report
from bindocracy.onboarding.project import _read_yaml
from bindocracy.pipelines.planning import load_pipeline
from bindocracy.store.records import canonical_json, sha256_text

BUDGET_HELP = (
    "Campaign max_workers and max_total_gpus are shared ceilings across all runs, generators and scorers. "
    "Run orchestration.concurrency limits simultaneous stages; each tool's jobs requests individual workers. "
    "Two generators with three one-GPU workers each need ceilings of at least 6 workers / 6 GPUs "
    "and stage concurrency of at least 2. Changing jobs never raises these ceilings automatically. "
    "New authored runs size their controller deadlines automatically; campaign controller walltime "
    "is the default for manual/native launches, not per-worker time. "
    "Saving invalidates old frozen plans: create and approve new plans before submitting again. "
    "No jobs are submitted."
)


class _ControllerBudget(ConfigModel):
    walltime: str


class _SiteBudget(ConfigModel):
    max_workers: int = Field(gt=0, strict=True)
    max_total_gpus: int = Field(ge=0, strict=True)
    controller: _ControllerBudget | None = None


class _Settings(ConfigModel):
    site: _SiteBudget
    revision: str | None = None


def _snapshot(root):
    campaign, _ = load_campaign(root)
    if campaign.site is None:
        raise ValueError("Configure site.controller in campaign.yaml or project settings first; "
                         "campaign-settings edits worker/GPU ceilings and controller walltime only.")
    site = campaign.site
    return {
        "site": {"max_workers": site.max_workers, "max_total_gpus": site.max_total_gpus,
                 "controller": {"walltime": site.controller.walltime}},
        "revision": sha256_text(canonical_json({
            "campaign": (root / "campaign.yaml").read_text(), "site": site.model_dump(mode="json"),
        })),
    }, site


def read_settings(directory: Path) -> dict:
    """Return a config-file-compatible budget snapshot with a stale-edit token."""
    root = find_campaign(directory)
    # Opening/cancelling the form does not create a lock file or mutate the campaign.
    return _snapshot(root)[0]


def _unsafe_edit(root, detail):
    return ValueError(
        "Campaign settings cannot change while submitted work is active or uncertain "
        f"({detail}). Editing campaign.yaml invalidates frozen plans. Inspect bindocracy status "
        f"--directory {root}; finish or cancel work and reconcile its scheduler status, then retry. "
        "Use a new campaign if the existing work must continue."
    )


def _require_idle(root, scheduler):
    report = status_report(root, scheduler=scheduler)
    settled = control._TERMINAL | {
        "WAITING", "EDITABLE", "DISABLED", "DONE", "PARTIAL", "INCOMPLETE",
        "PREPARATION_FAILED", "STOPPED", "BLOCKED",
    }
    occupied = []
    for row in chain(report["runs"], report["pipelines"], report["authored_runs"]):
        jobs = chain(row.get("jobs", ()), (job for attempt in row.get("attempts", ()) for job in attempt["jobs"]))
        if (row["state"] not in settled or row.get("outstanding")
                or any(job["state"] not in control._TERMINAL for job in jobs)):
            occupied.append(str(row.get("run_id") or row.get("name") or row.get("manifest")))
    if report["errors"] or occupied:
        raise _unsafe_edit(root, "; ".join([*report["errors"], *occupied]))


def save_settings(directory: Path, document: dict | Path, *, original=None, scheduler=None) -> dict:
    """Atomically update only budget fields, rejecting stale or unsafe edits.

    Config files use ``site.max_workers``, ``site.max_total_gpus`` and optional
    ``site.controller.walltime``. A read snapshot's revision protects round trips.
    """
    raw = document if isinstance(document, dict) else _read_yaml(Path(document).expanduser().resolve())
    settings = _Settings.model_validate(raw)
    root = find_campaign(directory)
    with authored_lock(root), _locked(root), ExitStack() as locks:
        current, site = _snapshot(root)
        expected = original["revision"] if original is not None else settings.revision
        if expected is not None and current["revision"] != expected:
            raise ValueError("Campaign configuration changed since it was opened; reopen before saving")
        updated = site.model_dump(mode="json")
        updated.update(max_workers=settings.site.max_workers, max_total_gpus=settings.site.max_total_gpus)
        if settings.site.controller is not None:
            updated["controller"]["walltime"] = settings.site.controller.walltime
        if Site.model_validate(updated) == site:
            return current
        # A controller can hold its journal lock while preparing a native launch.
        # Never wait with launch.lock held: refuse a busy controller instead.
        for path in sorted((root / "pipelines").glob("*/plans/*/plan.json")):
            try:
                plan = load_pipeline(path, verify=False)
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise _unsafe_edit(root, f"cannot inspect {path}: {error}") from error
            if locks.enter_context(control._locked(plan, blocking=False)) is None:
                raise _unsafe_edit(root, "controller busy or uncertain: " + plan["name"])
        _require_idle(root, scheduler or control.Slurm(timeout=10))
        path = root / "campaign.yaml"
        campaign_raw = _read_yaml(path)
        if campaign_raw.get("site") is None:
            campaign_raw["site"] = updated
        else:
            campaign_raw["site"].update(max_workers=updated["max_workers"], max_total_gpus=updated["max_total_gpus"])
            if settings.site.controller is not None:
                campaign_raw["site"]["controller"]["walltime"] = updated["controller"]["walltime"]
        contents = yaml.safe_dump(campaign_raw, sort_keys=False)
        fd, temporary = tempfile.mkstemp(prefix=".campaign-", suffix=".yaml", dir=root)
        try:
            with os.fdopen(fd, "w") as stream:
                os.fchmod(stream.fileno(), path.stat().st_mode & 0o777)
                stream.write(contents)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory_fd = os.open(root, os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return _snapshot(root)[0]
