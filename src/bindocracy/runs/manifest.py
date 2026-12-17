"""The run manifest: persistent identity and layout for one execution.

`run.json` is the stable handoff between planning, generation, collection, and
ingestion. It is created before any GPU work starts and is never rewritten, so
a restarted Snakemake execution reuses the same `run_id` and the same archived
inputs instead of quietly starting a second run.

Layout, all paths inside the manifest relative to the run directory:

    runs/<name>/
    |-- run.json
    |-- provenance/<driver>.py       the code that ran, archived and executed
    |-- tasks/0000/{designs.jsonl,status.json}
    |-- logs/
    `-- collected.json
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict

from bindocracy.config.load import LoadedConfigs, sha256_file
from bindocracy.paths import CHECKOUT_ROOT
from bindocracy.runs.inputs import InputDigest, TargetDigest, digest_of
from bindocracy.store.records import ConfigRecord, RunKind, RunRecord, new_id, utc_now

MANIFEST_NAME = "run.json"
DESIGNS_FILE = "designs.jsonl"
STATUS_FILE = "status.json"


@dataclass(frozen=True)
class ToolPlan:
    """What a tool's plugin must supply to have a run planned for it.

    Everything below this line is generic. A tool contributes its task count,
    its per-task output name, and the files worth archiving; it never reaches
    into the manifest itself.
    """

    jobs: int
    designs_per_task: int
    designs_file: str
    archives: dict[str, Path]
    container: Path
    workflow: dict[str, Any]
    # What the tool will attempt on the way there. Equal to designs_per_task
    # for a tool that produces exactly what it is asked for (Mosaic); larger
    # for one that generates a pool and keeps a budget (BoltzGen).
    generated_per_task: int | None = None
    # Every file this tool reads, keyed by a label. The plugin declares them,
    # because only it knows what it consumes: Mosaic reads the FASTA and the
    # MSA, BoltzGen reads the structure and ignores both. Digested so the run
    # records the bytes it used, and verified before the tool starts.
    inputs: dict[str, Path] = field(default_factory=dict)
    # What kind of run this is. Defaults to generation, so every existing
    # plugin keeps its behaviour without being touched. A scorer sets
    # RunKind.EVALUATE, which is the whole of what the manifest needs to know
    # about it -- the fan-out, the launch command and the adapter are already
    # the plugin's business and none of them care which kind it is.
    kind: RunKind = RunKind.GENERATE
    # Optional relative destinations below provenance/, preserving multi-file
    # extensions and preventing collisions between structure basenames.
    archive_paths: dict[str, str] = field(default_factory=dict)


class ManifestError(RuntimeError):
    """An existing run directory cannot be reused for the requested configs."""


class ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TaskPlan(ManifestModel):
    """One Mosaic task: one process, one GPU, one output directory."""

    task_id: int
    directory: str
    designs: str
    status: str
    log: str
    # Final outputs this task is asked for.
    n_requested: int
    # Candidates it will generate to get there, when that is a different
    # number. None means the tool attempts exactly n_requested.
    n_generated: int | None = None


class ArchivedFile(ManifestModel):
    """A file copied into provenance/ so the run stays inspectable."""

    path: str
    source_uri: str
    sha256: str


class RunManifest(ManifestModel):
    schema_version: Literal[1] = 1
    run_id: str
    name: str
    tool: str
    kind: RunKind
    general_config_id: str
    model_config_id: str
    created_at: datetime
    run_dir: str
    tasks: tuple[TaskPlan, ...]
    designs_per_task: int
    resources: dict[str, Any]
    provenance: dict[str, ArchivedFile]
    container: str
    container_digest: str | None
    code_revision: str | None
    workflow: dict[str, Any]
    attempt_id: str | None = None
    task_digest: str | None = None
    environment_digest: str | None = None
    # The biological target, by content rather than by path. One database
    # follows one target, and this is what makes that checkable.
    target: TargetDigest | None = None
    # Every referenced input, digested when the run was planned.
    inputs: dict[str, InputDigest] = {}
    # Carried whole so ingestion can insert the config pair without re-reading
    # and re-validating YAML that may have changed since the run was planned.
    config: ConfigRecord

    @property
    def directory(self) -> Path:
        return Path(self.run_dir)

    def path(self, relative: str) -> Path:
        return self.directory / relative

    @classmethod
    def read(cls, manifest_path: str | Path) -> Self:
        return cls.model_validate_json(Path(manifest_path).read_text())

    def verify_inputs(self) -> None:
        """Refuse to launch if a recorded input has changed since planning.

        Recording a digest is only worth anything if something checks it. The
        files here sit on a shared lab filesystem and are edited in place: a
        replaced FASTA, MSA, structure, spec, or wrapper would otherwise let a
        run consume bytes its own manifest does not describe.
        """
        changed = [
            f"{label}: {digest.uri}"
            for label, digest in self.inputs.items()
            if not digest.matches(digest.uri)
        ]
        archived = [
            f"{label}: {archive.path}"
            for label, archive in self.provenance.items()
            if sha256_file(self.path(archive.path)) != archive.sha256
        ]
        if changed or archived:
            raise ManifestError(
                f"run {self.run_id} cannot launch: inputs no longer match what it "
                "was planned with.\n"
                + "\n".join(f"  changed  {item}" for item in changed)
                + "\n".join(f"  archived {item}" for item in archived)
            )
        # A lock describes a closed file/dependency inventory. Checking only the
        # files above cannot detect additions to a bundle or dependency tree.
        # This input-label hook keeps the closure check generic across tools.
        if "kit_lock" in self.inputs:
            from bindocracy.kits.models import KitError
            from bindocracy.kits.resolve import load_lock

            try:
                load_lock(Path(self.inputs["kit_lock"].uri))
            except (KitError, OSError) as error:
                raise ManifestError(
                    f"run {self.run_id} kit lock no longer verifies: {error}"
                ) from error

    @property
    def parent_run_id(self) -> str | None:
        """Exact source UUID, including pre-parent-field frozen campaign runs."""
        if "parent_run_ids" in self.workflow and self.parent_run_ids:
            return None
        parent = self.workflow.get("parent_run_id")
        if parent is not None:
            if not isinstance(parent, str) or not parent:
                raise ManifestError("invalid frozen parent run UUID")
            return parent
        if self.kind != RunKind.EVALUATE:
            return None
        binding = self.directory / "campaign-binding.json"
        if binding.is_symlink():
            raise ManifestError(f"source provenance must not follow symlinks: {binding}")
        if not binding.is_file():
            return None  # Native scoring may deliberately pool several source runs.
        from bindocracy.campaign.plan import load_plan

        plan_dir = Path(json.loads(binding.read_text())["plan_dir"])
        if any(path.is_symlink() for path in (plan_dir / "plan.json", plan_dir, *plan_dir.parents)):
            raise ManifestError("frozen scoring plan must not follow symlinks")
        plan = load_plan(plan_dir / "plan.json", verify=False)
        launch = plan.get("launch")
        if launch is None:
            return None
        if (launch["stage"] != "score" or launch["run_id"] != self.name
                or len(plan["runs"]) != 1
                or plan["runs"][0]["manifest"] != str(self.directory / MANIFEST_NAME)
                or plan.get("artifacts", {}).get(str(self.directory / MANIFEST_NAME))
                != sha256_file(self.directory / MANIFEST_NAME)):
            raise ManifestError("frozen scoring plan disagrees with native run identity")
        source = launch.get("parent_run_id")
        if not source or source in {".", ".."} or Path(source).name != source:
            raise ManifestError("frozen scoring plan has no exact source execution")
        root = Path(plan["database"]).parent
        directory = root / "runs" / source
        manifest_path = directory / "results" / source / MANIFEST_NAME
        source_plan_path = directory / "plan" / "plan.json"
        for path in (binding, plan_dir / "plan.json", manifest_path, source_plan_path):
            if any(component.is_symlink() for component in (path, *path.parents)):
                raise ManifestError(f"source provenance must not follow symlinks: {path}")
        source_plan = load_plan(source_plan_path, verify=False)
        identity = source_plan.get("launch") or {}
        if (identity.get("run_id") != source or identity.get("stage") != "design"
                or identity.get("campaign") != launch["campaign"]
                or identity.get("target") != launch["target"]
                or source_plan["database"] != plan["database"]
                or source_plan["runs"][0]["manifest"] != str(manifest_path)
                or source_plan.get("artifacts", {}).get(str(manifest_path)) != sha256_file(manifest_path)):
            raise ManifestError("source execution is not bound to the same frozen campaign")
        parent_manifest = RunManifest.read(manifest_path)
        if (parent_manifest.name != source or parent_manifest.kind != RunKind.GENERATE
                or parent_manifest.directory != manifest_path.parent
                or parent_manifest.tool != identity.get("tool")):
            raise ManifestError("source manifest disagrees with frozen source identity")
        return parent_manifest.run_id

    @property
    def parent_run_ids(self) -> tuple[str, ...]:
        """Exact source UUIDs; a union has no arbitrary single parent."""
        if "parent_run_ids" in self.workflow:
            parents = self.workflow["parent_run_ids"]
            if (not isinstance(parents, list) or not parents
                    or any(not isinstance(parent, str) or not parent for parent in parents)
                    or len(set(parents)) != len(parents)
                    or self.workflow.get("parent_run_id") is not None):
                raise ManifestError("invalid frozen parent run UUIDs")
            return tuple(parents)
        parent = self.parent_run_id
        return (parent,) if parent is not None else ()

    def to_run_record(self) -> RunRecord:
        """The run row this manifest describes, before any output is parsed."""
        return RunRecord(
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            name=self.name,
            tool=self.tool,
            kind=self.kind,
            model_config_id=self.model_config_id,
            n_requested=self.designs_per_task * len(self.tasks),
            container_digest=self.container_digest,
            code_revision=self.code_revision,
            workflow_metadata={
                **self.workflow,
                **{
                    key: getattr(self, key)
                    for key in ("attempt_id", "task_digest", "environment_digest")
                    if getattr(self, key) is not None
                },
            },
            resources=self.resources,
            output_uri=self.run_dir,
            created_at=self.created_at,
        )


def plan_run(
    loaded: LoadedConfigs,
    tool_plan: ToolPlan,
    run_dir: str | Path,
    *,
    name: str | None = None,
    identity: dict[str, str] | None = None,
) -> RunManifest:
    """Create the run directory and manifest, or reuse a matching existing one.

    Restart-safe: an existing manifest for the same config pair is returned
    unchanged, keeping its run ID and its archived copies of the inputs.
    """
    if identity is None:
        from bindocracy.benchmark.identity import execution_identity

        identity = execution_identity()
    directory = Path(run_dir).resolve()
    manifest_path = directory / MANIFEST_NAME
    if manifest_path.is_file():
        existing = _reuse(manifest_path, loaded)
        if any(
            getattr(existing, key) != identity.get(key)
            for key in ("attempt_id", "task_digest", "environment_digest")
        ):
            raise ManifestError("run directory belongs to a different benchmark attempt")
        return existing

    config = loaded.to_record()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "provenance").mkdir(exist_ok=True)
    (directory / "logs").mkdir(exist_ok=True)

    tasks = []
    for task_id in range(tool_plan.jobs):
        task_dir = f"tasks/{task_id:04d}"
        (directory / task_dir).mkdir(parents=True, exist_ok=True)
        tasks.append(
            TaskPlan(
                task_id=task_id,
                directory=task_dir,
                designs=f"{task_dir}/{tool_plan.designs_file}",
                status=f"{task_dir}/{STATUS_FILE}",
                log=f"logs/task-{task_id:04d}.log",
                n_requested=tool_plan.designs_per_task,
                n_generated=tool_plan.generated_per_task,
            )
        )

    # Only inputs that are *consumed by the run* are archived -- Mosaic's driver
    # script, BoltzGen's design spec. The configs are carried whole in `config`
    # below and stored in the database, so copying their YAML would be a third
    # copy that nothing reads, and would make a file on a shared filesystem
    # load-bearing again.
    provenance = _archive_all(tool_plan.archives, directory, tool_plan.archive_paths)

    inputs = {label: digest_of(path) for label, path in tool_plan.inputs.items()}

    manifest = RunManifest(
        run_id=new_id(),
        **identity,
        name=name or loaded.model.name,
        tool=loaded.model.tool,
        kind=tool_plan.kind,
        general_config_id=config.general_config_id,
        model_config_id=config.model_config_id,
        created_at=utc_now(),
        run_dir=str(directory),
        tasks=tuple(tasks),
        designs_per_task=tool_plan.designs_per_task,
        resources=loaded.model.resources.model_dump(mode="json"),
        provenance=provenance,
        container=str(tool_plan.container),
        container_digest=None,
        code_revision=_code_revision(),
        workflow={"engine": "snakemake", **tool_plan.workflow},
        target=TargetDigest.of(
            loaded.general.target.name, loaded.preflight.target_sequence
        ),
        inputs=inputs,
        config=config,
    )
    _write_atomic(manifest_path, manifest.model_dump_json(indent=2) + "\n")
    return manifest


def _reuse(manifest_path: Path, loaded: LoadedConfigs) -> RunManifest:
    """Return an existing manifest, or refuse it loudly.

    Two ways a reused run can be wrong: the configuration changed under it, or
    an archived input was edited in place after being copied. Both are checked
    here, because everything downstream trusts the manifest.
    """
    manifest = RunManifest.read(manifest_path)
    config = loaded.to_record()
    if manifest.model_config_id != config.model_config_id:
        raise ManifestError(
            f"{manifest_path} was planned for model_config_id="
            f"{manifest.model_config_id}, not {config.model_config_id}; "
            "give this execution a different name"
        )

    tampered = [
        archived.path
        for archived in manifest.provenance.values()
        if sha256_file(manifest.directory / archived.path) != archived.sha256
    ]
    if tampered:
        raise ManifestError(
            f"{manifest_path} records archived inputs that have since changed: "
            + ", ".join(tampered)
            + "\nThe archive is what the run executes, so it cannot be edited."
        )
    return manifest


def _archive_all(
    sources: dict[str, Path], directory: Path, archive_paths: dict[str, str] | None = None,
) -> dict[str, ArchivedFile]:
    """Freeze files with validated, collision-free relative destinations."""
    overrides = archive_paths or {}
    if set(overrides) - set(sources):
        raise ManifestError("archive_paths names an unknown input")
    claimed: dict[Path, str] = {}
    destinations: dict[str, str] = {}
    for label, source in sources.items():
        name = overrides.get(label, source.name)
        relative = Path(name)
        if (
            not name or relative.is_absolute() or "\\" in name
            or any(part in {"", ".", ".."} for part in name.split("/"))
        ):
            raise ManifestError(f"unsafe archive destination: {name!r}")
        for previous, owner in claimed.items():
            if (
                relative == previous or relative in previous.parents
                or previous in relative.parents
            ):
                raise ManifestError(
                    f"cannot archive {label} and {owner}: destinations would overwrite "
                    "each other in provenance/"
                )
        claimed[relative] = label
        destinations[label] = name
    return {
        label: _archive(source, directory, destinations[label])
        for label, source in sources.items()
    }


def _archive(source: Path, directory: Path, filename: str) -> ArchivedFile:
    """Copy one input into provenance/ and record where it came from."""
    destination = directory / "provenance" / filename
    if not destination.resolve().is_relative_to((directory / "provenance").resolve()):
        raise ManifestError(f"archive destination escapes provenance: {filename}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return ArchivedFile(
        path=f"provenance/{filename}",
        source_uri=str(source.resolve()),
        sha256=sha256_file(destination),
    )


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _code_revision() -> str | None:
    """The bindocracy commit that planned this run, when there is one."""
    if CHECKOUT_ROOT is None:
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(CHECKOUT_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    """Serialize JSON-compatible data so a reader never sees a half file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(destination, json.dumps(payload, indent=2) + "\n")
    return destination
