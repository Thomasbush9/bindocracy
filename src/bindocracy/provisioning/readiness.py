"""Bounded, read-only readiness checks; never load a model or hash large assets."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field

from bindocracy import __version__
from bindocracy.onboarding.project import Project, _node_local
from bindocracy.onboarding.templates import lookup, runtime_fields

from .schema import RecipeModel

SCOPE = "GPU arithmetic only; model inference, weights compatibility and binder quality are not tested."


class Receipt(RecipeModel):
    schema_version: Literal[1] = 1
    tool: str
    status: Literal["running", "passed", "failed", "cancelled"]
    snapshot: dict
    message: str
    log: str
    request: str
    slurm_job_id: str | None = None
    devices: list[dict] = Field(default_factory=list)
    scope: str = SCOPE


def snapshot(tool: str, project: Project, config: Path) -> dict:
    settings = project.tools[tool]
    identities = {}
    for field in runtime_fields(tool):
        value = lookup(settings, field.path)
        if not value or field.kind == "text" or _node_local(field.path):
            continue
        path = Path(value).resolve()
        info = path.stat()
        # Mount/device and inode identities need not agree across cluster clients.
        # Compare shared file metadata, not login-node filesystem identifiers.
        identities[field.path] = {"path": str(path), "size": info.st_size,
                                  "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}
    return {"bindocracy_version": __version__, "project": str(config), "tool": tool,
            "settings": json.loads(json.dumps(settings, default=str)), "assets": identities,
            "account": project.cluster.account if project.cluster else None,
            "partition": project.cluster.default_partition if project.cluster else None,
            "qos": project.site.worker_qos if project.site else None}


def receipt_path(config: Path, tool: str) -> Path:
    return config.parent / ".bindocracy" / "gpu-tests" / tool / "latest.json"


def save_receipt(path: Path, receipt: Receipt) -> None:
    descriptor, name = tempfile.mkstemp(prefix=".receipt-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(receipt.model_dump_json(indent=2))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def report(tool: str, project: Project | None, config: Path | None, *, paths_valid: bool | None) -> dict:
    if paths_valid is None:
        return {"state": "available", "label": "available", "runtime_qualified": False,
                "message": "Not registered in this project.", "receipt": None}
    if not paths_valid:
        return {"state": "invalid", "label": "invalid", "runtime_qualified": False,
                "message": "Registered, but files/settings need attention; GPU readiness is not established.",
                "receipt": None}
    result = {"state": "files_valid", "label": "files valid", "runtime_qualified": False,
              "message": "Registered paths and SIF headers validated; GPU execution not tested.", "receipt": None}
    assert config is not None and project is not None
    path = receipt_path(config, tool)
    if not os.path.lexists(path):
        return result
    from .compute import _private_bytes

    try:
        receipt = Receipt.model_validate_json(_private_bytes(path, max_bytes=1024 * 1024))
        if receipt.tool != tool or receipt.snapshot != snapshot(tool, project, config):
            raise ValueError("installation, cluster or Bindocracy version changed")
    except (OSError, ValueError) as error:
        return {**result, "state": "gpu_stale", "label": "GPU test stale",
                "message": f"Repeat the GPU runtime test: {error}", "receipt": str(path)}
    labels = {"passed": "GPU runtime OK", "failed": "GPU failed",
              "cancelled": "GPU cancelled", "running": "GPU pending"}
    return {"state": "gpu_" + receipt.status, "label": labels[receipt.status],
            "runtime_qualified": receipt.status == "passed", "receipt": str(path),
            "message": receipt.message, "details": receipt.model_dump(mode="json")}
