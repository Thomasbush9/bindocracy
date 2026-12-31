"""Pinned, additive model data acquisition; never imports model runtimes."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from http.client import HTTPException
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import Field, field_validator, model_validator
from rich.console import Console
from rich.table import Table

from bindocracy.cli_output import emit, fail
from bindocracy.onboarding.project import load_project
from bindocracy.onboarding.templates import lookup

from .archives import directory_digest
from .install import _digest, _lock, _register, download
from .schema import ArchiveAsset, DownloadAsset, License, RecipeModel, relative_path


class WeightBundle(RecipeModel):
    description: str
    license: License
    assets: list[Annotated[DownloadAsset | ArchiveAsset, Field(discriminator="type")]]
    files: dict[str, str] = Field(default_factory=dict)
    download_bytes: int = Field(gt=0)
    runtime_note: str
    tool: Literal["scorer", "of3_upstream"]

    @field_validator("files")
    @classmethod
    def valid_files(cls, value: dict[str, str]) -> dict[str, str]:
        for path in value:
            relative_path(path)
        return value

    @model_validator(mode="after")
    def distinct_paths(self):
        paths = [asset.path for asset in self.assets] + list(self.files)
        for index, path in enumerate(paths):
            if path.startswith(".bindocracy-"):
                raise ValueError("Reserved weight metadata path")
            for other in paths[index + 1:]:
                if path == other or path.startswith(other + "/") or other.startswith(path + "/"):
                    raise ValueError("Overlapping weight asset paths")
        return self


def weight_bundles() -> dict[str, WeightBundle]:
    data = json.loads(files("bindocracy.provisioning").joinpath("weight-bundles.json").read_text())
    return {name: WeightBundle.model_validate(value) for name, value in data.items()}


def _safe_path(root: Path, relative: str) -> Path:
    path = root
    for part in relative_path(relative).split("/"):
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Refusing to write through a weight-library symlink: {path}")
    return path


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def _weight_path_lock(root: Path, relative: str):
    # Shared ancestor locks allow distinct files in the same model library to
    # download concurrently. An archive's exclusive leaf also excludes writes
    # underneath it; equal/shared assets are verified and reused after waiting.
    parts = relative_path(relative).split("/")
    with ExitStack() as locks:
        for index in range(1, len(parts) + 1):
            key = sha256("/".join(parts[:index]).encode()).hexdigest()
            locks.enter_context(_lock(root, f".bindocracy-weight-{key}.lock",
                                      wait=True, shared=index < len(parts)))
        yield


def _check_refs(bundle: WeightBundle, root: Path) -> None:
    for relative, text in bundle.files.items():
        path = _safe_path(root, relative)
        if path.exists() and (not path.is_file() or path.read_text() != text):
            raise ValueError(f"Existing cache reference conflicts with this pinned model: {path}; use a new weights directory")


def acquire_weights(bundle: WeightBundle, root: Path, *, accept_license: bool) -> dict:
    """Publish complete assets individually; retries reuse verified completed files.

    The library is additive. Existing conflicts and symlinks are refused, never
    overwritten. Archive receipts bind both the source and extracted tree hash.
    A bundle receipt appears only after every required asset and cache ref exists.
    """
    if bundle.license.acceptance_required and not accept_license:
        raise ValueError(f"License acceptance required: {bundle.license.name}; {bundle.license.url}. Use --accept-license after reviewing the terms.")
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = bundle.model_dump(mode="json")
    identity = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    reused = acquired = 0
    with _lock(root, ".bindocracy-weights.lock", wait=True):
        metadata = _safe_path(root, ".bindocracy-weights")
        metadata.mkdir(exist_ok=True)
        _check_refs(bundle, root)
    for asset in bundle.assets:
        with _weight_path_lock(root, asset.path):
            destination = _safe_path(root, asset.path)
            descriptor = asset.model_dump(mode="json", exclude={"id"})
            key = sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
            receipt = _safe_path(root, f".bindocracy-weights/asset-{key}.json")
            if destination.exists():
                if isinstance(asset, ArchiveAsset):
                    if not destination.is_dir() or not receipt.is_file():
                        raise ValueError(f"Untracked archive directory: {destination}; use a new weights directory or link the existing installation")
                    recorded = json.loads(receipt.read_text())
                    actual = directory_digest(destination, asset)
                    valid = recorded.get("asset") == descriptor and recorded.get("tree_sha256") == actual
                else:
                    valid = destination.is_file() and _digest(destination) == asset.sha256
                if not valid:
                    raise ValueError(f"Existing weight asset failed verification: {destination}; no files overwritten")
                reused += 1
                continue
            print(f"Downloading {asset.path}", file=sys.stderr, flush=True)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".weights-stage-", dir=destination.parent) as temporary:
                stage = Path(temporary) / "asset"
                digest = download(asset, stage)
                with _lock(root, ".bindocracy-weights.lock", wait=True):
                    # Cache refs from another bundle can finish during this
                    # download too. Publication must never overwrite them.
                    destination = _safe_path(root, asset.path)
                    if destination.exists():
                        raise ValueError(f"Weight destination appeared during download: {destination}; no files overwritten")
                    if isinstance(asset, ArchiveAsset):
                        # Persist before publication so a crash never leaves an
                        # installed tree without its verification provenance.
                        _atomic_text(receipt, json.dumps({"asset": descriptor, "tree_sha256": digest}, sort_keys=True))
                    os.rename(stage, destination)
            acquired += 1
    with _lock(root, ".bindocracy-weights.lock", wait=True):
        # Another model may have completed while this one downloaded. Recheck
        # under the publication lock; never overwrite its cache references.
        _check_refs(bundle, root)
        for relative, text in bundle.files.items():
            path = _safe_path(root, relative)
            if not path.exists():
                _atomic_text(path, text)
        receipt = _safe_path(root, f".bindocracy-weights/bundle-{identity}.json")
        _atomic_text(receipt, json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return {"directory": str(root), "receipt": str(receipt), "downloaded": acquired,
            "reused": reused, "runtime_qualified": False}


def weight_status(bundle: WeightBundle, root: Path) -> str:
    """Read download provenance and check presence, without hashing model data.

    A recorded download is not an integrity or runtime check. Archive contents
    are deliberately not walked on the login node; installation revalidates them.
    """
    root = root.expanduser().resolve()
    manifest = bundle.model_dump(mode="json")
    identity = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    receipt = _safe_path(root, f".bindocracy-weights/bundle-{identity}.json")
    found = complete = 0
    for asset in bundle.assets:
        path = _safe_path(root, asset.path)
        found += path.exists()
        if isinstance(asset, ArchiveAsset):
            ready = False
            if path.is_dir():
                with os.scandir(path) as entries:
                    ready = next(entries, None) is not None
        else:
            ready = path.is_file() and path.stat().st_size > 0
        complete += ready
    for relative, text in bundle.files.items():
        path = _safe_path(root, relative)
        found += path.exists()
        complete += path.is_file() and path.read_text() == text
    recorded = receipt.is_file()
    if complete != len(bundle.assets) + len(bundle.files):
        return "incomplete" if found or recorded else "missing"
    if recorded:
        try:
            if json.loads(receipt.read_text()) == manifest:
                return "downloaded"
        except (ValueError, UnicodeError):
            pass
    return "unverified"


def weights_list() -> None:
    """List downloadable model data, sizes, licenses and runtime requirements."""
    bundles = weight_bundles()
    table = Table(title="Scoring weights · downloads are not runtime qualification")
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("Download", justify="right")
    table.add_column("Contents / runtime")
    for name, bundle in bundles.items():
        table.add_row(name, f"{bundle.download_bytes / 2**30:.1f} GiB",
                      f"{bundle.description}\n{bundle.runtime_note}")
    # Capture through one console so terminal width and colour policy stay native.
    console = Console()
    with console.capture() as capture:
        console.print(table)
        console.print("Chai-1: weights and ESM2 are embedded by tools install chai1-0.6.1-source.\n"
                      "Sequence, geometry and ranking: no weights. AF3: user-supplied authorized weights only.\n"
                      "Download: bindocracy weights-install MODEL --project PROJECT --accept-license\n"
                      "Human interface: bindocracy tools --tui → Model weights")
    emit({"bundles": {name: bundle.model_dump(mode="json") for name, bundle in bundles.items()},
          "embedded": {"chai1": "chai1-0.6.1-source"}, "excluded": ["af3"]}, text=capture.get())


def weights_install(
    model: str,
    project: Annotated[Path | None, typer.Option("--project", help="Project directory or bindocracy.yaml.")] = None,
    directory: Annotated[Path | None, typer.Option("--directory", help="Additive weights library; default: registered weights or project images_dir/weights.")] = None,
    tool: Annotated[str, typer.Option("--tool", help="Register with scorer, mosaic, or of3_upstream when that tool already exists.")] = "scorer",
    accept_license: Annotated[bool, typer.Option("--accept-license")] = False,
    replace_registration: Annotated[bool, typer.Option("--replace-registration", help="Explicitly change an existing tool's weights location; old assets and launches stay unchanged.")] = False,
) -> None:
    """Download verified weights, without building images or submitting GPU jobs."""
    try:
        bundles = weight_bundles()
        if model not in bundles:
            raise ValueError(f"Unknown downloadable model {model!r}; use bindocracy weights-list. AF3 weights are never downloaded.")
        bundle = bundles[model]
        if bundle.tool == "of3_upstream":
            if tool not in {"scorer", "of3_upstream"}:
                raise ValueError("OpenFold3 weights require the of3_upstream plugin")
            tool = "of3_upstream"
        elif tool not in {"scorer", "mosaic"}:
            raise ValueError("Mosaic model weights require --tool scorer or --tool mosaic")
        config, config_path = load_project(project, validate_installation=False)
        field = "runtime.checkpoint" if tool == "of3_upstream" else "runtime.weights"
        old = lookup(config.tools.get(tool, {}), field)
        root = directory or (Path(old) if old and field == "runtime.weights" else config.images_dir / "weights")
        root = root.expanduser().resolve()
        value = str(root / bundle.assets[0].path) if tool == "of3_upstream" else str(root)
        if old and str(Path(old).resolve()) != value and not replace_registration:
            raise ValueError(f"{tool} already uses {old}. Choose that directory, or explicitly approve --replace-registration for a different library; existing models are not copied.")
        result = acquire_weights(bundle, root, accept_license=accept_license)
        config, config_path = load_project(config_path, validate_installation=False)
        registered = tool in config.tools
        if registered:
            _register(config_path, tool, {"runtime": {field.split(".")[1]: value}}, replace=replace_registration)
        result.update(model=model, tool=tool, registered=registered, runtime_note=bundle.runtime_note)
        next_step = (f"Saved {field} for {tool}. Existing launch configs are unchanged." if registered else
                     f"Next: link a compatible {tool} image through tools --tui, using this weights directory. No tool was registered.")
        emit(result, text=f"Weights verified: {model}\nDirectory: {root}\nDownloaded: {result['downloaded']}; reused: {result['reused']}\n{next_step}\n{bundle.runtime_note}\nGPU execution remains unqualified.")
    except (OSError, HTTPException, ValueError) as error:
        fail(error)
