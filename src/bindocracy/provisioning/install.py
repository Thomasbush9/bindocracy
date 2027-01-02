"""Verified, non-destructive provisioning followed by project registration."""
from __future__ import annotations

import copy
import errno
import fcntl
import hashlib
import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.request import HTTPRedirectHandler, HTTPSHandler, build_opener

import certifi
import yaml

from bindocracy import __version__
from bindocracy.assets import _check_sif
from bindocracy.paths import bundled_asset

from . import events
from .archives import directory_digest, extract_tar
from .discovery import resolve_bundled_assets
from .layout import installation_root, managed_content
from .schema import (
    ArchiveAsset,
    BuildAsset,
    DirectoryBinding,
    DownloadAsset,
    LocalAsset,
    Recipe,
    secure_url,
)


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        secure_url(newurl, allow_query=True)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _companion_digest(path: Path) -> str:
    if path.is_file():
        return _digest(path)
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if child.is_symlink():
            raise ValueError(f"Bundled companion directory contains a symlink: {child}")
        digest.update(child.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(b"d" if child.is_dir() else bytes.fromhex(_digest(child)))
    return digest.hexdigest()


def _check_asset(path: Path, kind: str) -> None:
    valid = path.is_dir() if kind == "directory" else path.is_file()
    if not valid or not os.access(path, os.R_OK):
        raise ValueError(f"Expected a readable {kind}: {path}")
    if kind == "sif":
        with path.open("rb") as stream:
            _check_sif(stream.read(42))


def download(asset: DownloadAsset | ArchiveAsset, destination: Path) -> str:
    """Verify remote bytes before extraction or making a wrapper executable."""
    if isinstance(asset, ArchiveAsset):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".archive-", dir=destination.parent) as temporary:
            archive = Path(temporary) / "download.tar"
            _download_file(asset, archive)
            return extract_tar(archive, destination, asset)
    _download_file(asset, destination)
    try:
        _check_asset(destination, asset.kind)
        if asset.executable:
            destination.chmod(0o755)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return asset.sha256


def _download_file(asset: DownloadAsset | ArchiveAsset, destination: Path) -> None:
    """Only publish complete bytes; the enclosing private stage owns this path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        context = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or certifi.where())
        with build_opener(SecureRedirect(), HTTPSHandler(context=context)).open(asset.url, timeout=60) as source:
            declared = source.headers.get("Content-Length")
            length = int(declared) if declared is not None else None
            digest = hashlib.sha256()
            size = 0
            with destination.open("xb") as output:
                created = True
                name = asset.path.rsplit("/", 1)[-1]
                while block := source.read(1024 * 1024):
                    output.write(block)
                    digest.update(block)
                    size += len(block)
                    events.emit("progress", throttle=True, step=f"download {name}", done=size, total=length)
                events.emit("progress", step=f"download {name}", done=size, total=length)
                output.flush()
                os.fsync(output.fileno())
            if size == 0 or (length is not None and size != length):
                raise ValueError("Empty or truncated download; nothing installed")
            if digest.hexdigest() != asset.sha256:
                raise ValueError("SHA-256 mismatch; nothing installed")
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise


def _run(args: list[str], *, cwd: Path, env: dict[str, str], capture: bool = False) -> str:
    result = subprocess.run(args, cwd=cwd, env=env, check=True, text=True,
                            stdout=subprocess.PIPE if capture else sys.stderr, stderr=sys.stderr)
    return result.stdout.strip() if capture else ""


def build(asset: BuildAsset, destination: Path, *, builder: str, fakeroot: bool) -> str:
    """Run only a full pinned checkout; container definitions are trusted code."""
    events.emit("step", step=f"build {asset.path.rsplit('/', 1)[-1]}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".checkout-", dir=destination.parent) as temporary:
        work = Path(temporary)
        checkout = work / "source"
        checkout.mkdir()
        home = work / "home"
        home.mkdir()
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        env.update(HOME=str(home), XDG_CONFIG_HOME=str(home), GIT_TERMINAL_PROMPT="0",
                   GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        git = ["git", "-c", "credential.helper=", "-c", "core.hooksPath=/dev/null",
               "-c", "protocol.file.allow=never", "-c", "protocol.ext.allow=never",
               "-c", "http.followRedirects=false"]
        _run([*git, "init", "--template=", "."], cwd=checkout, env=env)
        _run([*git, "fetch", "--depth=1", "--no-tags", asset.repository, asset.revision], cwd=checkout, env=env)
        _run([*git, "checkout", "--detach", "FETCH_HEAD"], cwd=checkout, env=env)
        revision = _run([*git, "rev-parse", "HEAD"], cwd=checkout, env=env, capture=True)
        if revision != asset.revision:
            raise ValueError("Git checkout does not match the recipe revision")
        for relative, resource in asset.build_files.items():
            destination_file = checkout / relative
            if (not destination_file.resolve().is_relative_to(checkout)
                    or any(parent.is_symlink() for parent in destination_file.parents
                           if parent.is_relative_to(checkout))):
                raise ValueError("Bundled build files must not traverse checkout symlinks")
            if os.path.lexists(destination_file):
                raise ValueError("Bundled build file collides with an existing checkout path")
            source = bundled_asset(resource)
            destination_file.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as reader, destination_file.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
            destination_file.chmod(source.stat().st_mode & 0o777)
        definition = checkout / asset.definition
        if not definition.resolve().is_relative_to(checkout):
            raise ValueError("Build definition must be a file inside the pinned checkout")
        if asset.definition_contents is not None:
            if os.path.lexists(definition):
                raise ValueError("Inline build definition collides with an existing checkout path")
            if any(parent.is_symlink() for parent in definition.parents if parent.is_relative_to(checkout)):
                raise ValueError("Inline build definition must not traverse checkout symlinks")
            definition.parent.mkdir(parents=True, exist_ok=True)
            with definition.open("x", encoding="utf-8") as stream:
                stream.write(asset.definition_contents)
        if not definition.is_file():
            raise ValueError("Build definition must be a file inside the pinned checkout")
        _run([builder, "build", *(["--fakeroot"] if fakeroot else []), str(destination), str(definition)],
             cwd=checkout, env=env)
    _check_asset(destination, "sif")
    return _digest(destination)


def _linked_directory(recipe: Recipe, binding: DirectoryBinding, assets: dict[str, Path]) -> Path:
    roots = set()
    for asset in recipe.assets:
        if asset.type == "local" or not asset.path.startswith(binding.directory + "/"):
            continue
        relative = Path(asset.path).relative_to(binding.directory)
        directory = assets[asset.id]
        for _ in relative.parts:
            directory = directory.parent
        if (directory / relative).resolve() != assets[asset.id]:
            raise ValueError(f"Grouped asset {asset.id} must retain recipe layout {asset.path}; "
                             "use a local directory recipe for a different layout")
        roots.add(directory)
    if len(roots) != 1:
        raise ValueError(f"Grouped assets under {binding.directory} must share one directory; "
                         "nothing registered")
    return roots.pop()


def _put(settings: dict, dotted: str, value: str) -> None:
    section, _, key = dotted.rpartition(".")
    target = settings
    for part in section.split(".") if section else ():
        target = target.setdefault(part, {})
    target[key] = value


def _merge_missing(existing: dict, supplied: dict, prefix: str = "", *, replace: bool = False) -> dict:
    result = copy.deepcopy(existing)
    for key, value in supplied.items():
        if key not in result:
            result[key] = value
        elif isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_missing(result[key], value, prefix + key + ".", replace=replace)
        elif result[key] != value:
            if not replace:
                raise ValueError(f"Refusing to overwrite project setting {prefix}{key}; "
                                 "pass --replace-registration to replace this tool's installation settings")
            result[key] = value
    return result


@contextmanager
def _lock(directory: Path, name: str, *, wait: bool = False, shared: bool = False):
    path = directory / name
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(descriptor, mode | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise ValueError(f"Another installation is using {directory}; retry after it finishes") from error
        yield
    finally:
        os.close(descriptor)


def _register(project_path: Path, tool: str, settings: dict, *, replace: bool = False) -> Path:
    from bindocracy.onboarding.project import (
        CONFIG_NAME,
        load_project,
        setup,
        validate_tool_settings,
    )

    with _lock(project_path.parent, ".tools-install.lock", wait=True):
        before = project_path.read_bytes()
        project, config = load_project(project_path, validate_installation=False)
        from bindocracy.onboarding.environment import save_environment, user_config_path

        global_config = config.resolve() == user_config_path().resolve()
        if not global_config and config != project.project_dir / CONFIG_NAME:
            raise ValueError("Register using the saved project or user environment configuration")
        existing = project.tools.get(tool, {})
        combined = _merge_missing(existing, settings, f"tools.{tool}.", replace=replace)
        errors = validate_tool_settings(tool, combined)
        if errors:
            raise ValueError("\n".join(errors))
        if tool in project.tools and combined == existing:
            return config
        data = project.model_dump(mode="json")
        data["tools"][tool] = combined
        if global_config:
            # Keep the persisted cache choice; environment overrides are per invocation.
            persisted = yaml.safe_load(before)
            data["images_dir"] = persisted["images_dir"]
            save_environment(data, config, expected=before)
            return config
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", prefix=".tools-register-",
                                         dir=config.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                yaml.safe_dump(data, stream, sort_keys=False)
                stream.flush()
                if config.read_bytes() != before:
                    raise ValueError("Project changed during registration; repeat after reviewing it")
                _, saved = setup(config=temporary, interactive=False)
                return saved
            finally:
                temporary.unlink(missing_ok=True)


def provision(recipe: Recipe, *, project_path: Path | None, local_assets: dict[str, Path],
              text_settings: dict[str, str], root: Path | None = None, link_only: bool = False,
              accept_license: bool = False, allow_build: bool = False,
              builder: str = "singularity", fakeroot: bool = False, local_build: bool = False,
              replace: bool = False) -> dict:
    from bindocracy.onboarding.project import _node_local, load_project, validate_tool_settings
    from bindocracy.onboarding.templates import lookup, runtime_fields

    if recipe.license.acceptance_required and not accept_license:
        raise ValueError(f"License acceptance required: {recipe.license.name} ({recipe.license.url}). "
                         "Read its terms, obtain authorization, then pass --accept-license; this does not grant access.")
    if builder not in {"singularity", "apptainer"}:
        raise ValueError("Builder must be singularity or apptainer")
    project, config = load_project(project_path, validate_installation=False)
    config = config.absolute()
    fields = {field.path: field for field in runtime_fields(recipe.tool)}
    if any(key not in fields or fields[key].kind != "text" for key in text_settings):
        raise ValueError("--set accepts only declared plugin runtime text settings")
    local_assets = resolve_bundled_assets(recipe, local_assets, project.images_dir,
                                          project.tools.get(recipe.tool, {}))
    supplied = {key: value.expanduser().resolve() for key, value in local_assets.items()}
    required_local = {asset.id for asset in recipe.assets if link_only or asset.type == "local"}
    if set(supplied) != required_local:
        raise ValueError(f"Supply exactly these --asset ID=PATH inputs: {', '.join(sorted(required_local)) or '(none)'}")
    for asset in recipe.assets:
        if asset.id in supplied:
            _check_asset(supplied[asset.id], asset.kind)
    building = not link_only and any(asset.type == "build" for asset in recipe.assets)
    if building and not allow_build:
        raise ValueError("Recipe builds execute trusted code; explicitly pass --allow-build after reviewing the recipe and pinned definition")
    if building and not os.environ.get("SLURM_JOB_ID") and not local_build:
        raise ValueError("Run --allow-build inside an allocated Slurm job, or explicitly authorize a build machine with --local-build; no jobs are submitted automatically")
    managed = [asset for asset in recipe.assets if asset.id not in supplied]
    identity = {"recipe": recipe.model_dump(mode="json"), "local_assets": {key: str(value) for key, value in supplied.items()},
                "text_settings": text_settings, "builder": builder if building else None, "fakeroot": fakeroot if building else False}
    if not managed:
        # A linked record may inherit required metadata from this project. Include
        # that resolved provenance in its identity, but not project-local scratch.
        declared_text = {**recipe.settings, **text_settings}
        identity["resolved_text_settings"] = {
            field.path: value for field in fields.values()
            if field.kind == "text" and not _node_local(field.path)
            and (value := declared_text.get(field.path, lookup(project.tools.get(recipe.tool, {}), field.path))) is not None
        }
    # Only companion-sized resources are hashed here, never external images or
    # checkpoints. Include overrides of bundled companions as well as defaults.
    companion_digests = {
        asset.id: _companion_digest(supplied[asset.id]) for asset in recipe.assets
        if isinstance(asset, LocalAsset) and asset.bundled is not None
    }
    if companion_digests:
        identity["companion_sha256"] = companion_digests
    if building:
        build_digests = {
            asset.id: {destination: _companion_digest(bundled_asset(resource))
                       for destination, resource in asset.build_files.items()}
            for asset in recipe.assets if isinstance(asset, BuildAsset) and asset.build_files
        }
        if build_digests:
            identity["build_files_sha256"] = build_digests
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    library = installation_root(project, root)
    target = managed_content(recipe, library).parent
    if not managed:
        target = target.with_name(f"{target.name}-link-{fingerprint}")
    elif not os.path.lexists(target):
        # Existing receipts keep their paths; only new acquisitions use the new layout.
        legacy_root = root.expanduser().resolve() if root is not None else project.images_dir / ".bindocracy-installed"
        legacy = legacy_root / f"{recipe.id}-{recipe.version}"
        if (legacy / "content/installation.json").is_file():
            target = legacy
    directory = target.parent
    content = target / "content"
    asset_paths = {asset.id: supplied[asset.id] if asset.id in supplied else content / asset.path
                   for asset in recipe.assets}
    settings: dict = {}
    for field, binding in recipe.bindings.items():
        if isinstance(binding, DirectoryBinding):
            value = _linked_directory(recipe, binding, supplied) if link_only else content / binding.directory
        else:
            value = asset_paths[binding]
        _put(settings, field, str(value))
    for field, value in {**recipe.settings, **text_settings}.items():
        _put(settings, field, value)
    existing = project.tools.get(recipe.tool, {})
    scratch_parent = None
    if ("runtime.scratch" in fields and fields["runtime.scratch"].kind == "text"
            and lookup(settings, "runtime.scratch") in (None, "")
            and lookup(existing, "runtime.scratch") in (None, "")):
        scratch_parent = project.project_dir / ".bindocracy" / "scratch"
        _put(settings, "runtime.scratch", str(scratch_parent / recipe.tool))
    combined = _merge_missing(existing, settings, f"tools.{recipe.tool}.", replace=replace)
    missing = [field.path for field in fields.values() if field.required and lookup(combined, field.path) in (None, "")]
    errors = validate_tool_settings(recipe.tool, combined, validate_installation=False)
    if missing or errors:
        raise ValueError("Missing runtime settings: " + ", ".join(missing) + ("\n" + "\n".join(errors) if errors else ""))
    resolved_settings = {}
    for field in fields:
        value = lookup(combined, field)
        if value is not None:
            _put(resolved_settings, field, value)
    qualification = ("Paths, checksums for downloaded/built files, and SIF headers only; "
                     "no GPU/runtime or linked-image source revision verification")
    adapter = {"kind": "bundled", "bindocracy_version": __version__}
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if not os.access(directory, os.W_OK):
            raise PermissionError(f"Installation library is not writable: {directory}")
    except OSError as error:
        if (managed or root is not None
                or not (isinstance(error, PermissionError) or error.errno == errno.EROFS)):
            raise
        # Shared images need not be writable merely to register external paths.
        target = project.project_dir / ".bindocracy" / "tools" / recipe.tool / target.name
        directory = target.parent
        content = target / "content"
        directory.mkdir(parents=True, exist_ok=True)
    receipt_path = target / "installation.json"
    reused = False
    with _lock(directory, f".{target.name}.lock"):
        if os.path.lexists(target):
            if not receipt_path.exists():
                receipt_path = content / "installation.json"  # Previous managed receipt schema/layout.
            if target.is_symlink() or content.is_symlink() or receipt_path.is_symlink() or not receipt_path.is_file():
                raise ValueError(f"Unrecognized or interrupted installation: {target}. Nothing overwritten; inspect and move it aside before retrying")
            try:
                saved = json.loads(receipt_path.read_text())
            except (ValueError, UnicodeError) as error:
                raise ValueError(f"Invalid installation receipt at {target}; nothing overwritten") from error
            if not isinstance(saved, dict) or not isinstance(saved.get("sha256"), dict):
                raise ValueError(f"Invalid installation receipt at {target}; nothing overwritten")
            if saved.get("fingerprint") != fingerprint:
                raise ValueError(f"Installation identity conflicts at {target}; use a different recipe version/root")
            for asset in managed:
                path = asset_paths[asset.id]
                if path.is_symlink() or not path.resolve().is_relative_to(content.resolve()):
                    raise ValueError(f"Installed asset escapes its directory: {path}")
                _check_asset(path, asset.kind)
                expected = asset.sha256 if asset.type == "download" else saved["sha256"].get(asset.id)
                observed = directory_digest(path, asset) if isinstance(asset, ArchiveAsset) else _digest(path)
                if observed != expected:
                    raise ValueError(f"Installed asset changed: {path}; nothing overwritten")
                if isinstance(asset, DownloadAsset) and asset.executable and not os.access(path, os.X_OK):
                    raise ValueError(f"Installed executable lost execution permission: {path}; nothing overwritten")
            reused = True
        else:
            stage = Path(tempfile.mkdtemp(prefix=f".stage-{recipe.id}-", dir=directory))
            reserved = False
            try:
                staged_content = stage / "content"
                staged_content.mkdir()
                digests = dict(companion_digests)
                for asset in managed:
                    destination = staged_content / asset.path
                    digests[asset.id] = (download(asset, destination) if isinstance(asset, (DownloadAsset, ArchiveAsset))
                                         else build(asset, destination, builder=builder, fakeroot=fakeroot))
                receipt = {
                    "schema_version": 2, "fingerprint": fingerprint, **identity,
                    "tool": recipe.tool, "assets": {key: str(value) for key, value in asset_paths.items()},
                    "settings": resolved_settings, "sha256": digests, "adapter": adapter,
                    "source": {"mode": "install" if managed else "link",
                               "upstream": recipe.source.model_dump(mode="json") if recipe.source else None},
                    "validation": {"static": True, "qualification": qualification},
                    "runtime_qualified": False,
                }
                with (stage / "installation.json").open("x") as stream:
                    json.dump(receipt, stream, indent=2)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                target.mkdir(mode=0o700)  # Exclusive reservation, including against empty user directories.
                reserved = True
                staged_content.rename(content)
                (stage / "installation.json").rename(receipt_path)  # Receipt publishes the completed installation.
            except BaseException:
                if reserved and not content.exists():
                    target.rmdir()
                raise
            finally:
                shutil.rmtree(stage)
    try:
        if scratch_parent is not None:
            scratch_parent.mkdir(parents=True, exist_ok=True)
        saved_config = _register(config, recipe.tool, settings, replace=replace)
    except (OSError, ValueError) as error:
        suffix = f" Verified assets remain at {content}; repeat after correcting project settings." if managed else " No local assets were changed."
        raise ValueError(str(error) + suffix) from error
    return {"tool": recipe.tool, "recipe": recipe.id, "version": recipe.version,
            "mode": "link" if not managed else "install", "reused": reused,
            "project": str(saved_config), "assets": {key: str(value) for key, value in asset_paths.items()},
            "installation": str(target), "receipt": str(receipt_path), "adapter": adapter,
            "license": recipe.license.model_dump(), "runtime_qualified": False,
            "qualification": qualification}


def registration_lock(directory: Path, *, wait: bool = False):
    """The lock every writer of a project's tool registrations must hold."""
    return _lock(directory, ".tools-install.lock", wait=wait)
