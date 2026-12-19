"""Extract verified molecular dictionaries without trusting archive paths or metadata."""
from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
from pathlib import Path

from .schema import ArchiveAsset, relative_path


def _finish(files: dict[str, bytes | None]) -> str:
    if not any(value is not None for value in files.values()):
        raise ValueError("Asset archive must contain regular files")
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        value = files[name]
        digest.update(b"d" if value is None else b"f")
        if value is not None:
            digest.update(value)
    return digest.hexdigest()


def _limits(asset: ArchiveAsset, count: int, size: int) -> None:
    if count > asset.max_files or size > asset.max_bytes:
        raise ValueError("Asset archive exceeds its file-count or unpacked-byte limit")


def extract_tar(archive: Path, destination: Path, asset: ArchiveAsset) -> str:
    """Caller verified the tar SHA-256; only ordinary files below its root survive."""
    destination.mkdir(parents=True)
    files: dict[str, bytes | None] = {}
    count = size = 0
    try:
        try:
            with tarfile.open(archive, mode="r|") as source:
                for member in source:
                    count += 1
                    if not (member.isdir() or member.isreg()) or member.issparse():
                        raise ValueError(f"Archive links and special files are forbidden: {member.name!r}")
                    if member.size < 0:
                        raise ValueError("Archive member has a negative size")
                    size += member.size
                    _limits(asset, count, size)
                    name = member.name.rstrip("/") if member.isdir() else member.name
                    relative_path(name)
                    if member.isdir() and name == asset.strip_prefix:
                        continue
                    prefix = asset.strip_prefix + "/" if asset.strip_prefix else ""
                    if not name.startswith(prefix):
                        raise ValueError(f"Archive member is outside strip_prefix: {name!r}")
                    relative = relative_path(name[len(prefix):])
                    parts = relative.split("/")
                    for depth in range(1, len(parts) + 1):
                        files.setdefault("/".join(parts[:depth]), None)
                    _limits(asset, len(files), size)
                    output = destination / relative
                    if member.isdir():
                        output.mkdir(parents=True, exist_ok=True)
                        continue
                    output.parent.mkdir(parents=True, exist_ok=True)
                    digest = hashlib.sha256()
                    written = 0
                    stream = source.extractfile(member)
                    assert stream is not None  # Only regular files reach this branch.
                    with stream, output.open("xb") as target:
                        while block := stream.read(1024 * 1024):
                            target.write(block)
                            digest.update(block)
                            written += len(block)
                    if written != member.size:
                        raise ValueError("Truncated archive member")
                    files[relative] = digest.digest()
        except tarfile.TarError as error:
            raise ValueError("Invalid or truncated asset archive") from error
        return _finish(files)
    except BaseException:
        shutil.rmtree(destination)
        raise


def directory_digest(root: Path, asset: ArchiveAsset) -> str:
    """Revalidate every installed filename and byte without following added links."""
    files: dict[str, bytes | None] = {}
    pending = [root]
    count = size = 0
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                count += 1
                if entry.is_symlink():
                    raise ValueError(f"Installed archive contains a link: {entry.path}")
                if entry.is_dir(follow_symlinks=False):
                    path = Path(entry.path)
                    files[path.relative_to(root).as_posix()] = None
                    pending.append(path)
                elif entry.is_file(follow_symlinks=False):
                    size += entry.stat(follow_symlinks=False).st_size
                    _limits(asset, count, size)
                    path = Path(entry.path)
                    with path.open("rb") as stream:
                        files[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").digest()
                else:
                    raise ValueError(f"Installed archive contains a special file: {entry.path}")
                _limits(asset, count, size)
    return _finish(files)
