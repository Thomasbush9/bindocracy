"""Explicit local SIF inventory and provisioning; no runtime probing."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from http.client import HTTPException
from pathlib import Path
from typing import Annotated, BinaryIO
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

import typer

from bindocracy.cli_output import emit, fail
from bindocracy.tools import registered_tools

app = typer.Typer(help="Inventory or explicitly provision local SIF files. Never runs images.")
Root = Annotated[Path | None, typer.Option("--root", envvar="BINDOCRACY_IMAGE_ROOT", help="Image directory (default: ~/.local/share/bindocracy/images).")]


def register_assets(parent: typer.Typer) -> None:
    from bindocracy.provisioning.cli import tools_catalog, tools_install, tools_link
    from bindocracy.provisioning.gpu_test import tools_test
    from bindocracy.provisioning.weights import weights_install, weights_list

    parent.command("weights-list")(weights_list)
    parent.command("weights-install")(weights_install)
    parent.add_typer(app, name="assets")
    parent.command("tools-catalog")(tools_catalog)
    parent.command("tools-install")(tools_install)
    parent.command("tools-link")(tools_link)
    parent.command("tools-test")(tools_test)


def _root(root: Path | None) -> Path:
    return (root if root is not None else Path.home() / '.local/share/bindocracy/images').expanduser().resolve()


def _raise(error: OSError) -> None:
    raise error


@app.command('list')
def list_images(root: Root = None) -> None:
    """List registered plugins separately from SIF files (including nested layouts)."""
    try:
        directory = _root(root)
        tools = registered_tools()
        files = []
        if directory.exists():
            for base, _, names in os.walk(directory, onerror=_raise):
                for name in names:
                    path = Path(base, name)
                    if path.suffix.lower() == '.sif' and path.is_file():
                        files.append({'path': str(path.resolve()), 'readable': os.access(path, os.R_OK), 'filename': name})
        files.sort(key=lambda entry: (entry['path'], entry['filename']))
        stems = {Path(entry['filename']).stem for entry in files if entry['readable']}
        matches = [tool for tool in tools if tool in stems]
        text = [
            f'Image root: {directory}',
            'Registered tools: ' + ', '.join(tools),
            'Registered names matching readable filenames (not runtime tests): ' + (', '.join(matches) or 'none'),
            'SIF files:',
        ]
        text.extend(f"  {entry['path']} ({'readable' if entry['readable'] else 'unreadable'})" for entry in files)
        if not files:
            text.append('  none')
        emit({'root': directory, 'registered_tools': tools, 'readable_filename_matches': matches, 'images': files}, text='\n'.join(text))
    except OSError as error:
        fail(error)


def _registered(tool: str) -> None:
    if tool not in registered_tools() or Path(tool).name != tool or tool in {'.', '..'}:
        raise ValueError('Specify a registered tool name from assets list.')


@app.command("path")
def image_path(tool: str, root: Root = None) -> None:
    """Print the unique canonical, readable SIF path for use in a tool configuration."""
    try:
        _registered(tool)
        directory = _root(root)
        filename = f"{tool}.sif"
        paths = {p.resolve() for p in (directory / filename, directory / tool / filename)
                 if p.is_file() and os.access(p, os.R_OK)}
        if len(paths) != 1:
            raise ValueError(f"Expected one readable {filename} in {directory} or its "
                             f"{tool}/ subdirectory; found {len(paths)}. Choose an explicit path.")
        path = paths.pop()
        with path.open("rb") as stream:
            _check_sif(stream.read(42))
        emit({"tool": tool, "path": path}, text=str(path))
    except (OSError, ValueError) as error:
        fail(error)


def _check_sif(header: bytes) -> None:
    # SIF v1 global header: 32-byte launch script followed by the magic field.
    # A format check, not signature validation or a test of the container contents.
    if header[32:42] != b"SIF_MAGIC\0":
        raise ValueError("Not a SIF image (invalid global header).")


def _target(tool: str, root: Path | None) -> Path:
    _registered(tool)
    directory = _root(root)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'{tool}.sif'
    if os.path.lexists(target):
        raise FileExistsError(f'Refusing to overwrite {target}')
    return target


def _install(source: BinaryIO, target: Path, digest: str | None = None, length: int | None = None) -> None:
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.import-', delete=False) as staging:
        temp = Path(staging.name)
        try:
            if digest is None:
                shutil.copyfileobj(source, staging, length=1024 * 1024)
            else:
                hashed = hashlib.sha256()
                while block := source.read(1024 * 1024):
                    hashed.update(block)
                    staging.write(block)
                if hashed.hexdigest() != digest.lower():
                    raise ValueError('SHA-256 mismatch; nothing installed.')
            if staging.tell() == 0 or (length is not None and length != staging.tell()):
                raise ValueError('Empty or incomplete image; nothing installed.')
            staging.seek(0)
            _check_sif(staging.read(42))
            os.fsync(staging.fileno())
            os.link(temp, target)  # Atomic, unlike replace(), also refuses concurrent winners.
        finally:
            temp.unlink()
    emit({'path': target}, text=str(target))


@app.command('import')
def import_image(tool: str, source: Path, root: Root = None) -> None:
    """Copy a trusted local .sif without replacing an existing file."""
    try:
        source = source.expanduser()
        if source.suffix.lower() != '.sif' or not source.is_file():
            raise ValueError('Source must be a regular .sif file.')
        target = _target(tool, root)
        with source.open('rb') as stream:
            _install(stream, target, length=os.fstat(stream.fileno()).st_size)
    except (OSError, ValueError) as error:
        fail(error)


def _https(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username is not None or parsed.password is not None:
        raise ValueError('Supply an HTTPS URL without embedded credentials.')


class _SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@app.command('fetch')
def fetch_image(tool: str, url: str, sha256: Annotated[str, typer.Option('--sha256')], root: Root = None) -> None:
    """Download an explicitly named trusted HTTPS image and verify its SHA-256."""
    try:
        _https(url)
        if not re.fullmatch(r'[a-fA-F0-9]{64}', sha256):
            raise ValueError('Expected 64 hex digits for --sha256.')
        target = _target(tool, root)
        with build_opener(_SecureRedirect()).open(url, timeout=60) as stream:
            size = stream.headers.get('Content-Length')
            _install(stream, target, sha256, int(size) if size is not None else None)
    except (OSError, HTTPException, ValueError) as error:
        fail(error)
