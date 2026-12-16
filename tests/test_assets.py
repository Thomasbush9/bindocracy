import hashlib
import io
import json

import pytest
from typer.testing import CliRunner

from bindocracy import assets
from bindocracy.cli import app
from bindocracy.tools import registered_tools

runner = CliRunner()
SIF_HEADER = bytes(32) + b"SIF_MAGIC\0"


def test_inventory_separates_installed_files_from_registry(tmp_path, monkeypatch):
    nested = tmp_path / 'nested'
    nested.mkdir()
    image = nested / 'not-a-plugin.sif'
    image.write_bytes(b'trusted bytes')
    monkeypatch.setenv('BINDOCRACY_IMAGE_ROOT', str(tmp_path))
    response = runner.invoke(app, ['--json', 'assets', 'list'])
    assert response.exit_code == 0, response.output
    result = json.loads(response.stdout)['result']
    assert result['registered_tools'] == list(registered_tools())
    assert result['images'] == [{'path': str(image), 'readable': True, 'filename': image.name}]


def test_import_never_replaces_existing_image(tmp_path):
    source = tmp_path / 'trusted.sif'
    source.write_bytes(SIF_HEADER + b'original')
    root = tmp_path / 'data'
    tool = registered_tools()[0]
    args = ['assets', 'import', tool, str(source), '--root', str(root)]
    assert runner.invoke(app, args).exit_code == 0
    source.write_bytes(b'different')
    assert runner.invoke(app, args).exit_code != 0
    assert (root / f'{tool}.sif').read_bytes() == SIF_HEADER + b'original'


def test_path_refuses_ambiguous_or_invalid_container(tmp_path):
    tool = registered_tools()[0]
    nested = tmp_path / tool / f"{tool}.sif"
    nested.parent.mkdir()
    args = ["assets", "path", tool, "--root", str(tmp_path)]
    nested.write_bytes(b"HTML error instead of a container")
    assert runner.invoke(app, args).exit_code != 0
    nested.write_bytes(SIF_HEADER)
    assert runner.invoke(app, args).stdout.strip() == str(nested)
    (tmp_path / nested.name).write_bytes(SIF_HEADER)
    assert runner.invoke(app, args).exit_code != 0


@pytest.mark.parametrize('digest,truncated,installed', [('bad', False, False), ('good', True, False), ('good', False, True)])
def test_fetch_publishes_only_complete_verified_bytes(tmp_path, monkeypatch, digest, truncated, installed):
    data = SIF_HEADER + b'opaque trusted bytes'
    stream = io.BytesIO(data)
    stream.headers = {'Content-Length': str(len(data) + int(truncated))}

    class Opener:
        def open(self, url, timeout):
            return stream

    monkeypatch.setattr(assets, 'build_opener', lambda *handlers: Opener())
    tool = registered_tools()[0]
    checksum = hashlib.sha256(data).hexdigest() if digest == 'good' else '0' * 64
    args = ['assets', 'fetch', tool, 'https://example.invalid/image', '--sha256', checksum, '--root', str(tmp_path)]
    response = runner.invoke(app, args)
    assert (response.exit_code == 0) == installed
    target = tmp_path / f'{tool}.sif'
    assert list(tmp_path.iterdir()) == ([target] if installed else [])
    if installed:
        assert target.read_bytes() == data
