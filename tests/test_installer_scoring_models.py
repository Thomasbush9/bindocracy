"""Build acquisition failures must not bless corrupt models or bypass AF3 authorization."""
import hashlib
import importlib.util
import io
from urllib.error import URLError

import pytest
from test_provisioning import project as project  # noqa: PLC0414

from bindocracy.paths import PACKAGE_ROOT
from bindocracy.provisioning import install
from bindocracy.provisioning.schema import load_recipe


@pytest.fixture
def chai_fetch():
    path = PACKAGE_ROOT / "provisioning/build_resources/chai1/fetch_assets.py"
    spec = importlib.util.spec_from_file_location("chai_build_fetch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def asset_entry(payload):
    return {
        "path": "models_v2/trunk.pt",
        "url": "https://example.invalid/chai/trunk.pt",
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def test_verified_chai_asset_replaces_only_its_destination(chai_fetch, tmp_path, monkeypatch):
    payload = b"verified checkpoint fixture"
    entry = asset_entry(payload)
    destination = tmp_path / entry["path"]
    destination.parent.mkdir()
    destination.write_bytes(b"old checkpoint")
    sibling = destination.with_name("confidence_head.pt")
    sibling.write_bytes(b"another model")

    def identified_download(request, **kwargs):
        agent = request.get_header("User-agent") if hasattr(request, "get_header") else None
        if not agent or agent.startswith("Python-urllib/"):
            raise URLError("Asset server refuses unidentified downloads")
        return io.BytesIO(payload)

    monkeypatch.setattr(chai_fetch, "urlopen", identified_download)

    chai_fetch.acquire(entry, tmp_path)

    assert destination.read_bytes() == payload
    assert sibling.read_bytes() == b"another model"
    assert not destination.with_suffix(".pt.partial").exists()


@pytest.mark.parametrize("payload", [b"corrupt", b"trunca", b""], ids=["wrong-digest", "truncated", "empty"])
def test_corrupt_chai_download_preserves_prior_model(chai_fetch, tmp_path, monkeypatch, payload):
    entry = asset_entry(b"trusted")
    destination = tmp_path / entry["path"]
    destination.parent.mkdir()
    destination.write_bytes(b"previous verified model")
    monkeypatch.setattr(chai_fetch, "urlopen", lambda *args, **kwargs: io.BytesIO(payload))

    with pytest.raises(ValueError, match="Asset integrity mismatch"):
        chai_fetch.acquire(entry, tmp_path)

    assert destination.read_bytes() == b"previous verified model"
    assert not destination.with_suffix(".pt.partial").exists()


def test_interrupted_chai_download_never_publishes_partial_model(chai_fetch, tmp_path, monkeypatch):
    class Interrupted(io.BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise URLError("connection closed")
            return super().read(2)

    entry = asset_entry(b"trusted")
    monkeypatch.setattr(chai_fetch, "urlopen", lambda *args, **kwargs: Interrupted(b"trusted"))

    with pytest.raises(URLError, match="connection closed"):
        chai_fetch.acquire(entry, tmp_path)

    destination = tmp_path / entry["path"]
    assert not destination.exists()
    assert not destination.with_suffix(".pt.partial").exists()


@pytest.mark.parametrize("argument", ["--use-msa-server", "--use-templates-server=true"])
def test_chai_offline_cli_refuses_network_services_before_loading_models(monkeypatch, argument):
    path = PACKAGE_ROOT / "provisioning/build_resources/chai1/chai1_offline.py"
    spec = importlib.util.spec_from_file_location("chai_build_offline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.sys, "argv", ["chai-lab", "fold", argument])

    with pytest.raises(SystemExit, match="Network services are disabled"):
        module.main()


def test_af3_source_install_refuses_unaccepted_restricted_terms(project):
    recipe = load_recipe(PACKAGE_ROOT / "provisioning/recipes/af3-source.yaml")
    before = project.read_bytes()

    with pytest.raises(ValueError, match="License acceptance required"):
        install.provision(recipe, project_path=project, local_assets={}, text_settings={},
                          allow_build=True, local_build=True)

    assert project.read_bytes() == before
    assert not list((project.parent.parent / "images").iterdir())


def test_af3_acceptance_does_not_supply_or_download_restricted_weights(project):
    recipe = load_recipe(PACKAGE_ROOT / "provisioning/recipes/af3-source.yaml")
    before = project.read_bytes()

    with pytest.raises(ValueError, match="Supply exactly these .*weights"):
        install.provision(recipe, project_path=project, local_assets={}, text_settings={},
                          accept_license=True, allow_build=True, local_build=True)

    assert project.read_bytes() == before
    assert not list((project.parent.parent / "images").iterdir())
