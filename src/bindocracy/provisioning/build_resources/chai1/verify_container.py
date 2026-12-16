#!/usr/bin/env python3
"""Build/test integrity checks. --assets-only also works with host Python 3.6."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "models_v2/feature_embedding.pt",
    "models_v2/bond_loss_input_proj.pt",
    "models_v2/token_embedder.pt",
    "models_v2/trunk.pt",
    "models_v2/diffusion_module.pt",
    "models_v2/confidence_head.pt",
    "esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt",
    "conformers_v1.apkl",
}


def verify():
    manifest = json.loads((ROOT / "assets-manifest.json").read_text())
    assert manifest["revision"] == "8d5ac0f93e9b6ea4c3a6545c253a6381c0f3694b"
    assert {entry["path"] for entry in manifest["assets"]} == EXPECTED
    assert len(manifest["assets"]) == len(EXPECTED)
    for entry in manifest["assets"]:
        path = ROOT / "downloads" / entry["path"]
        assert path.stat().st_size == entry["size_bytes"] > 0, str(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        assert digest.hexdigest() == entry["sha256"], str(path)
    print("Verified SHA256 and sizes of all eight inference assets", flush=True)
    if "--assets-only" in sys.argv:
        return
    import platform
    from importlib.metadata import version

    import torch

    assert platform.python_version() == "3.11.11", platform.python_version()
    assert torch.__version__ == "2.5.1+cu124", torch.__version__
    assert torch.version.cuda == "12.4", torch.version.cuda
    assert version("chai_lab") == "0.6.1", version("chai_lab")
    # Imports are CPU-only; do not load multi-GB models or require a GPU.
    from chai_lab.data.parsing.msas.aligned_pqt import merge_a3m_in_directory
    from chai_lab.main import cli

    assert callable(cli) and callable(merge_a3m_in_directory)
    print("Verified pinned Python/Torch/Chai and CLI/MSA imports", flush=True)


if __name__ == "__main__":
    verify()
