#!/usr/bin/env python3
"""Acquire the manifest-pinned Chai assets during the image build, never at inference."""

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def acquire(entry, downloads):
    destination = downloads / entry["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    digest = hashlib.sha256()
    size = 0
    try:
        request = Request(entry["url"], headers={"User-Agent": "Bindocracy/ChaiAssetInstaller"})
        with urlopen(request, timeout=120) as response, partial.open("wb") as output:
            while block := response.read(8 * 1024 * 1024):
                output.write(block)
                digest.update(block)
                size += len(block)
        if size != entry["size_bytes"] or digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Asset integrity mismatch: {entry['path']}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "assets-manifest.json").read_text())
    for entry in manifest["assets"]:
        acquire(entry, root / "downloads")


if __name__ == "__main__":
    main()
