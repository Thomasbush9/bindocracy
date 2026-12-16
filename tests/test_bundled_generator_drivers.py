"""Bundled launch companions remain usable outside the installed Python package."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bindocracy.paths import bundled_asset


@pytest.mark.parametrize(("resource", "argument"), [
    ("drivers/freebindcraft/run_freebindcraft.py", "--target-template"),
    ("drivers/genie3/run_genie3.py", "--template"),
    ("drivers/protein_hunter/run_boltz_design.py", "--msa-mode"),
])
def test_archived_driver_can_describe_its_cli_without_package_tree(tmp_path, resource, argument):
    driver = tmp_path / Path(resource).name
    shutil.copyfile(bundled_asset(resource), driver)
    result = subprocess.run(
        [sys.executable, "-I", str(driver), "--help"], cwd=tmp_path,
        text=True, capture_output=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert argument in result.stdout


def test_bundled_mosaic_wrapper_uses_explicit_image_and_cache_paths(tmp_path):
    image = tmp_path / "selected image.sif"
    image.touch()
    weights = tmp_path / "selected weights"
    (weights / "boltz").mkdir(parents=True)
    scratch = tmp_path / "selected scratch"
    output = tmp_path / "invocation.json"
    executable = tmp_path / "singularity"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['CAPTURE']).write_text(json.dumps(sys.argv[1:]))\n"
    )
    executable.chmod(0o755)
    environment = {
        **os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "MOSAIC_SIF": str(image), "MOSAIC_WEIGHTS": str(weights),
        "MOSAIC_SCRATCH": str(scratch), "MOSAIC_GPU_FLAG": "--nv",
        "CAPTURE": str(output),
    }
    environment.pop("MOSAIC_DEV_SRC", None)
    result = subprocess.run(
        [str(bundled_asset("drivers/mosaic/mosaic-exec.sh")),
         "python", "driver with spaces.py", "--seed", "7"],
        env=environment, text=True, capture_output=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr
    argv = json.loads(output.read_text())
    assert argv[-5:] == [str(image), "python", "driver with spaces.py", "--seed", "7"]
    assert f"{weights}/boltz:{scratch}/home/.boltz:ro" in argv
    assert argv[:4] == ["exec", "--nv", "-H", str(scratch / "home")]
