"""Filesystem resources passed to subprocesses or frozen into execution plans.

A wheel installs drivers and workflow under bindocracy itself. An editable
installation uses the same files in the source tree. Never search the cwd or
an environment variable for code to execute.
"""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
# An unpacked wheel is still an installation, even if pip's --target happens
# to be named "src" in a different project.
CHECKOUT_ROOT = (
    PACKAGE_ROOT.parent.parent
    if PACKAGE_ROOT.parent.name == "src"
    and not (PACKAGE_ROOT / "workflow" / "Snakefile").is_file()
    and (PACKAGE_ROOT.parent.parent / "pyproject.toml").is_file()
    else None
)
HARNESS_ROOT = CHECKOUT_ROOT or PACKAGE_ROOT
DRIVER_ROOT = HARNESS_ROOT / "drivers"
SNAKEFILE = HARNESS_ROOT / "workflow" / "Snakefile"
IO_HELPER = DRIVER_ROOT / "bindocracy_io.py"
