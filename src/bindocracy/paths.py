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


def bundled_asset(relative: str) -> Path:
    """Resolve trusted package data, never cwd-relative executable code."""
    if (not relative or relative.startswith("/")
            or any(part in {"", ".", ".."} for part in relative.split("/"))
            or "\\" in relative or ":" in relative
            or any(ord(char) < 32 for char in relative)):
        raise ValueError("Expected a nonempty relative POSIX path without traversal")
    root = HARNESS_ROOT if relative.split("/")[0] == "drivers" else PACKAGE_ROOT
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Bundled asset escapes its package: {relative}")
    if not path.exists():
        raise ValueError(f"Bundled asset is missing from this Bindocracy installation: {relative}")
    return path
