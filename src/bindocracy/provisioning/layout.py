"""Shared paths for immutable installation records and managed content."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bindocracy.onboarding.project import Project

    from .schema import Recipe


def installation_root(project: Project, root: Path | None = None) -> Path:
    """Return the library root, without creating it or touching existing assets."""
    return (root if root is not None else project.images_dir / "tools").expanduser().resolve()


def managed_content(recipe: Recipe, root: Path) -> Path:
    """Keep recipe-relative asset paths below a tool/version installation."""
    return root / recipe.tool / f"{recipe.id}-{recipe.version}" / "content"
