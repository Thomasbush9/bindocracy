"""Resolve declared asset locations or a previous project's registered paths."""
from __future__ import annotations

from pathlib import Path

from bindocracy.onboarding.project import CONFIG_NAME, _node_local, load_project
from bindocracy.onboarding.templates import lookup, runtime_fields

from .schema import DirectoryBinding, LocalAsset, Recipe


def discover_assets(recipe: Recipe, directory: Path,
                    explicit: dict[str, Path]) -> tuple[dict[str, Path], dict[str, str]]:
    """Never scan recursively or choose between multiple matching installations."""
    root = directory.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Asset directory does not exist: {root}")
    registered = {}
    if (root / CONFIG_NAME).is_file():
        project, _ = load_project(root / CONFIG_NAME, validate_installation=False)
        registered = project.tools.get(recipe.tool, {})
    assets = dict(explicit)
    errors = []
    for asset in recipe.assets:
        if asset.id in assets:
            continue
        configured = set()
        for field, binding in recipe.bindings.items():
            value = lookup(registered, field)
            if not isinstance(value, str) or not value:
                continue
            if binding == asset.id:
                configured.add(Path(value).expanduser().resolve())
            elif (isinstance(binding, DirectoryBinding) and not isinstance(asset, LocalAsset)
                  and asset.path.startswith(binding.directory + "/")):
                relative = Path(asset.path).relative_to(binding.directory)
                configured.add((Path(value).expanduser() / relative).resolve())
        locations = asset.locations if isinstance(asset, LocalAsset) else [asset.path]
        candidates = configured
        if not candidates:
            for location in locations:
                path = root / location
                if path.is_dir() if asset.kind == "directory" else path.is_file():
                    candidates.add(path.resolve())
        if len(candidates) == 1:
            assets[asset.id] = candidates.pop()
        elif candidates:
            errors.append(f"{asset.id}: ambiguous paths: {', '.join(map(str, sorted(candidates)))}; "
                          f"choose --asset {asset.id}=PATH")
        else:
            searched = ", ".join(locations) or "no declared locations"
            errors.append(f"{asset.id}: not found in {root} ({searched}); supply --asset {asset.id}=PATH")
    if errors:
        raise ValueError("Asset linking requires attention:\n- " + "\n- ".join(errors))
    settings = {
        field.path: value for field in runtime_fields(recipe.tool)
        if field.kind == "text" and not _node_local(field.path)
        and isinstance(value := lookup(registered, field.path), str) and value
    }
    return assets, settings
