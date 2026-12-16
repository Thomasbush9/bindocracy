"""Resolve declared asset locations or a previous project's registered paths."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from bindocracy.onboarding.project import CONFIG_NAME, _node_local, load_project
from bindocracy.onboarding.templates import lookup, runtime_fields

from .schema import DirectoryBinding, LocalAsset, Recipe


def _receipt_settings(root: Path, tool: str) -> list[dict]:
    """Inspect only managed receipts at documented depths, never arbitrary trees."""
    receipts = {path for pattern in ("installation.json", "*/content/installation.json",
                                    ".bindocracy-installed/*/content/installation.json")
                for path in root.glob(pattern) if path.is_file()}
    settings = []
    for path in sorted(receipts):
        try:
            saved = json.loads(path.read_text())
            if not isinstance(saved, dict) or not isinstance(saved.get("recipe"), dict):
                raise TypeError("missing recipe")
            if saved["recipe"].get("tool") != tool:
                continue
            installed = Recipe.model_validate(saved["recipe"])
            assets = {
                asset.id: (Path(saved["local_assets"][asset.id]) if asset.type == "local"
                           else path.parent / asset.path)
                for asset in installed.assets
            }
            values = dict(installed.settings)
            for field, binding in installed.bindings.items():
                values[field] = str(path.parent / binding.directory if isinstance(binding, DirectoryBinding)
                                    else assets[binding])
            nested = {}
            for field, value in values.items():
                section, key = field.split(".", 1)
                nested.setdefault(section, {})[key] = value
            settings.append(nested)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid managed installation receipt: {path}: {error}") from error
    return settings


class AssetDiscoveryError(ValueError):
    """Incomplete discovery, retaining resolved paths for interactive correction."""

    def __init__(self, assets: dict[str, Path], issues: dict[str, str]):
        self.assets = assets
        self.issues = issues
        super().__init__("Asset linking requires attention:\n- " + "\n- ".join(issues.values()))


def discover_assets(recipe: Recipe, directory: Path, explicit: dict[str, Path], *,
                    choose: Callable | None = None) -> tuple[dict[str, Path], dict[str, str]]:
    """Never scan recursively or choose between multiple matching installations."""
    root = directory.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Asset directory does not exist: {root}")
    registrations = []
    if (root / CONFIG_NAME).is_file():
        project, _ = load_project(root / CONFIG_NAME, validate_installation=False)
        if recipe.tool in project.tools:
            registrations.append(project.tools[recipe.tool])
    if not registrations:
        registrations = _receipt_settings(root, recipe.tool)
    assets = dict(explicit)
    errors = {}
    for asset in recipe.assets:
        if asset.id in assets:
            continue
        configured = set()
        for registered in registrations:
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
            if not candidates and asset.kind == "sif":
                # A user may name an image freely. Only inspect this directory;
                # multiple images still require an explicit choice, never guessing.
                candidates.update(path.resolve() for path in root.glob("*.sif") if path.is_file())
        if len(candidates) == 1:
            assets[asset.id] = candidates.pop()
        elif choose is not None:
            assets[asset.id] = choose(asset, sorted(candidates), root)
        elif candidates:
            errors[asset.id] = (f"{asset.id}: ambiguous paths: {', '.join(map(str, sorted(candidates)))}; "
                                f"choose --asset {asset.id}=PATH")
        else:
            searched = ", ".join(locations) or "no declared locations"
            errors[asset.id] = f"{asset.id}: not found in {root} ({searched}); supply --asset {asset.id}=PATH"
    if errors:
        raise AssetDiscoveryError(assets, errors)
    # Only inherit provenance/settings from registrations matching ALL selected
    # assets. Never attach one checkpoint revision to another installation.
    matching = []
    for registered in registrations:
        matches = True
        for field, binding in recipe.bindings.items():
            value = lookup(registered, field)
            if not isinstance(value, str):
                matches = False
                break
            if isinstance(binding, DirectoryBinding):
                children = [asset for asset in recipe.assets if not isinstance(asset, LocalAsset)
                            and asset.path.startswith(binding.directory + "/")]
                matches &= all(
                    (Path(value) / Path(asset.path).relative_to(binding.directory)).resolve()
                    == assets[asset.id].expanduser().resolve() for asset in children
                )
            else:
                matches &= Path(value).resolve() == assets[binding].expanduser().resolve()
        if matches:
            matching.append(registered)
    settings = {}
    for field in runtime_fields(recipe.tool):
        if field.kind != "text" or _node_local(field.path):
            continue
        values = {value for registered in matching
                  if isinstance(value := lookup(registered, field.path), str) and value}
        if len(values) > 1:
            raise ValueError(f"Conflicting installation metadata for {field.path}; link a specific project or content directory")
        if values:
            settings[field.path] = values.pop()
    return assets, settings
