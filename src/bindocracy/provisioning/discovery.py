"""Resolve declared asset locations or a previous project's registered paths."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from bindocracy.onboarding.project import CONFIG_NAME, _node_local, _put, load_project
from bindocracy.onboarding.templates import lookup, runtime_fields

from .schema import DirectoryBinding, LocalAsset, Recipe


def _receipt_settings(root: Path, tool: str) -> list[dict]:
    """Read bounded library/tool/version paths, including previous receipt layouts."""
    patterns = (
        "installation.json", "*/installation.json", "*/*/installation.json",
        "tools/*/*/installation.json", "content/installation.json",
        "*/content/installation.json", ".bindocracy-installed/*/content/installation.json",
        ".bindocracy/tool-installations/*.json", ".bindocracy/tools/*/*/installation.json",
    )
    receipts = {path for pattern in patterns for path in root.glob(pattern)
                if path.is_file() and not any(part.startswith(".stage-") for part in path.relative_to(root).parts)}
    if root.name == "content" and (root.parent / "installation.json").is_file():
        receipts.add(root.parent / "installation.json")
    if root.name == "tool-installations":
        receipts.update(root.glob("*.json"))
    settings = []
    for path in sorted(receipts):
        try:
            saved = json.loads(path.read_text())
            if not isinstance(saved, dict) or not isinstance(saved.get("recipe"), dict):
                raise TypeError("missing recipe")
            if saved["recipe"].get("tool") != tool:
                continue
            installed = Recipe.model_validate(saved["recipe"])
            if "settings" in saved:
                if not isinstance(saved["settings"], dict):
                    raise TypeError("invalid resolved settings")
                settings.append(saved["settings"])
                continue
            # Schema 1 managed receipts lived inside content; old service receipts
            # wrapped the same recipe plus a project registration with asset paths.
            registration = saved.get("registration", {})
            recorded_assets = saved.get("assets", registration.get("assets", {}))
            local = saved.get("local_assets", {})
            assets = {}
            for asset in installed.assets:
                value = recorded_assets.get(asset.id, local.get(asset.id))
                if value is not None:
                    assets[asset.id] = Path(value)
                elif not isinstance(asset, LocalAsset):
                    assets[asset.id] = path.parent / asset.path
                else:
                    raise ValueError(f"missing local asset {asset.id}")
            values = {**installed.settings, **saved.get("text_settings", {}),
                      **registration.get("text_settings", {})}
            for field, binding in installed.bindings.items():
                if isinstance(binding, DirectoryBinding):
                    roots = set()
                    for asset in installed.assets:
                        if isinstance(asset, LocalAsset) or not asset.path.startswith(binding.directory + "/"):
                            continue
                        relative = Path(asset.path).relative_to(binding.directory)
                        directory = assets[asset.id]
                        for _ in relative.parts:
                            directory = directory.parent
                        if (directory / relative).resolve() != assets[asset.id].resolve():
                            raise ValueError(f"incompatible grouped asset {asset.id}")
                        roots.add(directory)
                    if len(roots) != 1:
                        raise ValueError(f"incompatible grouped directory {binding.directory}")
                    values[field] = str(roots.pop())
                else:
                    values[field] = str(assets[binding])
            nested = {}
            for field, value in values.items():
                _put(nested, field, value)
            settings.append(nested)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid installation receipt: {path}: {error}") from error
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
        unrecognized_image = False
        if not candidates:
            for location in locations:
                path = root / location
                if path.is_dir() if asset.kind == "directory" else path.is_file():
                    candidates.add(path.resolve())
            if not candidates and asset.kind == "sif":
                # A filename alone cannot identify an arbitrary image's tool.
                # Offer it for explicit selection, never silently guess.
                candidates.update(path.resolve() for path in root.glob("*.sif") if path.is_file())
                unrecognized_image = bool(candidates)
        if len(candidates) == 1 and not unrecognized_image:
            assets[asset.id] = candidates.pop()
        elif choose is not None:
            assets[asset.id] = choose(asset, sorted(candidates), root)
        elif candidates:
            reason = "unrecognized image" if unrecognized_image and len(candidates) == 1 else "ambiguous paths"
            errors[asset.id] = (f"{asset.id}: {reason}: {', '.join(map(str, sorted(candidates)))}; "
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
