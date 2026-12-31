"""Resolve declared asset locations or a previous project's registered paths."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from bindocracy.onboarding.project import CONFIG_NAME, _node_local, _put, _read_yaml, load_project
from bindocracy.onboarding.templates import lookup, runtime_fields
from bindocracy.paths import bundled_asset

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


def _local_candidates(asset, root: Path) -> set[Path]:
    # Legacy repositories place images/*.sif beside overlays/ or model weights.
    # Only that literal images directory permits a parent lookup, and only for
    # companions: never broaden image identification or scan arbitrary ancestors.
    roots = [root]
    if asset.kind != "sif" and root.name == "images":
        roots.append(root.parent)
    locations = asset.locations if isinstance(asset, LocalAsset) else [asset.path]
    return {(base / location).resolve() for base in roots for location in locations
            if (base / location).exists()}


def _relocated_bundle(asset, path: Path) -> Path:
    """A previous wheel's bundled companions belong to the current installation.

    Custom files and explicit --asset overrides retain their original identity.
    Do not require the previous virtual environment to still exist.
    """
    if isinstance(asset, LocalAsset) and asset.bundled:
        suffix = ("bindocracy", *Path(asset.bundled).parts)
        parts = path.parts
        if (len(parts) > len(suffix) and parts[-len(suffix):] == suffix
                and parts[-len(suffix) - 1] in {"site-packages", "dist-packages"}):
            return bundled_asset(asset.bundled)
    return path.resolve()


def _registered_candidates(recipe: Recipe, asset, registrations: list[dict]) -> set[Path]:
    candidates = set()
    for registered in registrations:
        for field, binding in recipe.bindings.items():
            value = lookup(registered, field)
            if not isinstance(value, str) or not value:
                continue
            if binding == asset.id:
                candidates.add(_relocated_bundle(asset, Path(value).expanduser()))
            elif (isinstance(binding, DirectoryBinding) and not isinstance(asset, LocalAsset)
                  and asset.path.startswith(binding.directory + "/")):
                relative = Path(asset.path).relative_to(binding.directory)
                candidates.add((Path(value).expanduser() / relative).resolve())
    return candidates


def resolve_bundled_assets(recipe: Recipe, assets: dict[str, Path], root: Path,
                           registered: dict) -> dict[str, Path]:
    """Fill companion defaults only; external prerequisites remain required."""
    supplied = dict(assets)
    images = [supplied[asset.id] for asset in recipe.assets
              if asset.kind == "sif" and asset.id in supplied]
    root = images[0].expanduser().resolve().parent if len(images) == 1 else root.expanduser().resolve()
    for asset in recipe.assets:
        if not isinstance(asset, LocalAsset) or asset.bundled is None or asset.id in supplied:
            continue
        candidates = (_registered_candidates(recipe, asset, [registered])
                      or _local_candidates(asset, root))
        if len(candidates) > 1:
            raise AssetDiscoveryError(supplied, {asset.id: f"{asset.id}: ambiguous paths: "
                                      + ", ".join(map(str, sorted(candidates)))})
        supplied[asset.id] = next(iter(candidates)) if candidates else bundled_asset(asset.bundled)
    return supplied


def discover_assets(recipe: Recipe, directory: Path, explicit: dict[str, Path], *,
                    choose: Callable | None = None,
                    registered: dict | None = None) -> tuple[dict[str, Path], dict[str, str]]:
    """Resolve a tool's directory, environment YAML or exact image without running containers."""
    root = directory.expanduser().resolve()
    assets = dict(explicit)
    config = None
    if root.is_file() and root.suffix.lower() in {".yaml", ".yml"}:
        config, root = root, root.parent
    elif root.is_file():
        from .install import _check_asset

        images = [asset for asset in recipe.assets if asset.kind == "sif"]
        if len(images) != 1:
            raise ValueError("A direct SIF path requires exactly one image asset; use --asset ID=PATH for multiple images")
        _check_asset(root, "sif")
        image = images[0]
        if image.id in assets and assets[image.id].expanduser().resolve() != root:
            raise ValueError(f"Conflicting image selections for {image.id}: direct SIF and --asset")
        assets[image.id] = root
        root = root.parent
    elif not root.is_dir():
        raise ValueError(f"Asset directory or SIF does not exist: {root}")
    if config is None:
        candidates = [path for path in (root / CONFIG_NAME, root / ".bindocracy/config.yaml")
                      if path.is_file()]
        user_config = root / "config.yaml"
        # A tool repository may have its own unrelated config.yaml.
        if user_config.is_file() and "images_dir" in _read_yaml(user_config):
            candidates.append(user_config)
        if len(candidates) > 1:
            raise ValueError("Multiple Bindocracy configurations in the source directory; "
                             "pass the exact YAML path with --directory")
        config = candidates[0] if candidates else None
    registrations = []
    if config is not None:
        project, _ = load_project(config, validate_installation=False)
        if recipe.tool in project.tools:
            registrations.append(project.tools[recipe.tool])
    if not registrations:
        registrations = _receipt_settings(root, recipe.tool)
    errors = {}
    for asset in recipe.assets:
        if asset.id in assets:
            continue
        candidates = _registered_candidates(recipe, asset, registrations)
        if not candidates and isinstance(asset, LocalAsset) and asset.bundled and registered:
            candidates = _registered_candidates(recipe, asset, [registered])
        locations = asset.locations if isinstance(asset, LocalAsset) else [asset.path]
        unrecognized_image = False
        if not candidates:
            candidates = _local_candidates(asset, root)
            if not candidates and isinstance(asset, LocalAsset) and asset.bundled is not None:
                try:
                    candidates.add(bundled_asset(asset.bundled))
                except ValueError as error:
                    errors[asset.id] = f"{asset.id}: {error}"
                    continue
            if not candidates and asset.kind == "sif":
                # A filename alone cannot identify an arbitrary image's tool.
                # Offer it for explicit selection, never silently guess.
                candidates.update(path.resolve() for path in root.glob("*.sif") if path.is_file())
                unrecognized_image = bool(candidates)
        if len(candidates) == 1 and not unrecognized_image:
            candidate = candidates.pop()
            valid = candidate.is_dir() if asset.kind == "directory" else candidate.is_file()
            if not valid:
                errors[asset.id] = f"{asset.id}: expected a readable {asset.kind}: {candidate}"
            else:
                assets[asset.id] = candidate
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
    by_id = {asset.id: asset for asset in recipe.assets}
    for registration in registrations:
        matches = True
        for field, binding in recipe.bindings.items():
            value = lookup(registration, field)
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
                matches &= _relocated_bundle(by_id[binding], Path(value).expanduser()) == assets[binding].expanduser().resolve()
        if matches:
            matching.append(registration)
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
