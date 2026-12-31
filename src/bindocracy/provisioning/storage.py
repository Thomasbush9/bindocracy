"""Metadata-only acquisition estimates, never cache inventories or capacity guarantees."""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path

from .schema import Recipe


def _bundles() -> dict:
    return json.loads(files("bindocracy.provisioning").joinpath("weight-bundles.json").read_text())


def _identity(asset: dict) -> tuple:
    # Destination is added separately: equal bytes in different paths are not shared storage.
    return (asset["type"], asset.get("url"), asset.get("sha256"),
            asset.get("strip_prefix"), asset.get("executable", False))


def _free_bytes(directory: Path | None) -> int | None:
    if directory is None:
        return None
    path = directory.expanduser().absolute()
    while True:
        try:
            stat = os.statvfs(path)
            return stat.f_bavail * stat.f_frsize
        except FileNotFoundError:
            # Only walk the lexical ancestors, never enumerate directories or create them.
            if path.parent == path:
                return None
            path = path.parent
        except OSError:
            return None


def _total(groups: list[tuple[frozenset, int]]) -> tuple[int, bool]:
    """Sum disjoint aggregate sizes; retain a lower bound for inseparable overlaps.

    Shipped metadata gives bundle totals, not individual file sizes. A connected
    overlapping component can safely contribute its largest known total, but
    cannot contribute the sum unless an aggregate covers its entire union.
    """
    components: list[tuple[set, int, bool]] = []
    for assets, size in sorted(groups, key=lambda group: group[1], reverse=True):
        overlapping = [index for index, (seen, _, _) in enumerate(components) if seen & assets]
        union = set(assets)
        bound = size
        for index in overlapping:
            seen, value, _ = components[index]
            union.update(seen)
            bound = max(bound, value)
        exact = union == assets
        if len(overlapping) == 1:
            seen, value, complete = components[overlapping[0]]
            exact = exact or (complete and union == seen)
        for index in reversed(overlapping):
            components.pop(index)
        components.append((union, bound, exact))
    return sum(value for _, value, _ in components), all(exact for _, _, exact in components)


def estimate_storage(
    *, recipes: Iterable[Recipe] = (), weight_ids: Iterable[str] = (),
    directory: Path | None = None,
) -> dict:
    """Estimate fresh acquisitions from shipped metadata, without inspecting assets.

    ``directory`` is only the filesystem to query for available bytes; None skips
    filesystem probes. A missing destination uses its nearest existing ancestor.
    Recipes have separate tool/id/version content roots; weight bundles share one
    weights root. Existing files are not assumed reusable. Download totals exclude
    installed/extracted data, build workspaces and filesystem/receipt overhead.
    ``download_complete=False`` means ``known_download_bytes`` is only a lower bound.
    """
    bundles = _bundles()
    groups: list[tuple[frozenset, int]] = []
    required: set = set()
    items: list[dict] = []
    seen_recipes: set = set()

    def item(kind: str, name: str, assets: list[dict], scope: tuple) -> None:
        remote = [asset for asset in assets if asset["type"] in {"download", "archive"}]
        tokens = {asset["path"]: (*scope, asset["path"], _identity(asset)) for asset in remote}
        needed = set(tokens.values())
        required.update(needed)
        item_groups = []
        provenance = []
        for bundle_id, bundle in bundles.items():
            size = bundle.get("download_bytes")
            members = bundle.get("assets", [])
            if not members or type(size) is not int or size <= 0:
                continue
            first = members[0]
            for candidate in remote:
                if _identity(candidate) != _identity(first):
                    continue
                if len(members) == 1:
                    matched = [candidate]
                else:
                    if not candidate["path"].endswith(first["path"]):
                        continue
                    prefix = candidate["path"][:-len(first["path"])]
                    if prefix and not prefix.endswith("/"):
                        continue
                    by_path = {asset["path"]: asset for asset in remote}
                    matched = [by_path.get(prefix + member["path"]) for member in members]
                    if any(asset is None or _identity(asset) != _identity(member)
                           for asset, member in zip(matched, members)):
                        continue
                group = (frozenset(tokens[asset["path"]] for asset in matched), size)
                item_groups.append(group)
                provenance.append({
                    "source": f"weight-bundles.json#{bundle_id}.download_bytes",
                    "download_bytes": size,
                    "urls": [member["url"] for member in members],
                })
        covered = set().union(*(assets for assets, _ in item_groups))
        value, complete = _total(item_groups)
        unknown = []
        for asset in assets:
            label = f"{kind} {name}: {asset['id']}"
            if asset["type"] in {"download", "archive"} and tokens[asset["path"]] not in covered:
                unknown.append(f"{label} download size")
            if asset["type"] == "archive":
                unknown.append(f"{label} extracted size and extraction temporary space")
            elif asset["type"] == "build":
                unknown.append(f"{label} build downloads, installed image and build temporary space")
            elif asset["type"] == "local":
                unknown.append(f"{label} existing/bundled asset size (no download)")
        if not complete:
            unknown.append(f"{kind} {name}: shared-asset sizes within overlapping bundle totals")
        unknown.append(f"{kind} {name}: installed footprint and temporary/metadata overhead")
        complete = complete and needed <= covered and not any(
            asset["type"] == "build" for asset in assets
        )
        groups.extend(item_groups)
        items.append({
            "id": name, "kind": kind, "known_download_bytes": value,
            "download_complete": complete, "installed_bytes": None, "temporary_bytes": None,
            "unknown_items": unknown, "provenance": provenance,
        })

    for recipe in recipes:
        # Repeated selections are shared; changed descriptors are not silently conflated.
        key = (recipe.tool, recipe.id, recipe.version,
               tuple(asset.model_dump_json() for asset in recipe.assets))
        if key not in seen_recipes:
            seen_recipes.add(key)
            item("recipe", recipe.id, [asset.model_dump() for asset in recipe.assets],
                 ("recipe", recipe.tool, recipe.id, recipe.version))
    for bundle_id in dict.fromkeys(weight_ids):
        if bundle_id not in bundles:
            raise ValueError(f"Unknown weight bundle: {bundle_id}")
        item("weights", bundle_id, bundles[bundle_id].get("assets", []), ("weights",))

    total, complete = _total(groups)
    covered = set().union(*(assets for assets, _ in groups))
    unknown = list(dict.fromkeys(reason for row in items for reason in row["unknown_items"]))
    if not complete:
        unknown.append("Shared-asset sizes across overlapping bundles; download total is a lower bound")
    return {
        "known_download_bytes": total,
        "download_complete": complete and required <= covered
        and all(row["download_complete"] for row in items),
        "installed_bytes": None if items else 0,
        "temporary_bytes": None if items else 0,
        "free_bytes": _free_bytes(directory),
        "unknown_items": unknown,
        "items": items,
    }


def _size(value: int | None) -> str:
    if value is None:
        return "unknown"
    if value < 1024:
        return f"{value} B"
    for unit, divisor in (("TiB", 1024 ** 4), ("GiB", 1024 ** 3),
                          ("MiB", 1024 ** 2), ("KiB", 1024)):
        if value >= divisor:
            return f"{value / divisor:.2f} {unit} ({value:,} bytes)"
    raise AssertionError("unreachable size")


def format_storage_estimate(report: dict) -> str:
    """Render honest download lower bounds separately from unknown peak storage."""
    known = report["known_download_bytes"]
    if report["download_complete"]:
        download = _size(known)
    elif known:
        download = f"at least {_size(known)} (lower bound; additional downloads unknown)"
    else:
        download = "unknown (no known download sizes)"
    lines = [
        f"Download: {download}.",
        (f"Installed storage: {_size(report['installed_bytes'])}; "
         f"temporary/extraction/build space: {_size(report['temporary_bytes'])}."),
        (f"Cache filesystem free space: {_size(report['free_bytes'])} "
         "(filesystem availability, not a quota guarantee)."),
    ]
    if report["items"]:
        lines.append("Peak storage is unknown; download bytes alone do not establish sufficient space. "
                     "Existing cached assets are not checked or subtracted.")
    if report["unknown_items"]:
        lines.append("Unknown: " + "; ".join(report["unknown_items"]) + ".")
    sources = dict.fromkeys(source["source"] for row in report["items"]
                            for source in row.get("provenance", []))
    if sources:
        lines.append("Size metadata: " + ", ".join(sources) + ".")
    return "\n".join(lines)
