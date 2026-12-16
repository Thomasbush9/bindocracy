"""FreeBindCraft authoring with editable, target-neutral native profiles."""
import json

from bindocracy.onboarding.templates import (
    RuntimeField,
    base_config,
    document,
    require_value,
    structure,
)
from bindocracy.paths import bundled_asset

runtime_fields = (
    RuntimeField("runtime.container", "file"),
    RuntimeField("driver.script", "file"),
    RuntimeField("filters.template", "file", required=False),
    RuntimeField("advanced.template", "file", required=False),
    RuntimeField("target.template", "file", required=False),
)


def render(target, settings, directory, resources, binder_length):
    path = structure(target, "pdb")
    native = {"binder_name": target.name, "starting_pdb": str(path),
              "chains": target.chain_id, "lengths": [binder_length, binder_length]}
    doc, files = document("freebindcraft", "target", native, settings, directory, suffix="json")
    for key in ("starting_pdb", "chains", "lengths"):
        require_value(doc["contents"][key], native[key], f"target.{key}")
    config = base_config("freebindcraft", target, {
        "jobs": 1, "designs_per_job": 1, "max_trajectories": 1,
    }, resources)
    config["target"] = doc
    for key in ("filters", "advanced"):
        supplied = settings.get(key, {})
        default = {}
        if not supplied:
            default = json.loads(
                bundled_asset(f"tools/freebindcraft/defaults/{key}.json").read_text()
            )
        config[key], supplemental = document(
            "freebindcraft", key, default, settings, directory, suffix="json"
        )
        files.update(supplemental)
    return config, files, ("FreeBindCraft copies supplied or bundled filter and advanced profiles into editable launch-local JSON; review these science settings before running. Its default one-successful-trajectory budget does not guarantee acceptance and its RNG is unseeded.",)
