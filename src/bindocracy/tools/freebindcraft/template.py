"""FreeBindCraft authoring using explicitly supplied native profiles."""
from bindocracy.onboarding.templates import (
    RuntimeField,
    base_config,
    document,
    require_value,
    structure,
)

runtime_fields = (
    RuntimeField("runtime.container", "file"),
    RuntimeField("driver.script", "file"),
    RuntimeField("filters.template", "file"),
    RuntimeField("advanced.template", "file"),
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
        config[key], supplemental = document("freebindcraft", key, {}, settings, directory, suffix="json")
        files.update(supplemental)
    return config, files, ("FreeBindCraft uses the supplied filter and advanced profiles, not invented thresholds; its default one-successful-trajectory budget does not guarantee acceptance and its RNG is unseeded.",)
