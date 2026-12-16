"""BindCraft 2 campaign authoring."""
from bindocracy.onboarding.templates import (
    RuntimeField,
    base_config,
    document,
    require_value,
    structure,
)

runtime_fields = (
    RuntimeField("runtime.container", "file"),
    RuntimeField("settings.template", "file", required=False),
)


def render(target, settings, directory, resources, binder_length):
    structure(target, "pdb")
    config = base_config("bindcraft2", target, {
        "jobs": 1, "designs_per_job": 1, "max_trajectories": 1, "seed_base": 0,
    }, resources)
    doc, files = document("bindcraft2", "settings", {"binder_lengths": [binder_length]}, settings, directory, suffix="json")
    require_value(doc["contents"]["binder_lengths"], [binder_length], "settings.binder_lengths")
    config["settings"] = doc
    return config, files, ("BindCraft 2 uses image preset filters unless overridden; the default one-trajectory budget does not guarantee an accepted design.",)
