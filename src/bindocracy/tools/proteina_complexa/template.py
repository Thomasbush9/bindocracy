"""Proteina-Complexa target registry authoring."""
from bindocracy.onboarding.templates import (
    RuntimeField,
    base_config,
    document,
    hotspot_numbers,
    lookup,
    require_value,
    structure,
)
from bindocracy.tools.proteina_complexa.preflight import CONTAINER_TARGET

runtime_fields = (
    RuntimeField("runtime.container", "file"),
    RuntimeField("registry.template", "file", required=False),
)


def render(target, settings, directory, resources, binder_length):
    structure(target, "pdb")
    task_name = lookup(settings, "registry.task_name") or target.name
    entry = {"source": "bindocracy", "target_filename": target.name,
             "target_path": CONTAINER_TARGET, "target_input": target.chain_id,
             "hotspot_residues": [f"{target.chain_id}{number}" for number in hotspot_numbers(target)],
             "binder_length": [binder_length, binder_length], "pdb_id": None}
    doc, files = document("proteina_complexa", "registry", {"target_dict_cfg": {task_name: entry}}, settings, directory)
    authored = doc["contents"]["target_dict_cfg"][task_name]
    for key in ("target_path", "hotspot_residues", "binder_length"):
        require_value(authored[key], entry[key], f"registry.{task_name}.{key}")
    doc["task_name"] = task_name
    config = base_config("proteina_complexa", target, {
        "jobs": 1, "samples_per_job": 1, "keep_per_job": 1, "seed_base": 0,
    }, resources)
    config["registry"] = doc
    warnings = ("Proteina-Complexa defaults to one sample with no best-of-n oversampling.",)
    if not target.hotspots:
        warnings += ("Proteina-Complexa represents absent hotspots as its required empty list (an all-false hotspot mask), not omission of conditioning.",)
    return config, files, warnings
