"""BoltzGen native design specification authoring."""
from bindocracy.onboarding.templates import (
    RuntimeField,
    base_config,
    document,
    label_hotspots,
    require_label_chain,
    structure,
)

runtime_fields = (
    RuntimeField("runtime.container", "file"),
    RuntimeField("spec.template", "file", required=False),
)


def render(target, settings, directory, resources, binder_length):
    path = structure(target, "cif")
    require_label_chain(target)
    hotspots = label_hotspots(target, identity_required=True)
    chain = target.chain_id
    binder = "B" if chain != "B" else "A"
    entity = {"path": str(path), "include": [{"chain": {"id": chain}}]}
    if hotspots:
        entity["binding_types"] = [{"chain": {"id": chain, "binding": ",".join(map(str, hotspots))}}]
    spec = {"entities": [{"protein": {"id": binder, "sequence": binder_length}}, {"file": entity}]}
    doc, files = document("boltzgen", "spec", spec, settings, directory)
    proteins = [item["protein"] for item in doc["contents"].get("entities", []) if "protein" in item]
    if len(proteins) != 1 or str(proteins[0].get("sequence")) != str(binder_length):
        raise ValueError("BoltzGen spec must design one protein at the explicit binder_length")
    config = base_config("boltzgen", target, {"jobs": 1, "num_designs": 1, "budget": 1}, resources)
    config["spec"] = doc
    return config, files, ()
