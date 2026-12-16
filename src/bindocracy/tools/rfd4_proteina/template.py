"""RFD4 condition authoring with explicit author-to-label residue mapping."""
from bindocracy.onboarding.templates import (
    RuntimeField,
    base_config,
    document,
    label_hotspots,
    require_value,
    sequence,
    structure,
)
from bindocracy.tools.rfd4_proteina.preflight import _label_numbering

runtime_fields = (
    RuntimeField("runtime.container", "file"),
    RuntimeField("runtime.checkpoint_dir", "directory"),
    RuntimeField("runtime.checkpoint_revision", "text"),
    RuntimeField("spec.template", "file", required=False),
)


def render(target, settings, directory, resources, binder_length):
    path = structure(target, "cif")
    chain = target.chain_id.upper()
    if not chain.isalpha():
        raise ValueError("RFD4's preserved contigs require a letter chain identifier")
    mapping = _label_numbering(path, chain)
    labels = sorted(set(mapping.values()))
    if labels != list(range(1, len(sequence(target)) + 1)):
        raise ValueError("RFD4 target label_seq_id must cover the full FASTA contiguously from 1; repair/register a consistent target before authoring")
    hotspots = label_hotspots(target)
    conditions = {
        "C_CRDGRP": {1: [{"select": f"sel('{chain}/*/*/[N,CA,C,O]')"}]},
        "C_SEQ": {True: [{"select": f"sel('{chain}')"}]},
    }
    if hotspots:
        conditions["C_HOT"] = {True: [{"select": f"sel('{chain}/*/[{','.join(map(str, hotspots))}]')"}]}
    example = {"input": str(path), "contig": f"{chain}1-{len(labels)}, /0, BINDER:{binder_length}", "conditions": conditions}
    doc, files = document("rfd4_proteina", "spec", {target.name: example}, settings, directory)
    if set(doc["contents"]) != {target.name}:
        raise ValueError(f"RFD4 spec must contain exactly the target example {target.name!r}")
    authored = doc["contents"][target.name]
    for key in ("input", "contig"):
        require_value(authored[key], example[key], f"spec.{target.name}.{key}")
    config = base_config("rfd4_proteina", target, {"jobs": 1, "designs_per_job": 1, "seed_base": 0}, resources)
    config["spec"] = doc
    return config, files, ()
