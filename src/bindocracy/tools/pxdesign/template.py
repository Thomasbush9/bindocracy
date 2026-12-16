"""PXDesign native input and offline monomer alignment authoring."""
import re

from bindocracy.config.preflight import require_alignment_of
from bindocracy.onboarding.templates import (
    RuntimeField,
    base_config,
    document,
    label_hotspots,
    require_label_chain,
    require_settings,
    require_value,
    sequence,
    structure,
)
from bindocracy.tools.pxdesign.preflight import _require_cif_identifiers

runtime_fields = (
    RuntimeField("runtime.container", "file"),
    RuntimeField("sampling.preset", "text"),
    RuntimeField("spec.template", "file", required=False),
)


def _alignment(target):
    if target.msa is None or not target.msa.is_file():
        raise ValueError("PXDesign requires target.msa to build its offline alignment directory, or spec.contents.target.chains.<chain>.msa naming a prepared directory")
    query = sequence(target)
    require_alignment_of(target.msa, query, described_as="PXDesign's MSA")
    rows = []
    header = None
    parts = []
    for line in target.msa.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if header is not None:
                rows.append((header, "".join(parts)))
            header, parts = line, []
        else:
            parts.append(line)
    if header is not None:
        rows.append((header, "".join(parts)))
    if not rows:
        raise ValueError("PXDesign target MSA has no FASTA records")
    for header, alignment in rows:
        match_states = re.sub("[a-z]", "", alignment)
        if len(match_states) != len(query):
            raise ValueError(f"PXDesign MSA row {header!r} has {len(match_states)} match states, expected {len(query)}; repair the full-length alignment")
    nonpairing = "".join(f"{header}\n{alignment}\n" for header, alignment in rows)
    return nonpairing, f">query\n{query}\n"


def render(target, settings, directory, resources, binder_length):
    require_settings(settings, "sampling.preset")
    path = structure(target, "cif")
    require_label_chain(target)
    chain = target.chain_id
    _require_cif_identifiers(path, {chain: {}})
    hotspots = label_hotspots(target, identity_required=True)
    msa_root = directory / "pxdesign" / "msa"
    values = {"msa": str(msa_root)}
    if hotspots:
        values["hotspots"] = list(hotspots)
    spec = {"task_name": target.name, "target": {"file": str(path), "chains": {chain: values}}, "binder_length": binder_length}
    doc, files = document("pxdesign", "spec", spec, settings, directory)
    native = doc["contents"]
    require_value(native["binder_length"], binder_length, "spec.binder_length")
    require_value(native["target"]["file"], str(path), "spec.target.file")
    require_value(set(native["target"]["chains"]), {chain}, "spec.target.chains")
    chain_settings = native["target"]["chains"][chain]
    require_value(chain_settings.get("hotspots", []), list(hotspots), "spec.target.chains.hotspots")
    warnings = ()
    if chain_settings["msa"] == str(msa_root):
        nonpairing, pairing = _alignment(target)
        files["pxdesign/msa/non_pairing.a3m"] = nonpairing
        files["pxdesign/msa/pairing.a3m"] = pairing
        warnings = ("PXDesign offline MSA is materialized from the registered full-length alignment; pairing.a3m is query-only for the single MSA-bearing target entity, following the existing preparation recipe.",)
    config = base_config("pxdesign", target, {"jobs": 1, "designs_per_job": 1, "seed_base": 0}, resources)
    config["spec"] = doc
    return config, files, warnings
