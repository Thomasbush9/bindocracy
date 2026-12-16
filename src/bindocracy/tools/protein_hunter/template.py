"""Protein-Hunter campaign authoring."""
from bindocracy.onboarding.templates import (
    RuntimeField,
    base_config,
    hotspot_numbers,
    lookup,
    require_settings,
    require_value,
    sequence,
)
from bindocracy.tools.mosaic.preflight import _chain_residues

runtime_fields = (
    RuntimeField("runtime.container", "file"),
    RuntimeField("driver.script", "file"),
    RuntimeField("msa.mode", "text"),
)


def render(target, settings, directory, resources, binder_length):
    require_settings(settings, "msa.mode")
    if target.hotspots and target.structure_pdb is not None:
        residues = _chain_residues(target.structure_pdb, target.chain_id.upper())
        require_value("".join(aa for _, aa in residues), sequence(target), "Protein-Hunter PDB sequence")
        positions = {number: index for index, (number, _) in enumerate(residues, start=1)}
        if any(positions.get(number) != number for number in hotspot_numbers(target)):
            raise ValueError(
                "Protein-Hunter's existing contact-residue contract uses FASTA positions, "
                "not offset author numbering. Register a canonical target and "
                "explicitly remapped hotspots."
            )
    for key in ("min_binder_length", "max_binder_length"):
        supplied = lookup(settings, f"sampling.{key}")
        if supplied is not None:
            require_value(supplied, binder_length, f"sampling.{key}")
    config = base_config("protein_hunter", target, {
        "jobs": 1, "trajectories_per_job": 1,
        "min_binder_length": binder_length, "max_binder_length": binder_length,
    }, resources)
    return config, {}, ("Protein-Hunter has no upstream seed control; trajectories are not reproducible. Select msa.mode explicitly: single is alignment-free, mmseqs requires a precomputed target alignment.",)
