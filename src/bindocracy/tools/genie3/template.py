"""Offline Genie 3 single-chain problem authoring from real target geometry."""
from pathlib import Path

from bindocracy.onboarding.templates import (
    RuntimeField,
    base_config,
    document,
    hotspot_numbers,
    require_value,
    sequence,
    structure,
)
from bindocracy.tools.genie3.preflight import _load_problem
from bindocracy.tools.mosaic.preflight import _chain_residues

runtime_fields = (
    RuntimeField("runtime.container", "file"),
    RuntimeField("driver.script", "file"),
    RuntimeField("runtime.jax_plugin_overlay", "directory", required=False),
    RuntimeField("runtime.cudnn_overlay", "directory", required=False),
    RuntimeField("runtime.cuda_nvcc_overlay", "directory", required=False),
    RuntimeField("experiment.template", "file", required=False),
)


def _problem(target, directory, binder_length):
    pdb = structure(target, "pdb")
    residues = _chain_residues(pdb, target.chain_id)
    target_sequence = sequence(target)
    require_value("".join(aa for _, aa in residues), target_sequence, "Genie3 PDB sequence")
    numbers = [number for number, _ in residues]
    if numbers != list(range(1, len(residues) + 1)):
        raise ValueError("Genie3's existing hotspot preflight requires author residues numbered contiguously from 1. Register a canonical PDB and explicitly remapped hotspots; author offsets cannot be silently renumbered.")
    hotspots = hotspot_numbers(target)
    if not set(hotspots) <= set(numbers):
        raise ValueError("Genie3 target hotspots are absent from the selected PDB chain")
    atoms = []
    backbone = {number: set() for number in numbers}
    for line in pdb.read_text().splitlines(keepends=True):
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or line[21:22] != target.chain_id:
            continue
        if line[16:17].strip() or line[26:27].strip():
            raise ValueError("Genie3 problem preparation requires a PDB without alternate locations or insertion codes")
        number = int(line[22:26])
        if number in backbone:
            backbone[number].add(line[12:16].strip())
        atoms.append(line[:21] + "B" + line[22:].rstrip("\r\n") + "\n")
    incomplete = [
        number for number, present in backbone.items()
        if not {"N", "CA", "C", "O"} <= present
    ]
    if incomplete:
        raise ValueError(
            f"Genie3 requires complete N/CA/C/O backbone atoms; incomplete residues: {incomplete}"
        )
    root = "genie3/dataset"
    pdb_key = f"{root}/targets/pdb/target.pdb"
    fasta_key = f"{root}/targets/fasta/target.fasta"
    msa_key = f"{root}/targets/msa/target.a3m"
    pdb_path, fasta_path, msa_path = (str(directory / key) for key in (pdb_key, fasta_key, msa_key))
    native = {
        "key": target.name, "name": target.name,
        "target_pdb_filepath": pdb_path, "target_fasta_filepath": fasta_path,
        "target_msa_filepath": msa_path,
        "target_pdb_filepath_by_chain": [pdb_path],
        "target_fasta_filepath_by_chain": [fasta_path],
        "target_msa_filepath_by_chain": [msa_path],
        "target_chain_and_residues": [f"B1-{len(residues)}"],
        "target_interface_residues": {"hotspot": [f"B{number}" for number in hotspots]},
        "binder_min_length": binder_length, "binder_max_length": binder_length,
    }
    files = {
        pdb_key: f"REMARK 999 KEY    {target.name}\nREMARK 999 NAME   {target.name}\nREMARK 999 TARGET B    1 {len(residues):4}\n" + "".join(atoms),
        fasta_key: f">{target.name}\n{target_sequence}\n",
        msa_key: f">{target.name}\n{target_sequence}\n",
        f"{root}/problems/{target.name}.json": native,
    }
    return files


def render(target, settings, directory, resources, binder_length):
    if not target.hotspots:
        raise ValueError("Genie3 requires explicit target.hotspots: its success reducer has no hotspot-free binder mode; choose real target residues or omit genie3")
    dataset = directory / "genie3" / "dataset"
    experiment = {
        "experiment": {"name": target.name},
        "paths": {"dataset": str(dataset)},
        "generation": {
            "dataset": {"source": "target", "selections": target.name, "cond_strategy": "hotspot"},
            "sampler": {"sampler": {"direction_scale": 0.0}},
        },
        "evaluation": {
            "version": "binder",
            "inverse_folding": {"model_name": "proteinmpnn", "num_seq": 1},
            "folding": {"model_name": "colabfold", "mode": "template", "backend": "subprocess", "num_models": 5, "num_recycles": 20},
        },
        "runtime": {"num_devices": resources["gpus"]},
    }
    doc, files = document("genie3", "experiment", experiment, settings, directory)
    native = doc["contents"]
    mode = native["evaluation"]["folding"]["mode"]
    if mode not in ("template", "singleseq"):
        raise ValueError("Genie3 onboarding supports offline template or singleseq folding only")
    if native["paths"]["dataset"] == str(dataset):
        require_value(native["generation"]["dataset"]["selections"], target.name, "experiment.generation.dataset.selections")
        if native["generation"]["dataset"]["cond_strategy"] != "hotspot":
            raise ValueError("Genie3 generated problems condition on the user hotspots only; extended conditioning requires an explicitly supplied prepared paths.dataset with real extended-interface residues")
        files.update(_problem(target, directory, binder_length))
        warnings = ("Genie3 materializes the selected PDB chain as chain B, with target FASTA and a query-only unused alignment. Conditioning uses only your hotspots; offline AF2 template evaluation uses the existing 5-model/20-recycle recipe.",)
    else:
        selection = native["generation"]["dataset"]["selections"]
        if not isinstance(selection, str) or not selection or any(char in selection for char in ("/", "\\", ",")) or selection in (".", ".."):
            raise ValueError("Genie3 prepared dataset selection must name exactly one problem")
        problem = _load_problem(Path(native["paths"]["dataset"]) / "problems" / f"{selection}.json")
        for key in ("binder_min_length", "binder_max_length"):
            require_value(problem[key], binder_length, f"Genie3 problem.{key}")
        warnings = ("Genie3 uses the explicitly supplied prepared dataset; preflight must verify its target and hotspot correspondence.",)
    config = base_config("genie3", target, {"jobs": 1, "backbones_per_job": 1, "seed_base": 0}, resources)
    config["experiment"] = doc
    return config, files, warnings
