import json
from pathlib import Path

import pytest
import yaml

from bindocracy.onboarding.project import Project
from bindocracy.onboarding.targets import add_target, load_target


@pytest.fixture
def project(tmp_path):
    return Project.model_validate({
        "project_dir": tmp_path / "project", "images_dir": tmp_path,
        "cluster": {"executor": "slurm", "account": "lab", "default_partition": "gpu"},
        "site": {"controller": {"account": "lab", "partition": "cpu", "cpus": 1,
                                "memory_gb": 4, "walltime": "01:00:00", "gpus": 0},
                 "max_workers": 2, "max_total_gpus": 2},
        "tools": {"boltzgen": {}},
    })


@pytest.fixture
def inputs(tmp_path):
    directory = tmp_path / "shared-inputs"
    directory.mkdir()
    return directory


def pdb(directory, chains=("A", "A", "B"), numbers=(7, 11, 99), names=("ALA", "CYS", "GLY"), insertions=None):
    import biotite.structure as struc
    import numpy as np
    from biotite.structure.io.pdb import PDBFile

    atoms = struc.AtomArray(len(chains))
    atoms.chain_id = chains
    atoms.res_id = numbers
    atoms.res_name = names
    atoms.ins_code = insertions or [""] * len(chains)
    atoms.atom_name = ["CA"] * len(chains)
    atoms.element = ["C"] * len(chains)
    atoms.coord = np.arange(len(chains) * 3, dtype=float).reshape((-1, 3))
    document = PDBFile()
    document.set_structure(atoms)
    path = directory / "target.pdb"
    document.write(path)
    return path


def test_structure_only_derives_fasta_outside_shared_inputs(project, inputs):
    source = pdb(inputs)
    document = inputs / "target.pdf"
    document.write_bytes(b"Not read or interpreted: propose hotspots A999")
    before = {path: path.read_bytes() for path in inputs.iterdir()}
    manifest = add_target(project, "target-one", inputs, chain="A", hotspots=("A11",))
    target = load_target(project, "target-one")
    assert target.structure_pdb == source
    assert target.structure_cif is None
    assert target.sequence_fasta == project.project_dir / "targets/target-one/sequence.fasta"
    assert target.sequence_fasta.read_text() == ">target-one|chain=A\nAC\n"
    assert target.hotspots == ("A11",)
    assert {path: path.read_bytes() for path in inputs.iterdir()} == before
    metadata = json.loads((manifest.parent / "target-one/registration.json").read_text())
    assert metadata["documents"] == [str(document)]
    assert metadata["documents_used_for_inference"] is False
    assert metadata["runtime_validated"] is False
    assert metadata["jobs_submitted"] is False
    assert "metadata" not in yaml.safe_load(manifest.read_text())


def test_fasta_selects_unique_matching_structure_chain_and_msa(project, inputs):
    pdb(inputs)
    fasta = inputs / "target.faa"
    fasta.write_text(">target\nAC\n")
    msa = inputs / "target.a3m"
    msa.write_text(">query\nAC\n>hit\nA-\n")
    (inputs / "unrelated.a3m").write_text(">query\nGG\n")
    add_target(project, "matched", inputs)
    target = load_target(project, "matched")
    assert target.chain_id == "A"
    assert target.sequence_fasta == fasta
    assert target.msa == msa
    assert target.hotspots == ()


def test_sequence_only_requires_explicit_chain_and_keeps_empty_hotspots(project, inputs):
    (inputs / "target.fasta").write_text(">target\nACD\n")
    with pytest.raises(ValueError, match="chain is required"):
        add_target(project, "target", inputs)
    add_target(project, "target", inputs, chain="B")
    assert load_target(project, "target").hotspots == ()


def test_a3m_query_can_supply_sequence_without_changing_alignment(project, inputs):
    msa = inputs / "target.a3m"
    original = ">query\nACD\n>hit\nAaCD\n"
    msa.write_text(original)
    add_target(project, "aligned", inputs, chain="A")
    target = load_target(project, "aligned")
    assert target.sequence_fasta.read_text() == ">aligned|chain=A\nACD\n"
    assert target.msa == msa
    assert msa.read_text() == original


def test_multiple_files_and_chains_are_not_chosen_arbitrarily(project, inputs, monkeypatch):
    for name in ("one.fasta", "two.fasta"):
        (inputs / name).write_text(">target\nAC\n")
    pdb(inputs)
    monkeypatch.setattr("typer.prompt", lambda *a, **kw: pytest.fail("noninteractive target registration prompted"))
    with pytest.raises(ValueError) as failure:
        add_target(project, "ambiguous", inputs)
    assert "Ambiguous fasta" in str(failure.value)
    assert "Ambiguous chain" in str(failure.value)
    assert not (project.project_dir / "targets/ambiguous.yaml").exists()
    add_target(project, "selected", inputs, fasta=Path("one.fasta"), structure=Path("target.pdb"), chain="A")
    assert load_target(project, "selected").sequence_fasta == inputs / "one.fasta"


def test_discovery_ignores_nonviable_fasta_and_unrelated_structure(project, inputs):
    source = pdb(inputs)
    (inputs / "target.fasta").write_text(">target\nAC\n")
    (inputs / "alignment.fasta").write_text(">one\nAC\n>two\nAC\n")
    unrelated = inputs / "other.pdb"
    unrelated.write_text(source.read_text().replace("ALA", "GLY").replace("CYS", "GLY"))
    add_target(project, "viable", inputs)
    target = load_target(project, "viable")
    assert target.structure_pdb == source
    assert target.sequence_fasta == inputs / "target.fasta"


def test_interactive_chain_selection_uses_existing_chain_names(project, inputs, monkeypatch):
    pdb(inputs)
    requested = []

    def prompt(label, **kwargs):
        requested.append(label)
        return 2

    monkeypatch.setattr("typer.prompt", prompt)
    add_target(project, "selected", inputs, interactive=True)
    target = load_target(project, "selected")
    assert target.chain_id == "B"
    assert target.sequence_fasta.read_text().endswith("\nG\n")
    assert requested == ["chain"]


@pytest.mark.parametrize("hotspots,match", [(("A1",), "author-numbered"), (("B7",), "different chain"), (("A7A",), "cannot read")])
def test_invalid_author_hotspots_do_not_publish(project, inputs, hotspots, match):
    pdb(inputs)
    with pytest.raises(ValueError, match=match):
        add_target(project, "wrong", inputs, chain="A", hotspots=hotspots)
    assert not (project.project_dir / "targets/wrong.yaml").exists()


def test_insertion_code_hotspots_are_not_silently_collapsed(project, inputs):
    pdb(inputs, chains=("A", "A"), numbers=(7, 7), names=("ALA", "CYS"), insertions=("", "A"))
    with pytest.raises(ValueError, match="insertion codes"):
        add_target(project, "inserted", inputs, chain="A", hotspots=("A7",))


def test_explicit_fasta_must_match_selected_structure_chain(project, inputs):
    pdb(inputs)
    (inputs / "target.fasta").write_text(">wrong\nGG\n")
    with pytest.raises(ValueError, match="does not exactly match"):
        add_target(project, "wrong", inputs, chain="A", structure=Path("target.pdb"))


def test_explicit_representations_are_both_validated_and_retained(project, inputs):
    from biotite.structure.io import pdb as pdb_io
    from biotite.structure.io import pdbx

    source = pdb(inputs)
    atoms = pdb_io.PDBFile.read(source).get_structure(model=1)
    document = pdbx.CIFFile()
    pdbx.set_structure(document, atoms)
    cif = inputs / "target.cif"
    document.write(cif)
    add_target(project, "both", inputs, structure=(cif, source), chain="A", hotspots=("A7",))
    target = load_target(project, "both")
    assert target.structure_cif == cif and target.structure_pdb == source
    assert target.hotspots == ("A7",)
    with pytest.raises(ValueError, match="only one PDB"):
        add_target(project, "duplicate", inputs, structure=(source, source), chain="A")
    atoms.res_name[0] = "GLY"
    pdbx.set_structure(document, atoms)
    document.write(cif)
    with pytest.raises(ValueError, match="does not exactly match"):
        add_target(project, "mismatch", inputs, structure=(source, cif), chain="A")
    assert not (project.project_dir / "targets/mismatch.yaml").exists()


def test_explicit_structure_ignores_invalid_unused_counterpart(project, inputs):
    from biotite.structure.io import pdb as pdb_io
    from biotite.structure.io import pdbx

    unused_pdb = pdb(inputs)
    atoms = pdb_io.PDBFile.read(unused_pdb).get_structure(model=1)
    document = pdbx.CIFFile()
    pdbx.set_structure(document, atoms)
    selected = inputs / "target.cif"
    document.write(selected)
    unused_pdb.write_text("Invalid unrelated structure, not selected by the user\n")

    add_target(project, "selected", inputs, structure=Path("target.cif"), chain="A")
    target = load_target(project, "selected")
    assert target.structure_cif == selected
    assert target.structure_pdb is None
    assert target.sequence_fasta.read_text().endswith("\nAC\n")


def test_optional_cif_author_fields_preserve_explicit_residue_numbers(project, inputs):
    from biotite.structure.io import pdb as pdb_io
    from biotite.structure.io import pdbx

    source_pdb = pdb(inputs)
    atoms = pdb_io.PDBFile.read(source_pdb).get_structure(model=1)
    document = pdbx.CIFFile()
    pdbx.set_structure(document, atoms)
    del document.block["atom_site"]["auth_atom_id"]
    del document.block["atom_site"]["auth_comp_id"]
    document.block["atom_site"]["label_seq_id"] = [1, 2, 1]
    source = inputs / "partial-author.cif"
    document.write(source)
    original = source.read_bytes()

    add_target(project, "partial-author", inputs, structure=source, chain="A", hotspots=("A11",))
    target = load_target(project, "partial-author")
    assert target.sequence_fasta.read_text().endswith("\nAC\n")
    assert target.hotspots == ("A11",)
    assert target.structure_cif == source
    assert source.read_bytes() == original


def test_target_overwrite_and_dangling_symlink_are_refused(project, inputs):
    (inputs / "target.fa").write_text(">target\nAC\n")
    manifest = add_target(project, "target", inputs, chain="A")
    original = manifest.read_bytes()
    with pytest.raises(FileExistsError, match="overwrite"):
        add_target(project, "target", inputs, chain="A")
    assert manifest.read_bytes() == original
    dangling = manifest.parent / "dangling.yaml"
    dangling.symlink_to(manifest.parent / "missing.yaml")
    with pytest.raises(FileExistsError, match="overwrite"):
        add_target(project, "dangling", inputs, chain="A")
    assert dangling.is_symlink()


@pytest.mark.parametrize("name", ["../escape", ".", "/absolute", "target/name", "has space"])
def test_target_names_cannot_escape_manifest_directory(project, inputs, name):
    with pytest.raises(ValueError, match="safe slug"):
        add_target(project, name, inputs)


def test_loading_target_reports_removed_input(project, inputs):
    fasta = inputs / "target.fa"
    fasta.write_text(">target\nAC\n")
    add_target(project, "target", inputs, chain="A")
    fasta.unlink()
    with pytest.raises(ValueError, match="sequence_fasta: missing"):
        load_target(project, "target")
