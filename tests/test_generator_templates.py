"""Native campaign specs remain executable inputs, not placeholder examples."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml
from conftest import (
    RFD4_TARGET_RESIDUES,
    freebindcraft_advanced,
    freebindcraft_filters,
    write_genie3_overlays,
    write_rfd4_target_cif,
)

from bindocracy.config.models import GeneralConfig, TargetConfig
from bindocracy.onboarding.templates import generator_tools, render_template, runtime_fields
from bindocracy.tools import plugin_for

TOOLS = (
    "mosaic", "boltzgen", "bindcraft2", "freebindcraft", "genie3", "pxdesign",
    "protein_hunter", "proteina_complexa", "rfd4_proteina",
)
RESOURCES = {"gpus": 1, "cpus": 8, "memory_gb": 64, "walltime": "01:00:00"}


def make_target(root: Path, *, offset: int = 0, hotspots: bool = True) -> TargetConfig:
    fasta = root / "target.fasta"
    fasta.write_text(">target\nACDEFG\n")
    msa = root / "target.a3m"
    msa.write_text(">target\nACDEFG\n>homolog\nAC-EFG\n")
    pdb = root / "target.pdb"
    lines = []
    for residue, name in enumerate(RFD4_TARGET_RESIDUES, start=1):
        for atom_index, atom in enumerate(("N", "CA", "C", "O")):
            serial = (residue - 1) * 4 + atom_index + 1
            lines.append(
                f"ATOM  {serial:5d} {atom:^4} {name} A{residue + offset:4d}    "
                f"{residue * 3.8 + atom_index * 0.5:8.3f}{0.:8.3f}{0.:8.3f}"
                f"  1.00  0.00          {atom[0]:>2}\n"
            )
    pdb.write_text("".join(lines) + "END\n")
    cif = write_rfd4_target_cif(root, auth_offset=offset)
    return TargetConfig(
        name="target", sequence_fasta=fasta, chain_id="A", msa=msa,
        structure_pdb=pdb, structure_cif=cif,
        hotspots=(f"A{offset + 2}", f"A{offset + 5}") if hotspots else (),
    )


def settings_for(tool: str, root: Path) -> dict:
    image = root / f"{tool}.sif"
    image.write_text("fixture image metadata only\n")
    driver = root / "driver.py"
    driver.write_text("raise SystemExit('not executed by authoring tests')\n")
    settings = {"runtime": {"container": str(image)}}
    if tool in {"mosaic", "genie3", "freebindcraft", "protein_hunter"}:
        settings["driver"] = {"script": str(driver)}
    if tool == "mosaic":
        weights = root / "weights"
        (weights / "boltz").mkdir(parents=True)
        wrapper = root / "mosaic-exec.sh"
        wrapper.write_text("#!/bin/sh\nexit 1\n")
        settings["runtime"].update(weights=str(weights), exec_wrapper=str(wrapper))
    if tool == "genie3":
        settings["runtime"].update({key: str(path) for key, path in write_genie3_overlays(root).items()})
    if tool == "rfd4_proteina":
        checkpoint = root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}")
        (checkpoint / "model.safetensors").write_bytes(b"fixture")
        settings["runtime"].update(checkpoint_dir=str(checkpoint), checkpoint_revision="fixture-revision")
    if tool == "freebindcraft":
        for key, contents in (("filters", freebindcraft_filters()), ("advanced", freebindcraft_advanced())):
            path = root / f"{key}.json"
            path.write_text(json.dumps(contents))
            settings[key] = {"template": str(path)}
    if tool == "protein_hunter":
        settings["msa"] = {"mode": "single"}
    return settings


def materialize(directory: Path, files: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for relative, contents in files.items():
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(contents, str):
            path.write_text(contents)
        elif path.suffix == ".json":
            path.write_text(json.dumps(contents))
        else:
            path.write_text(yaml.safe_dump(contents))


def preflight(tool: str, target: TargetConfig, config: dict):
    general = GeneralConfig.model_validate({
        "schema_version": 1, "campaign": {"name": "onboarding"},
        "target": target,
        "cluster": {"executor": "slurm", "account": "test", "default_partition": "gpu"},
    })
    plugin = plugin_for(tool)
    return plugin.preflight(general, plugin.config_type.model_validate(config))


@pytest.mark.parametrize("tool", TOOLS)
def test_generated_native_inputs_pass_real_preflight(tmp_path: Path, tool: str) -> None:
    target = make_target(tmp_path)
    settings = settings_for(tool, tmp_path)
    settings.setdefault("sampling", {})["jobs"] = 3
    settings["resources"] = {"memory_gb": 80}
    original = copy.deepcopy(settings)
    directory = tmp_path / "final campaign" / "inputs" / tool
    effective_resources = {**RESOURCES, "memory_gb": 96}
    config, files, _ = render_template(tool, target, settings, directory, effective_resources, 12)
    materialize(directory, files)
    checked = preflight(tool, target, config)
    assert checked.target_length == 6
    assert config["sampling"]["jobs"] == 3
    assert config["resources"]["memory_gb"] == 96
    assert settings == original
    for value in config.values():
        if isinstance(value, dict) and "template" in value:
            assert Path(value["template"]).is_relative_to(directory)
            assert Path(value["template"]).is_file()
    if tool == "genie3":
        problem = checked.problem
        assert problem["binder_min_length"] == problem["binder_max_length"] == 12
        assert problem["target_interface_residues"]["hotspot"] == ["B2", "B5"]
        assert all(line[21] == "B" for line in Path(problem["target_pdb_filepath"]).read_text().splitlines() if line.startswith("ATOM"))
    elif tool == "rfd4_proteina":
        assert checked.binder_min_length == checked.binder_max_length == 12
        assert checked.hotspot_label_ids == (2, 5)
    elif tool == "pxdesign":
        assert checked.binder_length == 12
        assert checked.hotspots == (2, 5)
        assert config["sampling"]["preset"] == "preview"


@pytest.mark.parametrize("tool", TOOLS)
def test_no_hotspots_never_invents_an_epitope(tmp_path: Path, tool: str) -> None:
    target = make_target(tmp_path, hotspots=False)
    settings = settings_for(tool, tmp_path)
    directory = tmp_path / "campaign"
    if tool == "genie3":
        with pytest.raises(ValueError, match="no hotspot-free binder mode"):
            render_template(tool, target, settings, directory, RESOURCES, 12)
        return
    config, files, _ = render_template(tool, target, settings, directory, RESOURCES, 12)
    materialize(directory, files)
    checked = preflight(tool, target, config)
    if tool == "rfd4_proteina":
        assert checked.hotspot_label_ids == ()
        assert "C_HOT" not in checked.spec["target"]["conditions"]
    elif tool == "boltzgen":
        assert "binding_types" not in checked.spec["entities"][1]["file"]
    elif tool == "pxdesign":
        assert "hotspots" not in checked.spec["target"]["chains"]["A"]
    elif tool in {"bindcraft2", "freebindcraft"}:
        assert checked.hotspot_string == ""
    elif tool == "protein_hunter":
        assert checked.contact_residues == ""
    elif tool == "mosaic":
        assert checked.epitope_idx == ()
    else:
        assert checked.hotspots == ()


def test_rfd4_maps_author_numbered_hotspots_and_preserves_geometry(tmp_path: Path) -> None:
    target = make_target(tmp_path, offset=100)
    settings = settings_for("rfd4_proteina", tmp_path)
    directory = tmp_path / "campaign"
    config, files, _ = render_template("rfd4_proteina", target, settings, directory, RESOURCES, 17)
    materialize(directory, files)
    checked = preflight("rfd4_proteina", target, config)
    assert checked.hotspot_label_ids == (2, 5)
    assert checked.contig == "A1-6, /0, BINDER:17"
    conditions = checked.spec["target"]["conditions"]
    assert conditions["C_HOT"][True] == [{"select": "sel('A/*/[2,5]')"}]
    assert conditions["C_CRDGRP"][1] == [{"select": "sel('A/*/*/[N,CA,C,O]')"}]
    assert conditions["C_SEQ"][True] == [{"select": "sel('A')"}]


@pytest.mark.parametrize("tool", ("boltzgen", "pxdesign", "genie3", "protein_hunter"))
def test_unsupported_native_numbering_is_explained(tmp_path: Path, tool: str) -> None:
    target = make_target(tmp_path, offset=100)
    settings = settings_for(tool, tmp_path)
    with pytest.raises(ValueError, match="explicitly remapped hotspots"):
        render_template(tool, target, settings, tmp_path / "campaign", RESOURCES, 12)


@pytest.mark.parametrize("tool", TOOLS)
def test_all_missing_runtime_requirements_are_reported(tmp_path: Path, tool: str) -> None:
    target = make_target(tmp_path)
    with pytest.raises(ValueError) as caught:
        render_template(tool, target, {}, tmp_path / "campaign", RESOURCES, 12)
    for field in runtime_fields(tool):
        if field.required:
            assert field.path in str(caught.value)


def test_native_scientific_overrides_are_retained_in_authored_copy(tmp_path: Path) -> None:
    target = make_target(tmp_path)
    settings = settings_for("bindcraft2", tmp_path)
    source = tmp_path / "user-settings.json"
    source.write_text(json.dumps({"min_hotspot_contact_final": 0.75}))
    settings["settings"] = {"template": str(source), "contents": {"max_off_epitope_contact_final": 0.4}}
    settings["sampling"] = {"designs_per_job": 10, "max_trajectories": 1}
    directory = tmp_path / "campaign"
    config, files, _ = render_template("bindcraft2", target, settings, directory, RESOURCES, 12)
    materialize(directory, files)
    checked = preflight("bindcraft2", target, config)
    native = json.loads(Path(config["settings"]["template"]).read_text())
    assert native == {"binder_lengths": [12], "min_hotspot_contact_final": 0.75, "max_off_epitope_contact_final": 0.4}
    assert checked.binder_lengths == (12,)
    assert config["sampling"]["max_trajectories"] == 1
    assert config["sampling"]["designs_per_job"] == 10
    assert json.loads(source.read_text()) == {"min_hotspot_contact_final": 0.75}


@pytest.mark.parametrize("tool", TOOLS)
def test_invalid_typed_overrides_do_not_disappear(tmp_path: Path, tool: str) -> None:
    target = make_target(tmp_path)
    settings = settings_for(tool, tmp_path)
    settings.setdefault("sampling", {})["jobs"] = "not-an-integer"
    with pytest.raises(ValueError, match="jobs"):
        render_template(tool, target, settings, tmp_path / "campaign", RESOURCES, 12)


def test_runtime_path_is_not_invented_or_downloaded(tmp_path: Path) -> None:
    target = make_target(tmp_path)
    missing = tmp_path / "does-not-exist.sif"
    with pytest.raises(ValueError, match="runtime.container is not an existing file"):
        render_template("boltzgen", target, {"runtime": {"container": str(missing)}}, tmp_path / "campaign", RESOURCES, 12)
    assert not missing.exists()
    assert not (tmp_path / "campaign").exists()


def test_conflicting_explicit_length_is_not_silently_discarded(tmp_path: Path) -> None:
    target = make_target(tmp_path)
    settings = settings_for("bindcraft2", tmp_path)
    settings["settings"] = {"contents": {"binder_lengths": [40]}}
    with pytest.raises(ValueError, match="explicit binder_length"):
        render_template("bindcraft2", target, settings, tmp_path / "campaign", RESOURCES, 12)


def test_genie_rejects_incomplete_geometry_before_writing_problemset(tmp_path: Path) -> None:
    target = make_target(tmp_path)
    assert target.structure_pdb is not None
    lines = target.structure_pdb.read_text().splitlines(keepends=True)
    target.structure_pdb.write_text(
        "".join(line for line in lines if line[12:16].strip() != "O")
    )
    settings = settings_for("genie3", tmp_path)
    with pytest.raises(ValueError, match="complete N/CA/C/O backbone"):
        render_template("genie3", target, settings, tmp_path / "campaign", RESOURCES, 12)


def test_unknown_model_settings_are_rejected(tmp_path: Path) -> None:
    target = make_target(tmp_path)
    settings = settings_for("boltzgen", tmp_path)
    settings["sampling"] = {"unknown_scientific_knob": 2}
    with pytest.raises(ValueError, match="unknown_scientific_knob"):
        render_template("boltzgen", target, settings, tmp_path / "campaign", RESOURCES, 12)


def test_freebindcraft_bundled_profiles_are_editable_launch_copies(tmp_path: Path) -> None:
    from bindocracy.paths import bundled_asset

    target = make_target(tmp_path)
    settings = settings_for("freebindcraft", tmp_path)
    del settings["filters"], settings["advanced"]
    directory = tmp_path / "campaign"
    config, files, _ = render_template(
        "freebindcraft", target, settings, directory, RESOURCES, 12,
    )
    materialize(directory, files)
    checked = preflight("freebindcraft", target, config)
    assert checked.target_length == 6
    for key in ("filters", "advanced"):
        bundled = bundled_asset(f"tools/freebindcraft/defaults/{key}.json")
        original = bundled.read_bytes()
        local = Path(config[key]["template"])
        assert local.is_relative_to(directory)
        assert json.loads(local.read_text()) == json.loads(original)
        local.write_text("{}")
        assert bundled.read_bytes() == original


def test_freebindcraft_explicit_profiles_do_not_inherit_bundled_thresholds(tmp_path: Path) -> None:
    target = make_target(tmp_path)
    settings = settings_for("freebindcraft", tmp_path)
    custom = {"Average_pLDDT": {"threshold": 0.95, "higher": True}}
    source = Path(settings["filters"]["template"])
    source.write_text(json.dumps(custom))
    config, files, _ = render_template(
        "freebindcraft", target, settings, tmp_path / "campaign", RESOURCES, 12,
    )
    assert config["filters"]["contents"] == custom
    assert files["freebindcraft/filters.json"] == custom
    assert json.loads(source.read_text()) == custom


def test_protein_hunter_launch_defaults_to_alignment_free_single(tmp_path: Path) -> None:
    target = make_target(tmp_path).model_copy(update={"msa": None})
    settings = settings_for("protein_hunter", tmp_path)
    del settings["msa"]
    config, _, _ = render_template(
        "protein_hunter", target, settings, tmp_path / "campaign", RESOURCES, 12,
    )
    assert config["msa"]["mode"] == "single"
    assert preflight("protein_hunter", target, config).msa is None


def test_protein_hunter_explicit_mmseqs_retains_alignment_requirement(tmp_path: Path) -> None:
    from bindocracy.config.preflight import ConfigPreflightError

    target = make_target(tmp_path)
    settings = settings_for("protein_hunter", tmp_path)
    settings["msa"] = {"mode": "mmseqs"}
    config, _, _ = render_template(
        "protein_hunter", target, settings, tmp_path / "campaign", RESOURCES, 12,
    )
    assert config["msa"]["mode"] == "mmseqs"
    assert preflight("protein_hunter", target, config).msa == target.msa
    with pytest.raises(ConfigPreflightError, match="no `msa`"):
        preflight("protein_hunter", target.model_copy(update={"msa": None}), config)


def test_evaluators_are_not_offered_as_binder_generators() -> None:
    assert set(TOOLS) <= set(generator_tools())
    assert not set(generator_tools()) & {"af3", "chai1", "of3_upstream", "scorer", "function", "optimize"}
