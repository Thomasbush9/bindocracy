"""RFD4-Proteina's config, its preflight, and the command one task runs.

Most of these guard something that fails *quietly* rather than loudly: a default that deletes the
structures collection is about to read, a seed taken from the clock, a spec naming another
protein, and above all an epitope written in the wrong numbering. RFD4 reads residue ids as
`label_seq_id`, while a campaign writes `target.hotspots` in author numbering; where the two
differ, the run conditions on different residues and its output looks entirely normal.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from conftest import rfd4_spec, write_rfd4_configs, write_rfd4_target_cif
from pydantic import ValidationError

from bindocracy.config.preflight import ConfigPreflightError
from bindocracy.tools import launch_spec, load_configs, plan, resources
from bindocracy.tools.rfd4_proteina.config import RFD4ProteinaConfig


def argument(argv: tuple[str, ...], key: str) -> str:
    """The value of one Hydra `key=value` override."""
    matches = [item for item in argv if item.startswith(f"{key}=")]
    assert matches, f"{key}= not in {argv}"
    return matches[0].split("=", 1)[1]


def string_argument(argv: tuple[str, ...], key: str) -> str:
    """Decode a string override without depending on the optional model runtime."""
    value = yaml.safe_load(argument(argv, key))
    assert isinstance(value, str)
    return value


# --- configuration ---------------------------------------------------------

def test_a_rfd4_config_loads_and_keeps_its_spec(rfd4_configs) -> None:
    loaded = load_configs(*rfd4_configs)

    assert isinstance(loaded.model, RFD4ProteinaConfig)
    assert loaded.tool == "rfd4_proteina"
    # Folded in, so the stored config says what the run asked for rather than where the question
    # was written down.
    assert loaded.model.spec.contents == loaded.preflight.spec
    assert loaded.model.spec.contents["y84"]["contig"] == "A1-6, /0, BINDER:5"

def test_a_recovered_config_carrying_its_spec_still_validates(rfd4_configs) -> None:
    loaded = load_configs(*rfd4_configs)
    stored = loaded.model.model_dump(mode="json")

    assert RFD4ProteinaConfig.model_validate(stored).spec.contents is not None

def test_the_seed_has_no_default(tmp_path: Path) -> None:
    """Leaving it out must fail: RFD4's own default seeds from time.time()."""
    general, model = write_rfd4_configs(tmp_path)
    document = yaml.safe_load(model.read_text())
    del document["sampling"]["seed_base"]
    model.write_text(yaml.safe_dump(document))

    with pytest.raises(ValidationError, match="seed_base"):
        load_configs(general, model)

@pytest.mark.parametrize("lengths", [[100], [0], [-16], []])
def test_compile_buckets_that_cannot_pad_a_batch_are_refused(
    tmp_path: Path, lengths: list[int]
) -> None:
    """RFD4 pads to multiples of 16; anything else is an unusable bucket."""
    general, model = write_rfd4_configs(tmp_path, runtime={"compile_lengths": lengths})

    with pytest.raises(ValidationError, match="compile_lengths"):
        load_configs(general, model)

def test_compilation_can_be_turned_off_entirely(tmp_path: Path) -> None:
    """Which is the right answer for a smoke run, where warm-up dominates."""
    general, model = write_rfd4_configs(tmp_path, runtime={"compile_lengths": None})

    assert load_configs(general, model).model.runtime.compile_lengths is None


@pytest.mark.parametrize("gpus", [0, 2])
def test_each_task_requires_exactly_one_gpu(tmp_path: Path, gpus: int) -> None:
    general, model = write_rfd4_configs(tmp_path, resources={"gpus": gpus})

    with pytest.raises((ValidationError, ConfigPreflightError), match="GPU|gpu"):
        load_configs(general, model)


# --- preflight: the target and the spec ------------------------------------

def test_a_spec_for_another_structure_is_refused(tmp_path: Path) -> None:
    """The silent-wrong-answer case: everything else about the run is fine."""
    elsewhere = tmp_path / "other.cif"
    elsewhere.write_text("data_other\n#\n")
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(elsewhere, hotspots=[3])
    )

    with pytest.raises(ConfigPreflightError, match="campaign target"):
        load_configs(general, model)

@pytest.mark.parametrize("example", ["../escape", "/absolute"])
def test_an_example_name_cannot_escape_the_task_directory(tmp_path: Path, example: str) -> None:
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, hotspots=[3], example=example)
    )

    with pytest.raises(ConfigPreflightError, match="example"):
        load_configs(general, model)


@pytest.mark.parametrize("folder", ["bind,separator", "bind:separator"])
def test_input_paths_that_cannot_be_bound_are_refused(tmp_path: Path, folder: str) -> None:
    root = tmp_path / folder
    root.mkdir()
    general, model = write_rfd4_configs(root)

    with pytest.raises(ConfigPreflightError, match="bind"):
        load_configs(general, model)


def test_a_relative_input_path_is_refused(tmp_path: Path) -> None:
    """RFD4 resolves it against the spec's directory, which is provenance/ once archived."""
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(Path("target.cif"), hotspots=[3])
    )

    with pytest.raises(ConfigPreflightError, match="relative `input`"):
        load_configs(general, model)

def test_a_campaign_without_geometry_is_refused(tmp_path: Path) -> None:
    general, model = write_rfd4_configs(tmp_path)
    document = yaml.safe_load(general.read_text())
    del document["target"]["structure_cif"]
    general.write_text(yaml.safe_dump(document))

    with pytest.raises(ConfigPreflightError, match="target.structure_cif"):
        load_configs(general, model)

def test_two_examples_in_one_spec_are_refused(tmp_path: Path) -> None:
    """num_replicates is per example, so a second one doubles what the plan says."""
    cif = write_rfd4_target_cif(tmp_path)
    spec = {**rfd4_spec(cif, hotspots=[3]), "second": rfd4_spec(cif, hotspots=[3])["y84"]}
    general, model = write_rfd4_configs(tmp_path, spec=spec)

    with pytest.raises(ConfigPreflightError, match="exactly one is supported"):
        load_configs(general, model)

def test_an_unrecognized_spec_field_is_refused(tmp_path: Path) -> None:
    """RFD4 rejects it too -- this refuses before the queue wait rather than after."""
    cif = write_rfd4_target_cif(tmp_path)
    spec = rfd4_spec(cif, hotspots=[3])
    spec["y84"]["out_dir"] = "/somewhere"
    general, model = write_rfd4_configs(tmp_path, spec=spec)

    with pytest.raises(ConfigPreflightError, match="unrecognized field"):
        load_configs(general, model)


# --- preflight: the contig -------------------------------------------------

def test_a_contig_with_no_preserved_segment_is_refused(tmp_path: Path) -> None:
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, contig="BINDER:5", hotspots=[3])
    )

    with pytest.raises(ConfigPreflightError, match="no preserved segment"):
        load_configs(general, model)

def test_a_contig_that_builds_nothing_is_refused(tmp_path: Path) -> None:
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, contig="A1-6", hotspots=[3])
    )

    with pytest.raises(ConfigPreflightError, match="builds nothing"):
        load_configs(general, model)

def test_a_contig_that_trims_the_target_is_refused(tmp_path: Path) -> None:
    """A binder designed against a fragment is not a binder against this target."""
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, contig="A1-99, /0, BINDER:5", hotspots=[3])
    )

    with pytest.raises(ConfigPreflightError, match="1..6"):
        load_configs(general, model)

def test_a_contig_preserving_another_chain_is_refused(tmp_path: Path) -> None:
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, contig="B1-6, /0, BINDER:5", hotspots=[3])
    )

    with pytest.raises(ConfigPreflightError, match="target chain"):
        load_configs(general, model)

@pytest.mark.parametrize(("contig", "expected"), [
    ("A1-6, /0, BINDER:5", (5, 5)),
    ("A1-6, /0, E1:2-20", (2, 20)),
    ("A1-6, /0, 50-120", (50, 120)),
    ("A1-6, /0, 10R", (10, 10)),
])
def test_the_binder_length_is_read_out_of_the_contig(
    tmp_path: Path, contig: str, expected: tuple[int, int]
) -> None:
    """No harness field carries it, so the run record would not know it otherwise."""
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, contig=contig, hotspots=[3])
    )
    loaded = load_configs(general, model)

    assert (
        loaded.preflight.binder_min_length,
        loaded.preflight.binder_max_length,
    ) == expected
    assert plan(loaded, tmp_path / "run").workflow["binder_max_length"] == expected[1]


# --- preflight: the epitope ------------------------------------------------

def test_a_spec_with_no_epitope_is_refused_when_the_campaign_has_one(
    tmp_path: Path,
) -> None:
    """Anything a spec does not mention is not provided: no C_HOT is the whole surface."""
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(tmp_path, spec=rfd4_spec(cif))

    with pytest.raises(ConfigPreflightError, match="sets no C_HOT"):
        load_configs(general, model)

def test_an_epitope_the_campaign_did_not_ask_for_is_refused(tmp_path: Path) -> None:
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, hotspots=[5]), hotspots=["A3"]
    )

    with pytest.raises(ConfigPreflightError, match="conditions on label residues"):
        load_configs(general, model)

def test_an_epitope_in_author_numbering_is_refused_where_it_differs(
    tmp_path: Path,
) -> None:
    """The headline failure. The spec copies the campaign's number, which RFD4 reads as
    label_seq_id, so it conditions on a different residue and still runs normally."""
    cif = write_rfd4_target_cif(tmp_path, auth_offset=100)
    general, model = write_rfd4_configs(
        tmp_path,
        spec=rfd4_spec(cif, hotspots=[103]),
        hotspots=["A103"],
        auth_offset=100,
    )

    with pytest.raises(ConfigPreflightError, match="label_seq_id, not auth_seq_id"):
        load_configs(general, model)

def test_an_epitope_mapped_onto_label_numbering_is_accepted(tmp_path: Path) -> None:
    """Author residue 103 is label residue 3 here, and that is what the spec must say."""
    cif = write_rfd4_target_cif(tmp_path, auth_offset=100)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, hotspots=[3]), hotspots=["A103"], auth_offset=100
    )
    loaded = load_configs(general, model)

    assert loaded.preflight.hotspot_label_ids == (3,)
    # Both numberings reach the run record: what was asked for, and what ran.
    workflow = plan(loaded, tmp_path / "run").workflow
    assert workflow["hotspots"] == ["A103"]
    assert workflow["hotspot_label_ids"] == [3]

def test_a_hotspot_that_is_not_a_residue_of_the_target_is_refused(tmp_path: Path) -> None:
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, hotspots=[99]), hotspots=["A99"]
    )

    with pytest.raises(ConfigPreflightError, match="cannot be mapped"):
        load_configs(general, model)

def test_an_epitope_on_another_chain_is_refused(tmp_path: Path) -> None:
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, hotspots=[3]), hotspots=["B3"]
    )

    with pytest.raises(ConfigPreflightError, match="another chain"):
        load_configs(general, model)

def test_a_wildcard_epitope_is_refused(tmp_path: Path) -> None:
    """Conditioning on every residue of the chain is conditioning on none of them."""
    cif = write_rfd4_target_cif(tmp_path)
    conditions = {"C_HOT": {True: [{"select": "sel('A/*/*')"}]}}
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, conditions=conditions)
    )

    with pytest.raises(ConfigPreflightError, match="every residue"):
        load_configs(general, model)

def test_a_boolean_query_epitope_is_refused_rather_than_trusted(tmp_path: Path) -> None:
    """A legal selector this cannot evaluate. The point of the check is that the epitope
    is the campaign's, so guessing would be worse than refusing."""
    cif = write_rfd4_target_cif(tmp_path)
    conditions = {"C_HOT": {True: [{"select": "res_name == 'BINDER'"}]}}
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, conditions=conditions)
    )

    with pytest.raises(ConfigPreflightError, match="not a `sel"):
        load_configs(general, model)

def test_a_multi_residue_epitope_round_trips(tmp_path: Path) -> None:
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path,
        spec=rfd4_spec(cif, hotspots=[2, 4, 6]),
        hotspots=["A2", "A4", "A6"],
    )

    assert load_configs(general, model).preflight.hotspot_label_ids == (2, 4, 6)

def test_an_atom_level_epitope_selector_is_read_as_its_residue(tmp_path: Path) -> None:
    """The documented binder recipe uses atom-level hotspots; the residue is what compares."""
    cif = write_rfd4_target_cif(tmp_path)
    conditions = {"C_HOT": {True: [{"select": "sel('A/*/3/[CG,OH]')"}]}}
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, conditions=conditions)
    )

    assert load_configs(general, model).preflight.hotspot_label_ids == (3,)

def test_a_campaign_with_no_epitope_refuses_a_spec_that_has_one(tmp_path: Path) -> None:
    """Designing against a patch is not comparable with designing against the surface."""
    cif = write_rfd4_target_cif(tmp_path)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(cif, hotspots=[3]), hotspots=[]
    )

    with pytest.raises(ConfigPreflightError, match="whole surface"):
        load_configs(general, model)


# --- preflight: the checkpoint bundle --------------------------------------

def test_a_checkpoint_repo_id_is_refused(tmp_path: Path) -> None:
    """It would be downloaded, which HF_HUB_OFFLINE=1 then fails on inside the container."""
    general, model = write_rfd4_configs(
        tmp_path, runtime={"checkpoint_dir": "nvidia/RFD4-Proteina"}
    )

    with pytest.raises(ConfigPreflightError):
        load_configs(general, model)

@pytest.mark.parametrize("missing", ["config.json", "model.safetensors"])
def test_a_half_staged_checkpoint_bundle_is_refused(tmp_path: Path, missing: str) -> None:
    general, model = write_rfd4_configs(tmp_path)
    (tmp_path / "weights" / missing).unlink()

    with pytest.raises(ConfigPreflightError, match=missing):
        load_configs(general, model)


@pytest.mark.parametrize("filename", ["config.json", "model.safetensors"])
def test_checkpoint_files_cannot_escape_the_bound_bundle(tmp_path: Path, filename: str) -> None:
    general, model = write_rfd4_configs(tmp_path)
    staged = tmp_path / "weights" / filename
    outside = tmp_path / filename
    staged.rename(outside)
    staged.symlink_to(outside)

    with pytest.raises(ConfigPreflightError, match="checkpoint|bundle|symlink"):
        load_configs(general, model)


# --- the command one task runs ---------------------------------------------

@pytest.mark.parametrize("folder", ["plain", "inputs with spaces = [literal]", "long-project-" * 12])
def test_one_task_is_one_generate_call(tmp_path: Path, folder: str) -> None:
    root = tmp_path / folder
    root.mkdir()
    loaded = load_configs(*write_rfd4_configs(root))
    manifest = plan(loaded, root / "run", name="rfd4")
    spec = launch_spec(manifest, 0)

    assert spec.argv[:2] == ("singularity", "exec")
    image_index = spec.argv.index(str(loaded.model.runtime.container))
    assert {"--cleanenv", "--nv"} <= set(spec.argv[2:image_index])
    assert spec.argv[image_index + 1] == "rfd4-generate"
    binds = {
        mount
        for index, value in enumerate(spec.argv[:image_index])
        if value == "--bind"
        for mount in spec.argv[index + 1].split(",")
    }
    target = loaded.general.target.structure_cif
    checkpoint = loaded.model.runtime.checkpoint_dir
    scratch = spec.env["TMPDIR"]
    container_tmp = spec.env["SINGULARITYENV_TMPDIR"]
    # Leave room for multiprocessing's pymp-*/listener-* socket names.
    assert len(container_tmp.encode()) + 32 < 100
    assert {
        f"{manifest.directory}:{manifest.directory}:rw",
        f"{checkpoint}:{checkpoint}:ro",
        f"{target}:{target}:ro",
        f"{scratch}:{container_tmp}:rw",
    } <= binds
    assert argument(spec.argv, "num_replicates") == "4"
    assert argument(spec.argv, "batch_size") == "2"
    assert string_argument(spec.argv, "recycle_strategy") == "high/front_loaded"
    assert argument(spec.argv, "compile_lengths") == "[16]"
    # Preserve paths as one Hydra string, not a sweep, expression, or separate argv items.
    expected_paths = {
        "inputs": manifest.directory / manifest.provenance["spec"].path,
        "out_dir": manifest.directory / manifest.tasks[0].directory,
        "hydra.run.dir": manifest.directory / manifest.tasks[0].directory / "hydra",
        "hf_ckpt_path": checkpoint,
    }
    for key, expected in expected_paths.items():
        assert string_argument(spec.argv, key) == str(expected)
        if folder != "plain":
            raw = argument(spec.argv, key)
            assert raw[0] in {"'", '"'} and raw[-1] == raw[0]

def test_the_defaults_that_fail_quietly_are_all_overridden(rfd4_configs, tmp_path: Path) -> None:
    """Each of these is RFD4's own default, and each one fails without saying so."""
    loaded = load_configs(*rfd4_configs)
    manifest = plan(loaded, tmp_path / "run", name="rfd4")
    argv = launch_spec(manifest, 0).argv

    # Default true, and it deletes the structures collection is about to read.
    assert argument(argv, "delete_failing_pre_oracle") == "false"
    # Not composed at all: the metrics tree needs an oracle environment this image lacks, and a
    # filter whose metric never ran fails every design.
    assert "~metrics" in argv
    # Default writes `./hydra_outputs` beside whatever the working directory happens to be.
    assert string_argument(argv, "hydra.run.dir").endswith("/hydra")
    assert argument(argv, "prevalidate_inputs") == "true"
    assert argument(argv, "compress_outputs") == "false"
    assert argument(argv, "save_chain_of_interest") == "true"

def test_each_task_gets_its_own_seed(tmp_path: Path) -> None:
    """Without this RFD4 seeds from the clock and two tasks differ only by start time."""
    general, model = write_rfd4_configs(tmp_path, sampling={"jobs": 3, "seed_base": 100})
    manifest = plan(load_configs(general, model), tmp_path / "run", name="rfd4")

    seeds = [argument(launch_spec(manifest, task).argv, "seed") for task in range(3)]
    assert seeds == ["100", "101", "102"]

def test_job_id_is_never_passed(tmp_path: Path) -> None:
    """RFD4 uses `seed + job_id`, so passing one makes the recorded seed not the seed that ran."""
    general, model = write_rfd4_configs(tmp_path)
    manifest = plan(load_configs(general, model), tmp_path / "run", name="rfd4")

    assert not any(item.startswith("job_id=") for item in launch_spec(manifest, 0).argv)

def test_every_cache_this_image_writes_is_node_local(rfd4_configs, tmp_path: Path) -> None:
    """Inductor and Triton compile at run time, and Triton's cleanup fails on Lustre."""
    loaded = load_configs(*rfd4_configs)
    manifest = plan(loaded, tmp_path / "run", name="rfd4")
    spec = launch_spec(manifest, 0)

    node_tmp = spec.env["TMPDIR"]
    assert node_tmp.startswith(str(tmp_path / "nodetmp"))
    container_tmp = spec.env["SINGULARITYENV_TMPDIR"]
    assert spec.env["SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR"].startswith(container_tmp + "/")
    assert spec.env["SINGULARITYENV_TRITON_CACHE_DIR"].startswith(container_tmp + "/")
    assert f"{node_tmp}:{container_tmp}:rw" in spec.argv
    assert Path(node_tmp) in spec.mkdirs

def test_the_run_is_offline(rfd4_configs, tmp_path: Path) -> None:
    """A half-staged bundle must fail, not quietly fetch something the config does not pin."""
    loaded = load_configs(*rfd4_configs)
    manifest = plan(loaded, tmp_path / "run", name="rfd4")
    env = launch_spec(manifest, 0).env

    assert env["SINGULARITYENV_HF_HUB_OFFLINE"] == "1"
    assert env["SINGULARITYENV_TRANSFORMERS_OFFLINE"] == "1"

def test_two_tasks_do_not_share_node_local_scratch(tmp_path: Path) -> None:
    general, model = write_rfd4_configs(tmp_path, sampling={"jobs": 2})
    manifest = plan(load_configs(general, model), tmp_path / "run", name="rfd4")

    first = launch_spec(manifest, 0).env["TMPDIR"]
    second = launch_spec(manifest, 1).env["TMPDIR"]
    assert first != second

def test_resources_resolve_before_a_manifest_exists(rfd4_configs) -> None:
    loaded = load_configs(*rfd4_configs)

    assert resources(loaded)["slurm_partition"] == "test-gpu"

def test_the_plan_is_one_job_per_task(rfd4_configs, tmp_path: Path) -> None:
    loaded = load_configs(*rfd4_configs)
    manifest = plan(loaded, tmp_path / "run", name="rfd4")

    assert len(manifest.tasks) == 1
    assert manifest.designs_per_task == 4
    # RFD4 filters nothing, so attempted and produced are the same question.
    assert manifest.tasks[0].n_requested == 4
    assert manifest.tasks[0].designs.endswith("inference_metrics/per_example_metrics.csv")


def test_launch_uses_frozen_spec_and_absolute_inputs_from_another_cwd(
    rfd4_configs, tmp_path: Path, monkeypatch
) -> None:
    loaded = load_configs(*rfd4_configs)
    manifest = plan(loaded, tmp_path / "run", name="rfd4")
    expected_spec = loaded.preflight.spec
    loaded.model.spec.template.write_text("no longer the planned specification\n")
    rfd4_configs[0].write_text("not a general config\n")
    rfd4_configs[1].write_text("tool: nonexistent\n")
    worker = tmp_path / "worker"
    worker.mkdir()
    monkeypatch.chdir(worker)

    spec = launch_spec(manifest, 0)
    archived = Path(string_argument(spec.argv, "inputs"))
    consumed = yaml.safe_load(archived.read_text())

    assert archived == manifest.directory / manifest.provenance["spec"].path
    assert consumed == expected_spec
    assert Path(consumed["y84"]["input"]) == loaded.general.target.structure_cif
    assert Path(consumed["y84"]["input"]).is_absolute()
    assert string_argument(spec.argv, "hf_ckpt_path") == str(loaded.model.runtime.checkpoint_dir)
    assert argument(spec.argv, "seed") == "100"


def test_repointing_the_spec_target_alias_cannot_substitute_geometry(tmp_path: Path) -> None:
    target = write_rfd4_target_cif(tmp_path)
    alias = tmp_path / "target-alias.cif"
    alias.symlink_to(target)
    general, model = write_rfd4_configs(
        tmp_path, spec=rfd4_spec(alias, hotspots=[3])
    )
    manifest = plan(load_configs(general, model), tmp_path / "run", name="rfd4")
    other = tmp_path / "other.cif"
    other.write_text("data_other\n#\n")
    alias.unlink()
    alias.symlink_to(other)

    spec = launch_spec(manifest, 0)
    frozen = yaml.safe_load(Path(string_argument(spec.argv, "inputs")).read_text())
    binds = {
        mount
        for index, value in enumerate(spec.argv)
        if value == "--bind"
        for mount in spec.argv[index + 1].split(",")
    }

    assert f"{target.resolve()}:{frozen['y84']['input']}:ro" in binds
    assert not any(mount.startswith(f"{other.resolve()}:") for mount in binds)
