"""Consumer contracts for discovery, error handling and exact scope previews."""

import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.store import CampaignStore, create_database
from bindocracy.store.records import CollectedRun, DesignRecord, MetricRecord, RunRecord
from bindocracy.tools import load_configs


@pytest.fixture
def database(configs, tmp_path):
    record = load_configs(*configs).to_record()
    path = create_database(tmp_path / "protocol.duckdb")
    generator = RunRecord(
        run_id="gen",
        name="generation",
        tool="mosaic",
        kind="generate",
        model_config_id=record.model_config_id,
        status="succeeded",
        n_requested=3,
        n_produced=3,
    )
    designs = tuple(
        DesignRecord(
            design_id=identifier,
            run_id="gen",
            native_id=identifier,
            candidate_type="sequence",
            sequence=sequence,
        )
        for identifier, sequence in [("a", "ACDEFG"), ("b", "ACDEFG"), ("c", "GGGGGG")]
    )
    with CampaignStore(path) as store:
        store.ingest(CollectedRun(run=generator, designs=designs), configs=[record])
        for run_id in ("first", "second"):
            run = RunRecord(
                run_id=run_id,
                name="evaluation",
                tool="scorer",
                kind="evaluate",
                model_config_id=record.model_config_id,
                status="partial",
            )
            metrics = (
                MetricRecord(
                    metric_id=f"{run_id}-0",
                    run_id=run_id,
                    design_id="a",
                    name="scorer_iptm",
                    value=0.8,
                    direction="max",
                    replicate=0,
                ),
                MetricRecord(
                    metric_id=f"{run_id}-1",
                    run_id=run_id,
                    design_id="a",
                    name="scorer_iptm",
                    value=None,
                    status="failed",
                    direction="max",
                    replicate=1,
                ),
            )
            store.ingest(CollectedRun(run=run, metrics=metrics))
    return path


def invoke(*args):
    return CliRunner().invoke(app, ["--json", *map(str, args)])


def result_of(result):
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    envelope = json.loads(result.stdout)
    assert envelope["schema_version"] == 1 and envelope["ok"] is True
    return envelope["result"]


def test_discovery_schema_can_validate_and_reject_real_configuration(configs):
    names = result_of(invoke("tools", "catalog"))["registered_plugins"]
    assert "mosaic" in names
    schema = result_of(invoke("config", "schema", "--tool", "mosaic"))
    validator = Draft202012Validator(schema)
    authored = yaml.safe_load(configs[1].read_text())
    validator.validate(authored)
    assert list(validator.iter_errors({**authored, "misspelled_option": 1}))
    described = result_of(invoke("tools", "describe", "mosaic"))
    assert described["availability"] == "registered"
    assert described["launchability"] == "requires_preflight"


def test_rfd4_discovery_exposes_a_registered_configuration():
    names = result_of(invoke("tools", "catalog"))["registered_plugins"]
    assert "rfd4_proteina" in names
    described = result_of(invoke("tools", "describe", "rfd4_proteina"))
    assert described["availability"] == "registered"
    schema = result_of(invoke("config", "schema", "--tool", "rfd4_proteina"))
    assert schema == described["config_schema"]
    assert schema["properties"]["tool"]["const"] == "rfd4_proteina"
    assert {"spec", "sampling", "runtime"} <= set(schema["required"])


def test_legacy_image_is_discoverable_but_not_a_campaign_tool():
    inventory = result_of(invoke("tools", "list"))
    assert "rfdiffusion" not in inventory["tools"]
    assert result_of(invoke("tools", "describe", "rfdiffusion"))["launchability"] == "no_registered_plugin"
    assert invoke("config", "schema", "--tool", "rfdiffusion").exit_code != 0


def test_human_tool_description_explains_fields_without_dumping_schema():
    human = CliRunner().invoke(app, ["tools", "describe", "rfd4_proteina"])
    assert human.exit_code == 0, human.output
    assert "Installation status: bindocracy tools list" in human.stdout
    assert "$defs" not in human.stdout and "\x1b[" not in human.stdout
    rows = {
        line.split()[0]: line for line in human.stdout.splitlines()
        if line.startswith(("runtime.", "sampling.", "spec."))
    }
    assert "required" in rows["runtime.container"]
    assert "required" in rows["spec.template"]
    assert "required" in rows["sampling.seed_base"]
    assert "default:" in rows["runtime.node_tmp_root"]
    assert "bindocracy new-run NAME" in human.stdout


@pytest.mark.parametrize("no_color", [None, "", "1"])
def test_terminal_color_never_contaminates_json_or_ignores_no_color(monkeypatch, no_color):
    monkeypatch.setenv("TERM", "xterm-256color")
    if no_color is None:
        monkeypatch.delenv("NO_COLOR", raising=False)
    else:
        monkeypatch.setenv("NO_COLOR", no_color)
    runner = CliRunner()
    human = runner.invoke(app, ["tools", "describe", "rfd4_proteina"], color=True)
    assert human.exit_code == 0, human.output
    assert ("\x1b[" in human.stdout) is (no_color is None)
    machine = runner.invoke(app, ["--json", "tools", "describe", "rfd4_proteina"], color=True)
    assert "\x1b[" not in machine.stdout
    description = result_of(machine)
    assert description["config_schema"]["properties"]["tool"]["const"] == "rfd4_proteina"


def test_every_registered_tool_has_a_readable_description():
    for tool in result_of(invoke("tools", "catalog"))["registered_plugins"]:
        human = CliRunner().invoke(app, ["tools", "describe", tool])
        assert human.exit_code == 0, (tool, human.output)
        assert "Configuration fields" in human.stdout
        assert "$defs" not in human.stdout
        assert "bindocracy new-run NAME" in human.stdout


def test_cpu_experiment_creates_valid_configs_and_refuses_overwrite(tmp_path):
    work = tmp_path / "campaign with spaces"
    result = result_of(invoke(
        "experiment", "init", work, "--account", "lab", "--partition", "cpu"
    ))
    index = yaml.safe_load(Path(result["index"]).read_text())
    loaded = load_configs(index["general_config"], index["runs"][0]["config"])
    assert loaded.tool == "function"
    assert loaded.general.cluster.account == "lab"
    assert loaded.general.cluster.default_partition == "cpu"
    assert loaded.model.resources.gpus == 0
    assert Path(result["site"]).is_file()
    before = {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}
    refused = invoke("experiment", "init", work, "--account", "different", "--partition", "gpu")
    assert refused.exit_code == 2
    assert json.loads(refused.stderr)["error"]["code"] == "experiment_init_error"
    assert {p: p.read_bytes() for p in work.rglob("*") if p.is_file()} == before


def test_parser_failure_is_json_on_stderr_not_a_success_document():
    result = invoke("config", "check", "--general", "missing.yaml")
    assert result.exit_code == 2
    assert result.stdout == ""
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "invalid_arguments"


def test_json_mode_never_succeeds_with_unstructured_help_output():
    result = invoke("campaign", "--help")
    assert result.exit_code == 2 and result.stdout == ""
    assert json.loads(result.stderr)["error"]["code"] == "invalid_arguments"


def test_validation_failure_has_field_locations_and_does_not_leak_json_mode(configs):
    general, model = configs
    raw = yaml.safe_load(model.read_text())
    raw["unrecognized_field"] = 1
    model.write_text(yaml.safe_dump(raw))
    result = invoke("config", "check", "--general", general, "--model", model, "--no-preflight")
    assert result.exit_code == 2 and result.stdout == ""
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "validation_error"
    assert any(entry["loc"] == ["unrecognized_field"] for entry in error["details"])
    human = CliRunner().invoke(app, ["version"])
    assert human.exit_code == 0 and not human.stdout.startswith("{")


def test_config_check_is_read_only_and_distinguishes_schema_from_preflight(configs, tmp_path):
    general, model = configs
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}
    checked = result_of(invoke("config", "check", "--general", general, "--model", model))
    assert checked["valid"] and checked["preflight"]
    after = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}
    assert after == before
    general_data = yaml.safe_load(general.read_text())
    Path(general_data["target"]["sequence_fasta"]).unlink()
    schema = result_of(
        invoke("config", "check", "--general", general, "--model", model, "--no-preflight")
    )
    assert schema["valid"] and not schema["preflight"]
    assert "model_config_id" not in schema
    failed = invoke("config", "check", "--general", general, "--model", model)
    assert failed.exit_code != 0 and json.loads(failed.stderr)["ok"] is False


def test_preview_matches_frozen_membership_with_limit_and_deduplication(database, tmp_path):
    before = database.read_bytes()
    preview = result_of(
        invoke("designset", "preview", database, "--limit", "2", "--distinct-sequences")
    )
    assert database.read_bytes() == before
    assert preview["n_designs"] == 1
    frozen = result_of(
        invoke(
            "designset",
            "build",
            database,
            "--out-dir",
            tmp_path / "sets",
            "--limit",
            "2",
            "--distinct-sequences",
        )
    )
    manifest = json.loads(Path(frozen["manifest"]).read_text())
    assert preview["n_designs"] == manifest["n_designs"]
    assert preview["query"] == manifest["query"]
    assert [entry["design_id"] for entry in manifest["entries"]] == ["a"]
    empty = result_of(invoke("designset", "preview", database, "--min-length", "100"))
    assert empty["n_designs"] == 0 and empty["by_tool"] == {}
    refused = invoke(
        "designset", "build", database, "--out-dir", tmp_path / "empty", "--min-length", "100"
    )
    assert refused.exit_code != 0 and not (tmp_path / "empty").exists()


def test_repeated_build_returns_the_persisted_selection(database, tmp_path):
    args = ("designset", "build", database, "--out-dir", tmp_path / "sets")
    first = result_of(invoke(*args))
    manifest_path = Path(first["manifest"])
    original = manifest_path.read_bytes()

    repeated = result_of(invoke(*args))

    assert manifest_path.read_bytes() == original
    assert repeated["design_set"] == json.loads(original)
    assert repeated["design_set"] == first["design_set"]


def test_same_members_cannot_overwrite_selection_provenance(database, tmp_path):
    directory = tmp_path / "sets"
    first = result_of(invoke("designset", "build", database, "--out-dir", directory))
    manifest_path = Path(first["manifest"])
    original = manifest_path.read_bytes()

    refused = invoke(
        "designset", "build", database, "--out-dir", directory, "--min-length", "2"
    )

    assert refused.exit_code == 2 and refused.stdout == ""
    assert json.loads(refused.stderr)["error"]["code"] == "selection_error"
    assert manifest_path.read_bytes() == original
    distinct = result_of(
        invoke(
            "designset", "build", database,
            "--out-dir", tmp_path / "different-selection", "--min-length", "2",
        )
    )
    persisted = json.loads(Path(distinct["manifest"]).read_text())
    assert persisted["digest"] == first["design_set"]["digest"]
    assert persisted["query"]["min_length"] == 2
    assert first["design_set"]["query"]["min_length"] is None
    assert distinct["design_set"] == persisted


def test_metric_discovery_preserves_run_and_replica_scope(database):
    all_metrics = result_of(invoke("filter", "metrics", database))["metrics"]
    assert {row["run_id"] for row in all_metrics} == {"first", "second"}
    scoped = result_of(invoke("filter", "metrics", database, "--run", "first"))["metrics"]
    assert len(scoped) == 1
    assert scoped[0]["replicates"] == [0, 1]
    assert scoped[0]["n_rows"] == 2 and scoped[0]["n_valid"] == 1
    ambiguous = invoke("filter", "metrics", database, "--run", "evaluation")
    assert ambiguous.exit_code == 2
    assert json.loads(ambiguous.stderr)["error"]["code"] == "selection_error"
