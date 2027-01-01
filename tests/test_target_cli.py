"""Public target input/configuration flows; scheduling uses isolated test fixtures."""
import json
from pathlib import Path

import pytest
import test_target_creation as target_fixtures
import typer
import yaml
from typer.testing import CliRunner

from bindocracy.onboarding import target_cli
from bindocracy.onboarding.project import Project

creation_request = target_fixtures.creation_request


@pytest.fixture
def target_command(creation_request, tmp_path, monkeypatch):
    config, calls = creation_request
    app = typer.Typer()
    target_cli.register(app)
    models = [
        {"name": name, "variants": ["mini"] if name == "protenix" else [],
         "weights": str(config.runtime.weights), "status": "installed",
         "accepts_target_msa": name != "promera"}
        for name in ("boltz2", "esmfold2", "protenix", "promera")
    ]
    monkeypatch.setattr(target_cli, "scorer_models", lambda runtime: models)
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    return app, source, config, calls, models


def save_source(source, **changes):
    data = yaml.safe_load(source.read_text())
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    source.write_text(yaml.safe_dump(data))


def configured_path(config):
    return config.output.with_name(config.output.name + ".creation.yaml")


@pytest.mark.parametrize("pasted", [
    "acdefghiklmnpqrstvwy" * 30,
    "AC DE\nFG HI\nKL MN",
    ">my protein description\n" + "ACDEFGHIKLMNPQRSTVWY" * 20,
    ">my protein\nacde\nfghi\nklmn",
])
def test_pasted_sequence_or_fasta_writes_editable_config_without_jobs(target_command, pasted):
    app, source, config, calls, _ = target_command
    save_source(source, sequence=None, fasta=None)
    result = CliRunner().invoke(app, ["sample", "--config", str(source), "--tui", "--configure"],
                                input=pasted + "\n\n")
    assert result.exit_code == 0, result.output
    document = yaml.safe_load(configured_path(config).read_text())
    sequence_lines = pasted.splitlines()[1:] if pasted.startswith(">") else pasted.splitlines()
    assert document["sequence"] == "".join("".join(sequence_lines).split()).upper()
    assert document["predictor"]["recycling_steps"] == config.predictor.recycling_steps
    assert calls["msa"] == calls["submit"] == 0
    assert not config.output.exists()


@pytest.mark.parametrize("pasted", ["A" * 400 + "X", ">first\nAC\n>second\nGG", ">empty"])
def test_invalid_paste_reports_sequence_error_not_filename_error(target_command, pasted):
    app, source, config, calls, _ = target_command
    save_source(source, sequence=None, fasta=None)
    result = CliRunner().invoke(app, ["sample", "--config", str(source), "--tui", "--configure"],
                                input=pasted + "\n\n")
    assert result.exit_code != 0
    assert "filename too long" not in result.output.lower()
    assert "sequence" in result.output.lower() or "fasta" in result.output.lower()
    assert not configured_path(config).exists()
    assert calls["msa"] == calls["submit"] == 0


def test_fasta_path_with_spaces_remains_a_file_input(target_command, tmp_path):
    app, source, config, calls, _ = target_command
    fasta = tmp_path / "my protein.fasta"
    fasta.write_text(">protein\nAC\n")
    save_source(source, sequence=None, fasta=None)
    result = CliRunner().invoke(app, ["sample", "--config", str(source), "--tui", "--configure"],
                                input=str(fasta) + "\n")
    assert result.exit_code == 0, result.output
    document = yaml.safe_load(configured_path(config).read_text())
    assert document["fasta"] == str(fasta)
    assert "sequence" not in document
    assert calls["msa"] == calls["submit"] == 0


@pytest.mark.parametrize("model", ["esmfold2", "protenix", "promera"])
def test_installed_predictor_choices_save_user_scientific_settings(target_command, model):
    app, source, config, calls, models = target_command
    models[:] = [row for row in models if row["name"] == model]
    save_source(source, predictor=None)
    answers = model + "\n5\n17\n30\n" + ("mini\n" if model == "protenix" else "")
    result = CliRunner().invoke(app, ["sample", "--config", str(source), "--tui", "--configure"],
                                input=answers)
    assert result.exit_code == 0, result.output
    assert f"Installed predictors: {model}" in result.output
    assert "boltz2" not in result.output and "af2" not in result.output
    predictor = yaml.safe_load(configured_path(config).read_text())["predictor"]
    assert predictor["name"] == model
    assert predictor["recycling_steps"] == 5
    assert predictor["seed"] == 17 and predictor["sampling_steps"] == 30
    assert predictor["use_target_msa"] is (model != "promera")
    assert predictor.get("variant") == ("mini" if model == "protenix" else None)
    assert calls["msa"] == calls["submit"] == 0


def test_explicit_uninstalled_predictor_is_rejected_before_submission(target_command):
    app, source, config, calls, models = target_command
    models[:] = [row for row in models if row["name"] == "esmfold2"]
    result = CliRunner().invoke(app, ["sample", "--config", str(source), "--predictor", "boltz2"])
    assert result.exit_code != 0
    assert "Installed predictors: esmfold2" in result.output
    assert calls["msa"] == calls["submit"] == 0
    assert not config.output.exists()


def test_uninstalled_protenix_variant_is_rejected(target_command):
    app, source, config, calls, _ = target_command
    model = config.predictor.model_dump(mode="json")
    model.update(name="protenix", variant="base")
    save_source(source, predictor=model)
    result = CliRunner().invoke(app, ["sample", "--config", str(source), "--configure"])
    assert result.exit_code != 0
    assert "Installed Protenix variants: mini" in result.output
    assert not configured_path(config).exists()
    assert calls["msa"] == calls["submit"] == 0


def test_editing_saved_target_settings_changes_submitted_prediction(target_command):
    app, source, config, calls, _ = target_command
    result = CliRunner().invoke(app, ["sample", "--config", str(source), "--configure"])
    assert result.exit_code == 0, result.output
    saved = configured_path(config)
    document = yaml.safe_load(saved.read_text())
    document["predictor"]["recycling_steps"] = 7
    saved.write_text(yaml.safe_dump(document))
    result = CliRunner().invoke(app, ["sample", "--config", str(saved)])
    assert result.exit_code == 0, result.output
    receipt = json.loads((config.output.parent / f".{config.output.name}.creation/creation.json").read_text())
    command = receipt["prediction"]["command"]
    assert command[command.index("--recycling") + 1] == "7"
    assert calls["msa"] == calls["submit"] == 1


def test_project_configuration_is_inherited_without_unrelated_controller_requirements(target_command, monkeypatch):
    app, source, config, calls, _ = target_command
    project = Project(project_dir=config.output.parent, images_dir=config.output.parent,
                      tools={"scorer": {"runtime": config.runtime.model_dump(mode="json")}},
                      msa=config.msa, cluster=config.cluster, resources=config.resources)
    monkeypatch.setattr(target_cli, "load_project", lambda *args, **kwargs: (project, Path("project.yaml")))
    save_source(source, runtime=None, msa=None, cluster=None)
    result = CliRunner().invoke(app, ["sample", "--config", str(source), "--configure"])
    assert result.exit_code == 0, result.output
    document = yaml.safe_load(configured_path(config).read_text())
    assert not {"runtime", "msa", "cluster"} & document.keys()
    result = CliRunner().invoke(app, ["sample", "--config", str(configured_path(config))])
    assert result.exit_code == 0, result.output
    assert calls["msa"] == calls["submit"] == 1


def test_configure_preserves_existing_user_edits(target_command):
    app, source, config, calls, _ = target_command
    saved = configured_path(config)
    saved.write_text("sequence: MYEDIT\n")
    result = CliRunner().invoke(app, ["sample", "--config", str(source), "--configure"])
    assert result.exit_code != 0
    assert "already exists" in result.output
    assert saved.read_text() == "sequence: MYEDIT\n"
    assert calls["msa"] == calls["submit"] == 0
