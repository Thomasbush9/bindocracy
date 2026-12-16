import pytest
import yaml

from bindocracy.onboarding.project import find_project, load_project, setup, validate_tool_settings


@pytest.fixture
def setup_input(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "boltzgen.sif").write_bytes(bytes(32) + b"SIF_MAGIC\0")
    data = {
        "project_dir": "project",
        "images_dir": "images",
        "cluster": {"account": "lab", "default_partition": "gpu"},
        "site": {
            "controller": {"account": "lab", "partition": "cpu", "cpus": 1,
                           "memory_gb": 4, "walltime": "02:00:00"},
            "max_workers": 3, "max_total_gpus": 3, "worker_qos": "normal",
        },
        "tools": {"boltzgen": {}},
    }
    config = tmp_path / "setup.yaml"
    config.write_text(yaml.safe_dump(data))
    return config, data


def save(config, data):
    config.write_text(yaml.safe_dump(data))


def test_relative_installation_paths_and_ancestor_discovery(setup_input, tmp_path, monkeypatch):
    config, _ = setup_input
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    project, path = setup(config)
    assert project.project_dir == tmp_path / "project"
    assert project.tools["boltzgen"]["runtime"]["container"] == str(tmp_path / "images/boltzgen.sif")
    assert project.site.controller.gpus == 0
    assert project.site.worker_qos == "normal"
    nested = project.project_dir / "campaign/deeper"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    loaded, found = load_project()
    assert loaded == project
    assert found == path == find_project()


def test_noninteractive_reports_independent_missing_fields(tmp_path, monkeypatch):
    config = tmp_path / "partial.yaml"
    config.write_text("tools:\n  mosaic: {}\n")
    monkeypatch.setattr("typer.prompt", lambda *a, **kw: pytest.fail("noninteractive setup prompted"))
    with pytest.raises(ValueError) as failure:
        setup(config)
    text = str(failure.value)
    for required in ("cluster.account", "cluster.default_partition", "site.controller.partition",
                     "tools.mosaic.runtime.container", "tools.mosaic.driver.script"):
        assert required in text
    assert not (tmp_path / "bindocracy.yaml").exists()


def test_setup_without_yaml_asks_only_for_cluster_choices(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    answers = {
        "cluster.account": "lab",
        "cluster.default_partition": "gpu",
        "site.controller.partition": "cpu",
    }
    requested = []

    def prompt(label, **kwargs):
        requested.append(label)
        return answers[label]

    monkeypatch.setattr("typer.prompt", prompt)
    project, path = setup(interactive=True)
    assert requested == list(answers)
    assert project.project_dir == tmp_path and project.images_dir.is_dir()
    assert project.site.controller.account == "lab"
    assert project.tools == {}
    assert load_project(path)[0] == project


def test_setup_cli_flags_create_and_update_without_losing_tools(setup_input, tmp_path):
    from typer.testing import CliRunner

    from bindocracy.cli import app

    config, _ = setup_input
    project, path = setup(config)
    original_tools = project.tools
    target = project.project_dir / "targets/retained.yaml"
    target.parent.mkdir()
    target.write_text("retained")
    result = CliRunner().invoke(app, [
        "setup", "--project-dir", str(project.project_dir), "--account", "new-lab",
        "--gpu-partition", "new-gpu", "--cpu-partition", "new-cpu",
        "--max-workers", "2", "--max-gpus", "2", "--non-interactive",
    ])
    assert result.exit_code == 0, result.output
    updated, _ = load_project(path)
    assert updated.cluster.account == updated.site.controller.account == "new-lab"
    assert updated.cluster.default_partition == "new-gpu"
    assert updated.site.controller.partition == "new-cpu"
    assert updated.site.max_workers == updated.site.max_total_gpus == 2
    assert updated.tools == original_tools
    assert target.read_text() == "retained"


@pytest.mark.parametrize("via_flag", [False, True])
def test_partial_setup_file_preserves_existing_settings_and_path_origins(setup_input, tmp_path, via_flag):
    config, _ = setup_input
    original, destination = setup(config)
    saved = yaml.safe_load(destination.read_text())
    saved["images_dir"] = "../images"
    saved["tools"]["boltzgen"]["runtime"]["container"] = "../images/boltzgen.sif"
    save(destination, saved)
    updates = tmp_path / "updates"
    updates.mkdir()
    image = updates / "replacement.sif"
    image.write_bytes(bytes(32) + b"SIF_MAGIC\0")
    partial = updates / "partial.yaml"
    data = {
        "site": {"controller": {"walltime": "03:00:00"}},
        "resources": {"cpus": 2},
        "tools": {"boltzgen": {"runtime": {"container": "replacement.sif"}}},
    }
    if not via_flag:
        data["project_dir"] = "../project"
    save(partial, data)
    updated, path = setup(partial, project_dir=original.project_dir if via_flag else None)
    assert path == destination
    assert updated.images_dir == tmp_path / "images"
    assert updated.tools["boltzgen"]["runtime"]["container"] == str(image)
    assert updated.cluster == original.cluster
    assert updated.site.max_workers == original.site.max_workers
    assert updated.site.controller.walltime == "03:00:00"
    assert updated.resources.cpus == 2 and updated.resources.memory_gb == original.resources.memory_gb


def test_minimal_setup_file_needs_no_manual_controller_resources(tmp_path):
    config = tmp_path / "setup.yaml"
    config.write_text(
        "cluster: {account: lab, default_partition: gpu}\n"
        "site: {controller: {partition: cpu}}\n"
    )
    project, path = setup(config)
    assert project.project_dir == tmp_path
    assert project.images_dir == tmp_path / "images"
    assert project.site.controller.account == "lab"
    assert project.resources.gpus == 1
    assert path.is_file()


def test_setup_creates_explicit_new_installation_storage(tmp_path):
    config = tmp_path / "setup.yaml"
    config.write_text(
        "images_dir: missing-shared-assets\n"
        "cluster: {account: lab, default_partition: gpu}\n"
        "site: {controller: {partition: cpu}}\n"
    )
    project, config_path = setup(config)
    assert project.images_dir == tmp_path / "missing-shared-assets"
    assert project.images_dir.is_dir()
    assert load_project(config_path)[0].images_dir == project.images_dir


def test_partial_resource_defaults_remain_overridable(setup_input):
    config, data = setup_input
    data["resources"] = {"cpus": 12}
    save(config, data)
    project, _ = setup(config)
    assert project.resources.cpus == 12
    assert project.resources.gpus == 1
    assert project.resources.memory_gb == 64


def test_malformed_runtime_does_not_hide_other_missing_fields(setup_input):
    config, data = setup_input
    data["tools"]["boltzgen"] = {"runtime": "not-a-mapping"}
    del data["cluster"]["account"]
    save(config, data)
    with pytest.raises(ValueError) as failure:
        setup(config)
    assert "cluster.account" in str(failure.value)
    assert "tools.boltzgen.runtime" in str(failure.value)


def test_partial_yaml_prompts_only_missing_fields(setup_input, monkeypatch):
    config, data = setup_input
    del data["cluster"]["account"]
    del data["site"]["max_workers"]
    save(config, data)
    requested = []

    def prompt(label, **kwargs):
        requested.append(label)
        return {"cluster.account": "new-lab", "site.max_workers": 7}[label]

    monkeypatch.setattr("typer.prompt", prompt)
    project, _ = setup(config, interactive=True)
    assert project.cluster.account == "new-lab"
    assert project.site.max_workers == 1
    assert requested == ["cluster.account"]


def test_ambiguous_images_never_choose_first(setup_input, tmp_path):
    config, data = setup_input
    nested = tmp_path / "images/boltzgen/boltzgen.sif"
    nested.parent.mkdir()
    nested.write_bytes(bytes(32) + b"SIF_MAGIC\0")
    with pytest.raises(ValueError, match="runtime.container"):
        setup(config)
    data["tools"]["boltzgen"] = {"runtime": {"container": "images/boltzgen/boltzgen.sif"}}
    save(config, data)
    project, _ = setup(config)
    assert project.tools["boltzgen"]["runtime"]["container"] == str(nested)


@pytest.mark.parametrize("change,match", [
    (lambda d: d.update(typo=True), "typo"),
    (lambda d: d["tools"]["boltzgen"].update(runtime={"container": "images/boltzgen.sif", "typo": 1}), "runtime.typo"),
    (lambda d: d["tools"]["boltzgen"].update(sampling={"num_designs": "many"}), "sampling.num_designs"),
    (lambda d: d["site"]["controller"].update(gpus=1), "CPU-only"),
    (lambda d: d["tools"]["boltzgen"].update(runtime={"node_tmp_root": "relative"}), "absolute"),
])
def test_invalid_settings_never_publish(setup_input, tmp_path, change, match):
    config, data = setup_input
    change(data)
    save(config, data)
    with pytest.raises(ValueError, match=match):
        setup(config)
    assert not (tmp_path / "project/bindocracy.yaml").exists()


def test_explicit_reconfiguration_preserves_targets_and_failed_update(setup_input):
    config, data = setup_input
    project, path = setup(config)
    target = project.project_dir / "targets/original.yaml"
    target.parent.mkdir()
    target.write_text("original target\n")
    original = path.read_bytes()
    data["cluster"]["account"] = "another-lab"
    data["site"]["controller"]["gpus"] = 1
    save(config, data)
    with pytest.raises(ValueError):
        setup(config)
    assert path.read_bytes() == original
    data["site"]["controller"]["gpus"] = 0
    save(config, data)
    updated, _ = setup(config)
    assert updated.cluster.account == "another-lab"
    assert target.read_text() == "original target\n"
    assert setup(project_dir=project.project_dir)[0] == updated


def test_image_header_and_disappearing_installation_are_not_runtime_probes(setup_input, tmp_path):
    config, _ = setup_input
    image = tmp_path / "images/boltzgen.sif"
    image.write_text("download failed HTML")
    with pytest.raises(ValueError, match="Not a SIF"):
        setup(config)
    image.write_bytes(bytes(32) + b"SIF_MAGIC\0")
    project, _ = setup(config)
    image.unlink()
    assert any("readable file" in error for error in validate_tool_settings("boltzgen", project.tools["boltzgen"]))
    assert load_project(project.project_dir, validate_installation=False)[0] == project


def test_read_only_load_does_not_rediscover_missing_installation_settings(setup_input, tmp_path):
    config, _ = setup_input
    project, path = setup(config)
    data = project.model_dump(mode="json")
    del data["tools"]["boltzgen"]["runtime"]["container"]
    save(path, data)
    alternative = tmp_path / "images/boltzgen/boltzgen.sif"
    alternative.parent.mkdir()
    alternative.write_bytes(bytes(32) + b"SIF_MAGIC\0")

    loaded, _ = load_project(path, validate_installation=False)
    assert loaded.tools["boltzgen"]["runtime"] == {}
    assert any("runtime.container" in error for error in validate_tool_settings("boltzgen", loaded.tools["boltzgen"]))


def test_node_scratch_need_not_exist_on_login_host(setup_input):
    config, data = setup_input
    data["tools"]["boltzgen"] = {"runtime": {"node_tmp_root": "/node-only/unmounted/work"}}
    save(config, data)
    project, _ = setup(config)
    assert project.tools["boltzgen"]["runtime"]["node_tmp_root"] == "/node-only/unmounted/work"


def test_dangling_project_manifest_is_not_overwritten(setup_input, tmp_path):
    config, _ = setup_input
    directory = tmp_path / "project"
    directory.mkdir()
    destination = directory / "bindocracy.yaml"
    destination.symlink_to(directory / "absent.yaml")
    with pytest.raises(FileExistsError, match="symlink"):
        setup(config)
    assert destination.is_symlink()
