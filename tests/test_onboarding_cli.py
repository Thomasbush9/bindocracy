"""Fresh-user onboarding through the installed CLI, without executing models or Slurm."""

import json

import pytest
import yaml
from conftest import write_rfd4_configs
from typer.testing import CliRunner

from bindocracy.cli import app
from bindocracy.launches.authoring import add_launch, load_campaign, load_launch
from bindocracy.onboarding import cli as onboarding_cli
from bindocracy.onboarding.campaign import create_campaign
from bindocracy.onboarding.project import Project
from bindocracy.onboarding.templates import render_template


def invoke(*args, **kwargs):
    return CliRunner().invoke(app, ["--json", *map(str, args)], **kwargs)


def result_of(result):
    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    return json.loads(result.stdout)["result"]


@pytest.fixture
def onboarded(tmp_path):
    assets = tmp_path / "shared assets"
    assets.mkdir()
    general_path, model_path = write_rfd4_configs(assets)
    general = yaml.safe_load(general_path.read_text())
    model = yaml.safe_load(model_path.read_text())
    # These are format-only test fixtures, never executable model images.
    for tool in ("rfd4_proteina", "boltzgen"):
        (assets / f"{tool}.sif").write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    project = tmp_path / "project"
    config = tmp_path / "setup.yaml"
    config.write_text(yaml.safe_dump({
        "project_dir": str(project), "images_dir": str(assets),
        "cluster": general["cluster"],
        "site": {
            "controller": {"account": "controller-account", "partition": "cpu",
                           "cpus": 1, "memory_gb": 2, "walltime": "02:00:00", "gpus": 0},
            "max_workers": 2, "max_total_gpus": 2, "worker_qos": "gpu-qos",
        },
        "resources": {"gpus": 1, "cpus": 8, "memory_gb": 64, "walltime": "01:00:00"},
        "tools": {
            "rfd4_proteina": {"runtime": model["runtime"]},
            "boltzgen": {"runtime": {"container": str(assets / "boltzgen.sif")}},
        },
    }))
    result_of(invoke("setup", "--config", config))
    result_of(invoke("target-add", "target", "--project", project,
                     "--directory", assets, "--chain", "A", "--hotspots", "A3"))
    return project, assets


def create(project, directory, *extra):
    return invoke("new-campaign", directory, "--project", project,
                  "--target", "target", "--tools", "rfd4_proteina,boltzgen",
                  "--binder-length", "80", *extra)


def test_multitool_campaign_snapshots_defaults_and_registers_root(onboarded, tmp_path):
    project, assets = onboarded
    parent = tmp_path / "screens with spaces"
    work = parent / "screen"
    created = result_of(create(project, work))
    assert created["readiness"]["static_status"] == "ready", created["readiness"]
    assert created["readiness"]["scheduler_status"] == "unknown"
    campaign, root = load_campaign(work)
    assert root == work and campaign.target.hotspots == ("A3",)
    assert set(created["launches"]) == {"rfd4_proteina", "boltzgen"}
    assert created["database"] == str(work / "campaign.duckdb")
    assert created["runs"] == str(work / "runs")
    assert result_of(invoke("results", "--directory", work))["candidate_count"] == 0
    assert json.loads((project / ".bindocracy" / "campaigns.json").read_text()) == [str(work)]
    for tool in created["launches"]:
        launch = load_launch(work, tool)
        assert launch.binder_length == 80 and launch.stage == "design"
        assert "spec" not in launch.settings
    before = {path: path.read_bytes() for path in work.rglob("*") if path.is_file()}
    defaults = yaml.safe_load((project / "bindocracy.yaml").read_text())
    defaults["cluster"]["account"] = "future-account"
    (project / "bindocracy.yaml").write_text(yaml.safe_dump(defaults))
    add_launch(work, "another", "rfd4_proteina", binder_length=50)
    assert load_launch(work, "another").cluster.account == campaign.cluster.account
    assert {path: path.read_bytes() for path in before} == before
    assert not list((work / "runs").iterdir())
    assert not list(assets.glob("*.lock"))


def test_empty_campaign_needs_no_scheduler_configuration(onboarded, tmp_path):
    project, _ = onboarded
    config = project / "bindocracy.yaml"
    raw = yaml.safe_load(config.read_text())
    raw.pop("cluster")
    raw.pop("site")
    config.write_text(yaml.safe_dump(raw))
    root = tmp_path / "offline"
    result_of(invoke("new-campaign", root, "--project", project, "--target", "target"))
    assert result_of(invoke("results", "--directory", root))["candidate_count"] == 0
    denied = invoke("launch-add", "design", "--directory", root, "--tool", "rfd4_proteina",
                    "--binder-length", "20")
    assert denied.exit_code == 2
    assert "Configure cluster and site" in denied.stderr
    assert not (root / "launches" / "design").exists()


def test_campaign_target_can_be_selected_in_yaml(onboarded, tmp_path):
    project, _ = onboarded
    config = tmp_path / "new-campaign.yaml"
    config.write_text(yaml.safe_dump({"target": "target"}))
    root = tmp_path / "configured"
    created = result_of(invoke("new-campaign", root, "--project", project, "--config", config))
    assert created["target"] == "target"
    assert load_campaign(root)[0].target.name == "target"
    assert result_of(invoke("results", "--directory", root))["candidate_count"] == 0


def test_database_creation_failure_leaves_no_campaign_or_registration(onboarded, tmp_path, monkeypatch):
    from bindocracy.onboarding import campaign as authoring

    project, _ = onboarded
    root = tmp_path / "failed-database"

    def refuse(path):
        raise OSError("database destination unavailable")

    monkeypatch.setattr(authoring, "create_database", refuse)
    failed = invoke("new-campaign", root, "--project", project, "--target", "target")
    assert failed.exit_code == 2
    assert "database destination unavailable" in failed.stderr
    assert not root.exists()
    assert not (project / ".bindocracy" / "campaigns.json").exists()


def test_campaign_override_precedence_and_controller_separation(onboarded, tmp_path):
    project, _ = onboarded
    override = tmp_path / "overrides.yaml"
    override.write_text(yaml.safe_dump({
        "cluster": {"account": "campaign-account", "default_partition": "campaign-gpu"},
        "resources": {"cpus": 10, "memory_gb": 80},
        "site": {"max_workers": 1},
        "tools": {"rfd4_proteina": {"resources": {"cpus": 12, "memory_gb": 88}, "sampling": {"seed_base": 42}}},
    }))
    work = tmp_path / "overridden"
    result_of(create(project, work, "--config", override, "--account", "cli-account",
                     "--partition", "cli-gpu", "--memory-gb", "96"))
    campaign = yaml.safe_load((work / "campaign.yaml").read_text())
    site = campaign["site"]
    rfd4 = yaml.safe_load((work / "launches" / "rfd4_proteina" / "config.yaml").read_text())
    boltz = yaml.safe_load((work / "launches" / "boltzgen" / "config.yaml").read_text())
    assert campaign["cluster"]["account"] == "cli-account"
    assert campaign["cluster"]["default_partition"] == "cli-gpu"
    assert site["controller"]["account"] == "controller-account"
    assert site["controller"]["partition"] == "cpu"
    assert site["worker_qos"] == "gpu-qos" and site["max_workers"] == 1
    assert rfd4["resources"]["cpus"] == 12 and boltz["resources"]["cpus"] == 10
    assert rfd4["resources"]["memory_gb"] == boltz["resources"]["memory_gb"] == 96
    assert rfd4["settings"]["sampling"]["seed_base"] == 42
    add_launch(work, "override", "rfd4_proteina", binder_length=60,
               resource_override={"cpus": 3}, account="launch-account", partition="launch-gpu")
    extra = load_launch(work, "override")
    assert extra.resources.cpus == 3 and extra.resources.memory_gb == 96
    assert extra.cluster.account == "launch-account" and extra.cluster.default_partition == "launch-gpu"


@pytest.mark.parametrize("destination", ["directory", "file", "dangling-symlink"])
def test_campaign_never_overwrites_existing_destination(onboarded, tmp_path, destination):
    project, _ = onboarded
    work = tmp_path / "occupied"
    if destination == "directory":
        work.mkdir()
        (work / "mine").write_text("user data")
    elif destination == "file":
        work.write_text("user data")
    else:
        work.symlink_to(tmp_path / "absent")
    refused = create(project, work)
    assert refused.exit_code == 2
    assert "already exists" in json.loads(refused.stderr)["error"]["message"]
    if destination == "directory":
        assert (work / "mine").read_text() == "user data"
    elif destination == "file":
        assert work.read_text() == "user data"
    else:
        assert work.is_symlink() and not (tmp_path / "absent").exists()


@pytest.mark.parametrize("tools", ["rfd4_proteina,rfd4_proteina", "rfd4_proteina,unknown", "scorer"])
def test_invalid_tool_selection_writes_nothing(onboarded, tmp_path, tools):
    project, _ = onboarded
    work = tmp_path / "invalid"
    failed = invoke("new-campaign", work, "--project", project, "--target", "target",
                    "--tools", tools, "--binder-length", "80")
    assert failed.exit_code == 2
    assert not work.exists()


def test_noninteractive_campaign_collects_missing_selections(onboarded, tmp_path):
    project, _ = onboarded
    work = tmp_path / "missing"
    failed = invoke("new-campaign", work, "--project", project)
    assert failed.exit_code == 2
    message = json.loads(failed.stderr)["error"]["message"]
    assert "--target" in message
    assert "--tools" not in message and "--binder-length" not in message
    assert not work.exists()


def test_interactive_campaign_selects_tools_and_target(onboarded, tmp_path, monkeypatch):
    project, _ = onboarded
    work = tmp_path / "interactive"
    monkeypatch.setattr(onboarding_cli, "can_prompt", lambda: True)
    result = CliRunner().invoke(app, ["new-campaign", str(work), "--project", str(project), "--tui"],
                                input="target\nrfd4_proteina,boltzgen\n80\n")
    assert result.exit_code == 0, result.output
    assert "Static readiness: ready" in result.stdout
    assert "Nothing submitted" in result.stdout
    assert (work / "launches" / "rfd4_proteina" / "config.yaml").is_file()
    assert (work / "launches" / "boltzgen" / "config.yaml").is_file()


def test_tool_inventory_reports_missing_paths_without_hiding_other_tools(onboarded):
    project, assets = onboarded
    before = result_of(invoke("tools", "list", "--project", project))["installations"]
    assert before["rfd4_proteina"]["configured"] and before["rfd4_proteina"]["paths_valid"]
    assert "mosaic" not in before
    (assets / "boltzgen.sif").unlink()
    after = result_of(invoke("tools", "list", "--project", project))["installations"]
    assert not after["boltzgen"]["paths_valid"] and after["boltzgen"]["issues"]
    assert after["rfd4_proteina"]["paths_valid"]


def test_unselected_missing_installation_does_not_block_campaign(onboarded, tmp_path):
    project, assets = onboarded
    (assets / "boltzgen.sif").unlink()
    created = result_of(invoke("new-campaign", tmp_path / "rfd-only", "--project", project,
                               "--target", "target", "--tools", "rfd4_proteina", "--binder-length", "80"))
    assert created["readiness"]["static_status"] == "ready"


def test_budget_failure_and_unknown_override_preserve_project(onboarded, tmp_path):
    project, _ = onboarded
    original = (project / "bindocracy.yaml").read_bytes()
    override = tmp_path / "override.yaml"
    override.write_text("resources:\n  gpuus: 1\n")
    bad = create(project, tmp_path / "bad", "--config", override)
    assert bad.exit_code == 2 and not (tmp_path / "bad").exists()
    override.write_text("site:\n  max_total_gpus: 0\n")
    bad_budget = create(project, tmp_path / "bad-budget", "--config", override)
    assert bad_budget.exit_code == 2 and not (tmp_path / "bad-budget").exists()
    assert (project / "bindocracy.yaml").read_bytes() == original


def test_human_readiness_is_not_a_json_dump(onboarded, tmp_path):
    project, _ = onboarded
    work = tmp_path / "readable"
    result = CliRunner().invoke(app, ["new-campaign", str(work), "--project", str(project),
                                     "--target", "target", "--tools", "rfd4_proteina", "--binder-length", "80"])
    assert result.exit_code == 0, result.output
    assert "Static readiness: ready" in result.stdout
    assert "Scheduler/GPU execution: not tested" in result.stdout
    assert "campaign.yaml" in result.stdout and "launches/<config>/config.yaml" in result.stdout
    assert not result.stdout.lstrip().startswith("{")


def test_empty_campaign_then_launch_add_uses_copied_defaults(onboarded, tmp_path):
    project, _ = onboarded
    work = tmp_path / "empty"
    created = result_of(invoke("new-campaign", work, "--project", project, "--target", "target"))
    assert created["launches"] == {}
    assert list((work / "launches").iterdir()) == []
    result = add_launch(work, "short", "rfd4_proteina", binder_length=24)
    assert result["config"] == work / "launches" / "short" / "config.yaml"
    assert load_launch(work / "launches" / "short", "short").binder_length == 24
    assert json.loads((project / ".bindocracy" / "campaigns.json").read_text()) == [str(work)]


def test_hotspot_override_is_campaign_local_and_normalizes_numbers(onboarded, tmp_path):
    project, _ = onboarded
    manifest = project / "targets" / "target.yaml"
    before = manifest.read_bytes()
    work = tmp_path / "hotspots"
    result_of(create(project, work, "--hotspots", "2,5"))
    campaign, _ = load_campaign(work)
    assert campaign.target.hotspots == ("A2", "A5")
    assert manifest.read_bytes() == before
    launch = load_launch(work, "rfd4_proteina")
    rendered, _, _ = render_template("rfd4_proteina", campaign.target, launch.settings,
                                     tmp_path / "native", launch.resources.model_dump(mode="json"), 37)
    example = rendered["spec"]["contents"]["target"]
    assert example["conditions"]["C_HOT"]["true"] == [{"select": "sel('A/*/[2,5]')"}]
    assert example["contig"].endswith("BINDER:37")


@pytest.mark.parametrize("hotspots", [[True], [-1], [0], [1.5], ["A-1"], ["B2"]])
def test_invalid_hotspots_refused_before_publication(onboarded, tmp_path, hotspots):
    from bindocracy.onboarding.project import load_project

    project, _ = onboarded
    settings, path = load_project(project)
    with pytest.raises(ValueError):
        create_campaign(settings, path, tmp_path / "invalid", "target", hotspots=hotspots)
    assert not (tmp_path / "invalid").exists()
    assert not (project / ".bindocracy" / "campaigns.json").exists()


def test_integer_yaml_hotspot_edit_regenerates_rfd4_without_stale_native_input(onboarded, tmp_path):
    project, _ = onboarded
    work = tmp_path / "editable"
    result_of(create(project, work))
    campaign_path = work / "campaign.yaml"
    raw = yaml.safe_load(campaign_path.read_text())
    raw["target"]["hotspots"] = [2, 5]
    campaign_path.write_text(yaml.safe_dump(raw))
    launch_path = work / "launches" / "rfd4_proteina" / "config.yaml"
    raw_launch = yaml.safe_load(launch_path.read_text())
    raw_launch["binder_length"] = 42
    raw_launch["settings"]["sampling"]["seed_base"] = 17
    launch_path.write_text(yaml.safe_dump(raw_launch))
    campaign, _ = load_campaign(work)
    launch = load_launch(work, "rfd4_proteina")
    assert campaign.target.hotspots == ("A2", "A5")
    rendered, _, _ = render_template(launch.tool, campaign.target, launch.settings,
                                     tmp_path / "native", launch.resources.model_dump(mode="json"),
                                     launch.binder_length)
    example = rendered["spec"]["contents"]["target"]
    assert example["conditions"]["C_HOT"]["true"] == [{"select": "sel('A/*/[2,5]')"}]
    assert example["contig"].endswith("BINDER:42")
    assert rendered["sampling"]["seed_base"] == 17
    assert "spec" not in yaml.safe_load(launch_path.read_text())["settings"]


@pytest.mark.parametrize("name", ["../escape", "/absolute", ".", "..", "nested/name", r"nested\\name", "bad name"])
def test_launch_names_cannot_escape_campaign(onboarded, tmp_path, name):
    project, _ = onboarded
    work = tmp_path / "safe"
    result_of(invoke("new-campaign", work, "--project", project, "--target", "target"))
    with pytest.raises(ValueError):
        add_launch(work, name, "rfd4_proteina", binder_length=20)
    assert list((work / "launches").iterdir()) == []


@pytest.mark.parametrize("name", ["unsafe.name", "bad name", "_hidden"])
def test_campaign_names_are_safe_filesystem_identities(onboarded, tmp_path, name):
    project, _ = onboarded
    destination = tmp_path / name
    result = invoke("new-campaign", destination, "--project", project, "--target", "target")
    assert result.exit_code == 2 and not destination.exists()


def test_registry_symlink_is_refused_without_touching_target(onboarded, tmp_path):
    project, _ = onboarded
    state = project / ".bindocracy"
    state.mkdir()
    outside = tmp_path / "private.json"
    outside.write_text('["/private"]')
    (state / "campaigns.json").symlink_to(outside)
    work = tmp_path / "refused"
    result = invoke("new-campaign", work, "--project", project, "--target", "target")
    assert result.exit_code == 2 and not work.exists()
    assert outside.read_text() == '["/private"]'


@pytest.mark.parametrize("location", ["launches", "launch", "config"])
def test_symlink_launch_paths_are_never_followed(onboarded, tmp_path, location):
    project, _ = onboarded
    work = tmp_path / "safe"
    result_of(invoke("new-campaign", work, "--project", project, "--target", "target"))
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "config.yaml"
    marker.write_text("private")
    if location == "launches":
        (work / "launches").rmdir()
        (work / "launches").symlink_to(outside)
    elif location == "launch":
        (work / "launches" / "attack").symlink_to(outside)
    else:
        (work / "launches" / "attack").mkdir()
        (work / "launches" / "attack" / "config.yaml").symlink_to(marker)
    with pytest.raises(ValueError):
        add_launch(work, "attack", "rfd4_proteina", binder_length=20)
    with pytest.raises(ValueError):
        load_launch(work, "attack")
    assert marker.read_text() == "private"


def test_duplicate_launch_preserves_original(onboarded, tmp_path):
    project, _ = onboarded
    work = tmp_path / "safe"
    result_of(create(project, work))
    source = work / "launches" / "rfd4_proteina" / "config.yaml"
    before = source.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        add_launch(work, "rfd4_proteina", "rfd4_proteina", binder_length=12)
    assert source.read_bytes() == before


def test_multiple_campaign_registrations_preserve_prior_entries(onboarded, tmp_path):
    project, _ = onboarded
    roots = [tmp_path / "one", tmp_path / "two"]
    for work in roots:
        result_of(invoke("new-campaign", work, "--project", project, "--target", "target"))
    assert json.loads((project / ".bindocracy" / "campaigns.json").read_text()) == list(map(str, roots))


def test_failed_publication_does_not_register_campaign(onboarded, tmp_path, monkeypatch):
    from bindocracy.onboarding import campaign as authoring

    project, _ = onboarded
    first = tmp_path / "existing"
    result_of(invoke("new-campaign", first, "--project", project, "--target", "target"))
    registry = project / ".bindocracy" / "campaigns.json"
    before = registry.read_bytes()

    def refuse(stage, destination):
        raise OSError("publication refused")

    monkeypatch.setattr(authoring, "publish_directory", refuse)
    work = tmp_path / "failed"
    failed = invoke("new-campaign", work, "--project", project, "--target", "target")
    assert failed.exit_code == 2 and not work.exists()
    assert registry.read_bytes() == before


def test_imported_evaluator_retains_protocol_but_not_selection(onboarded, scorer_configs, tmp_path):
    project, _ = onboarded
    work = tmp_path / "score"
    result_of(invoke("new-campaign", work, "--project", project, "--target", "target"))
    _, model = scorer_configs
    imported = tmp_path / "evaluator.yaml"
    raw = model.model_dump(mode="json")
    raw["driver"]["script"] = "d.py"
    imported.write_text(yaml.safe_dump(raw))
    add_launch(work, "boltz2", "scorer", config=imported, resource_override={"cpus": 2})
    launch = load_launch(work, "boltz2")
    assert launch.stage == "score" and launch.binder_length is None
    assert launch.settings["model"] == model.model.model_dump(mode="json")
    assert launch.settings["readers"] == model.readers.model_dump(mode="json")
    assert launch.settings["driver"]["script"] == str(tmp_path / "d.py")
    assert "design_set" not in launch.settings and "database" not in launch.settings
    assert launch.resources.cpus == 2
    with pytest.raises(ValueError, match="explicit model protocol"):
        add_launch(work, "invented", "scorer")
    with pytest.raises(ValueError, match="supported"):
        add_launch(work, "optimizer", "optimize", config=imported)


def test_evaluator_import_without_source_selection_still_validates_protocol(onboarded, tmp_path):
    project, _ = onboarded
    work = tmp_path / "function-score"
    result_of(invoke("new-campaign", work, "--project", project, "--target", "target"))
    source = tmp_path / "function.yaml"
    protocol = {
        "schema_version": 1, "tool": "function", "name": "sequence-properties",
        "builtin": "sequence",
        "resources": {"gpus": 0, "cpus": 1, "memory_gb": 2, "walltime": "00:05:00"},
    }
    source.write_text(yaml.safe_dump(protocol))
    add_launch(work, "properties", "function", config=source)
    launch = load_launch(work, "properties")
    assert launch.stage == "score" and launch.resources.gpus == 0
    assert launch.settings["builtin"] == "sequence"
    assert "design_set" not in launch.settings and "database" not in launch.settings
    protocol.pop("builtin")
    source.write_text(yaml.safe_dump(protocol))
    with pytest.raises(ValueError, match="exactly one"):
        add_launch(work, "invalid", "function", config=source)
    assert not (work / "launches" / "invalid").exists()


def test_imported_rfd4_native_inputs_become_target_independent_overrides(onboarded, tmp_path):
    project, _ = onboarded
    work = tmp_path / "import"
    result_of(create(project, work))
    campaign, _ = load_campaign(work)
    launch = load_launch(work, "rfd4_proteina")
    rendered, _, _ = render_template(launch.tool, campaign.target, launch.settings,
                                     tmp_path / "native", launch.resources.model_dump(mode="json"), 80)
    native = rendered["spec"]["contents"]
    native["target"]["input_as_annotated_cif"] = False
    source = tmp_path / "native.yaml"
    source.write_text(yaml.safe_dump(native))
    imported = tmp_path / "custom.yaml"
    imported.write_text(yaml.safe_dump({
        "tool": "rfd4_proteina", "sampling": {"seed_base": 31},
        "spec": {"template": "native.yaml"},
    }))
    campaign_path = work / "campaign.yaml"
    raw = yaml.safe_load(campaign_path.read_text())
    raw["target"]["hotspots"] = [2, 5]
    campaign_path.write_text(yaml.safe_dump(raw))
    add_launch(work, "imported", "rfd4_proteina", binder_length=29, config=imported)
    saved = load_launch(work, "imported")
    assert saved.settings["spec"] == {"contents": {"target": {"input_as_annotated_cif": False}}}
    assert saved.settings["sampling"]["seed_base"] == 31
    campaign, _ = load_campaign(work)
    rendered, _, _ = render_template(saved.tool, campaign.target, saved.settings, tmp_path / "fresh",
                                     saved.resources.model_dump(mode="json"), saved.binder_length)
    example = rendered["spec"]["contents"]["target"]
    assert example["conditions"]["C_HOT"]["true"] == [{"select": "sel('A/*/[2,5]')"}]
    assert example["contig"].endswith("BINDER:29")
    assert example["input_as_annotated_cif"] is False


@pytest.mark.parametrize("project_preset", [None, "extended"])
def test_pxdesign_launch_preset_is_science_not_installation(onboarded, tmp_path, project_preset):
    from test_generator_templates import make_target, materialize, preflight

    project, assets = onboarded
    target_root = tmp_path / "pxdesign target"
    target_root.mkdir()
    target = make_target(target_root).model_copy(update={"name": "pxdesign-target"})
    (project / "targets" / "pxdesign-target.yaml").write_text(
        yaml.safe_dump(target.model_dump(mode="json")))
    image = assets / "pxdesign.sif"
    image.write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    config = project / "bindocracy.yaml"
    data = yaml.safe_load(config.read_text())
    settings = {"runtime": {"container": str(image)}}
    if project_preset is not None:
        settings["sampling"] = {"preset": project_preset}
    data["tools"]["pxdesign"] = settings
    config.write_text(yaml.safe_dump(data))
    before = config.read_bytes()
    work = tmp_path / "pxdesign-campaign"
    result_of(invoke("new-campaign", work, "--project", project, "--target", "pxdesign-target",
                     "--tools", "pxdesign", "--binder-length", "12"))
    launch = load_launch(work, "pxdesign")
    assert launch.settings["sampling"]["preset"] == (project_preset or "preview")
    assert config.read_bytes() == before

    override = tmp_path / "pxdesign-override.yaml"
    override.write_text(yaml.safe_dump({"sampling": {"preset": "extended"}}))
    result_of(invoke("launch-add", "extended", "--directory", work, "--tool", "pxdesign",
                     "--binder-length", "17", "--config", override))
    extra = load_launch(work, "extended")
    assert extra.settings["sampling"]["preset"] == "extended"
    native_root = tmp_path / "native"
    rendered, files, _ = render_template("pxdesign", target, extra.settings, native_root,
                                         extra.resources.model_dump(mode="json"), extra.binder_length)
    materialize(native_root, files)
    checked = preflight("pxdesign", target, rendered)
    assert rendered["sampling"]["preset"] == "extended"
    assert checked.binder_length == 17
    assert checked.hotspots == (2, 5)
    assert (native_root / "pxdesign/msa/non_pairing.a3m").read_text().startswith(">target\nACDEFG\n")

    override.write_text(yaml.safe_dump({"sampling": {"preset": "custom"}}))
    invalid = invoke("launch-add", "invalid", "--directory", work, "--tool", "pxdesign",
                     "--binder-length", "12", "--config", override)
    assert invalid.exit_code != 0 and "preset" in invalid.output
    assert not (work / "launches" / "invalid").exists()
    assert config.read_bytes() == before


def test_all_nine_generators_create_independent_editable_launches(tmp_path):
    from test_generator_templates import TOOLS, make_target, settings_for

    assets = tmp_path / "assets"
    assets.mkdir()
    target = make_target(assets)
    tools = {}
    for tool in TOOLS:
        root = assets / tool
        root.mkdir()
        tools[tool] = settings_for(tool, root)
        (root / f"{tool}.sif").write_bytes(b"\0" * 32 + b"SIF_MAGIC\0")
    project_dir = tmp_path / "project"
    (project_dir / "targets").mkdir(parents=True)
    (project_dir / "targets" / "target.yaml").write_text(yaml.safe_dump(target.model_dump(mode="json")))
    project = Project.model_validate({
        "project_dir": project_dir, "images_dir": assets, "tools": tools,
        "cluster": {"executor": "slurm", "account": "a", "default_partition": "gpu"},
        "site": {"controller": {"account": "a", "partition": "cpu", "gpus": 0, "cpus": 1,
                               "memory_gb": 2, "walltime": "01:00:00"},
                 "max_workers": 1, "max_total_gpus": 1},
    })
    source = project_dir / "bindocracy.yaml"
    source.write_text(yaml.safe_dump(project.model_dump(mode="json")))
    work = tmp_path / "all-tools"
    create_campaign(project, source, work, "target", TOOLS, 12)
    for tool in TOOLS:
        launch = load_launch(work, tool)
        assert launch.tool == tool and launch.binder_length == 12
        assert launch.settings["runtime"]["container"] == tools[tool]["runtime"]["container"]
        assert "binder_length" not in launch.settings.get("sampling", {})
        assert "min_binder_length" not in launch.settings.get("sampling", {})
        assert not any(isinstance(value, dict) and "contents" in value
                       for value in launch.settings.values())
