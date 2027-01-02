"""Resource recommendations and actionable failures, without container builds."""
import json

import pytest
from test_provisioning import project as project  # noqa: PLC0414

from bindocracy.provisioning import compute, service
from bindocracy.provisioning.cli import _recipe
from bindocracy.provisioning.resources import build_resources


@pytest.mark.parametrize("recipe_id,memory", [("freebindcraft-cu12", 32), ("rfd4-cu13", 32),
                                             ("boltzgen-source", 64), ("pxdesign-source", 64)])
def test_recommendations_keep_acquisition_identity_and_allow_partial_overrides(recipe_id, memory):
    recipe = _recipe(recipe_id)
    before = recipe.model_dump_json()
    resources = build_resources(recipe)
    assert resources.memory_gb == memory
    overridden = build_resources(recipe, memory_gb=96)
    assert overridden.memory_gb == 96 and overridden.cpus == resources.cpus
    assert overridden.walltime == resources.walltime
    assert recipe.model_dump_json() == before
    assert "not a measured minimum" in resources.note


@pytest.mark.parametrize("overrides", [{"cpus": 0}, {"cpus": True}, {"memory_gb": -1},
                                      {"walltime": "00:00:00"}, {"walltime": "00:99:00"}])
def test_invalid_build_resources_are_rejected(overrides):
    with pytest.raises(ValueError):
        build_resources(_recipe("freebindcraft-cu12"), **overrides)


def test_service_uses_recommendations_for_managed_build(project, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    calls = []

    def install(recipe, **kwargs):
        calls.append(kwargs)
        return {"tool": recipe.tool}

    monkeypatch.setattr(compute, "install_on_compute", install)
    service.install_recipe(_recipe("freebindcraft-cu12"), project_path=project,
                           local_assets={}, text_settings={}, allow_build=True, build_cpus=12)
    assert calls[0]["build_cpus"] == 12
    assert calls[0]["build_memory_gb"] == 32
    assert calls[0]["build_walltime"] == "04:00:00"


def test_default_plan_build_resources_match_recipe_and_accept_overrides(project):
    from bindocracy.provisioning.plan import ToolRequest, plan_tool

    plan = plan_tool(ToolRequest(recipe="freebindcraft-cu12", project=project, link=False))
    assert plan["build"]["memory_gb"] == 32 and plan["build"]["walltime"] == "04:00:00"
    assert "--build-memory-gb" in plan["command"] and "32" in plan["command"]
    plan = plan_tool(ToolRequest(recipe="freebindcraft-cu12", project=project, link=False, build_memory_gb=48))
    assert plan["build"]["memory_gb"] == 48
    assert plan_tool(ToolRequest(recipe="boltzgen-source", project=project, link=False))["build"]["memory_gb"] == 64


def test_job_reports_final_cli_failure_not_slurm_banner():
    from bindocracy.provisioning.batch import command_result

    message = "Build failed: out of memory. Log: /project/build.log"
    payload = {"schema_version": 1, "ok": False, "error": {"code": "validation_error", "message": message}}
    stderr = "CPU source build: lab/cpu, 8 CPUs, 16 GiB\n" + json.dumps(payload) + "\n"
    with pytest.raises(ValueError, match="CLI exited 2: Build failed: out of memory") as error:
        command_result(2, b"", stderr)
    assert "CPU source build" not in str(error.value)
    assert "/project/build.log" in str(error.value)
