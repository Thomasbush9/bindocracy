"""Mosaic campaign authoring."""
from bindocracy.config.models import slurm_walltime_seconds
from bindocracy.onboarding.templates import RuntimeField, base_config, lookup, require_value

runtime_fields = (
    RuntimeField("runtime.container", "file"),
    RuntimeField("runtime.weights", "directory"),
    RuntimeField("runtime.exec_wrapper", "file"),
    RuntimeField("driver.script", "file"),
)


def render(target, settings, directory, resources, binder_length):
    if target.msa is None or not target.msa.is_file():
        raise ValueError("Mosaic requires target.msa: register a precomputed target alignment")
    length = lookup(settings, "sampling.binder_length")
    if length is not None:
        require_value(length, binder_length, "sampling.binder_length")
    seconds = slurm_walltime_seconds(resources["walltime"])
    config = base_config("mosaic", target, {
        "binder_length": binder_length, "jobs": 1, "designs_per_job": 1,
        "seed_base": 0, "max_runtime_hours": seconds * 0.9 / 3600,
    }, resources, version=2)
    config["runtime"] = {"scratch": str(directory / "scratch")}
    return config, {}, ("Mosaic optimizer uses its benchmarked model defaults; the default runtime budget is 90% of worker walltime.",)
