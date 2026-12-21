"""Build allocation recommendations, separate from immutable acquisition receipts."""
from functools import cache
from importlib.resources import files

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from bindocracy.config.models import slurm_walltime_seconds

from .schema import Recipe


class BuildResources(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    cpus: int = Field(default=8, gt=0)
    memory_gb: int = Field(default=16, gt=0)
    walltime: str = "02:00:00"
    note: str = "Planning recommendation, not a measured minimum or guaranteed build duration."

    @field_validator("walltime")
    @classmethod
    def positive_walltime(cls, value: str) -> str:
        if slurm_walltime_seconds(value) <= 0:
            raise ValueError("Build walltime must be positive")
        return value


@cache
def _metadata() -> dict:
    return yaml.safe_load(files("bindocracy.provisioning").joinpath("catalog.yaml").read_text())


def build_resources(recipe: Recipe, *, cpus: int | None = None,
                    memory_gb: int | None = None, walltime: str | None = None) -> BuildResources:
    metadata = _metadata()
    entry = metadata["recipes"].get(recipe.id)
    defaults = (metadata["tools"][recipe.tool].get("build_resources", {})
                if entry and entry["tool"] == recipe.tool else {})
    overrides = {key: value for key, value in
                 (("cpus", cpus), ("memory_gb", memory_gb), ("walltime", walltime))
                 if value is not None}
    return BuildResources.model_validate({**defaults, **overrides})
