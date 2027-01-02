"""Editable parallel pipelines with explicit, reviewable scientific dependencies."""
from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from bindocracy.campaign.models import Controller
from bindocracy.config.models import ConfigModel, slurm_walltime_seconds
from bindocracy.launches.models import safe_name


class MetricDependency(ConfigModel):
    stage: str
    metric: str = Field(min_length=1)
    replicate: int = Field(default=0, ge=0, strict=True)


class Stage(ConfigModel):
    name: str
    launch: str
    source: str | None = None
    sources: list[str] = Field(default_factory=list)
    after: list[str] = Field(default_factory=list)
    structures_from: str | None = None
    metric_inputs: dict[str, MetricDependency] = Field(default_factory=dict)
    deadline_seconds: int = Field(gt=0, strict=True)

    @field_validator("name", "launch")
    @classmethod
    def names(cls, value: str) -> str:
        return safe_name(value)

    @model_validator(mode="after")
    def source_selection(self):
        if self.source is not None and self.sources:
            raise ValueError("Choose source or sources, not both")
        for label, values in (("sources", self.sources), ("after", self.after)):
            if len(values) != len(set(values)):
                raise ValueError(f"Stage {self.name}: duplicate {label} references")
            for value in values:
                safe_name(value)
        if "source" in self.sources or "source" in self.after:
            raise ValueError("sources and after must name pipeline stages, not the external source")
        return self

    @field_validator("metric_inputs")
    @classmethod
    def aliases(cls, value):
        if any(not alias.strip() for alias in value):
            raise ValueError("Metric aliases must not be empty")
        return value


class Pipeline(ConfigModel):
    schema_version: Literal[1] = 1
    name: str
    source_run: str | None = Field(default=None, pattern=r"^r[0-9]{4,}$")
    selection_name: str | None = None
    concurrency: int = Field(default=1, gt=0, strict=True)
    deadline_mode: Literal["auto", "manual"] = "manual"
    queue_buffer_seconds: int = Field(default=3600, ge=0, strict=True)
    deadline_seconds: int = Field(gt=0, strict=True)
    poll_seconds: int = Field(default=15, ge=1, le=300, strict=True)
    controller: Controller
    stages: list[Stage] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def names(cls, value: str) -> str:
        return safe_name(value)

    @model_validator(mode="after")
    def dependencies(self):
        if self.selection_name is not None:
            safe_name(self.selection_name)
            if self.source_run is not None:
                raise ValueError("Choose source_run or selection_name, not both")
        if self.controller.gpus:
            raise ValueError("The persistent pipeline controller must request zero GPUs")
        if self.deadline_mode == "manual" and self.deadline_seconds >= slurm_walltime_seconds(self.controller.walltime):
            raise ValueError("Pipeline deadline_seconds must be shorter than controller.walltime")
        seen = {"source"}
        for stage in self.stages:
            if stage.name in seen:
                raise ValueError(f"Duplicate stage name: {stage.name}")
            references = [stage.source, *stage.sources, *stage.after, stage.structures_from,
                          *(item.stage for item in stage.metric_inputs.values())]
            if any(reference is not None and reference not in seen for reference in references):
                raise ValueError(f"Stage {stage.name}: dependencies must name an earlier stage or source")
            if self.deadline_mode == "manual" and stage.deadline_seconds > self.deadline_seconds:
                raise ValueError(f"Stage {stage.name}: deadline exceeds the pipeline deadline")
            seen.add(stage.name)
        return self
