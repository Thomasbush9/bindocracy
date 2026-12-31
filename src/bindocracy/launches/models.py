"""Editable campaign and launch documents, independent of execution snapshots."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator

from bindocracy.campaign.models import Site
from bindocracy.config.models import ClusterConfig, ConfigModel, CPUResourceConfig, TargetConfig
from bindocracy.config.preflight import parse_hotspots


def safe_name(value: str) -> str:
    """Validate a single filesystem identity, never a path."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError("Names must start with a letter or digit and contain only letters, digits, '_' or '-'.")
    return value


def normalize_hotspots(value, *, chain_id: str | None = None) -> tuple[str, ...]:
    """Normalize author residue IDs without interpreting them as sequence positions."""
    if not isinstance(value, (list, tuple)):
        raise ValueError("Target hotspots must be a list of residue IDs.")  # noqa: TRY004 - Pydantic validation
    residues = []
    for spot in value:
        if isinstance(spot, bool) or not isinstance(spot, (int, str)):
            raise ValueError("Target hotspots must be positive integers or author residue IDs such as A67.")  # noqa: TRY004 - Pydantic validation
        residues.append(str(spot).strip())
    parsed = parse_hotspots(tuple(residues))
    chain = chain_id.upper() if chain_id is not None else None
    if any(spot.number <= 0 or chain is not None and spot.chain and spot.chain != chain for spot in parsed):
        raise ValueError("Target hotspots must name positive residues on target.chain_id.")
    return tuple(f"{spot.chain or chain or ''}{spot.number}" for spot in parsed)


class CampaignDocument(ConfigModel):
    schema_version: Literal[1] = 1
    name: str
    target: TargetConfig
    project_config: Path
    site: Site | None = None
    cluster: ClusterConfig | None = None
    resources: CPUResourceConfig
    tools: dict[str, dict] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def campaign_name(cls, value: str) -> str:
        return safe_name(value)

    @field_validator("target", mode="before")
    @classmethod
    def author_hotspots(cls, value):
        if isinstance(value, TargetConfig):
            value = value.model_dump()
        if not isinstance(value, dict):
            return value
        value = dict(value)
        value["hotspots"] = normalize_hotspots(value.get("hotspots", ()), chain_id=value.get("chain_id", ""))
        return value

    @field_validator("site")
    @classmethod
    def cpu_controller(cls, value: Site | None) -> Site | None:
        if value is not None and value.controller.gpus != 0:
            raise ValueError("The campaign controller must request zero GPUs; configure worker GPUs separately.")
        return value

    def require_execution(self) -> None:
        if self.cluster is None or self.site is None:
            raise ValueError(
                "Configure cluster and site in campaign.yaml or your user configuration before creating "
                "or executing runs: cluster.account, cluster.default_partition and site.controller "
                "must name real Slurm resources. Empty campaign creation and results inspection "
                "do not need scheduler settings."
            )


class LaunchConfig(ConfigModel):
    schema_version: Literal[1] = 1
    tool: str
    stage: Literal["design", "score"] = "design"
    binder_length: int | None = Field(default=None, gt=0, strict=True)
    hotspots: tuple[str, ...] | None = None
    cluster: ClusterConfig
    resources: CPUResourceConfig
    settings: dict = Field(default_factory=dict)

    @field_validator("hotspots", mode="before")
    @classmethod
    def author_hotspots(cls, value):
        return None if value is None else normalize_hotspots(value)

    @model_validator(mode="after")
    def stage_settings(self):
        if self.stage == "design" and self.binder_length is None:
            raise ValueError("Design launches require an explicit positive binder_length.")
        if self.stage == "score" and self.binder_length is not None:
            raise ValueError("Score launches inherit candidates from a source run, not binder_length.")
        return self
