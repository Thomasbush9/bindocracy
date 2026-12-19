"""Versioned, explicit installation recipes; a recipe is trusted executable input."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Annotated, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)


class RecipeModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def secure_url(value: str, *, allow_query: bool = False) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or (parsed.query and not allow_query) or parsed.fragment
            or any(ord(char) < 33 for char in value) or "\\" in value):
        raise ValueError("URLs must use HTTPS without embedded credentials, fragments or whitespace; recipe URLs cannot contain queries")
    return value


def relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/"))
            or "\\" in value or ":" in value or any(ord(char) < 32 for char in value)):
        raise ValueError("Expected a nonempty relative POSIX path without traversal")
    return value


Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Revision = Annotated[str, Field(pattern=r"^[a-f0-9]{40}$")]


class License(RecipeModel):
    name: str = Field(min_length=1)
    url: str
    acceptance_required: bool
    notes: str = ""

    _url = field_validator("url")(secure_url)


class Source(RecipeModel):
    url: str
    revision: Revision
    evidence: str = Field(min_length=1)

    _url = field_validator("url")(secure_url)


class LocalAsset(RecipeModel):
    id: Name
    type: Literal["local"]
    kind: Literal["sif", "file", "directory"]
    locations: list[str] = Field(default_factory=list)
    bundled: str | None = None

    @field_validator("bundled")
    @classmethod
    def valid_bundled(cls, value: str | None) -> str | None:
        return relative_path(value) if value is not None else None

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        if self.bundled is None:
            data.pop("bundled", None)
        return data

    @field_validator("locations")
    @classmethod
    def valid_locations(cls, values: list[str]) -> list[str]:
        return [relative_path(value) for value in values]


class DownloadAsset(RecipeModel):
    id: Name
    type: Literal["download"]
    kind: Literal["sif", "file"]
    path: str
    url: str
    sha256: Digest
    executable: bool = False

    _url = field_validator("url")(secure_url)
    _path = field_validator("path")(relative_path)

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        if not self.executable:
            data.pop("executable", None)
        return data


class ArchiveAsset(RecipeModel):
    id: Name
    type: Literal["archive"]
    kind: Literal["directory"] = "directory"
    path: str
    url: str
    sha256: Digest
    strip_prefix: str
    max_files: int = Field(gt=0, le=1_000_000)
    max_bytes: int = Field(gt=0)

    _url = field_validator("url")(secure_url)
    _path = field_validator("path")(relative_path)

    @field_validator("strip_prefix")
    @classmethod
    def valid_prefix(cls, value: str) -> str:
        # Empty explicitly means a flat archive, e.g. official AF2 parameters.
        return relative_path(value) if value else value


class BuildAsset(RecipeModel):
    id: Name
    type: Literal["build"]
    kind: Literal["sif"] = "sif"
    path: str
    repository: str
    revision: Revision
    definition: str
    definition_contents: str | None = Field(default=None, min_length=1)
    build_files: dict[str, str] = Field(default_factory=dict)

    @field_validator("build_files")
    @classmethod
    def valid_build_files(cls, value: dict[str, str]) -> dict[str, str]:
        for destination, resource in value.items():
            relative_path(destination)
            relative_path(resource)
            if ".git" in PurePosixPath(destination).parts:
                raise ValueError("Build files must not modify Git metadata")
        return value

    _url = field_validator("repository")(secure_url)
    _paths = field_validator("path", "definition")(relative_path)

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        data = handler(self)
        if self.definition_contents is None:
            data.pop("definition_contents", None)
        if not self.build_files:
            data.pop("build_files", None)
        return data


Asset = Annotated[LocalAsset | DownloadAsset | ArchiveAsset | BuildAsset, Field(discriminator="type")]


class DirectoryBinding(RecipeModel):
    directory: str

    _path = field_validator("directory")(relative_path)


class Recipe(RecipeModel):
    schema_version: Literal[1]
    id: Name
    version: Name
    tool: str
    description: str = Field(min_length=1)
    license: License
    source: Source | None = None
    assets: list[Asset] = Field(min_length=1)
    bindings: dict[str, str | DirectoryBinding] = Field(min_length=1)
    settings: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_mapping(self) -> Recipe:
        from bindocracy.onboarding.templates import runtime_fields
        from bindocracy.tools import registered_tools

        if self.tool not in registered_tools():
            raise ValueError(f"Unknown plugin: {self.tool}")
        fields = {field.path: field for field in runtime_fields(self.tool)}
        assets = {asset.id: asset for asset in self.assets}
        if len(assets) != len(self.assets):
            raise ValueError("Asset IDs must be unique")
        paths = [asset.path for asset in self.assets if asset.type != "local"]
        for index, path in enumerate(paths):
            if path == "installation.json" or path.startswith("installation.json/"):
                raise ValueError("installation.json is reserved")
            if any(path == other or path.startswith(other + "/") or other.startswith(path + "/")
                   for other in paths[index + 1:]):
                raise ValueError("Asset output paths must not overlap")
        if set(self.bindings) & set(self.settings):
            raise ValueError("Bindings and settings must not overlap")
        bound = set()
        for key, binding in self.bindings.items():
            if key not in fields or fields[key].kind == "text":
                raise ValueError(f"Not a plugin runtime path setting: {key}")
            if isinstance(binding, DirectoryBinding):
                children = {asset.id for asset in self.assets if asset.type != "local"
                            and asset.path.startswith(binding.directory + "/")}
                if fields[key].kind != "directory" or not children:
                    raise ValueError(f"Directory binding {key} requires downloaded/built children")
                bound.update(children)
                continue
            if binding not in assets:
                raise ValueError(f"Unknown bound asset: {binding}")
            expected = "directory" if assets[binding].kind == "directory" else "file"
            if fields[key].kind != expected:
                raise ValueError(f"Asset {binding} has the wrong kind for {key}")
            if key.endswith("container") and assets[binding].kind != "sif":
                raise ValueError(f"Container binding {key} requires a SIF asset")
            bound.add(binding)
        if set(assets) - bound:
            raise ValueError("Every asset must have a runtime binding")
        for key in self.settings:
            if key not in fields or fields[key].kind != "text":
                raise ValueError(f"Not a plugin runtime text setting: {key}")
        return self


def load_recipe(path: Path) -> Recipe:
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise ValueError("Invalid recipe YAML; inspect the local document") from error
    try:
        return Recipe.model_validate(data)
    except ValidationError as error:
        # Pydantic's normal string includes input values, potentially a rejected
        # URL credential. Return locations/messages, never echo those inputs.
        messages = [f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
                    for item in error.errors(include_input=False, include_context=False)]
        raise ValueError("Invalid installation recipe:\n" + "\n".join(messages)) from error
