"""Everything the harness needs to know about one tool, in one object.

A tool is four decisions the generic machinery cannot make for it: how its
config validates, how many tasks a run splits into, what command runs one task,
and how to read the result. Binder generators may additionally opt into native
campaign authoring; that hook never participates in executing an existing run.

Adding a tool is one module implementing this, plus one line in the registry.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from bindocracy.onboarding.templates import GeneratorTemplate

from bindocracy.adapters.base import OutputAdapter
from bindocracy.config.load import LoadedConfigs, load_pair
from bindocracy.config.models import GeneralConfig, ToolConfig
from bindocracy.runs.launch import LaunchSpec
from bindocracy.runs.manifest import RunManifest, ToolPlan


class ToolPlugin(ABC):
    # Opt-in authoring is separate from execution; evaluators have no template.
    authoring: GeneratorTemplate | None = None
    tool: str
    config_type: type[ToolConfig]
    adapter_type: type[OutputAdapter]

    def load(self, general_path: str | Path, model_path: str | Path) -> LoadedConfigs:
        """Validate a general + model pair and run this tool's preflight."""
        loaded = load_pair(general_path, model_path, self.config_type, self.preflight)
        resolved = self.resolve(loaded)
        return loaded if resolved is loaded.model else replace(loaded, model=resolved)

    def resolve(self, loaded: LoadedConfigs) -> Any:
        """Fold externally referenced content into the config that gets stored.

        A config that only *names* a file leaves the database insufficient: the
        stored JSON says where the science was, not what it was, and editing
        that file changes the run without changing model_config_id. A tool with
        such a reference returns a config with the content folded in. The
        default returns the config unchanged.
        """
        return loaded.model

    def adapter(self) -> OutputAdapter:
        return self.adapter_type()

    def configs_of(self, manifest: RunManifest) -> tuple[GeneralConfig, Any]:
        """Rebuild this run's configs from the manifest, never from live YAML.

        The manifest carries both documents whole. Reading them back is what
        makes a launch depend on the run that was planned rather than on
        whatever the authored file happens to say now.
        """
        return (
            GeneralConfig.model_validate(manifest.config.general_config_json),
            self.config_type.model_validate(manifest.config.model_config_json),
        )

    @abstractmethod
    def preflight(self, general: GeneralConfig, model: Any) -> Any:
        """Check what this tool needs from the environment before any GPU work."""

    @abstractmethod
    def tool_plan(self, loaded: LoadedConfigs) -> ToolPlan:
        """Task count, per-task output name, and the inputs worth archiving."""

    @abstractmethod
    def launch_spec(self, manifest: RunManifest, task_id: int) -> LaunchSpec:
        """The argv, environment, resources, and expected outputs of one task.

        Takes the manifest alone: a planned run must launch what it was planned
        with, even if the authored YAML has changed since.
        """

    @abstractmethod
    def resources(self, loaded: LoadedConfigs) -> dict[str, Any]:
        """Slurm resources, resolvable before a run manifest exists."""
