"""Opt-in terminal manager; acquisition always runs through the public CLI."""
from __future__ import annotations

import asyncio
import json
import os
import shlex
import sys
from collections import deque
from contextlib import nullcontext
from pathlib import Path

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.theme import Theme
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Select,
    SelectionList,
    Static,
    Tab,
    Tabs,
)

from bindocracy.onboarding import project as project_api
from bindocracy.onboarding.environment import cache_path, initialize, user_config_path
from bindocracy.onboarding.project import Project
from bindocracy.onboarding.templates import lookup, runtime_fields
from bindocracy.runs.msa import MsaConfig

from .batch import Batch, Job, JobSpec, command_result, stop_process
from .catalog import _requirements_text, catalog_report
from .cli import _recipe, _recipes
from .discovery import AssetDiscoveryError, discover_assets
from .gpu_test import describe_plan, gpu_test_plan, plan_digest
from .install import _check_asset, _linked_directory, _lock, _merge_missing, _put
from .layout import installation_root, managed_content
from .resources import build_resources
from .schema import DirectoryBinding, Recipe
from .setup import _prepare_inputs
from .storage import estimate_storage, format_storage_estimate
from .weights import weight_bundles, weight_status

# Stable field IDs also identify inline validation messages.
_PROJECT_FIELDS = (
    ("project_dir", "project-dir", "Project directory", str),
    ("images_dir", "images-dir", "Image / installation directory", str),
    ("cluster.account", "account", "GPU account", str),
    ("cluster.default_partition", "partition", "GPU partition", str),
    ("site.controller.account", "controller-account", "CPU controller account (blank: GPU account)", str),
    ("site.controller.partition", "controller-partition", "CPU controller partition", str),
    ("site.controller.cpus", "controller-cpus", "Controller CPUs", int),
    ("site.controller.memory_gb", "controller-memory", "Controller RAM (GiB)", int),
    ("site.controller.walltime", "controller-walltime", "Controller walltime", str),
    ("site.max_workers", "max-workers", "Maximum workers", int),
    ("site.max_total_gpus", "max-gpus", "Maximum total GPUs", int),
)


_MSA_FIELDS = (
    ("container", "msa-container", "Container image (.sif) with GPU ColabFold search"),
    ("database", "msa-database", "Existing GPU-prepared MMseqs database directory"),
    ("cache", "msa-cache", "Existing alignment cache directory (not model weights)"),
    ("resources.cpus", "msa-cpus", "Search CPUs"),
    ("resources.memory_gb", "msa-memory", "Search RAM (GiB)"),
    ("resources.walltime", "msa-walltime", "Search walltime (HH:MM:SS)"),
    ("uniref_db", "msa-uniref", "UniRef database prefix"),
    ("environment_db", "msa-environment", "Environmental database prefix"),
)


def _initial_state(config: Path | None, project_dir: Path | None, overrides: dict):
    """Read partial documents using setup's own path-origin and overlay rules."""
    source = Path(config).expanduser().resolve() if config is not None else None
    if source is None:
        if project_dir is None:
            source = project_api.find_project()
        elif (Path(project_dir).expanduser() / project_api.CONFIG_NAME).is_file():
            source = project_api.find_project(project_dir)
    data = project_api._setup_paths(project_api._read_yaml(source), source.parent) if source else {}
    base = source.parent if source else Path.cwd()
    if project_dir is not None:
        data["project_dir"] = Path(project_dir).expanduser().absolute()
    for key, value in overrides.items():
        project_api._put(data, key, value)
    destination = Path(data.get("project_dir") or base).expanduser()
    previous = destination / project_api.CONFIG_NAME
    if previous.is_file() and previous != source:
        data = project_api._overlay(project_api._setup_paths(project_api._read_yaml(previous), previous.parent), data)
    project = None
    if source is not None and not overrides and (project_dir is None or destination == source.parent):
        try:
            project, source = project_api.load_project(source, validate_installation=False)
        except ValueError:
            # A partial configuration belongs in the editable setup form.
            pass
    defaults = {
        "project_dir": str(destination), "images_dir": str(destination / "images"),
        "site.controller.cpus": 1, "site.controller.memory_gb": 2,
        "site.controller.walltime": "02:00:00", "site.max_workers": 1, "site.max_total_gpus": 1,
    }
    values = {key: str(lookup(data, key) if lookup(data, key) not in (None, "") else defaults.get(key, ""))
              for key, _, _, _ in _PROJECT_FIELDS}
    return source, project, values


def _save_project(config: Path | None, project_dir: Path | None, overrides: dict,
                  saved: Path | None):
    # General settings must not overwrite a tool registration completed while
    # the form was open. setup reads the latest document inside the same lock.
    with _lock(saved.parent, ".tools-install.lock", wait=True) if saved else nullcontext():
        return project_api.setup(config, project_dir, interactive=False, overrides=overrides)


def _inputs(recipe: Recipe, config: Path, *, link: bool, directory: Path | None,
            assets: dict[str, Path], settings: dict[str, str]):
    if link:
        return _prepare_inputs(recipe, config, link=True, directory=directory, assets=assets,
                               settings=settings, interactive=False)
    # Installation discovers only local prerequisites, never substitutes a local
    # checkpoint for a pinned download or inherits provenance from a partial match.
    local = [asset for asset in recipe.assets if asset.type == "local"]
    local_ids = {asset.id for asset in local}
    supplied = {key: value for key, value in assets.items() if key in local_ids}
    if local_ids - supplied.keys():
        project, _ = project_api.load_project(config, validate_installation=False)
        prerequisites = recipe.model_copy(update={
            "assets": local,
            "bindings": {key: value for key, value in recipe.bindings.items()
                         if isinstance(value, str) and value in local_ids},
            "settings": {},
        })
        supplied, _ = discover_assets(prerequisites, directory or project.images_dir, supplied,
                                      registered=project.tools.get(recipe.tool, {}))
    return supplied, settings


class SetupApp(App[tuple[Project, Path, list[dict]] | None]):
    """Interactive project setup and repeatable tool management.

    ``operation`` is the current asyncio task, ``process`` is the owned child,
    and ``completed`` contains only validated successful registrations. Tests and
    terminal drivers may await the task; no polling of subprocesses is necessary.
    """

    TITLE = "Bindocracy · Tools"
    CSS = """
    Screen { background: $background; color: $foreground; }
    Header { background: $surface; color: $primary; text-style: bold; }
    Footer { background: $surface; }
    #project-form, #manager { height: 1fr; padding: 0 1; }
    #inventory { height: 1fr; layout: horizontal; }
    #tool-list { width: 1fr; height: 1fr; }
    #tool-table { height: 1fr; min-height: 5; border: round #556d59; }
    #details { width: 42; height: 1fr; border: round #6c6c4b; padding: 0 1; }
    #inventory.narrow { layout: vertical; }
    #inventory.narrow #details { width: 1fr; height: auto; max-height: 6; }
    #tool-form { height: 1fr; border: round #5c588d; padding: 0 1; }
    DataTable > .datatable--cursor { background: #805252; color: $primary; text-style: bold; }
    DataTable > .datatable--header { background: $surface; color: $primary; }
    Input { border: round $text-muted; background: $surface; }
    Input:focus { border: round $secondary; }
    Button { border: round $text-muted; background: $surface; color: $foreground; }
    Button.-primary { background: $surface; color: $secondary; }
    Button:focus { border: round $secondary; text-style: bold; }
    Button:disabled { color: $text-disabled; border: round $text-disabled; }
    Label { color: $foreground; }
    #checklist, #preview { color: $foreground; }
    #definition, #preview, #checklist, #requirements-help, #outcome {
        height: auto; margin-bottom: 1;
    }
    #step-title { color: $primary; text-style: bold; height: auto; margin: 0 1; }
    #status { height: auto; max-height: 3; padding: 0 1; }
    #status.error, #weight-status.error, #msa-feedback.error, .field-error { color: $error; }
    #status.success, #weight-status.success, #msa-feedback.success { color: $success; }
    #msa-form, #gpu-form { height: 1fr; border: round #5c588d; padding: 0 1; }
    #gpu-preview, #gpu-feedback, #operation-error { height: auto; margin: 1 0; }
    #operation-error, #gpu-feedback.error { color: $error; }
    #gpu-feedback.success { color: $success; }
    #msa-feedback { height: auto; margin: 1 0; }
    #status.warning, #weight-status.warning { color: $warning; }
    #logs { height: 6; }
    #technical { height: auto; max-height: 9; }
    #batch-toolbar { height: 3; }
    #batch-toolbar Button { min-width: 8; width: auto; margin-right: 1; }
    #batch-summary, #batch-detail { height: auto; }
    #batch-table { height: 8; }
    #batch-log { height: 8; }
    #weight-selection { height: 8; }
    #actions { height: 3; padding: 0 1; }
    #actions Button { min-width: 8; width: auto; margin-right: 1; }
    #asset-fields, #text-fields, .field-row, .section { height: auto; }
    Label, .field-error { height: auto; }
    Input, Select { height: 3; margin: 0; }
    Checkbox { height: auto; }
    Collapsible { padding: 0; margin: 0; }
    Input.invalid { border: tall $error; }
    .hint { color: $text-muted; height: auto; }
    """
    BINDINGS = (
        Binding("ctrl+f", "search", "Search"),
        Binding("f6", "preview", "Check", show=False),
        Binding("escape", "back", "Back / cancel"),
        Binding("ctrl+q,ctrl+c", "quit", "Quit", priority=True),
    )

    def __init__(self, config: Path | None = None, project_dir: Path | None = None,
                 overrides: dict | None = None):
        super().__init__()
        self.register_theme(Theme(
            name="bindocracy-btop", primary="#eeeeee", secondary="#77ca9b",
            accent="#dc4c4c", foreground="#cccccc", background="#000000",
            surface="#111111", panel="#111111", success="#77ca9b",
            warning="#cbc06c", error="#dc4c4c",
            variables={"text-muted": "#555555", "text-disabled": "#555555"},
        ))
        self.theme = "bindocracy-btop"
        self.config = config
        self.user_environment = config is not None and config.resolve() == user_config_path().resolve()
        self.project_dir = project_dir
        self.overrides = dict(overrides or {})
        self.project: Project | None = None
        self.project_path: Path | None = None
        self.completed: list[dict] = []
        self.report: dict = {"tools": [], "recipes": []}
        self.recipes: dict[str, Recipe] = {}
        self.selected_tool: str | None = None
        self.recipe: Recipe | None = None
        self.recipe_key: str | None = None
        self.asset_fields: dict[str, str] = {}
        self.text_fields: dict[str, str] = {}
        self._discovered_assets: dict[str, str] = {}
        self._inherited_text: dict[str, str] = {}
        self._registered_text: dict[str, str] = {}
        self.operation: asyncio.Task | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.cancel_requested = False
        self.busy = False
        self.status_text = "Loading project…"
        self.stderr = deque(maxlen=256)
        self.last_command: list[str] | None = None
        self._io_task: asyncio.Future | None = None
        self._stop_lock = asyncio.Lock()
        self._closing = False
        self.step = "project"
        self.gpu_plan: dict | None = None
        self.checked = False
        self._updating_inputs = False
        self._mounting_recipe = False
        self._field_issues: dict[str, str] = {}
        self.batch = Batch(changed=self._batch_changed, prepare=self._prepare_batch_job,
                           validate=self._validate_batch_job)
        self._batch_selected: int | None = None
        self._batch_log_version = 0
        self._weight_reviews: deque[str] = deque()

    def compose(self) -> ComposeResult:
        yield Header()
        yield Tabs(Tab("General configuration", id="general-tab"),
                   Tab("Tools", id="tools-tab", disabled=True), id="sections")
        yield Static("General configuration", id="step-title", markup=False)
        with VerticalScroll(id="project-form"):
            yield Static(
                f"User configuration: {self.config}" if self.user_environment
                else "Where should Bindocracy store your project and tools?",
                classes="hint", markup=False)
            with Vertical(id="project-location", classes="field-row"):
                yield Label("Project directory")
                yield Input(id="project-dir")
            yield Label("Shared asset cache" if self.user_environment else "Image / installation directory")
            yield Input(id="images-dir")
            yield Static(
                "Default storage for tools across campaigns. Changing it does not move existing assets.",
                classes="hint", markup=False)
            yield Static("", id="cache-override", classes="hint", markup=False)
            with Collapsible(title="Optional scheduler defaults", id="execution-settings",
                             collapsed=self.user_environment):
                yield Static("Not needed to browse or link tools.", classes="hint")
                for _, identifier, label, _ in _PROJECT_FIELDS[2:6]:
                    yield Label(label)
                    yield Input(id=identifier)
                with Collapsible(title="Advanced cluster defaults", collapsed=True):
                    for _, identifier, label, _ in _PROJECT_FIELDS[6:]:
                        yield Label(label)
                        yield Input(id=identifier)
        with Vertical(id="manager"):
            with Horizontal(id="batch-toolbar"):
                yield Button("Queue (0)", id="show-queue")
                yield Button("Browse tools", id="batch-browse")
            with VerticalScroll(id="batch-form"):
                yield Static(
                    "Review each tool's recipe/settings or each model's license, then Add to queue. "
                    "Start queue launches independent CLI jobs. Browse and configure while they run.",
                    classes="hint", markup=False)
                yield Label("Maximum concurrent jobs (1–32; lowering waits for running jobs)")
                yield Input("2", id="batch-concurrency", type="integer")
                yield Button("Start queue / apply limit", id="batch-start", variant="primary")
                yield Static("", id="batch-summary", markup=False)
                yield DataTable(id="batch-table", cursor_type="row")
                yield Static("Select a job for its reviewed settings, errors and logs.",
                             id="batch-detail", markup=False)
                yield RichLog(id="batch-log", markup=False, max_lines=1000, wrap=True)
                yield Button("Cancel selected job", id="batch-cancel")
                yield Button("Cancel all jobs", id="batch-cancel-all")
            with Vertical(id="inventory"):
                with Vertical(id="tool-list"):
                    yield Input(placeholder="Search tools, models or installation options…", id="search")
                    yield DataTable(id="tool-table", cursor_type="row")
                yield Static("Select a tool", id="details", markup=False)
            with VerticalScroll(id="tool-form"):
                with Vertical(id="configure", classes="section"):
                    yield Label("How would you like to add this tool?")
                    yield Select([("Link existing installation", "link"),
                                  ("Install new", "install")],
                                 value="link", allow_blank=False, id="mode")
                    with Vertical(id="recipe-choice", classes="section"):
                        yield Label("Installation option")
                        yield Select([], id="recipe", prompt="Choose an option")
                    yield Static("", id="requirements-help", markup=False)
                    with Vertical(id="replacement-section", classes="section"):
                        yield Checkbox("Replace this tool's project registration", id="replace-registration")
                        yield Static(
                            "Old assets and campaigns stay unchanged. Future launches use the new settings.",
                            classes="hint", markup=False)
                    with Vertical(id="directory-section", classes="section"):
                        yield Label("Container image (.sif), asset folder, or previous project")
                        yield Input(id="directory", placeholder="/shared/images or /shared/images/tool.sif")
                        yield Static("", id="directory-error", classes="field-error", markup=False)
                    with Vertical(id="destination-section", classes="section"):
                        yield Label("Install into")
                        yield Input(id="root")
                    yield Static("", id="checklist", markup=False)
                    with Vertical(id="asset-fields"):
                        pass
                    with Vertical(id="text-fields"):
                        pass
                    with Collapsible(title="Advanced settings", id="advanced", collapsed=True):
                        yield Static(
                            "A recipe is a maintainer's installation specification, not a campaign config. "
                            "Supported tools already include one; no YAML is needed to link them.",
                            classes="hint")
                        yield Input(placeholder="Custom installation specification (.yaml)", id="recipe-path")
                        yield Button("Load recipe", id="load-recipe")
                        yield Button("Edit all file paths", id="edit-paths")
                        with Vertical(id="build-settings", classes="section"):
                            yield Label("Container builder")
                            yield Input("singularity", id="builder")
                            yield Checkbox("Use fakeroot", id="fakeroot")
                            yield Checkbox("Build on THIS machine, not Slurm", id="local-build")
                            yield Label("Build CPUs")
                            yield Input("8", id="build-cpus")
                            yield Label("Build memory (GiB)")
                            yield Input("16", id="build-memory")
                            yield Label("Build walltime")
                            yield Input("02:00:00", id="build-walltime")
                            yield Static("", id="build-note", classes="hint", markup=False)
                with Vertical(id="review", classes="section"):
                    yield Static("", id="preview", markup=False)
                    yield Static("", id="license-terms", markup=False)
                    yield Checkbox("I accept the displayed license terms", id="accept-license")
                    yield Checkbox("I approve this source build on the displayed resources", id="allow-build")
                    yield Button("Add reviewed tool to queue", id="queue-tool")
                with Collapsible(title="Tool details and sources", id="tool-details", collapsed=True):
                    yield Static("", id="tool-info", markup=False)
                    yield Static("", id="definition", markup=False)
                yield Static("", id="outcome", markup=False)
                yield Static("", id="operation-error", markup=False)
            with VerticalScroll(id="gpu-form"):
                yield Static("", id="gpu-preview", markup=False)
                yield Checkbox("I approve this one-GPU runtime test", id="gpu-approve")
                yield Static("", id="gpu-feedback", markup=False)
            with VerticalScroll(id="msa-form"):
                yield Static(
                    "Link existing assets only. Nothing downloaded, built or submitted.",
                    classes="hint", markup=False)
                for _, identifier, label in _MSA_FIELDS[:3]:
                    yield Label(label)
                    yield Input(id=identifier)
                yield Static(
                    "Ask your cluster administrator for the GPU-ready database. "
                    "New searches need writable cache space; completed alignments can be reused.",
                    classes="hint", markup=False)
                with Collapsible(title="Search resources and database options", id="msa-advanced", collapsed=True):
                    yield Static("", id="msa-cluster", markup=False)
                    for _, identifier, label in _MSA_FIELDS[3:]:
                        yield Label(label)
                        yield Input(id=identifier)
                    yield Label("Container runtime")
                    yield Select([(name, name) for name in ("auto", "singularity", "apptainer")],
                                 value="auto", allow_blank=False, id="msa-runtime")
                    yield Checkbox("Search environmental sequences too", value=True, id="msa-use-env")
                yield Static("", id="msa-feedback", markup=False)
            with VerticalScroll(id="weights-form"):
                yield Label("Model data · no container build or GPU submission")
                with Collapsible(title="Select multiple models", id="weight-bulk", collapsed=True):
                    yield SelectionList(*[(name, name) for name in weight_bundles()],
                                        id="weight-selection")
                    yield Button("Select all models", id="weights-select-all")
                    yield Button("Review selected models", id="weights-review-selected")
                    yield Static("Each model needs its own destination and license review before queuing.",
                                 classes="hint", markup=False)
                yield Select([(name, name) for name in weight_bundles()],
                             value="boltz2", allow_blank=False, id="weight-model")
                yield Static("", id="weight-status", markup=False)
                yield Static("", id="weight-info", markup=False)
                yield Label("Weights directory (models are added; existing files are never overwritten)")
                yield Input(id="weight-directory")
                yield Label("Use weights with")
                yield Select([("Structure scorer", "scorer"), ("Mosaic design", "mosaic")],
                             value="scorer", allow_blank=False, id="weight-tool")
                yield Checkbox("I accept these model and auxiliary-data license terms", id="weight-license")
                yield Checkbox("Change this registered tool to this weights directory", id="weight-replace")
                yield Button("Add reviewed model to queue", id="queue-weight")
                yield Static(
                    "A compatible image is still required. If the tool is not registered, "
                    "download first, then link its image and this weights folder. "
                    "Chai-1 downloads its weights during Install new; AF3 requires authorized files.",
                    classes="hint", markup=False)
        yield Static(self.status_text, id="status", markup=False)
        with Collapsible(title="Technical details", id="technical", collapsed=True):
            yield RichLog(id="logs", markup=False, max_lines=1000, wrap=True)
        with Horizontal(id="actions"):
            yield Button("Back", id="back")
            yield Button("Save settings" if self.user_environment else "Save project",
                         id="save-project", variant="primary")
            yield Button("Continue", id="choose-tool", variant="primary")
            yield Button("Model weights", id="weights")
            yield Button("MSA setup", id="msa")
            yield Button("GPU test", id="gpu-test")
            yield Button("Run GPU test", id="gpu-run", variant="primary")
            yield Button("Check and save", id="msa-save", variant="primary")
            yield Button("Download weights", id="weights-download", variant="primary")
            yield Button("Check installation", id="preview-inputs", variant="primary")
            yield Button("Register tool", id="use-existing", variant="primary")
            yield Button("Install and register", id="install", variant="primary")
            yield Button("Cancel", id="cancel")
            yield Button("Add another tool", id="another", variant="primary")
            yield Button("Done", id="done")
        yield Footer()

    def _show_step(self, step: str) -> None:
        self.step = step
        tabs = self.query_one("#sections", Tabs)
        tabs.get_tab("tools-tab").disabled = self.project is None
        with tabs.prevent(Tabs.TabActivated):
            tabs.active = "general-tab" if step == "project" else "tools-tab"
        title = {"project": "General configuration" if self.user_environment else "Project setup",
                 "browse": "1 · Choose a tool",
                 "configure": "2 · Locate files or choose an installation",
                 "review": "3 · Review and confirm", "running": "Adding tool…",
                 "success": "Tool registered", "weights": "Model weights",
                 "queue": "Installation and model download queue",
                 "weights-running": "Downloading model weights…",
                 "msa": "Target MSA · existing cluster assets",
                 "msa-running": "Checking MSA assets…",
                 "gpu": "GPU runtime · review before submission",
                 "gpu-running": "GPU runtime test · waiting for Slurm"}[step]
        if self.recipe and step in {"configure", "review", "running", "success"}:
            title += f" — {self.recipe.tool}"
        self.query_one("#step-title", Static).update(title)
        self.query_one("#project-form").display = step == "project"
        self.query_one("#manager").display = step != "project"
        self.query_one("#inventory").display = step == "browse"
        self.query_one("#batch-form").display = step == "queue"
        self.query_one("#batch-toolbar").display = step not in {
            "running", "weights-running", "msa-running", "gpu-running"}
        self.query_one("#tool-form").display = step in {"configure", "review", "running", "success"}
        self.query_one("#weights-form").display = step in {"weights", "weights-running"}
        self.query_one("#msa-form").display = step in {"msa", "msa-running"}
        self.query_one("#gpu-form").display = step in {"gpu", "gpu-running"}
        self.query_one("#configure").display = step == "configure"
        self.query_one("#review").display = step in {"review", "running"}
        self.query_one("#outcome").display = step == "success"
        self.query_one("#tool-details").display = step in {"configure", "review"}
        link = self.query_one("#mode", Select).value == "link"
        visible = {
            "back": step in {"configure", "review", "weights", "msa", "gpu", "queue"},
            "gpu-test": step in {"browse", "success"},
            "gpu-run": step == "gpu",
            "weights": step == "browse", "weights-download": step == "weights",
            "msa": step == "browse", "msa-save": step == "msa",
            "save-project": step == "project", "choose-tool": step == "browse",
            "preview-inputs": step == "configure" and self.recipe is not None,
            "use-existing": step == "review" and link,
            "install": step == "review" and not link,
            "cancel": step in {"running", "weights-running", "msa-running", "gpu-running"}, "another": step == "success",
            "done": step in {"browse", "success", "queue"} or (step == "project" and self.project is not None),
        }
        for identifier, show in visible.items():
            self.query_one(f"#{identifier}").display = show
        self.query_one("#choose-tool").disabled = self.selected_tool is None

    @on(Tabs.TabActivated, "#sections")
    async def section_changed(self, event: Tabs.TabActivated) -> None:
        if self.busy or event.tab.id != self.query_one("#sections", Tabs).active:
            return
        if event.tab.id == "general-tab":
            self.checked = False
            self._show_step("project")
            self._status("Edit shared settings, then Save settings." if self.user_environment
                         else "Edit project defaults, then Save project.")
        elif self.step == "project":
            await self.action_search()

    @on(Button.Pressed, "#choose-tool")
    def choose_tool(self) -> None:
        if self.selected_tool and not self.busy:
            self._show_step("configure")
            self._status("Choose Link existing or Install new. Nothing changes until confirmation.")
            self.query_one("#mode").focus()

    @on(Button.Pressed, "#back")
    async def action_back(self) -> None:
        if self.busy:
            await self.action_cancel()
        elif self.step == "project":
            await self.action_quit()
        else:
            self.checked = False
            self._show_step("configure" if self.step == "review" else "browse")
            self._status("No changes made. Adjust your selection, then check again.")

    @on(Button.Pressed, "#another")
    def another_tool(self) -> None:
        self.checked = False
        self._show_step("browse")
        self.query_one("#search").focus()
        self._status("Select another tool.")

    def on_resize(self, event: Resize) -> None:
        if self.is_mounted:
            self.query_one("#inventory").set_class(event.size.width < 100, "narrow")

    async def on_mount(self) -> None:
        self.query_one("#inventory").set_class(self.size.width < 100, "narrow")
        self.query_one("#tool-table").border_title = "┐tools┌"
        self.query_one("#details").border_title = "┐details┌"
        self.query_one("#tool-form").border_title = "┐installation┌"
        self.query_one("#project-location").display = not self.user_environment
        self._show_step("project")
        table = self.query_one("#tool-table", DataTable)
        table.add_columns("Tool", "Readiness")
        self.query_one("#batch-table", DataTable).add_columns("Job", "State", "Item")
        self._set_busy(True)
        try:
            source, project, values = await asyncio.to_thread(_initial_state, self.config, self.project_dir, self.overrides)
            self.config = source
            for key, identifier, _, _ in _PROJECT_FIELDS:
                self.query_one(f"#{identifier}", Input).value = values[key]
            if self.user_environment:
                cache = self.query_one("#images-dir", Input)
                cache.value = str(cache_path(Path(values["images_dir"])))
                cache.disabled = bool(os.environ.get("BINDOCRACY_CACHE"))
                if cache.disabled:
                    self.query_one("#cache-override", Static).update(
                        "BINDOCRACY_CACHE controls this path. Unset it and reopen to edit the saved cache.")
            self.recipes = await asyncio.to_thread(_recipes)
            if project is not None:
                self.project, self.project_path = project, source
                if self.user_environment:
                    self._show_step("project")
                    self._status("Review shared settings, or open Tools to manage installations.")
                else:
                    await self._show_manager()
            else:
                self._status("Complete the project fields, then Save project. No tools installed yet.")
        except (OSError, ValueError) as error:
            self._status(f"Project needs attention: {error}", state="error")
        finally:
            self._set_busy(False)
        if self.user_environment:
            self.query_one("#images-dir", Input).focus()

    def _status(self, text: str, *, state: str = "") -> None:
        self.status_text = text
        if not self._closing:
            widget = self.query_one("#status", Static)
            widget.set_classes(state)
            widget.update(text.splitlines()[0])
            self.query_one("#logs", RichLog).write(text)

    def _set_busy(self, value: bool) -> None:
        self.busy = value
        if self._closing:
            return
        for identifier in ("sections", "project-form", "manager", "save-project", "choose-tool",
                           "back", "preview-inputs", "use-existing", "install", "another",
                           "weights", "weights-download", "msa", "msa-save", "gpu-test", "gpu-run"):
            self.query_one(f"#{identifier}").disabled = value
        if not value:
            self.query_one("#choose-tool").disabled = self.selected_tool is None

    async def _show_manager(self) -> None:
        self.report = await asyncio.to_thread(catalog_report, self.project_path)
        if self._closing:
            return
        self._show_step("browse")
        self.query_one("#directory", Input).value = str(self.project.images_dir)
        if not self.query_one("#root", Input).value:
            self.query_one("#root", Input).value = str(installation_root(self.project))
        self._filter_tools()
        if self.report["tools"]:
            await self.select_tool(self.selected_tool or self.report["tools"][0]["id"])
        self._status("Choose a tool, then Continue. Registration checks files, not GPU execution.")

    @on(Button.Pressed, "#save-project")
    async def save_project(self) -> None:
        if self.busy:
            return
        self._set_busy(True)
        try:
            overrides = dict(self.overrides)
            previous_root = str(installation_root(self.project)) if self.project else ""
            scheduling = any(self.query_one(f"#{identifier}", Input).value.strip()
                             for identifier in ("account", "partition", "controller-account", "controller-partition"))
            if self.user_environment and not scheduling:
                overrides.update(cluster=None, site=None)
            for key, identifier, _, kind in _PROJECT_FIELDS:
                if self.user_environment and key.startswith("site.") and not scheduling:
                    continue
                value = self.query_one(f"#{identifier}", Input).value.strip()
                if self.user_environment and scheduling and key == "site.controller.account" and not value:
                    value = self.query_one("#account", Input).value.strip()
                if value:
                    overrides[key] = kind(value)
            if self.user_environment:
                self.project, self.project_path = await asyncio.to_thread(
                    initialize, config=self.config, overrides=overrides)
            else:
                self.project, self.project_path = await asyncio.to_thread(
                    _save_project, self.config, self.project_dir, overrides, self.project_path)
            root = self.query_one("#root", Input)
            if root.value in ("", previous_root):
                root.value = str(installation_root(self.project))
            self.query_one("#images-dir", Input).value = str(self.project.images_dir)
            if self.user_environment:
                self._show_step("project")
                self._status(f"Saved settings to {self.project_path}. Open Tools to manage installations.",
                             state="success")
            else:
                await self._show_manager()
        except (OSError, ValueError) as error:
            self._status(f"Project needs attention: {error}", state="error")
        finally:
            self._set_busy(False)

    @on(Input.Changed, "#search")
    def search_changed(self) -> None:
        self._filter_tools()

    def _filter_tools(self) -> None:
        query = self.query_one("#search", Input).value.casefold().strip()
        table = self.query_one("#tool-table", DataTable)
        table.clear()
        recipe_matches = {
            entry["tool"] for entry in self.report["recipes"]
            if query in " ".join(entry.get(key, "") for key in
                                 ("id", "display_name", "description")).casefold()
        }
        for row in self.report["tools"]:
            if row["id"] in recipe_matches or query in " ".join(
                str(row.get(key, "")) for key in ("id", "display_name", "category", "description")
            ).casefold():
                table.add_row(row["display_name"], row["status"], key=row["id"])
        self.query_one("#choose-tool").disabled = not bool(table.row_count)
        if not table.row_count:
            self.selected_tool = None
            self.recipe = None
            self.recipe_key = None
        for index, row in enumerate(table.ordered_rows):
            if row.key.value == self.selected_tool:
                table.move_cursor(row=index)
                break

    @on(DataTable.RowHighlighted, "#tool-table")
    async def tool_highlighted(self, event: DataTable.RowHighlighted) -> None:
        table = self.query_one("#tool-table", DataTable)
        if (table.row_count and event.row_key == table.ordered_rows[table.cursor_row].key
                and event.row_key.value != self.selected_tool):
            await self.select_tool(str(event.row_key.value))

    async def select_tool(self, tool: str) -> None:
        """Select a catalog tool, updating only its detail and recipe panes."""
        row = next((row for row in self.report["tools"] if row["id"] == tool), None)
        if row is None:
            return
        changed = tool != self.selected_tool
        self.selected_tool = tool
        table = self.query_one("#tool-table", DataTable)
        for index, table_row in enumerate(table.ordered_rows):
            if table_row.key.value == tool:
                table.move_cursor(row=index)
                break
        details = [f"{row['display_name']} ({tool}) — {row['category']}", row["description"],
                   f"Readiness: {row['status']}", row["readiness"]["message"]]
        details.extend(row.get("issues", []))
        related = [entry for entry in self.report["recipes"] if entry["tool"] == tool]
        if related:
            details.append("Resources (unknown is not a minimum): " + _requirements_text(related[0]["requirements"]))
            details.append(f"Upstream: {related[0]['repository_url']}")
            details.append(f"Documentation: {related[0]['documentation_url']}")
        else:
            details.append("Resource requirements: unknown. No shipped acquisition recipe; load a reviewed local recipe below.")
        methods = ("Link existing files; automatic installation available."
                   if any(not entry["link_only"] for entry in related)
                   else "Link existing files only; no automatic installer shipped."
                   if related else "No supported installation option shipped.")
        self.query_one("#details", Static).update(
            f"{row['display_name']} · {row['status']}\n{row['description']}\n\n{methods}\n"
            f"{row['readiness']['message']}\n"
            + ("\n".join(details[4:]) if related else ""))
        self.query_one("#tool-info", Static).update("\n".join(details))
        if changed:
            self.recipe_key = None
            self.recipe = None
            self.asset_fields.clear()
            self.text_fields.clear()
            self._discovered_assets.clear()
            self._inherited_text.clear()
            self._registered_text.clear()
        await self._recipe_options()

    @on(Select.Changed, "#mode")
    async def mode_changed(self) -> None:
        if not self.busy:
            await self._recipe_options()

    async def _recipe_options(self) -> None:
        link = self.query_one("#mode", Select).value == "link"
        names = {entry["id"]: entry["display_name"] for entry in self.report["recipes"]}
        options = [(names.get(key, key), key) for key, recipe in self.recipes.items()
                   if recipe.tool == self.selected_tool and
                   (link or any(asset.type != "local" for asset in recipe.assets)
                    or key.endswith((".yaml", ".yml")))]
        local = [pair for pair in options
                 if all(asset.type == "local" for asset in self.recipes[pair[1]].assets)]
        if link and local:
            options = local
        options.sort()
        select = self.query_one("#recipe", Select)
        select.set_options(options)
        key = self.recipe_key if self.recipe_key in {value for _, value in options} else (options[0][1] if options else None)
        if key is not None:
            select.value = key
            await self._select_recipe(key)
        else:
            self.recipe = None
            self.recipe_key = None
            self.asset_fields.clear()
            self.text_fields.clear()
            await self.query_one("#asset-fields").remove_children()
            await self.query_one("#text-fields").remove_children()
            self.query_one("#definition", Static).update("")
            self.query_one("#checklist", Static).update("")
            self.query_one("#requirements-help", Static).update(
                "No automatic installer is shipped for this tool. Choose Link existing installation "
                "to use your own files. Custom installation specifications belong in Advanced settings.")
        self.query_one("#recipe-choice").display = len(options) > 1
        self._mode_layout()
        self._show_step(self.step)

    def _mode_layout(self) -> None:
        link = self.query_one("#mode", Select).value == "link"
        local = bool(self.recipe and any(asset.type == "local" for asset in self.recipe.assets))
        building = bool(not link and self.recipe and any(asset.type == "build" for asset in self.recipe.assets))
        self.query_one("#directory-section").display = link or local
        self.query_one("#destination-section").display = not link
        self.query_one("#replacement-section").display = bool(
            self.recipe and self.project and self.recipe.tool in self.project.tools)
        self.query_one("#build-settings").display = building
        self.query_one("#allow-build").display = building
        self.query_one("#accept-license").display = bool(self.recipe and self.recipe.license.acceptance_required)
        if self.recipe:
            description = next(
                (entry["description"] for entry in self.report["recipes"]
                 if entry["id"] == self.recipe_key), self.recipe.description,
            )
            guidance = (
                "Choose this tool's SIF or a folder containing images, even if it contains several tools. "
                "Bundled by Bindocracy companions are supplied automatically; custom paths take precedence. "
                "Check installation asks only for missing external assets, such as weights; nothing is copied."
                if link else "Choose a destination. Listed downloads and builds run after confirmation; "
                "only assets marked External required need existing files."
            )
            self.query_one("#requirements-help", Static).update(f"{description}\n\n{guidance}")
            self.query_one("#license-terms", Static).update(
                f"License: {self.recipe.license.name}\n{self.recipe.license.url}")
        self.query_one("#preview-inputs", Button).label = "Check installation" if link else "Review install"

    @on(Select.Changed, "#recipe")
    async def recipe_changed(self, event: Select.Changed) -> None:
        if (isinstance(event.value, str) and event.value != self.recipe_key
                and event.value == self.query_one("#recipe", Select).value):
            await self._select_recipe(event.value)

    async def _select_recipe(self, key: str) -> None:
        # CLI completion can refresh widgets while queued Input events are dispatched.
        self._mounting_recipe = True
        try:
            await self._mount_recipe(key)
        finally:
            self._mounting_recipe = False

    async def _mount_recipe(self, key: str) -> None:
        recipe = self.recipes[key]
        old_assets = {key: self.query_one(f"#{identifier}", Input).value for key, identifier in self.asset_fields.items()}
        old_text = {key: self.query_one(f"#{identifier}", Input).value for key, identifier in self.text_fields.items()}
        discovered_assets = self._discovered_assets
        inherited_text = self._inherited_text
        registered_text = self._registered_text
        if key != self.recipe_key:
            resources = build_resources(recipe)
            for identifier, value in (("build-cpus", resources.cpus), ("build-memory", resources.memory_gb),
                                      ("build-walltime", resources.walltime)):
                self.query_one(f"#{identifier}", Input).value = str(value)
            self.query_one("#build-note", Static).update(resources.note)
        self.recipe, self.recipe_key = recipe, key
        self.checked = False
        self._field_issues.clear()
        self._discovered_assets = {}
        self._inherited_text = {}
        self._registered_text = {}
        with self.query_one("#replace-registration", Checkbox).prevent(Checkbox.Changed):
            self.query_one("#replace-registration", Checkbox).value = False
        self.query_one("#accept-license", Checkbox).value = False
        self.query_one("#allow-build", Checkbox).value = False
        self.query_one("#local-build", Checkbox).value = False
        self.query_one("#preview", Static).update("")
        description = [
            recipe.description,
            f"License: {recipe.license.name}\n{recipe.license.url}",
            "Assets:",
        ]
        for asset in recipe.assets:
            source = (
                f"{asset.repository} @ {asset.revision}" if asset.type == "build"
                else str(asset.url) if asset.type in ("download", "archive")
                else "Bundled by Bindocracy (custom paths override)" if getattr(asset, "bundled", None)
                else "external required asset"
            )
            description.append(f"  {asset.id}: {asset.kind}, {asset.type} — {source}")
        description.append(f"Full pinned recipe: bindocracy tools catalog {key} --definition")
        self.query_one("#definition", Static).update("\n".join(description))
        existing = (self.project.tools.get(recipe.tool, {})
                    if self.project and self.query_one("#directory", Input).value == str(self.project.images_dir)
                    else {})
        await self.query_one("#asset-fields").remove_children()
        await self.query_one("#text-fields").remove_children()
        self.asset_fields = {}
        self.text_fields = {}
        for index, asset in enumerate(recipe.assets):
            identifier = f"asset-{index}"
            self.asset_fields[asset.id] = identifier
            value = old_assets.get(asset.id, "")
            if not value:
                value = next((str(lookup(existing, field)) for field, binding in recipe.bindings.items()
                              if binding == asset.id and lookup(existing, field)), "")
                if value:
                    self._discovered_assets[asset.id] = value
            elif value == discovered_assets.get(asset.id):
                self._discovered_assets[asset.id] = value
            await self.query_one("#asset-fields").mount(
                Vertical(Label(self._asset_label(asset)), Input(value, id=identifier),
                         Static("", id=f"{identifier}-error", classes="field-error", markup=False),
                         id=f"{identifier}-row", classes="field-row"))
            self.query_one(f"#{identifier}-row").display = False
        for index, field in enumerate(runtime_fields(recipe.tool)):
            if field.kind != "text":
                continue
            identifier = f"setting-{index}"
            self.text_fields[field.path] = identifier
            value = recipe.settings.get(field.path) or old_text.get(field.path) or lookup(existing, field.path) or ""
            if value and field.path not in recipe.settings:
                if value == inherited_text.get(field.path):
                    self._inherited_text[field.path] = str(value)
                elif not old_text.get(field.path) or value == registered_text.get(field.path):
                    self._registered_text[field.path] = str(value)
            await self.query_one("#text-fields").mount(
                Vertical(Label(self._setting_label(field.path)),
                         Input(str(value), id=identifier),
                         Static("", id=f"{identifier}-error", classes="field-error", markup=False),
                         id=f"{identifier}-row", classes="field-row"))
            self.query_one(f"#{identifier}-row").display = False
        self._mode_layout()
        self._render_checklist()

    @staticmethod
    def _asset_label(asset) -> str:
        return {"image": "Container image (.sif)", "weights": "Model checkpoint directory",
                "model": "Model checkpoint file", "config": "Model configuration file",
                "wrapper": "Execution wrapper"}.get(asset.id, asset.id.replace("_", " ").capitalize())

    @staticmethod
    def _setting_label(field: str) -> str:
        return {"runtime.checkpoint_revision": "Checkpoint revision (actual source version)",
                "runtime.scratch": "Scratch directory (created automatically if blank)"}.get(
                    field, field.split(".")[-1].replace("_", " ").capitalize())

    def _render_checklist(self) -> None:
        if not self.recipe or any(asset.id not in self.asset_fields for asset in self.recipe.assets):
            return
        if any(field.path not in self.text_fields for field in runtime_fields(self.recipe.tool)
               if field.kind == "text"):
            return
        link = self.query_one("#mode", Select).value == "link"
        lines = ["Assets for this tool (external files required unless bundled)"]
        for asset in self.recipe.assets:
            if not link and asset.type != "local":
                status = "Will build" if asset.type == "build" else "Will download"
            elif asset.id in self._field_issues:
                status = "Needs attention"
            elif (value := self.query_one(f"#{self.asset_fields[asset.id]}", Input).value):
                status = "Found" if self.checked else "Path supplied; check required"
                if getattr(asset, "bundled", None):
                    from bindocracy.paths import bundled_asset

                    try:
                        if Path(value).resolve() == bundled_asset(asset.bundled):
                            status = "Bundled by Bindocracy"
                    except ValueError:
                        pass  # Discovery reports an incomplete installation inline.
            else:
                status = "Bundled by Bindocracy (default)" if getattr(asset, "bundled", None) else "External required; not checked"
            lines.append(f"  {self._asset_label(asset)} — {status}")
        for field in runtime_fields(self.recipe.tool):
            if field.kind == "text" and field.required and field.path != "runtime.scratch":
                value = self.query_one(f"#{self.text_fields[field.path]}", Input).value
                status = "Needs attention" if field.path in self._field_issues else ("Provided" if value else "Not checked")
                lines.append(f"  {self._setting_label(field.path)} — {status}")
        self.query_one("#checklist", Static).update("\n".join(lines))

    @on(Button.Pressed, "#edit-paths")
    def edit_paths(self) -> None:
        self.checked = False
        link = self.query_one("#mode", Select).value == "link"
        if self.recipe:
            for asset in self.recipe.assets:
                self.query_one(f"#{self.asset_fields[asset.id]}-row").display = link or asset.type == "local"
            for identifier in self.text_fields.values():
                self.query_one(f"#{identifier}-row").display = True
        self.query_one("#advanced", Collapsible).collapsed = True
        self._status("Edit external paths or override bundled defaults below, then check again.")

    @on(Button.Pressed, "#load-recipe")
    async def load_local_recipe(self) -> None:
        if self.busy:
            return
        key = self.query_one("#recipe-path", Input).value.strip()
        try:
            recipe = await asyncio.to_thread(_recipe, key)
            self.recipes[key] = recipe
            await self.select_tool(recipe.tool)
            self.query_one("#recipe", Select).value = key
            await self._select_recipe(key)
        except (OSError, ValueError) as error:
            self._status(f"Recipe needs attention: {error}")

    @on(Input.Changed)
    def discovery_input_changed(self, event: Input.Changed) -> None:
        identifier = event.input.id
        if identifier not in {"directory", "root", "builder", "build-cpus", "build-memory", "build-walltime",
                              *self.asset_fields.values(), *self.text_fields.values()}:
            return
        if self._updating_inputs or self._mounting_recipe:
            return
        self.checked = False
        invalidate_text = identifier == "directory"
        if identifier == "directory":
            for key, value in self._discovered_assets.items():
                if key in self.asset_fields:
                    field = self.query_one(f"#{self.asset_fields[key]}", Input)
                    if field.value == value:
                        field.value = ""
            self._discovered_assets.clear()
        for key, field_id in self.asset_fields.items():
            if identifier == field_id and event.value != self._discovered_assets.get(key):
                self._discovered_assets.pop(key, None)
                invalidate_text = True
        if invalidate_text:
            for inherited in (self._inherited_text, self._registered_text):
                for key, value in inherited.items():
                    field = self.query_one(f"#{self.text_fields[key]}", Input)
                    if field.value == value:
                        field.value = ""
                inherited.clear()
        for key, field_id in self.text_fields.items():
            for inherited in (self._inherited_text, self._registered_text):
                if identifier == field_id and event.value != inherited.get(key):
                    inherited.pop(key, None)
        if self.step == "review":
            self._show_step("configure")
        self._render_checklist()

    @on(Checkbox.Changed, "#replace-registration")
    @on(Checkbox.Changed, "#local-build")
    @on(Checkbox.Changed, "#fakeroot")
    def review_choice_changed(self) -> None:
        if self._mounting_recipe:
            return
        self.checked = False
        if self.step == "review":
            self._show_step("configure")
        self._render_checklist()

    def _values(self):
        assets = {key: Path(value).expanduser().absolute() for key, identifier in self.asset_fields.items()
                  if (value := self.query_one(f"#{identifier}", Input).value.strip())}
        settings = {key: value for key, identifier in self.text_fields.items()
                    if (value := self.query_one(f"#{identifier}", Input).value.strip())}
        directory = self.query_one("#directory", Input).value.strip()
        return assets, settings, Path(directory).expanduser() if directory else None

    async def _prepare(self, link: bool):
        assets, settings, directory = self._values()
        explicit_assets = set(assets)
        settings = {key: value for key, value in settings.items() if value != self._inherited_text.get(key)}
        explicit_settings = set(settings)
        self._field_issues.clear()
        self.query_one("#directory-error", Static).update("")
        for identifier in (*self.asset_fields.values(), *self.text_fields.values()):
            self.query_one(f"#{identifier}-error", Static).update("")
            self.query_one(f"#{identifier}", Input).remove_class("invalid")
        try:
            assets, settings = await asyncio.to_thread(
                _inputs, self.recipe, self.project_path, link=link,
                directory=directory, assets=assets, settings=settings)
        except AssetDiscoveryError as error:
            assets = error.assets
            self._field_issues.update(error.issues)
        except (OSError, ValueError) as error:
            self.query_one("#directory-error", Static).update(str(error))
            raise

        self._updating_inputs = True
        try:
            for key, value in assets.items():
                if key not in explicit_assets:
                    self._discovered_assets[key] = str(value)
                field = self.query_one(f"#{self.asset_fields[key]}", Input)
                with field.prevent(Input.Changed):
                    field.value = str(value)
            for key, value in settings.items():
                if key in self.text_fields:
                    if key not in explicit_settings:
                        self._inherited_text[key] = value
                    field = self.query_one(f"#{self.text_fields[key]}", Input)
                    with field.prevent(Input.Changed):
                        field.value = value
        finally:
            self._updating_inputs = False

        for asset in self.recipe.assets:
            if asset.id in assets:
                try:
                    await asyncio.to_thread(_check_asset, assets[asset.id], asset.kind)
                except (OSError, ValueError) as error:
                    self._field_issues[asset.id] = str(error)
        for field in runtime_fields(self.recipe.tool):
            if (field.kind == "text" and field.required and field.path != "runtime.scratch"
                    and not settings.get(field.path) and not self.recipe.settings.get(field.path)):
                self._field_issues[field.path] = "Required: enter the actual source value; it cannot be inferred from the image name."
        for key, message in self._field_issues.items():
            identifier = self.asset_fields.get(key) or self.text_fields.get(key)
            if identifier:
                self.query_one(f"#{identifier}-row").display = True
                self.query_one(f"#{identifier}-error", Static).update(message)
                self.query_one(f"#{identifier}", Input).add_class("invalid")
        if self._field_issues:
            self._render_checklist()
            raise ValueError("Some required files or settings need attention. Correct the highlighted fields, then check again.")

        # The same plugin checks used by registration, without writing or acquiring files.
        root = self.query_one("#root", Input).value.strip()
        destination = installation_root(self.project, Path(root) if root else None)
        content = managed_content(self.recipe, destination)
        combined = {}
        for field, binding in self.recipe.bindings.items():
            if isinstance(binding, DirectoryBinding):
                value = _linked_directory(self.recipe, binding, assets) if link else content / binding.directory
            else:
                asset = next(item for item in self.recipe.assets if item.id == binding)
                value = assets.get(binding) or content / asset.path
            _put(combined, field, str(value))
        for field, value in {**self.recipe.settings, **settings}.items():
            _put(combined, field, value)
        fields = runtime_fields(self.recipe.tool)
        if (any(field.path == "runtime.scratch" for field in fields)
                and not lookup(combined, "runtime.scratch")
                and not lookup(self.project.tools.get(self.recipe.tool, {}), "runtime.scratch")):
            _put(combined, "runtime.scratch", str(self.project.project_dir / ".bindocracy/scratch" / self.recipe.tool))
        previous = self.project.tools.get(self.recipe.tool, {})
        replacing = self.query_one("#replace-registration", Checkbox).value
        combined = _merge_missing(previous, combined, replace=replacing)
        problems = await asyncio.to_thread(project_api.validate_tool_settings, self.recipe.tool,
                                            combined, validate_installation=link)
        if problems:
            for key, identifier in self.text_fields.items():
                messages = [message for message in problems if key in message]
                if messages:
                    self._field_issues[key] = "; ".join(messages)
                    self.query_one(f"#{identifier}-row").display = True
                    self.query_one(f"#{identifier}-error", Static).update(self._field_issues[key])
                    self.query_one(f"#{identifier}", Input).add_class("invalid")
            raise ValueError("\n".join(problems))
        if not link and any(asset.type == "build" for asset in self.recipe.assets):
            if self.query_one("#builder", Input).value.strip() not in {"singularity", "apptainer"}:
                raise ValueError("Choose singularity or apptainer under Advanced settings.")
            for identifier in ("build-cpus", "build-memory"):
                if int(self.query_one(f"#{identifier}", Input).value) < 1:
                    raise ValueError("Build CPUs and memory must be positive integers.")
        self.checked = True
        self._render_checklist()
        summary = ["Link existing files; no copying or downloading." if link else
                   f"Install into: {content}", f"Project: {self.project_path}"]
        summary.extend(f"{self._asset_label(asset)}: {assets.get(asset.id) or content / asset.path}"
                       for asset in self.recipe.assets)
        summary.extend(f"{self._setting_label(key)}: {value}" for key, value in settings.items())
        if self.recipe.tool in self.project.tools:
            summary.append("Project registration: replace explicitly approved" if replacing else
                           "Project registration: keep existing; conflicting changes refused")
            for field in dict.fromkeys([
                *(field.path for field in fields), *self.recipe.bindings, *self.recipe.settings, *settings,
            ]):
                old, proposed = lookup(previous, field), lookup(combined, field)
                if old is None and proposed is None:
                    continue
                summary.append(f"{field}{' (changed)' if old != proposed else ' (unchanged)'}\n"
                               f"  Old: {old if old is not None else '(not registered)'}\n"
                               f"  Proposed: {proposed if proposed is not None else '(not registered)'}")
            summary.append("Old assets and campaigns stay unchanged. Future launches use the new settings.")
        if not link and any(asset.type == "build" for asset in self.recipe.assets):
            if not self.query_one("#local-build", Checkbox).value:
                self.project.require_execution()
            location = ("THIS machine" if self.query_one("#local-build", Checkbox).value else
                        f"Slurm {self.project.site.controller.account}/{self.project.site.controller.partition}")
            summary.append(f"Build: {location}; {self.query_one('#build-cpus', Input).value} CPUs, "
                           f"{self.query_one('#build-memory', Input).value} GiB, "
                           f"{self.query_one('#build-walltime', Input).value}; "
                           f"{self.query_one('#builder', Input).value}, "
                           f"fakeroot={self.query_one('#fakeroot', Checkbox).value}")
        if not link:
            summary.append(format_storage_estimate(estimate_storage(
                recipes=(self.recipe,), directory=destination)))
        summary.append("File checks only. GPU execution and model compatibility remain untested.")
        self.query_one("#preview", Static).update("\n".join(summary))
        return assets, settings

    @on(Button.Pressed, "#preview-inputs")
    async def action_preview(self) -> None:
        if self.busy or self.recipe is None or self.project_path is None or self.step != "configure":
            return
        self._set_busy(True)
        try:
            await self._prepare(self.query_one("#mode", Select).value == "link")
            self._show_step("review")
            self._status("Checks passed. Review the paths and approvals before confirming.", state="success")
        except (OSError, ValueError) as error:
            self.checked = False
            self._status(f"Needs attention: {error}", state="error")
        finally:
            self._set_busy(False)

    @on(Button.Pressed, "#use-existing")
    def action_link(self) -> None:
        self._start_operation(link=True)

    @on(Button.Pressed, "#install")
    def action_install(self) -> None:
        self._start_operation(link=False)

    def _tool_approved(self, link: bool) -> bool:
        if (self.busy or self.recipe is None or self.project_path is None
                or self.step != "review" or not self.checked
                or link != (self.query_one("#mode", Select).value == "link")):
            return False
        if self.recipe.license.acceptance_required and not self.query_one("#accept-license", Checkbox).value:
            self._status("License approval required. Read the terms above and check acceptance.", state="warning")
            return False
        if not link and any(asset.type == "build" for asset in self.recipe.assets) and not self.query_one("#allow-build", Checkbox).value:
            self._status("Build approval required. Review the sources and resources above, then check approval.", state="warning")
            return False
        return True

    def _tool_command(self, link: bool, assets: dict, settings: dict) -> list[str]:
        command = [sys.executable, "-m", "bindocracy.cli", "--json", "tools", "link" if link else "install",
                   self.recipe_key, "--project", str(self.project_path)]
        for key, value in assets.items():
            command.extend(["--asset", f"{key}={value}"])
        for key, value in settings.items():
            command.extend(["--set", f"{key}={value}"])
        if self.query_one("#accept-license", Checkbox).value:
            command.append("--accept-license")
        if self.query_one("#replace-registration", Checkbox).value:
            command.append("--replace-registration")
        root = self.query_one("#root", Input).value.strip()
        if root and (not link or installation_root(self.project, Path(root)) != installation_root(self.project)):
            command.extend(["--root", str(Path(root).expanduser())])
        if not link:
            command.extend(["--builder", self.query_one("#builder", Input).value.strip(),
                            "--build-cpus", self.query_one("#build-cpus", Input).value.strip(),
                            "--build-memory-gb", self.query_one("#build-memory", Input).value.strip(),
                            "--build-walltime", self.query_one("#build-walltime", Input).value.strip()])
            for identifier in ("allow-build", "fakeroot", "local-build"):
                if self.query_one(f"#{identifier}", Checkbox).value:
                    command.append(f"--{identifier}")
        return command

    @on(Button.Pressed, "#queue-tool")
    async def queue_tool(self) -> None:
        link = self.query_one("#mode", Select).value == "link"
        if not self._tool_approved(link):
            return
        self._set_busy(True)
        try:
            assets, settings = await self._prepare(link)
            command = self._tool_command(link, assets, settings)
            root = self.query_one("#root", Input).value.strip()
            building = not link and any(asset.type == "build" for asset in self.recipe.assets)
            controller = (self.project.site.controller.model_dump(mode="json")
                          if building and not self.query_one("#local-build", Checkbox).value else None)
            self.batch.add(JobSpec(
                key=f"tool:{self.project_path}:{self.recipe.tool}",
                label=f"{self.recipe.tool} · {self.recipe_key} · {'link' if link else 'install'}",
                command=tuple(command), project=self.project_path, tool=self.recipe.tool,
                recipe=self.recipe.model_copy(deep=True),
                directory=None if link else installation_root(self.project, Path(root) if root else None),
                controller=controller,
                review=str(self.query_one("#preview", Static).render()) + "\n"
                + str(self.query_one("#license-terms", Static).render())))
            self.checked = False
            self._show_step("browse")
            self._status("Reviewed tool queued, not started. Add another tool or open Queue to launch.")
        except (OSError, ValueError) as error:
            self._status(f"Cannot queue tool: {error}", state="error")
        finally:
            self._set_busy(False)

    def _start_operation(self, *, link: bool) -> None:
        if not self._tool_approved(link):
            return
        self.cancel_requested = False
        self._set_busy(True)
        self.query_one("#operation-error", Static).update("")
        self._show_step("running")
        self.operation = asyncio.create_task(self._operate(link=link))

    async def _operate(self, *, link: bool) -> None:
        try:
            assets, settings = await self._prepare(link)
            if self.cancel_requested:
                self._status("Cancelled before action; no installation started.")
                return
            command = self._tool_command(link, assets, settings)
            self._status("Adding tool. Downloads/builds may take time; open Technical details for logs. Esc cancels.")
            result = await self._run_command(command)
            if result is None:
                return
            project, config = await asyncio.to_thread(project_api.load_project, self.project_path, validate_installation=False)
            if result.get("tool") != self.recipe.tool or self.recipe.tool not in project.tools:
                raise ValueError("CLI result does not match a registered tool")
            issues = await asyncio.to_thread(project_api.validate_tool_settings, self.recipe.tool, project.tools[self.recipe.tool])
            if issues:
                raise ValueError("Registration validation failed: " + "; ".join(issues))
            self.project, self.project_path = project, config
            if not self._closing:
                await self._show_manager()
            if self.cancel_requested:
                self._status("Cancellation requested after CLI completion; registration may exist. Review the inventory before retrying. No success reported.")
                return
            self.completed.append(result)
            self.query_one("#outcome", Static).update(
                f"Registered {self.recipe.tool}\n\nRequired files validated and saved to:\n{self.project_path}\n\n"
                "GPU execution is not tested by registration.\nOptional: select GPU test to review and approve "
                "a small runtime check. Model inference needs a separate campaign test.")
            self._show_step("success")
            self._status(f"Registered {self.recipe.tool}: files validated. GPU execution not tested.", state="success")
        except (OSError, ValueError) as error:
            self.query_one("#operation-error", Static).update(f"Operation failed\n{error}")
            self.query_one("#operation-error").scroll_visible()
            self._status(f"Operation failed: {str(error).splitlines()[0]}\n{error}", state="error")
        finally:
            if self.process is not None and self.process.returncode is None:
                await self._terminate_process()
            self.process = None
            self._io_task = None
            self.checked = False
            if self.step == "running":
                self._show_step("configure")
            self._set_busy(False)

    @on(Button.Pressed, "#gpu-test")
    async def show_gpu_test(self) -> None:
        if self.busy or self.selected_tool is None or self.project_path is None:
            return
        self.gpu_plan = None
        self.query_one("#gpu-approve", Checkbox).value = False
        self.query_one("#gpu-feedback", Static).update("")
        self.query_one("#gpu-feedback").remove_class("error", "success")
        self._show_step("gpu")
        self.query_one("#gpu-run").disabled = True
        try:
            self.gpu_plan = await asyncio.to_thread(gpu_test_plan, self.selected_tool, self.project_path)
            self.query_one("#gpu-preview", Static).update(describe_plan(self.gpu_plan))
            self.query_one("#gpu-run").disabled = False
            self._status("Nothing submitted. Review resources, approve, then Run GPU test.")
        except (OSError, ValueError) as error:
            self.query_one("#gpu-preview", Static).update(str(error))
            self._status("GPU test unavailable. Fix the selected tool's registration first.", state="warning")

    @on(Button.Pressed, "#gpu-run")
    def start_gpu_test(self) -> None:
        if self.busy or self.gpu_plan is None or self.step != "gpu":
            return
        if not self.query_one("#gpu-approve", Checkbox).value:
            self._status("Approval required: check the one-GPU test box first.", state="warning")
            return
        self.cancel_requested = False
        self.query_one("#gpu-feedback", Static).update("")
        self.query_one("#gpu-feedback").remove_class("error", "success")
        self._set_busy(True)
        self._show_step("gpu-running")
        self.operation = asyncio.create_task(self._operate_gpu_test())

    async def _operate_gpu_test(self) -> None:
        plan = self.gpu_plan
        try:
            # Recheck before invoking the public command; changed resources must
            # never be silently approved by a stale TUI review.
            current = await asyncio.to_thread(gpu_test_plan, plan["tool"], self.project_path)
            if current != plan:
                raise ValueError("Installation or resources changed; reopen GPU test and review again.")
            command = [sys.executable, "-m", "bindocracy.cli", "--json", "tools", "test", plan["tool"],
                       "--project", str(self.project_path), "--approve", "--expected-plan", plan_digest(plan)]
            self._status("GPU test submitted; waiting for Slurm. Cancel stops this owned test.")
            result = await self._run_command(command)
            if result is None:
                self.query_one("#gpu-feedback", Static).update("Cancelled. No successful test reported.")
            else:
                self.query_one("#gpu-feedback", Static).update(
                    f"GPU runtime OK · job {result['slurm_job_id']}\n{result['scope']}\n"
                    f"Log: {result['log']}\nReceipt: {result['receipt']}")
                self.query_one("#gpu-feedback").set_class(True, "success")
                self._status("GPU runtime arithmetic passed. Model inference remains untested.", state="success")
        except (OSError, ValueError) as error:
            self.query_one("#gpu-feedback", Static).update(str(error))
            self.query_one("#gpu-feedback").set_class(True, "error")
            self._status(f"GPU test failed: {str(error).splitlines()[0]}", state="error")
        finally:
            if self.process is not None and self.process.returncode is None:
                await self._terminate_process()
            self.process = None
            self._io_task = None
            self.query_one("#gpu-approve", Checkbox).value = False
            self._show_step("gpu")
            self._set_busy(False)
            if not self._closing:
                self.report = await asyncio.to_thread(catalog_report, self.project_path)
                self._filter_tools()
                await self.select_tool(plan["tool"])
                self.call_after_refresh(self.query_one("#gpu-feedback").scroll_visible, animate=False)

    @on(Button.Pressed, "#msa")
    def show_msa(self) -> None:
        if self.busy or self.project is None:
            return
        data = self.project.msa.model_dump(mode="json") if self.project.msa else {
            name: field.default for name, field in MsaConfig.model_fields.items()
            if not field.is_required()
        }
        if self.project.msa is None:
            data["resources"] = data["resources"].model_dump(mode="json")
        for key, identifier, _ in _MSA_FIELDS:
            self.query_one(f"#{identifier}", Input).value = str(lookup(data, key) or "")
        self.query_one("#msa-runtime", Select).value = data["runtime"]
        self.query_one("#msa-use-env", Checkbox).value = data["use_env"]
        cluster = self.project.cluster
        self.query_one("#msa-cluster", Static).update(
            f"One GPU per search · {cluster.account}/{cluster.default_partition}\n"
            "Account and partition come from user settings, not the CPU controller."
            if cluster else "Configure cluster.account and cluster.default_partition before searching.")
        feedback = self.query_one("#msa-feedback", Static)
        feedback.set_classes("")
        feedback.update(
            "Saved settings loaded. Check and save revalidates the files."
            if self.project.msa else "Not configured. Supply all three existing paths, then Check and save.")
        self._show_step("msa")
        self._status("MSA setup checks files only; GPU/runtime qualification requires a target search.")
        self.query_one("#msa-container").focus()

    @on(Button.Pressed, "#msa-save")
    def save_msa(self) -> None:
        if self.busy or self.step != "msa" or self.project_path is None:
            return
        command = [sys.executable, "-m", "bindocracy.cli", "--json", "msa-setup",
                   "--project", str(self.project_path)]
        options = ("container", "database", "cache", "cpus", "memory-gb", "walltime",
                   "uniref-db", "environment-db")
        feedback = self.query_one("#msa-feedback", Static)
        for (_, identifier, label), option in zip(_MSA_FIELDS, options, strict=True):
            value = self.query_one(f"#{identifier}", Input).value.strip()
            if not value:
                feedback.set_classes("error")
                feedback.update(f"Required: {label}. No settings saved.")
                self._status(f"Required: {label}. No settings saved.", state="error")
                self.query_one(f"#{identifier}").focus()
                return
            command.extend([f"--{option}", value])
        command.extend(["--runtime", str(self.query_one("#msa-runtime", Select).value)])
        command.append("--use-env" if self.query_one("#msa-use-env", Checkbox).value else "--no-use-env")
        self.cancel_requested = False
        feedback.set_classes("")
        feedback.update("Checking image and database components…")
        self._set_busy(True)
        self._show_step("msa-running")
        self.operation = asyncio.create_task(self._operate_msa(command))

    async def _operate_msa(self, command: list[str]) -> None:
        feedback = self.query_one("#msa-feedback", Static)
        try:
            result = await self._run_command(command)
            if result is None:
                feedback.update("Cancelled. Reopen MSA setup to inspect saved settings before retrying.")
                return
            self.project, self.project_path = await asyncio.to_thread(
                project_api.load_project, self.project_path, validate_installation=False)
            if self.project.msa is None or self.project.msa.model_dump(mode="json") != result.get("msa"):
                raise ValueError("CLI result does not match saved MSA settings")
            feedback.set_classes("success")
            feedback.update(
                f"MSA settings saved to {self.project_path}\n"
                "Files validated; GPU execution not tested. Nothing downloaded or submitted.\n\n"
                "Next, for a registered target:\n"
                "bindocracy target-msa TARGET --dry-run\nbindocracy target-msa TARGET")
            self._status("MSA settings saved. Target searches are a separate command.", state="success")
        except (OSError, ValueError) as error:
            feedback.set_classes("error")
            feedback.update(f"MSA setup needs attention:\n{error}")
            self._status("MSA setup failed. Correct the fields; details are shown in the form.", state="error")
        finally:
            if self.process is not None and self.process.returncode is None:
                await self._terminate_process()
            self.process = None
            self._io_task = None
            self._show_step("msa")
            self._set_busy(False)
            if not self._closing:
                self.call_after_refresh(feedback.scroll_visible, animate=False)

    @on(Button.Pressed, "#weights")
    def show_weights(self) -> None:
        if not self.busy and self.project is not None:
            self._show_step("weights")
            self._weight_selection()
            self._status("Review model requirements, destination and license before downloading.")
            self.query_one("#weight-bulk CollapsibleTitle").focus(scroll_visible=False)
            self.call_after_refresh(self.query_one("#weights-form", VerticalScroll).scroll_home,
                                    animate=False)

    @on(Select.Changed, "#weight-model")
    @on(Select.Changed, "#weight-tool")
    def _weight_selection(self) -> None:
        if self.project is None:
            return
        name = self.query_one("#weight-model", Select).value
        if not isinstance(name, str):
            return
        bundle = weight_bundles()[name]
        tool = "of3_upstream" if bundle.tool == "of3_upstream" else self.query_one("#weight-tool", Select).value
        self.query_one("#weight-tool").display = bundle.tool != "of3_upstream"
        old = lookup(self.project.tools.get(tool, {}), "runtime.weights")
        with self.prevent(Input.Changed):
            self.query_one("#weight-directory", Input).value = str(old or self.project.images_dir / "weights")
        self.query_one("#weight-license", Checkbox).value = False
        self.query_one("#weight-replace", Checkbox).value = False
        self._weight_info()
        self._refresh_weight_status()

    def _weight_info(self) -> None:
        name = self.query_one("#weight-model", Select).value
        if not isinstance(name, str):
            return
        bundle = weight_bundles()[name]
        directory = self.query_one("#weight-directory", Input).value.strip()
        estimate = estimate_storage(weight_ids=(name,),
                                    directory=Path(directory) if directory else None)
        self.query_one("#weight-info", Static).update(
            f"{bundle.description}\n{format_storage_estimate(estimate)}\n"
            f"{bundle.runtime_note}\nLicense: {bundle.license.name}\n{bundle.license.url}\n"
            f"{bundle.license.notes}")

    @on(Input.Changed, "#weight-directory")
    def weight_directory_changed(self) -> None:
        self._weight_info()
        self._refresh_weight_status()

    @work(exclusive=True, group="weight-status")
    async def _refresh_weight_status(self) -> None:
        if self.busy or self.step != "weights":
            return
        widget = self.query_one("#weight-status", Static)
        button = self.query_one("#weights-download", Button)
        widget.set_classes("")
        widget.update("Checking local download…")
        button.label = "Download weights"
        name = self.query_one("#weight-model", Select).value
        directory = self.query_one("#weight-directory", Input).value.strip()
        if not directory:
            widget.update("Choose a weights directory.")
            return
        try:
            # Coalesce typing before touching a potentially remote filesystem.
            await asyncio.sleep(0.15)
            status = await asyncio.to_thread(weight_status, weight_bundles()[name], Path(directory))
        except (OSError, ValueError, RuntimeError) as error:
            if not self._closing:
                widget.set_classes("error")
                widget.update(f"Unable to inspect weights: {error}")
            return
        if self._closing or self.busy or self.step != "weights":
            return
        message, label, style = {
            "downloaded": (
                ("Already downloaded · recorded by Bindocracy.\n"
                 "Quick file check only; Verify / register rechecks checksums. GPU compatibility is not tested."),
                "Verify / register", "success"),
            "unverified": (
                ("Files found · no matching download receipt.\n"
                 "Verify / register checks files before reuse. Untracked archives must be linked as an existing installation."),
                "Verify / register", "warning"),
            "incomplete": (
                ("Incomplete download · required model files are missing or empty.\n"
                 "Matching completed assets will be reused."),
                "Complete download", "warning"),
            "missing": ("Not downloaded in this directory.", "Download weights", ""),
        }[status]
        widget.set_classes(style)
        widget.update(message)
        button.label = label

    def _weight_command(self) -> list[str] | None:
        name = self.query_one("#weight-model", Select).value
        bundle = weight_bundles()[name]
        accepted = self.query_one("#weight-license", Checkbox).value
        if bundle.license.acceptance_required and not accepted:
            self._status("Review the model terms and check license acceptance before downloading.", state="warning")
            return None
        directory = self.query_one("#weight-directory", Input).value.strip()
        if not directory:
            self._status("Choose a weights directory.", state="error")
            return None
        tool = "of3_upstream" if bundle.tool == "of3_upstream" else self.query_one("#weight-tool", Select).value
        command = [sys.executable, "-m", "bindocracy.cli", "--json", "weights-install", name,
                   "--project", str(self.project_path), "--directory",
                   str(Path(directory).expanduser().resolve()), "--tool", tool]
        if accepted:
            command.append("--accept-license")
        if self.query_one("#weight-replace", Checkbox).value:
            command.append("--replace-registration")
        return command

    @on(Button.Pressed, "#weights-select-all")
    def select_all_weights(self) -> None:
        self.query_one("#weight-selection", SelectionList).select_all()

    @on(Button.Pressed, "#weights-review-selected")
    def review_selected_weights(self) -> None:
        if self.busy:
            return
        self._weight_reviews = deque(self.query_one("#weight-selection", SelectionList).selected)
        if not self._weight_reviews:
            self._status("Select models to review first.", state="warning")
            return
        self.query_one("#weight-bulk", Collapsible).collapsed = True
        self._next_weight_review()

    def _next_weight_review(self) -> None:
        name = self._weight_reviews[0]
        select = self.query_one("#weight-model", Select)
        with select.prevent(Select.Changed):
            select.value = name
        self._weight_selection()
        self._status(f"Review {name} ({len(self._weight_reviews)} remaining), then Add reviewed model to queue.")

    @on(Button.Pressed, "#queue-weight")
    def queue_weight(self) -> None:
        if self.busy or self.step != "weights" or self.project_path is None:
            return
        command = self._weight_command()
        if command is None:
            return
        name = self.query_one("#weight-model", Select).value
        directory = Path(command[command.index("--directory") + 1])
        tool = command[command.index("--tool") + 1]
        try:
            if any(job.state in {"queued", "running"} and job.spec.weight_id
                   and job.spec.tool == tool and job.spec.directory != directory
                   for job in self.batch.jobs):
                raise ValueError(f"Queued weights for {tool} use a different directory; use one shared library.")
            self.batch.add(JobSpec(
                key=f"weights:{self.project_path}:{name}", label=f"Weights · {name}",
                command=tuple(command), project=self.project_path, tool=tool,
                weight_id=name, directory=directory,
                review=str(self.query_one("#weight-info", Static).render()) + f"\nDirectory: {directory}\nTool: {tool}"))
        except ValueError as error:
            self._status(str(error), state="error")
            return
        self.query_one("#weight-selection", SelectionList).deselect(name)
        self._weight_reviews = deque(item for item in self._weight_reviews if item != name)
        self.query_one("#weight-license", Checkbox).value = False
        if self._weight_reviews:
            self._next_weight_review()
        else:
            self._status("Reviewed model queued, not started. Add more models or open Queue to launch.")

    @on(Button.Pressed, "#weights-download")
    def download_weights(self) -> None:
        if self.busy or self.step != "weights" or self.project_path is None:
            return
        command = self._weight_command()
        if command is None:
            return
        self.cancel_requested = False
        self._set_busy(True)
        self._show_step("weights-running")
        self.operation = asyncio.create_task(self._operate_weights(command))

    async def _operate_weights(self, command: list[str]) -> None:
        try:
            self._status("Downloading and verifying weights. Technical details shows progress; Esc cancels.")
            result = await self._run_command(command)
            if result is None:
                return
            self.project, self.project_path = await asyncio.to_thread(
                project_api.load_project, self.project_path, validate_installation=False)
            self._status(
                f"Weights verified: {result['model']} in {result['directory']}. "
                + ("Registration updated. " if result["registered"] else "Now link a compatible image to this weights folder. ")
                + "GPU execution not tested.", state="success")
        except (OSError, ValueError) as error:
            self._status(f"Weight download failed: {error}", state="error")
        finally:
            if self.process is not None and self.process.returncode is None:
                await self._terminate_process()
            self.process = None
            self._io_task = None
            self._show_step("weights")
            self._set_busy(False)
            if not self._closing:
                self._refresh_weight_status()

    async def _prepare_batch_job(self, job: Job) -> None:
        spec = job.spec
        if spec.recipe is not None:
            recipe = await asyncio.to_thread(_recipe, spec.command[6])
            if recipe != spec.recipe:
                raise ValueError("Recipe changed since review. Review and queue it again.")
        if spec.controller is not None:
            project, _ = await asyncio.to_thread(
                project_api.load_project, spec.project, validate_installation=False)
            project.require_execution()
            if project.site.controller.model_dump(mode="json") != spec.controller:
                raise ValueError("Build resources changed since review. Review and queue the tool again.")

    async def _validate_batch_job(self, job: Job, result: dict) -> None:
        spec = job.spec
        project, _ = await asyncio.to_thread(
            project_api.load_project, spec.project, validate_installation=False)
        if spec.recipe is not None:
            if result.get("tool") != spec.tool or spec.tool not in project.tools:
                raise ValueError("CLI result does not match a registered tool")
            issues = await asyncio.to_thread(
                project_api.validate_tool_settings, spec.tool, project.tools[spec.tool])
            if issues:
                raise ValueError("Registration validation failed: " + "; ".join(issues))
        elif result.get("model") != spec.weight_id or Path(result.get("directory", "")) != spec.directory:
            raise ValueError("CLI result does not match the reviewed model and directory")
        self.project = project

    def _batch_changed(self, job: Job) -> None:
        if job.state == "succeeded" and job.spec.recipe is not None:
            self.completed.append(job.result)
        if self._closing or not self.is_mounted:
            return
        table = self.query_one("#batch-table", DataTable)
        key = str(job.id)
        if key not in table.rows:
            table.add_row(key, job.state, job.spec.label, key=key)
        else:
            table.update_cell(key, table.ordered_columns[1].key, job.state)
        count = sum(item.state in {"queued", "running"} for item in self.batch.jobs)
        self.query_one("#show-queue", Button).label = f"Queue ({count})"
        if self._batch_selected == job.id:
            self._render_batch_job(job)
        if job.state in {"queued", "succeeded", "failed", "cancelled"}:
            self._refresh_batch_storage()
        if job.state in {"succeeded", "failed", "cancelled"}:
            self.query_one("#logs", RichLog).write(f"{job.spec.label}: {job.state}\n{job.error}")
            self._refresh_batch_inventory()
            if self.step == "weights":
                self._refresh_weight_status()

    @on(DataTable.RowHighlighted, "#batch-table")
    def batch_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._batch_selected = int(event.row_key.value)
        self._render_batch_job(self.batch.jobs[self._batch_selected - 1], reset_log=True)

    def _render_batch_job(self, job: Job, *, reset_log: bool = False) -> None:
        details = [f"{job.spec.label} — {job.state}", job.spec.review,
                   f"Command: {shlex.join(job.spec.command)}"]
        if job.error:
            details.append(job.error)
        if job.result:
            details.append(json.dumps(job.result, indent=2))
        self.query_one("#batch-detail", Static).update("\n\n".join(details))
        log = self.query_one("#batch-log", RichLog)
        if reset_log:
            log.clear()
            for text in job.logs:
                log.write(text)
        elif job.log_version != self._batch_log_version and job.logs:
            log.write(job.logs[-1])
        self._batch_log_version = job.log_version

    @work(exclusive=True, group="batch-storage")
    async def _refresh_batch_storage(self) -> None:
        grouped: dict[Path, list[JobSpec]] = {}
        for job in self.batch.jobs:
            if job.state in {"queued", "running"} and job.spec.directory is not None:
                grouped.setdefault(job.spec.directory, []).append(job.spec)
        summaries = []
        for directory, specs in grouped.items():
            report = await asyncio.to_thread(
                estimate_storage, recipes=tuple(spec.recipe for spec in specs if spec.recipe),
                weight_ids=tuple(spec.weight_id for spec in specs if spec.weight_id), directory=directory)
            summaries.append(f"{directory}\n{format_storage_estimate(report)}")
        if not self._closing:
            self.query_one("#batch-summary", Static).update(
                "\n\n".join(summaries) or "No pending downloads/builds. Linked assets are not copied.")

    @work(exclusive=True, group="batch-inventory")
    async def _refresh_batch_inventory(self) -> None:
        report = await asyncio.to_thread(catalog_report, self.project_path)
        if not self._closing:
            self.report = report
            if self.step == "browse" and not self.busy:
                self._filter_tools()

    @on(Button.Pressed, "#show-queue")
    def show_queue(self) -> None:
        if not self.busy and self.project is not None:
            self._show_step("queue")
            self._refresh_batch_storage()
            self._status("Start queue launches only reviewed jobs. Select any row for settings, logs and errors.")

    @on(Button.Pressed, "#batch-browse")
    async def batch_browse(self) -> None:
        await self.action_search()

    @on(Button.Pressed, "#batch-start")
    def start_batch(self) -> None:
        try:
            self.batch.start(int(self.query_one("#batch-concurrency", Input).value))
        except ValueError as error:
            self._status(str(error), state="error")
            return
        self._status(f"Queue started; at most {self.batch.concurrency} jobs. Browsing remains available.")

    @on(Button.Pressed, "#batch-cancel")
    async def cancel_batch_job(self) -> None:
        if self._batch_selected is not None:
            await self.batch.cancel(self.batch.jobs[self._batch_selected - 1])

    @on(Button.Pressed, "#batch-cancel-all")
    async def cancel_batch(self) -> None:
        await self.batch.cancel_all()
        self._status("Queue stopped. Completed assets/registrations remain; cancelled jobs report no success.")

    async def _run_command(self, command: list[str]) -> dict | None:
        self.last_command = command
        self.stderr.clear()
        self.process = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, start_new_session=True)
        stdout_task = asyncio.create_task(self.process.stdout.read())
        stderr_task = asyncio.create_task(self._read_stderr())
        self._io_task = asyncio.gather(stdout_task, stderr_task)
        if self.cancel_requested:
            await self._terminate_process()
        try:
            stdout, _ = await asyncio.shield(self._io_task)
            code = await self.process.wait()
        finally:
            if self.process.returncode is None:
                await self._terminate_process()
            for task in (stdout_task, stderr_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
        if self.cancel_requested:
            self._status("Cancelled; owned process group stopped. Completed assets may remain; retry verifies them. No success reported.")
            return None
        return command_result(code, stdout, ''.join(self.stderr))

    async def _read_stderr(self) -> None:
        while chunk := await self.process.stderr.read(4096):
            text = chunk.decode(errors="replace")
            self.stderr.append(text)
            if not self._closing:
                self.query_one("#logs", RichLog).write(text)

    async def _terminate_process(self) -> None:
        await stop_process(self.process, self._io_task, self._stop_lock)

    @on(Button.Pressed, "#cancel")
    async def action_cancel(self) -> None:
        if self.busy:
            self.cancel_requested = True
            self._status("Cancelling; waiting for the owned operation to stop. Do not close the terminal yet.")
            await self._terminate_process()
        elif self.project is None:
            self.exit(None)
        else:
            self._status("No active operation; no action taken. Done closes the manager.")

    @on(Button.Pressed, "#done")
    async def action_quit(self) -> None:
        if self.busy:
            await self.action_cancel()
            if self.operation is not None and not self.operation.done():
                await self.operation
        await self.batch.close()
        self.exit((self.project, self.project_path, self.completed) if self.project is not None else None)

    async def action_search(self) -> None:
        if self.project is not None and not self.busy:
            if self.step == "project":
                self._set_busy(True)
                try:
                    await self._show_manager()
                except (OSError, ValueError) as error:
                    self._status(str(error), state="error")
                    return
                finally:
                    self._set_busy(False)
            else:
                self._show_step("browse")
            self.query_one("#search", Input).focus()

    async def on_unmount(self) -> None:
        # Also cover programmatic App shutdown: never orphan an owned build.
        self._closing = True
        self.cancel_requested = True
        await self.batch.close()
        await self._terminate_process()
        if self.operation is not None and not self.operation.done():
            await self.operation


def run_setup_tui(config: Path | None = None, project_dir: Path | None = None,
                  overrides: dict | None = None) -> tuple[Project, Path, list[dict]]:
    result = SetupApp(config=config, project_dir=project_dir, overrides=overrides).run()
    if result is None:
        raise ValueError("Setup cancelled before saving a project; no installation started")
    return result
