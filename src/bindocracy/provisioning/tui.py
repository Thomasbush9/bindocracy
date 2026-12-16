"""Opt-in terminal manager; acquisition always runs through the public CLI."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections import deque
from pathlib import Path

from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Select,
    Static,
)

from bindocracy.onboarding import project as project_api
from bindocracy.onboarding.project import Project
from bindocracy.onboarding.templates import lookup, runtime_fields

from .catalog import _requirements_text, catalog_report
from .cli import _recipe, _recipes
from .discovery import discover_assets
from .schema import Recipe
from .setup import _prepare_inputs

# IDs are stable for keyboard automation and App.run_test/Pilot consumers.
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
        supplied, _ = discover_assets(prerequisites, directory or project.images_dir, supplied)
    return supplied, settings


class SetupApp(App[tuple[Project, Path, list[dict]] | None]):
    """Interactive project setup and repeatable tool management.

    ``operation`` is the current asyncio task, ``process`` is the owned child,
    and ``completed`` contains only validated successful registrations. Tests and
    terminal drivers may await the task; no polling of subprocesses is necessary.
    """

    TITLE = "Bindocracy tool manager"
    CSS = """
    #project-form, #manager { height: 1fr; }
    #project-form { padding: 0 2; }
    #inventory { width: 36%; min-width: 26; }
    #tool-table { height: 1fr; }
    #tool-form { width: 1fr; padding: 0 1; }
    #details, #definition, #preview { height: auto; margin-bottom: 1; }
    #asset-fields, #text-fields { height: auto; }
    #status { height: 3; padding: 0 1; }
    #logs { height: 6; border: solid $primary; }
    #actions { height: 3; }
    #actions Button { min-width: 8; width: auto; margin-right: 1; }
    Label { height: auto; }
    Input, Select { margin-bottom: 1; }
    Checkbox { height: auto; }
    """
    BINDINGS = (
        Binding("ctrl+f", "search", "Search"),
        Binding("f2", "recipe_focus", "Recipe"),
        Binding("f3", "directory_focus", "Directory"),
        Binding("f4", "asset_focus", "Assets"),
        Binding("f5", "setting_focus", "Settings"),
        Binding("f6", "preview", "Preview"),
        Binding("f7", "link", "Use existing"),
        Binding("f8", "install", "Install"),
        Binding("escape", "cancel", "Cancel operation"),
        Binding("ctrl+q,ctrl+c", "quit", "Done / quit", priority=True),
    )

    def __init__(self, config: Path | None = None, project_dir: Path | None = None,
                 overrides: dict | None = None):
        super().__init__()
        self.config = config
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

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="project-form"):
            yield Static("Project setup — saving config does not install tools.")
            for _, identifier, label, _ in _PROJECT_FIELDS:
                yield Label(label)
                yield Input(id=identifier)
            yield Button("Save project", id="save-project", variant="primary")
        with Horizontal(id="manager"):
            with Vertical(id="inventory"):
                yield Input(placeholder="Search tools…", id="search")
                yield DataTable(id="tool-table", cursor_type="row")
            with VerticalScroll(id="tool-form"):
                yield Static("Select a tool", id="details", markup=False)
                yield Label("Acquisition recipe (local recipes are not runtime qualification)")
                yield Select([], id="recipe", prompt="Select recipe")
                yield Input(placeholder="Optional reviewed local recipe YAML", id="recipe-path")
                yield Button("Load recipe", id="load-recipe")
                yield Static("", id="definition", markup=False)
                yield Label("Preview mode")
                yield Select([("Use existing assets", "link"), ("Install / download / build", "install")],
                             value="link", allow_blank=False, id="mode")
                yield Label("Discover from directory, previous project, or managed receipts")
                yield Input(id="directory")
                with Vertical(id="asset-fields"):
                    pass
                with Vertical(id="text-fields"):
                    pass
                yield Label("Managed install root (blank: project default)")
                yield Input(id="root")
                yield Checkbox("I reviewed and accept the displayed license terms", id="accept-license")
                yield Checkbox("I approve this trusted source build (managed CPU allocation)", id="allow-build")
                yield Label("Container builder: singularity or apptainer")
                yield Input("singularity", id="builder")
                yield Checkbox("Use fakeroot for the approved build", id="fakeroot")
                yield Checkbox("Explicitly authorize THIS machine instead of managed Slurm", id="local-build")
                yield Label("Managed build CPUs / RAM GiB / walltime")
                yield Input("8", id="build-cpus")
                yield Input("16", id="build-memory")
                yield Input("02:00:00", id="build-walltime")
                yield Static("", id="preview", markup=False)
        yield Static(self.status_text, id="status", markup=False)
        yield RichLog(id="logs", markup=False, max_lines=1000, wrap=True)
        with Horizontal(id="actions"):
            yield Button("Preview", id="preview-inputs")
            yield Button("Use existing", id="use-existing", variant="primary")
            yield Button("Install", id="install", variant="warning")
            yield Button("Cancel", id="cancel")
            yield Button("Done", id="done")
        yield Footer()

    async def on_mount(self) -> None:
        self.query_one("#manager").display = False
        table = self.query_one("#tool-table", DataTable)
        table.add_columns("Tool", "Static registration")
        self._set_busy(True)
        try:
            source, project, values = await asyncio.to_thread(_initial_state, self.config, self.project_dir, self.overrides)
            self.config = source
            for key, identifier, _, _ in _PROJECT_FIELDS:
                self.query_one(f"#{identifier}", Input).value = values[key]
            self.recipes = await asyncio.to_thread(_recipes)
            if project is not None:
                self.project, self.project_path = project, source
                await self._show_manager()
            else:
                self._status("Complete the project fields, then Save project. No tools installed yet.")
        except (OSError, ValueError) as error:
            self._status(f"Project needs attention: {error}")
        finally:
            self._set_busy(False)

    def _status(self, text: str) -> None:
        self.status_text = text
        if not self._closing:
            self.query_one("#status", Static).update(text)
            self.query_one("#logs", RichLog).write(text)

    def _set_busy(self, value: bool) -> None:
        self.busy = value
        if self._closing:
            return
        for identifier in ("project-form", "manager", "preview-inputs", "use-existing", "install"):
            self.query_one(f"#{identifier}").disabled = value

    async def _show_manager(self) -> None:
        self.report = await asyncio.to_thread(catalog_report, self.project_path)
        if self._closing:
            return
        self.query_one("#project-form").display = False
        self.query_one("#manager").display = True
        self.query_one("#directory", Input).value = str(self.project.images_dir)
        self._filter_tools()
        if self.report["tools"]:
            await self.select_tool(self.selected_tool or self.report["tools"][0]["id"])
        self._status("Select a tool. Static registration is not GPU/runtime qualification; unknown resources remain unknown.")

    @on(Button.Pressed, "#save-project")
    async def save_project(self) -> None:
        if self.busy:
            return
        self._set_busy(True)
        try:
            overrides = dict(self.overrides)
            for key, identifier, _, kind in _PROJECT_FIELDS:
                value = self.query_one(f"#{identifier}", Input).value.strip()
                if value:
                    overrides[key] = kind(value)
            self.project, self.project_path = await asyncio.to_thread(
                project_api.setup, self.config, self.project_dir, interactive=False, overrides=overrides)
            await self._show_manager()
        except (OSError, ValueError) as error:
            self._status(f"Project needs attention: {error}")
        finally:
            self._set_busy(False)

    @on(Input.Changed, "#search")
    def search_changed(self) -> None:
        self._filter_tools()

    def _filter_tools(self) -> None:
        query = self.query_one("#search", Input).value.casefold().strip()
        table = self.query_one("#tool-table", DataTable)
        table.clear()
        for row in self.report["tools"]:
            if query in " ".join(str(row.get(key, "")) for key in ("id", "display_name", "category", "description")).casefold():
                table.add_row(row["display_name"], row["status"], key=row["id"])
        self.query_one("#tool-form").display = bool(table.row_count)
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
                   f"Static registration: {row['status']}", "GPU/runtime qualification: not established by setup."]
        details.extend(row.get("issues", []))
        related = [entry for entry in self.report["recipes"] if entry["tool"] == tool]
        if related:
            details.append("Resources (unknown is not a minimum): " + _requirements_text(related[0]["requirements"]))
            details.append(f"Upstream: {related[0]['repository_url']}")
            details.append(f"Documentation: {related[0]['documentation_url']}")
        else:
            details.append("Resource requirements: unknown. No shipped acquisition recipe; load a reviewed local recipe below.")
        self.query_one("#details", Static).update("\n".join(details))
        options = [(key, key) for key, recipe in self.recipes.items() if recipe.tool == tool]
        options.sort(key=lambda pair: (not all(asset.type == "local" for asset in self.recipes[pair[1]].assets), pair[0]))
        select = self.query_one("#recipe", Select)
        select.set_options(options)
        key = self.recipe_key if not changed and self.recipe_key in dict(options) else (options[0][1] if options else None)
        if changed:
            self.recipe_key = None
            self.recipe = None
            self.asset_fields.clear()
            self.text_fields.clear()
            self._discovered_assets.clear()
            self._inherited_text.clear()
        if key is not None:
            select.value = key
            await self._select_recipe(key)
        else:
            self.recipe = None
            self.recipe_key = None
            await self.query_one("#asset-fields").remove_children()
            await self.query_one("#text-fields").remove_children()
            self.query_one("#definition", Static).update("")

    @on(Select.Changed, "#recipe")
    async def recipe_changed(self, event: Select.Changed) -> None:
        if (isinstance(event.value, str) and event.value != self.recipe_key
                and event.value == self.query_one("#recipe", Select).value):
            await self._select_recipe(event.value)

    async def _select_recipe(self, key: str) -> None:
        recipe = self.recipes[key]
        old_assets = {key: self.query_one(f"#{identifier}", Input).value for key, identifier in self.asset_fields.items()}
        old_text = {key: self.query_one(f"#{identifier}", Input).value for key, identifier in self.text_fields.items()}
        self.recipe, self.recipe_key = recipe, key
        self._discovered_assets.clear()
        self._inherited_text.clear()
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
                else "existing local path"
            )
            description.append(f"  {asset.id}: {asset.kind}, {asset.type} — {source}")
        description.append(f"Full pinned recipe: bindocracy tools-catalog {key} --definition")
        self.query_one("#definition", Static).update("\n".join(description))
        existing = self.project.tools.get(recipe.tool, {}) if self.project else {}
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
            label = f"{asset.id}: {asset.kind} ({asset.type}); " + ("required local input" if asset.type == "local" else "path for Use existing; Install acquires pinned asset")
            await self.query_one("#asset-fields").mount(Label(label), Input(value, id=identifier))
        for index, field in enumerate(runtime_fields(recipe.tool)):
            if field.kind != "text":
                continue
            identifier = f"setting-{index}"
            self.text_fields[field.path] = identifier
            value = recipe.settings.get(field.path) or old_text.get(field.path) or lookup(existing, field.path) or ""
            await self.query_one("#text-fields").mount(
                Label(f"{field.path}" + (" (required)" if field.required else " (optional)")), Input(str(value), id=identifier))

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
            for key, value in self._inherited_text.items():
                field = self.query_one(f"#{self.text_fields[key]}", Input)
                if field.value == value:
                    field.value = ""
            self._inherited_text.clear()
        for key, field_id in self.text_fields.items():
            if identifier == field_id and event.value != self._inherited_text.get(key):
                self._inherited_text.pop(key, None)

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
        # Previously discovered provenance must be earned again by a complete
        # match, not promoted to an explicit user assertion by a preview.
        settings = {key: value for key, value in settings.items() if value != self._inherited_text.get(key)}
        explicit_settings = set(settings)
        assets, settings = await asyncio.to_thread(_inputs, self.recipe, self.project_path, link=link,
                                                  directory=directory, assets=assets, settings=settings)
        if self._closing:
            return assets, settings
        for key, value in assets.items():
            if key not in explicit_assets:
                self._discovered_assets[key] = str(value)
            self.query_one(f"#{self.asset_fields[key]}", Input).value = str(value)
        for key, value in settings.items():
            if key in self.text_fields:
                if key not in explicit_settings:
                    self._inherited_text[key] = value
                self.query_one(f"#{self.text_fields[key]}", Input).value = value
        self.query_one("#preview", Static).update("\n".join([
            "Existing installation" if link else "New installation",
            *(f"{key}: {value}" for key, value in assets.items()),
            *(f"{key}: {value}" for key, value in settings.items()),
        ]))
        return assets, settings

    @on(Button.Pressed, "#preview-inputs")
    async def action_preview(self) -> None:
        if self.busy or self.recipe is None or self.project_path is None:
            return
        self._set_busy(True)
        try:
            await self._prepare(self.query_one("#mode", Select).value == "link")
            self._status("Discovery preview only. Review every required path and text field; final validation occurs on action.")
        except (OSError, ValueError) as error:
            self._status(f"Inputs need attention: {error}\nSupply missing weights/revision, or select an eligible weights-download recipe. Ambiguous paths require explicit input.")
        finally:
            self._set_busy(False)

    @on(Button.Pressed, "#use-existing")
    def action_link(self) -> None:
        self._start_operation(link=True)

    @on(Button.Pressed, "#install")
    def action_install(self) -> None:
        self._start_operation(link=False)

    def _start_operation(self, *, link: bool) -> None:
        if self.busy or self.recipe is None or self.project_path is None:
            return
        if self.recipe.license.acceptance_required and not self.query_one("#accept-license", Checkbox).value:
            self._status("License approval required. Review the displayed terms and check acceptance; no operation started.")
            return
        if not link and any(asset.type == "build" for asset in self.recipe.assets) and not self.query_one("#allow-build", Checkbox).value:
            self._status("Build approval required. Review the pinned definition and explicitly approve; no operation started.")
            return
        self.cancel_requested = False
        self._set_busy(True)
        self.query_one("#mode", Select).value = "link" if link else "install"
        self.operation = asyncio.create_task(self._operate(link=link))

    async def _operate(self, *, link: bool) -> None:
        try:
            assets, settings = await self._prepare(link)
            if self.cancel_requested:
                self._status("Cancelled before action; no installation started.")
                return
            command = [sys.executable, "-m", "bindocracy.cli", "--json", "tools-link" if link else "tools-install",
                       self.recipe_key, "--project", str(self.project_path)]
            for key, value in assets.items():
                command.extend(["--asset", f"{key}={value}"])
            for key, value in settings.items():
                command.extend(["--set", f"{key}={value}"])
            if self.query_one("#accept-license", Checkbox).value:
                command.append("--accept-license")
            if not link:
                root = self.query_one("#root", Input).value.strip()
                if root:
                    command.extend(["--root", str(Path(root).expanduser())])
                command.extend(["--builder", self.query_one("#builder", Input).value.strip(),
                                "--build-cpus", self.query_one("#build-cpus", Input).value.strip(),
                                "--build-memory-gb", self.query_one("#build-memory", Input).value.strip(),
                                "--build-walltime", self.query_one("#build-walltime", Input).value.strip()])
                for identifier in ("allow-build", "fakeroot", "local-build"):
                    if self.query_one(f"#{identifier}", Checkbox).value:
                        command.append(f"--{identifier}")
            self.last_command = command
            self.stderr.clear()
            self._status("Running managed CLI operation; Escape cancels its owned process group. Logs appear below.")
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
                self._status("Cancelled; owned process group stopped. Completed assets may remain; inspect logs and refresh/retry before reuse. No success reported.")
                return
            if code:
                raise ValueError(f"CLI exited {code}: {''.join(self.stderr) or stdout.decode(errors='replace')}")
            payload = json.loads(stdout)
            if not isinstance(payload, dict) or payload.get("ok") is not True or not isinstance(payload.get("result"), dict):
                raise ValueError("CLI did not return a successful registration result")
            result = payload["result"]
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
            self._status(f"Registered {self.recipe.tool}: static paths validated. GPU/runtime qualification remains unverified.")
        except (OSError, ValueError) as error:
            self._status(f"Operation failed; correct inputs and retry: {error}")
        finally:
            if self.process is not None and self.process.returncode is None:
                await self._terminate_process()
            self.process = None
            self._io_task = None
            self._set_busy(False)

    async def _read_stderr(self) -> None:
        while chunk := await self.process.stderr.read(4096):
            text = chunk.decode(errors="replace")
            self.stderr.append(text)
            if not self._closing:
                self.query_one("#logs", RichLog).write(text)

    async def _terminate_process(self) -> None:
        async with self._stop_lock:
            process = self.process
            if process is None:
                return
            if process.returncode is not None and (self._io_task is None or self._io_task.done()):
                return
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            # Pipes remain open while owned descendants are alive, even if the
            # CLI leader has already exited. Wait for both, then escalate.
            async def stopped():
                await process.wait()
                if self._io_task is not None:
                    await asyncio.shield(self._io_task)
            try:
                await asyncio.wait_for(stopped(), timeout=5)
            except TimeoutError:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()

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
            return
        self.exit((self.project, self.project_path, self.completed) if self.project is not None else None)

    def action_search(self) -> None:
        if self.project is not None and not self.busy:
            self.query_one("#search", Input).focus()

    def _focus_input(self, identifier: str | None) -> None:
        if self.project is not None and not self.busy and identifier is not None:
            widget = self.query_one(f"#{identifier}")
            widget.scroll_visible(animate=False)
            widget.focus()

    def action_recipe_focus(self) -> None:
        self._focus_input("recipe")

    def action_directory_focus(self) -> None:
        self._focus_input("directory")

    def action_asset_focus(self) -> None:
        self._focus_input(next(iter(self.asset_fields.values()), None))

    def action_setting_focus(self) -> None:
        self._focus_input(next(iter(self.text_fields.values()), None))

    async def on_unmount(self) -> None:
        # Also cover programmatic App shutdown: never orphan an owned build.
        self._closing = True
        self.cancel_requested = True
        await self._terminate_process()
        if self.operation is not None and not self.operation.done():
            await self.operation


def run_setup_tui(config: Path | None = None, project_dir: Path | None = None,
                  overrides: dict | None = None) -> tuple[Project, Path, list[dict]]:
    result = SetupApp(config=config, project_dir=project_dir, overrides=overrides).run()
    if result is None:
        raise ValueError("Setup cancelled before saving a project; no installation started")
    return result
