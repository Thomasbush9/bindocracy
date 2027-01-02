"""A single in-memory run document, edited as native fields or complete YAML."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from urllib.parse import quote

import duckdb
import yaml
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Footer, Header, Input, Label, Select, Static, TextArea

from bindocracy.launches.run_configuration import read_configuration, save_configuration

_ERRORS = (OSError, ValueError, TypeError, RuntimeError, KeyError, yaml.YAMLError, duckdb.Error)


def scalar_fields(mapping, prefix=()):
    """Keep the native hierarchy; lists and compound edits belong in full YAML."""
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue  # Non-string native keys remain editable in complete YAML.
        path = (*prefix, key)
        if isinstance(value, dict):
            yield from scalar_fields(value, path)
        elif value is None or isinstance(value, (str, bool, int, float)):
            yield path, value


def field_id(path):
    # Escape arbitrary native dictionary keys, including separators, without collisions.
    return "field-" + "--".join(
        quote(str(part), safe="").replace("-", "%2D").replace("_", "%5F")
        .replace(".", "%2E").replace("~", "%7E").replace("%", "_") for part in path
    )


def parse_scalar(text, previous, path):
    if isinstance(previous, str):
        return text
    value = yaml.safe_load(text)
    if isinstance(value, (dict, list)):
        raise TypeError(f"{'.'.join(path)} must be a scalar; use Advanced YAML for nested settings.")
    if isinstance(previous, bool) and not isinstance(value, bool):
        raise TypeError(f"{'.'.join(path)} must be true or false.")
    if isinstance(previous, int) and not isinstance(previous, bool) and type(value) is not int:
        raise TypeError(f"{'.'.join(path)} must be an integer.")
    if isinstance(previous, float):
        # PyYAML treats Python's scientific notation (e.g. 1e-05) as a string.
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                pass
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise TypeError(f"{'.'.join(path)} must be a number.")
    return value


class RunConfigurationScreen(Screen):
    """Saving is the only filesystem action; cancel discards every pending edit."""

    BINDINGS = (
        Binding("ctrl+s", "save", "Save run", priority=True),
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("ctrl+q", "cancel", "Cancel", show=False, priority=True),
    )
    CSS = """
    #configuration-body { height: 1fr; padding: 0 1; }
    #configuration-fields, #native-fields { height: auto; }
    #configuration-fields Input { margin-bottom: 1; }
    #configuration-fields Label { height: auto; }
    #budget-note, #configuration-help { height: auto; margin-bottom: 1; }
    #editor-toolbar, #configuration-actions { height: 3; }
    #editor-toolbar Button, #configuration-actions Button { margin-right: 1; }
    #configuration-actions { padding: 0 1; }
    #configuration-feedback { height: auto; max-height: 4; color: $error; padding: 0 1; }
    #configuration-yaml { height: 1fr; min-height: 8; }
    """

    def __init__(self, directory: Path, name: str, document: dict, *, original=None):
        super().__init__()
        self.directory = directory
        self.run_name = name
        self.document = deepcopy(document)
        self.original = original
        self._stage = None
        self._fields = []
        self._yaml_mode = False
        self._saved = False

    def stage_options(self):
        return [(f"{role[:-1]}: {label} ({launch.get('tool', '?')})", f"{role}/{label}")
                for role in ("generators", "scorers")
                for label, launch in self.document[role].items()]

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="editor-toolbar"):
            yield Button("Advanced YAML (all settings)", id="show-yaml")
            yield Button("Apply YAML / show fields", id="show-fields")
        with VerticalScroll(id="configuration-body"):
            yield Static("Save confirms these settings; no jobs are submitted. Cancel discards changes. "
                         "Relative paths resolve against the campaign directory.", id="configuration-help")
            with Vertical(id="configuration-fields"):
                yield Label("Run name")
                yield Input(self.document["name"], id="configuration-name", disabled=self.original is not None)
                yield Checkbox("Enabled for campaign dispatch", value=self.document.get("enabled", True),
                               id="configuration-enabled")
                yield Label("Stage to configure (each stage has independent settings)")
                yield Select(self.stage_options(), allow_blank=False, id="configuration-stage")
                yield Static("", id="budget-note", markup=False)
                with Vertical(id="native-fields"):
                    pass
                yield Static("Orchestration, hotspots, nested science and cluster settings: Advanced YAML.")
            yield TextArea(id="configuration-yaml")
        yield Static("", id="configuration-feedback", markup=False)
        with Horizontal(id="configuration-actions"):
            yield Button("Save run", id="save-configuration", variant="primary")
            yield Button("Cancel", id="cancel-configuration")
        yield Footer()

    async def on_mount(self):
        self.query_one("#configuration-yaml").display = False
        self.query_one("#show-fields").display = False
        self._stage = self.query_one("#configuration-stage", Select).value
        await self.render_stage()

    def launch(self):
        role, label = self._stage.split("/", 1)
        return self.document[role][label]

    async def render_stage(self):
        launch = self.launch()
        tool = launch.get("tool")
        note = "Walltime is a per-worker limit. jobs is the independent worker count, never derived from walltime."
        if tool == "bindcraft2":
            note += (" designs_per_job is the accepted-design goal per job (can overshoot); "
                     "max_trajectories caps attempts. Filters or time limits may reduce accepted output.")
        elif tool == "pxdesign":
            note += " designs_per_job requests samples/summary rows; rows may include failed designs."
        self.query_one("#budget-note", Static).update(note)
        fields = self.query_one("#native-fields", Vertical)
        await fields.remove_children()
        ordered = {key: launch[key] for key in ("binder_length", "resources", "settings", "cluster", "hotspots")
                   if key in launch and not (key == "binder_length" and launch.get("stage") == "score")}
        self._fields = list(scalar_fields(ordered))
        widgets = []
        for path, value in self._fields:
            widgets.append(Label(" / ".join(path)))
            text = "null" if value is None else str(value).lower() if isinstance(value, bool) else str(value)
            widgets.append(Input(text, id=field_id(path)))
        await fields.mount(*widgets)

    def flush_fields(self):
        """Parse everything first, so a malformed field cannot partly replace the document."""
        values = [(path, parse_scalar(self.query_one(f"#{field_id(path)}", Input).value, previous, path))
                  for path, previous in self._fields]
        launch = self.launch()
        for path, value in values:
            parent = launch
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
        self.document["name"] = self.query_one("#configuration-name", Input).value.strip()
        self.document["enabled"] = self.query_one("#configuration-enabled", Checkbox).value

    def error(self, error):
        self.query_one("#configuration-feedback", Static).update(str(error))

    @on(Select.Changed, "#configuration-stage")
    async def change_stage(self, event):
        if self._stage is None or event.value == self._stage or event.value is Select.BLANK:
            return
        try:
            self.flush_fields()
        except _ERRORS as error:
            self.error(error)
            with self.prevent(Select.Changed):
                event.select.value = self._stage
            return
        self._stage = event.value
        await self.render_stage()
        self.error("")

    @on(Button.Pressed, "#show-yaml")
    def show_yaml(self):
        try:
            self.flush_fields()
        except _ERRORS as error:
            self.error(error)
            return
        self.query_one("#configuration-yaml", TextArea).load_text(yaml.safe_dump(self.document, sort_keys=False))
        self.set_yaml_mode(True)
        self.query_one("#configuration-yaml", TextArea).focus()

    def set_yaml_mode(self, enabled):
        self._yaml_mode = enabled
        self.query_one("#configuration-fields").display = not enabled
        self.query_one("#configuration-yaml").display = enabled
        self.query_one("#show-yaml").display = not enabled
        self.query_one("#show-fields").display = enabled
        self.error("")

    def parse_yaml(self):
        document = yaml.safe_load(self.query_one("#configuration-yaml", TextArea).text)
        if not isinstance(document, dict) or not isinstance(document.get("name"), str):
            raise TypeError("Run YAML must be a mapping with a name.")
        for role in ("generators", "scorers"):
            stages = document.get(role)
            if not isinstance(stages, dict) or not stages or any(
                not isinstance(label, str) or not isinstance(launch, dict) for label, launch in stages.items()
            ):
                raise TypeError(f"{role} must contain named, inlined tool configuration mappings.")
        if not isinstance(document.get("enabled", True), bool):
            raise TypeError("enabled must be true or false.")
        if not isinstance(document.get("orchestration", {}), dict):
            raise TypeError("orchestration must be a mapping.")
        if self.original is not None and document["name"] != self.run_name:
            raise ValueError("An existing draft cannot be renamed here; create a new named run instead.")
        return document

    @on(Button.Pressed, "#show-fields")
    async def show_fields(self):
        try:
            document = self.parse_yaml()
        except _ERRORS as error:
            self.error(error)
            return
        self.document = document
        self.query_one("#configuration-name", Input).value = document["name"]
        self.query_one("#configuration-enabled", Checkbox).value = document.get("enabled", True)
        options = self.stage_options()
        if self._stage not in {value for _, value in options}:
            self._stage = options[0][1]
        with self.prevent(Select.Changed):
            select = self.query_one("#configuration-stage", Select)
            select.set_options(options)
            select.value = self._stage
        await self.render_stage()
        self.set_yaml_mode(False)

    @on(Button.Pressed, "#save-configuration")
    def action_save(self):
        if self._saved:
            return
        try:
            if self._yaml_mode:
                document = self.parse_yaml()
            else:
                self.flush_fields()
                document = self.document
            result = save_configuration(self.directory, document["name"], document, original=self.original)
        except _ERRORS as error:
            self.error(error)
            return
        self._saved = True
        self.query_one("#save-configuration", Button).disabled = True
        self.finish(result)

    @on(Button.Pressed, "#cancel-configuration")
    def action_cancel(self):
        self.finish(None)

    def finish(self, result):
        """Standalone editors end their app; an embedding app overrides this to return to itself."""
        self.app.exit(result)


class EditRunApp(App[dict | None]):
    TITLE = "Bindocracy — edit unsubmitted run"

    def __init__(self, directory: Path, name: str):
        super().__init__()
        self.directory = directory
        self.run_name = name
        self.original = read_configuration(directory, name)

    def on_mount(self):
        self.push_screen(RunConfigurationScreen(self.directory, self.run_name, self.original,
                                               original=self.original))


def run_edit_run_tui(directory: Path, name: str) -> dict | None:
    return EditRunApp(directory, name).run()
