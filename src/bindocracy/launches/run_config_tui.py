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
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    Footer,
    Header,
    Input,
    Label,
    Select,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)

from bindocracy.config.models import slurm_walltime_seconds
from bindocracy.launches.run_budget import preview_budget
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
    #configuration-fields, #native-fields, #configuration-tabs, TabPane { height: auto; }
    #configuration-tabs ContentSwitcher { height: auto; }
    #configuration-fields Input { margin-bottom: 1; }
    #configuration-fields Label { height: auto; }
    #budget-note, #sample-summary, #configuration-help, #budget-summary, #budget-preview, #deadline-help {
        height: auto; margin-bottom: 1;
    }
    #editor-toolbar, #configuration-actions, #configuration-identity { height: 3; }
    #configuration-name { width: 1fr; }
    #configuration-enabled { width: auto; }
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
        self._ready = False
        self._preview_timer = None
        self._budget_input_ids = {
            "configuration-concurrency", "configuration-queue-buffer", "configuration-deadline-seconds",
            "configuration-controller-walltime",
            *(field_id(path) for path in (
                ("resources", "walltime"), ("resources", "gpus"),
                ("settings", "sampling", "jobs"), ("settings", "sampling", "designs_per_job"),
                ("settings", "sampling", "max_trajectories"), ("settings", "sharding", "jobs"),
            )),
        }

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
                with Horizontal(id="configuration-identity"):
                    yield Input(self.document["name"], id="configuration-name", disabled=self.original is not None)
                    yield Checkbox("Enabled for campaign dispatch", value=self.document.get("enabled", True),
                                   id="configuration-enabled")
                with TabbedContent(initial="tool-settings", id="configuration-tabs"):
                    with TabPane("Tool settings", id="tool-settings"):
                        yield Label("Stage to configure (each stage has independent settings)")
                        yield Select(self.stage_options(), allow_blank=False, id="configuration-stage")
                        yield Static("", id="budget-summary", markup=False)
                        yield Static("", id="sample-summary", markup=False)
                        with Collapsible(title="Samples, jobs and stopping rules", collapsed=True):
                            yield Static("", id="budget-note", markup=False)
                        with Vertical(id="native-fields"):
                            pass
                        yield Static("Lists, nested science and all other settings: Advanced YAML.")
                    with TabPane("Run budget", id="run-budget"):
                        yield Label("Concurrent independent stages (not jobs per tool)")
                        yield Input(id="configuration-concurrency")
                        yield Label("Deadline mode")
                        yield Select([("Automatic — cover worker waves and queue allowance", "auto"),
                                      ("Manual — explicit deadline and controller walltime", "manual")],
                                     allow_blank=False, id="configuration-deadline-mode")
                        yield Label("Queue allowance (seconds)")
                        yield Input(id="configuration-queue-buffer")
                        yield Label("Manual run deadline (seconds)")
                        yield Input(id="configuration-deadline-seconds")
                        yield Label("Manual controller walltime (Slurm time, e.g. 16:00:00)")
                        yield Input(id="configuration-controller-walltime")
                        yield Static("Automatic mode previews the deadline and controller walltime below. "
                                     "Manual mode must cover the planned work and queue allowance. "
                                     "Job walltime is separate: configure it per tool.",
                                     id="deadline-help")
                        yield Static("", id="budget-preview", markup=False)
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
        self.load_budget_fields()
        await self.render_stage()
        self._ready = True
        self.refresh_budget()

    def load_budget_fields(self):
        orchestration = self.document.get("orchestration", {})
        with self.prevent(Input.Changed, Select.Changed):
            self.query_one("#configuration-concurrency", Input).value = str(orchestration.get("concurrency", 1))
            self.query_one("#configuration-deadline-mode", Select).value = orchestration.get("deadline_mode", "auto")
            self.query_one("#configuration-queue-buffer", Input).value = str(
                orchestration.get("queue_buffer_seconds", 3600))
            self.query_one("#configuration-deadline-seconds", Input).value = str(
                orchestration.get("deadline_seconds", ""))
            self.query_one("#configuration-controller-walltime", Input).value = str(
                orchestration.get("controller", {}).get("walltime", ""))
        self.set_deadline_mode()

    def set_deadline_mode(self):
        automatic = self.query_one("#configuration-deadline-mode", Select).value == "auto"
        self.query_one("#configuration-deadline-seconds", Input).disabled = automatic
        self.query_one("#configuration-controller-walltime", Input).disabled = automatic

    def budget_fields(self):
        orchestration = dict(self.document.get("orchestration", {}))
        mode = self.query_one("#configuration-deadline-mode", Select).value
        if mode not in ("auto", "manual"):
            raise ValueError("deadline_mode must be auto or manual.")
        # Retain omitted authoring defaults unless the user changes them.
        for key, selector, default, minimum in (
            ("concurrency", "#configuration-concurrency", 1, 1),
            ("queue_buffer_seconds", "#configuration-queue-buffer", 3600, 0),
        ):
            value = parse_scalar(self.query_one(selector, Input).value, default, ("orchestration", key))
            if value < minimum:
                raise ValueError(f"{key} must be at least {minimum}.")
            if key in orchestration or value != default:
                orchestration[key] = value
        if "deadline_mode" in orchestration or mode != "auto":
            orchestration["deadline_mode"] = mode
        if mode == "manual":
            deadline = parse_scalar(self.query_one("#configuration-deadline-seconds", Input).value,
                                    1, ("orchestration", "deadline_seconds"))
            walltime = self.query_one("#configuration-controller-walltime", Input).value.strip()
            if deadline < 1:
                raise ValueError("deadline_seconds must be a positive integer.")
            if deadline >= slurm_walltime_seconds(walltime):
                raise ValueError("Manual deadline_seconds must be shorter than controller.walltime.")
            orchestration["deadline_seconds"] = deadline
            orchestration["controller"] = {**orchestration.get("controller", {}), "walltime": walltime}
        return orchestration

    def refresh_budget(self):
        if not self._ready or self._yaml_mode:
            return
        try:
            self.flush_fields()
            self.update_stage_note()
            budget = preview_budget(self.directory, self.document)
        except _ERRORS as error:
            self.query_one("#budget-preview", Static).update(f"Budget unavailable: {error}")
            self.query_one("#budget-summary", Static).update(
                "Budget unavailable — correct fields or use Run budget. "
                "Campaign ceilings: bindocracy campaign-settings --tui")
            return
        ceilings = (f"Campaign ceilings (shared): {budget['max_workers']} workers, "
                    f"{budget['max_total_gpus']} GPUs")
        allocations = ", ".join(f"{stage}: {workers}" for stage, workers in budget["stage_workers"].items())
        self.query_one("#budget-summary", Static).update(
            f"{ceilings}. Stage concurrency: {budget['concurrency']}.\n"
            f"Effective stage workers — {allocations}\n"
            "Change ceilings: bindocracy campaign-settings --tui")
        if self.query_one("#configuration-deadline-mode", Select).value == "auto":
            with self.prevent(Input.Changed):
                self.query_one("#configuration-deadline-seconds", Input).value = str(budget["deadline_seconds"])
                self.query_one("#configuration-controller-walltime", Input).value = budget["controller_walltime"]
        lines = [
            ceilings,
            "Change ceilings: bindocracy campaign-settings --tui",
            f"Stage concurrency: {budget['concurrency']}; effective stage worker allocations:",
        ]
        for stage, workers in budget["stage_workers"].items():
            seconds = budget["stage_seconds"][stage]
            lines.append(f"  {stage}: {workers} workers; deadline budget: {seconds:,} seconds")
        lines.extend([
            f"Run deadline: {budget['deadline_seconds']:,} seconds",
            f"Controller walltime: {budget['controller_walltime']}",
            "Worker/GPU ceilings are shared with other runs; scheduler availability is not guaranteed.",
        ])
        lines.extend(f"Warning: {warning}" for warning in budget["warnings"])
        self.query_one("#budget-preview", Static).update("\n".join(lines))

    @on(Input.Changed)
    def fields_changed(self, event):
        if not self._ready or self._yaml_mode or event.input.id not in self._budget_input_ids:
            return
        if self._preview_timer is not None:
            self._preview_timer.stop()
        self._preview_timer = self.set_timer(0.2, self.refresh_budget)

    @on(Select.Changed, "#configuration-deadline-mode")
    def change_deadline_mode(self):
        if not self._ready:
            return
        self.set_deadline_mode()
        self.refresh_budget()

    def launch(self):
        role, label = self._stage.split("/", 1)
        return self.document[role][label]

    def update_stage_note(self):
        launch = self.launch()
        tool = launch.get("tool")
        scoring = self._stage.startswith("scorers/")
        sampling = launch.get("settings", {}).get("sampling", {})
        jobs = sampling.get("jobs", 1)
        summary = f"Independent tasks: {jobs} (not guaranteed simultaneous)."
        note = "Job walltime is a per-worker time limit, not a sample count. "
        if scoring and tool == "function":
            summary = "CPU function scorer: one task over actual available candidates; no scoring shards."
            note += ("CPU function scorers process actual candidates in one task; "
                     "they do not use settings.sharding.jobs.")
        elif scoring:
            shards = launch.get("settings", {}).get("sharding", {}).get("jobs", 1)
            summary = f"Scoring jobs/shards: {shards}; split actual candidates, not generator targets."
            note += ("Scoring jobs/shards split actual available candidates, not generator targets. "
                     "Campaign ceilings and stage allocation limit simultaneous workers.")
        else:
            note += ("sampling.jobs is the number of independent tasks, not guaranteed simultaneous workers. "
                     "See Run budget for effective capacity. ")
        if tool == "bindcraft2":
            note += ("designs_per_job is the accepted-design goal per job (can overshoot); "
                     "max_trajectories is the trajectory attempt cap, not guaranteed acceptances. "
                     "Jobs stop early at the accepted-design target or attempt cap; "
                     "filters, failures or job walltime can reduce output.")
            goal = sampling.get("designs_per_job")
            attempts = sampling.get("max_trajectories")
            summary += f" Accepted target: {goal}/job; attempt cap: {attempts}/job."
            if isinstance(goal, int) and isinstance(attempts, int) and attempts < goal:
                summary += f" Warning: accepted target {goal} exceeds attempt cap {attempts}; output is not guaranteed."
                note += (f" Warning: accepted-design target {goal} exceeds attempt cap {attempts}. "
                         "One trajectory can yield multiple accepted variants, but output is not guaranteed.")
        elif tool == "pxdesign":
            jobs = sampling.get("jobs")
            designs = sampling.get("designs_per_job")
            note += "Requested samples = jobs × designs_per_job"
            if isinstance(jobs, int) and isinstance(designs, int):
                note += f" = {jobs} × {designs} = {jobs * designs}"
                summary = f"{jobs} independent tasks × {designs} samples/job = {jobs * designs} requested samples (failures possible)."
            note += "; rows may include failed designs, so this is not a successful-design guarantee."
        self.query_one("#budget-note", Static).update(note)
        self.query_one("#sample-summary", Static).update(summary)

    async def render_stage(self):
        launch = self.launch()
        self.update_stage_note()
        fields = self.query_one("#native-fields", Vertical)
        await fields.remove_children()
        ordered = {key: launch[key] for key in ("binder_length", "resources", "settings", "cluster", "hotspots")
                   if key in launch and not (key == "binder_length" and launch.get("stage") == "score")}
        self._fields = list(scalar_fields(ordered))
        widgets = []
        for path, value in self._fields:
            label = " / ".join(path)
            if path == ("settings", "sampling", "jobs"):
                label += " — independent tasks (not guaranteed simultaneous)"
            elif path == ("settings", "sharding", "jobs"):
                label += " — scoring jobs/shards (split actual candidates)"
            widgets.append(Label(label))
            text = "null" if value is None else str(value).lower() if isinstance(value, bool) else str(value)
            widgets.append(Input(text, id=field_id(path)))
        await fields.mount(*widgets)

    def flush_fields(self):
        """Parse everything first, so a malformed field cannot partly replace the document."""
        values = [(path, parse_scalar(self.query_one(f"#{field_id(path)}", Input).value, previous, path))
                  for path, previous in self._fields]
        orchestration = self.budget_fields()
        launch = self.launch()
        for path, value in values:
            parent = launch
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
        self.document["orchestration"] = orchestration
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
        self._ready = False
        await self.render_stage()
        self._ready = True
        self.refresh_budget()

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
        orchestration = document.get("orchestration", {})
        if not isinstance(orchestration, dict):
            raise TypeError("orchestration must be a mapping.")
        if orchestration.get("deadline_mode", "auto") not in ("auto", "manual"):
            raise ValueError("deadline_mode must be auto or manual.")
        for key, minimum in (("concurrency", 1), ("queue_buffer_seconds", 0), ("deadline_seconds", 1)):
            if key in orchestration and (type(orchestration[key]) is not int or orchestration[key] < minimum):
                raise ValueError(f"{key} must be an integer of at least {minimum}.")
        if not isinstance(orchestration.get("controller", {}), dict):
            raise TypeError("controller must be a mapping.")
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
        self._ready = False
        self.document = document
        self.load_budget_fields()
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
        self._ready = True
        self.refresh_budget()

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
        self.app.exit(result)

    @on(Button.Pressed, "#cancel-configuration")
    def action_cancel(self):
        self.app.exit(None)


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
