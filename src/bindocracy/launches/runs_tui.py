"""Terminal authoring only; saving delegates to the shared run service."""
from __future__ import annotations

from pathlib import Path

import duckdb
import yaml
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Footer, Header, Input, Label, SelectionList, Static

from bindocracy.launches.run_config_tui import RunConfigurationScreen
from bindocracy.launches.run_configuration import new_configuration, save_configuration
from bindocracy.launches.runs import installed_tools


class NewRunApp(App[dict | None]):
    """Select installed tools and save editable YAML without submitting a job."""

    TITLE = "Bindocracy — new run"
    BINDINGS = (
        Binding("ctrl+s", "create", "Create run", priority=True),
        Binding("ctrl+e", "configure", "Configure", priority=True),
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("ctrl+q", "cancel", "Cancel", show=False, priority=True),
    )
    CSS = """
    #form { padding: 0 1; }
    #fields { height: 5; }
    #fields > Vertical { width: 1fr; padding-right: 1; }
    #selections { height: 10; }
    #selections > Vertical { width: 1fr; padding-right: 1; }
    SelectionList { height: 8; }
    #models, #feedback, #instructions { height: auto; margin-bottom: 1; }
    #feedback { color: $error; }
    #actions { height: 3; padding: 0 1; }
    #actions Button { margin-right: 1; }
    """

    def __init__(self, directory: Path, name: str, *, generators=(), scorers=(),
                 binder_length: int | None = None):
        super().__init__()
        self.directory = directory
        self.run_name = name
        self.binder_length = binder_length
        self.choices = installed_tools(directory)
        for label, selected, available in (
            ("generator", generators, self.choices["generators"]),
            ("scorer", scorers, self.choices["scorer_choices"]),
        ):
            if len(set(selected)) != len(selected):
                raise ValueError("Repeated tool selections need distinct named entries in --config RUN.yaml")
            unknown = set(selected) - set(available)
            if unknown:
                raise ValueError(f"Unavailable {label} selections: {', '.join(sorted(unknown))}")
        self.generators = generators
        self.scorers = scorers
        self._saved = False

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="form"):
            yield Static("Select tools with Space; Tab moves between fields. Configure edits each stage before saving; "
                         "Create uses defaults. Neither submits jobs.",
                         id="instructions")
            with Horizontal(id="fields"):
                with Vertical():
                    yield Label("Run name")
                    yield Input(self.run_name, id="run-name")
                with Vertical():
                    yield Label("Binder length")
                    yield Input("" if self.binder_length is None else str(self.binder_length),
                                type="integer", id="binder-length")
            with Horizontal(id="selections"):
                with Vertical():
                    yield Label("Installed generators (Space to toggle)")
                    yield SelectionList(*[
                        (name, name, name in self.generators) for name in self.choices["generators"]
                    ], id="generators")
                with Vertical():
                    yield Label("Campaign scorers / eligible presets")
                    yield SelectionList(*[
                        (name, name, name in self.scorers) for name in self.choices["scorer_choices"]
                    ], id="scorers")
            models = [
                row["name"] + (f" ({', '.join(row['variants'])})" if row["variants"] else "")
                for row in self.choices["scorer_models"]
            ]
            yield Static("Installed scorer models: " + (", ".join(models) or "none"),
                         id="models", markup=False)
            yield Static("", id="feedback", markup=False)
        with Horizontal(id="actions"):
            yield Button("Configure…", id="configure", variant="primary")
            yield Button("Create run", id="create")
            yield Button("Cancel", id="cancel")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#generators", SelectionList).focus()

    def configuration(self) -> dict:
        generators = self.query_one("#generators", SelectionList).selected
        scorers = self.query_one("#scorers", SelectionList).selected
        if not generators or not scorers:
            raise ValueError("Select at least one generator and one scorer.")
        value = self.query_one("#binder-length", Input).value.strip()
        if not value.isdecimal() or int(value) < 1:
            raise ValueError("Binder length must be a positive integer.")
        return new_configuration(
            self.directory, self.query_one("#run-name", Input).value.strip(),
            generators=generators, scorers=scorers, binder_length=int(value),
        )

    @on(Button.Pressed, "#configure")
    def action_configure(self) -> None:
        if isinstance(self.screen, RunConfigurationScreen):
            return
        try:
            document = self.configuration()
        except (OSError, ValueError, RuntimeError, KeyError, yaml.YAMLError, duckdb.Error) as error:
            feedback = self.query_one("#feedback", Static)
            feedback.update(str(error))
            feedback.scroll_visible()
            return
        self.push_screen(RunConfigurationScreen(self.directory, document["name"], document))

    @on(Button.Pressed, "#create")
    def action_create(self) -> None:
        if self._saved:
            return
        if isinstance(self.screen, RunConfigurationScreen):
            self.screen.action_save()
            return
        feedback = self.query_one("#feedback", Static)
        try:
            document = self.configuration()
            result = save_configuration(self.directory, document["name"], document)
        except (OSError, ValueError, RuntimeError, KeyError, yaml.YAMLError, duckdb.Error) as error:
            feedback.update(str(error))
            feedback.scroll_visible()
            return
        self._saved = True
        self.query_one("#create", Button).disabled = True
        self.exit(result)

    @on(Button.Pressed, "#cancel")
    def action_cancel(self) -> None:
        self.exit(None)


def run_new_run_tui(directory: Path, name: str, *, generators=(), scorers=(),
                    binder_length: int | None = None) -> dict | None:
    return NewRunApp(directory, name, generators=generators, scorers=scorers,
                     binder_length=binder_length).run()
