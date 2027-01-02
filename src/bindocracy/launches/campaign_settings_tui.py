"""A small explicit budget form, backed by the same service as CLI flags/YAML."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Footer, Header, Input, Label, Static

from bindocracy.launches.campaign_settings import BUDGET_HELP, read_settings, save_settings


class CampaignSettingsApp(App[dict | None]):
    TITLE = "Bindocracy — campaign worker / GPU ceilings"
    BINDINGS = (
        Binding("ctrl+s", "save", "Save budgets", priority=True),
        Binding("escape", "cancel", "Cancel", priority=True),
        Binding("ctrl+q", "cancel", "Cancel", show=False, priority=True),
    )
    CSS = """
    #budget-fields { height: 1fr; padding: 0 1; }
    #budget-fields Label, #budget-help { height: auto; }
    #budget-help, #budget-fields Input { margin-bottom: 1; }
    #budget-actions { height: 3; padding: 0 1; }
    #budget-actions Button { margin-right: 1; }
    #budget-feedback { height: auto; max-height: 5; color: $error; padding: 0 1; }
    """

    def __init__(self, directory: Path):
        super().__init__()
        self.directory = directory
        self.original = read_settings(directory)
        self._saved = False

    def compose(self) -> ComposeResult:
        site = self.original["site"]
        yield Header()
        with VerticalScroll(id="budget-fields"):
            yield Static(BUDGET_HELP + " Save confirms these ceilings; Cancel discards all edits.",
                         id="budget-help", markup=False)
            yield Label("Campaign max_workers (shared simultaneous workers, at least 1)")
            yield Input(str(site["max_workers"]), id="max-workers", type="integer")
            yield Label("Campaign max_total_gpus (shared GPU budget; 0 permits CPU-only work)")
            yield Input(str(site["max_total_gpus"]), id="max-total-gpus", type="integer")
            yield Label("Default controller walltime (manual/native launches; e.g. 06:00:00)")
            yield Input(site["controller"]["walltime"], id="controller-walltime")
        yield Static("", id="budget-feedback", markup=False)
        with Horizontal(id="budget-actions"):
            yield Button("Save budgets", id="save-budgets", variant="primary")
            yield Button("Cancel", id="cancel-budgets")
        yield Footer()

    @on(Button.Pressed, "#save-budgets")
    def action_save(self):
        if self._saved:
            return
        try:
            document = deepcopy(self.original)
            document["site"].update(
                max_workers=int(self.query_one("#max-workers", Input).value),
                max_total_gpus=int(self.query_one("#max-total-gpus", Input).value),
                controller={"walltime": self.query_one("#controller-walltime", Input).value.strip()},
            )
            result = save_settings(self.directory, document, original=self.original)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, yaml.YAMLError) as error:
            self.query_one("#budget-feedback", Static).update(str(error))
            return
        self._saved = True
        self.query_one("#save-budgets", Button).disabled = True
        self.exit(result)

    @on(Button.Pressed, "#cancel-budgets")
    def action_cancel(self):
        self.exit(None)


def run_campaign_settings_tui(directory: Path) -> dict | None:
    return CampaignSettingsApp(directory).run()
