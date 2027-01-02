"""Terminal tool manager: one inventory, keyboard-first.

Everything that downloads, builds, registers or submits is a reviewed job that
runs the public CLI in its own process group. Reviews come from ``plan_tool``
(and the GPU-test/weights equivalents), so this module holds no resolution rules.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import DataTable, Footer, Input, OptionList, RichLog, Static
from textual.widgets.option_list import Option

from bindocracy.onboarding import project as project_api
from bindocracy.onboarding.environment import cache_path, initialize, user_config_path
from bindocracy.onboarding.inventory import STATES, inventory_report, inventory_rows
from bindocracy.onboarding.project import Project
from bindocracy.onboarding.templates import lookup, runtime_fields
from bindocracy.runs.msa import MsaConfig

from .batch import Batch, Job, JobSpec
from .catalog import catalog_report
from .cli import load_recipe_choice, shipped_recipes
from .gpu_test import describe_plan, gpu_test_plan, plan_digest
from .install import registration_lock
from .layout import installation_root
from .plan import (
    ToolRequest,
    asset_label,
    confirm_registration,
    plan_command,
    plan_tool,
    recheck_plan,
    setting_label,
)
from .schema import Recipe
from .storage import estimate_storage
from .weights import weight_bundles, weight_status

# name: text, strong text, background, surface, accent, warning, error, dim, line, cursor row, field
THEMES = {
    "forest": ("#c8cec9", "#eeeeee", "#0c0e0d", "#151917", "#77ca9b", "#cbc06c", "#dc4c4c", "#6b736e",
               "#3a423d", "#24312a", "#262e2a"),
    "ocean": ("#c9d3e0", "#f0f4f9", "#0b1017", "#121a24", "#6cb6ff", "#e3b341", "#f47067", "#68778a",
              "#2b3a4d", "#1b2b40", "#1c2836"),
    "amber": ("#d8cfc0", "#f5eee2", "#100d09", "#1a1510", "#e8a33d", "#d6c46a", "#e05f4b", "#7d7263",
              "#453a2b", "#33281a", "#2a2219"),
    "mono": ("#d6d6d6", "#ffffff", "#000000", "#111111", "#ffffff", "#bdbdbd", "#ff6b6b", "#808080",
             "#444444", "#333333", "#222222"),
    "paper": ("#2b2f2c", "#111111", "#f6f4ee", "#ebe8df", "#1f7a4d", "#8a6d00", "#b3261e", "#7b8079",
              "#c9c5b8", "#d7e6dc", "#dedacd"),
}
GREEN, YELLOW, RED, DIM = "#77ca9b", "#cbc06c", "#dc4c4c", "#6b736e"
COLOURS = {"green": GREEN, "yellow": YELLOW, "dim": DIM}
APPROVAL_KEYS = "abcdfghjklmnpqrstuvwxyz"  # e and o are review actions


def use_palette(name: str) -> None:
    """Point the colours used in drawn text at a theme; CSS follows the Textual theme."""
    global GREEN, YELLOW, RED, DIM
    GREEN, YELLOW, RED, DIM = THEMES[name][4:8]
    COLOURS.update(green=GREEN, yellow=YELLOW, dim=DIM)


def _preferences() -> Path:
    return user_config_path().parent / "tui.json"


def saved_theme() -> str:
    name = os.environ.get("BINDOCRACY_THEME")
    if not name:
        try:
            name = json.loads(_preferences().read_text()).get("theme")
        except (OSError, ValueError, AttributeError):
            name = None
    return name if name in THEMES else "forest"


def plan_problems(plan: dict) -> list[str]:
    problems = [*plan["problems"], *(f"{row['label']}: {row['issue']}" for row in
                                     (*plan["assets"], *plan["settings"]) if row["issue"])]
    return [text.replace("configure them with bindocracy tools init --config YAML",
                         "close this and press , to add your Slurm account") for text in problems]
CLI = (sys.executable, "-m", "bindocracy.cli", "--json")

_PROJECT_FIELDS = (
    ("project_dir", "Project directory", str),
    ("images_dir", "Asset cache (where tools and weights are stored)", str),
    ("cluster.account", "Slurm GPU account (only for builds, tests and runs)", str),
    ("cluster.default_partition", "GPU partition", str),
    ("site.controller.account", "CPU account (blank: GPU account)", str),
    ("site.controller.partition", "CPU partition", str),
    ("site.controller.cpus", "Controller CPUs", int),
    ("site.controller.memory_gb", "Controller RAM (GiB)", int),
    ("site.controller.walltime", "Controller walltime", str),
    ("site.max_workers", "Maximum workers", int),
    ("site.max_total_gpus", "Maximum total GPUs", int),
)
_MSA_FIELDS = (
    ("container", "container", "Container image (.sif) with GPU ColabFold search"),
    ("database", "database", "GPU-prepared MMseqs database directory"),
    ("cache", "cache", "Alignment cache directory"),
    ("resources.cpus", "cpus", "Search CPUs"),
    ("resources.memory_gb", "memory-gb", "Search RAM (GiB)"),
    ("resources.walltime", "walltime", "Search walltime (HH:MM:SS)"),
    ("uniref_db", "uniref-db", "UniRef database prefix"),
    ("environment_db", "environment-db", "Environmental database prefix"),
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
            pass  # A partial configuration belongs in the editable settings form.
    defaults = {
        "project_dir": str(destination), "images_dir": str(destination / "images"),
        "site.controller.cpus": 1, "site.controller.memory_gb": 2,
        "site.controller.walltime": "02:00:00", "site.max_workers": 1, "site.max_total_gpus": 1,
    }
    values = {key: str(lookup(data, key) if lookup(data, key) not in (None, "") else defaults.get(key, ""))
              for key, _, _ in _PROJECT_FIELDS}
    return source, project, values


def _save_project(config: Path | None, project_dir: Path | None, overrides: dict, saved: Path | None):
    # Settings must not overwrite a tool registration completed while the form
    # was open: setup reads the latest document inside the same lock.
    with registration_lock(saved.parent, wait=True) if saved else nullcontext():
        return project_api.setup(config, project_dir, interactive=False, overrides=overrides)


def _size(value: float | None) -> str:
    if value is None:
        return "?"
    for unit in ("B", "K", "M", "G", "T"):
        if value < 1024 or unit == "T":
            return f"{value:.0f}{unit}" if unit in "BK" else f"{value:.1f}{unit}"
        value /= 1024
    raise AssertionError("unreachable")


def _bar(done: float, total: float, width: int) -> str:
    filled = round(width * min(1.0, done / total)) if total else 0
    return "█" * filled + "░" * (width - filled)


def load_state(config: Path) -> dict:
    """Everything the inventory shows, read in one worker thread."""
    project, path = project_api.load_project(config, validate_installation=False)
    report = inventory_report(path)
    catalog = catalog_report(path)
    rows = inventory_rows(report)
    if "msa" not in report["installations"]:
        rows.append({"id": "msa", "name": "Local MSA (ColabFold)", "state": "not_installed",
                     "note": "m set up", "category": "Setup", "locations": {}})
    for name, bundle in weight_bundles().items():
        directory = Path(lookup(project.tools.get(bundle.tool, {}), "runtime.weights")
                         or project.images_dir / "weights")
        try:
            status = weight_status(bundle, directory)
        except (OSError, ValueError, RuntimeError) as error:
            status = f"error: {error}"
        state, note = {
            "downloaded": ("installed", "downloaded"),
            "unverified": ("installed", "files found, no download receipt"),
            "incomplete": ("needs_fix", "incomplete download"),
            "missing": ("not_installed", f"download {_size(bundle.download_bytes)}"),
        }.get(status, ("needs_fix", status))
        rows.append({"id": f"weights:{name}", "name": f"{name} weights", "state": state, "note": note,
                     "category": "Weights", "locations": {"directory": str(directory)} if state != "not_installed" else {}})
    return {"project": project, "path": path, "report": report, "catalog": catalog, "rows": rows}


class Box(ModalScreen):
    """Shared dialog frame; esc always closes without changing anything."""
    BINDINGS = (Binding("escape", "dismiss(None)", "Cancel"),)
    DEFAULT_CSS = """
    Box { align: center middle; background: #000000 60%; }
    Box > .frame { width: 80; max-width: 96%; height: auto; max-height: 92%;
                   border: round $secondary; background: $surface; padding: 1 2; }
    Box Input { margin-bottom: 1; }
    Form .frame Input { margin-bottom: 0; background: $field; }
    Form .keys { dock: bottom; background: $surface; }
    Form > .frame { padding: 1 2 0 2; }
    Box .label { color: $dim; }
    Box .keys { color: $dim; margin-top: 1; }
    Box OptionList { height: auto; max-height: 12; border: none; background: $surface; }
    Box OptionList:focus { border: none; }
    Box OptionList > .option-list--option-highlighted { background: $cursor; color: $primary; text-style: bold; }
    Box OptionList:focus > .option-list--option-highlighted { background: $cursor; color: $primary; }
    Box RichLog { height: 10; background: $surface; }
    """


class Choose(Box):
    """Pick one of a few options; returns its key."""

    def __init__(self, title: str, options: list[tuple[str, str]]):
        super().__init__()
        self.heading, self.options = title, options

    def compose(self) -> ComposeResult:
        with Vertical(classes="frame") as frame:
            frame.border_title = self.heading
            yield OptionList(*(Option(label, id=key) for key, label in self.options))
            yield Static("enter choose   esc cancel", classes="keys")

    @on(OptionList.OptionSelected)
    def chosen(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)


_THEME_NOTES = {"forest": "dark green (default)", "ocean": "dark blue", "amber": "dark, warm",
                "mono": "black and white, high contrast", "paper": "light"}


class ThemePicker(Box):
    """Moving through the list previews each theme; enter keeps it, esc restores the old one."""
    BINDINGS = (Binding("escape", "revert", "Cancel"),)

    def __init__(self, current: str):
        super().__init__()
        self.original = current

    def compose(self) -> ComposeResult:
        with Vertical(classes="frame") as frame:
            frame.border_title = "Theme"
            yield OptionList(*(Option(f"{name:<8} {_THEME_NOTES.get(name, '')}", id=name) for name in THEMES))
            yield Static(id="theme-sample")
            yield Static("↑↓ preview   enter keep   esc cancel", classes="keys")

    def on_mount(self) -> None:
        self.query_one(OptionList).highlighted = list(THEMES).index(self.original)
        self.sample()

    def sample(self) -> None:
        out = Text("\n")
        for glyph, label, style in STATES.values():
            out.append(f"{glyph} {label}   ", style=COLOURS[style])
        out.append("\n")
        out.append(_bar(45, 100, 14), style=GREEN)
        out.append("  45%  ")
        out.append("download model.ckpt", style=DIM)
        out.append("   ✗ failed", style=RED)
        self.query_one("#theme-sample", Static).update(out)

    @on(OptionList.OptionHighlighted)
    def preview(self, event: OptionList.OptionHighlighted) -> None:
        if event.option.id != self.app.palette:
            self.app.set_palette(event.option.id)
        self.sample()

    @on(OptionList.OptionSelected)
    def keep(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_revert(self) -> None:
        self.app.set_palette(self.original)
        self.dismiss(None)


class Ask(Box):
    """One line of text; returns it."""

    def __init__(self, title: str, label: str):
        super().__init__()
        self.heading, self.label = title, label

    def compose(self) -> ComposeResult:
        with Vertical(classes="frame") as frame:
            frame.border_title = self.heading
            yield Static(self.label, classes="label")
            yield Input(compact=True)
            yield Static("enter continue   esc cancel", classes="keys")

    def on_mount(self) -> None:
        self.query_one(Input).focus()

    @on(Input.Submitted)
    def submitted(self, event: Input.Submitted) -> None:
        if event.value.strip():
            self.dismiss(event.value.strip())


class Confirm(Box):
    """One review for anything that costs disk, compute or a licence.

    Returns the set of approved IDs, or None. Nothing can start while a
    ``problem`` is shown or an approval is unchecked.
    """
    BINDINGS = (Binding("enter", "go", show=False),)

    def __init__(self, title: str, lines: list[tuple[str, str, str]], approvals: list[dict],
                 problems: list[str] | None = None, verb: str = "start", extras: dict[str, str] | None = None):
        super().__init__()
        self.heading, self.lines, self.approvals = title, lines, approvals[:len(APPROVAL_KEYS)]
        self.problems, self.verb, self.extras = problems or [], verb, extras or {}  # extras: key -> label
        self.checked = [False] * len(self.approvals)

    def on_key(self, event) -> None:
        if event.key in self.extras:
            event.stop()
            self.dismiss(event.key)
        elif len(event.key) == 1 and event.key in APPROVAL_KEYS[:len(self.approvals)]:
            event.stop()
            self.action_toggle(APPROVAL_KEYS.index(event.key))

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="frame") as frame:
            frame.border_title = self.heading
            yield Static(id="review")
            yield Static("", classes="keys", id="review-keys")

    def on_mount(self) -> None:
        self.draw()

    def draw(self) -> None:
        out = Text()
        for verb, what, amount in self.lines:
            out.append(f"  {verb:<9} ", style=DIM)
            head, _, tail = what.partition(" → ")
            out.append(head)
            if tail:
                out.append(f"\n             {tail}")
            out.append(f"  {amount}\n" if amount else "\n", style=DIM)
        for problem in self.problems:
            out.append(f"\n  ✗ {problem}\n", style=RED)
        if self.approvals:
            out.append("\nApprovals\n", style="bold")
        for index, approval in enumerate(self.approvals):
            ticked = self.checked[index]
            out.append(f"  [{'x' if ticked else ' '}] {APPROVAL_KEYS[index]}  ", style=GREEN if ticked else YELLOW)
            out.append(approval["text"] + "\n")
        self.query_one("#review", Static).update(out)
        extra = "".join(f"   {key} {label}" for key, label in self.extras.items())
        keys = APPROVAL_KEYS[:len(self.approvals)]
        self.query_one("#review-keys", Static).update(
            f"esc close — fix the problem above first{extra}" if self.problems
            else f"enter {self.verb}   esc cancel{extra}" if all(self.checked)
            else f"press {'/'.join(keys) if len(keys) <= 3 else keys[0] + '…' + keys[-1]} to approve, "
                 f"then enter{extra}")

    def action_toggle(self, index: int) -> None:
        if index < len(self.checked) and not self.problems:
            self.checked[index] = not self.checked[index]
            self.draw()

    def action_go(self) -> None:
        if all(self.checked) and not self.problems:
            self.dismiss({approval["id"] for approval in self.approvals})


class Link(Box):
    """Point at existing files; the checklist re-checks as you type. Returns a ready plan."""

    def __init__(self, app_: SetupApp, key: str, recipe: Recipe):
        super().__init__()
        self.owner, self.key, self.recipe = app_, key, recipe
        self.text_fields = [item for item in runtime_fields(recipe.tool)
                            if item.kind == "text" and item.path not in recipe.settings]
        self.plan: dict | None = None
        self.version = 0

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="frame") as frame:
            frame.border_title = f"Link {self.recipe.tool} · {self.key}"
            yield Static("A .sif, a folder of images, or a previous bindocracy directory. Nothing is copied.",
                         classes="label")
            yield Input(str(self.owner.project.images_dir), id="link-directory", compact=True)
            yield Static(id="link-checks")
            yield Static("Only if something above was not found:", classes="label", id="link-overrides")
            for index, asset in enumerate(self.recipe.assets):
                yield Input(placeholder=f"{asset_label(asset.id)} path (blank: found automatically)",
                            id=f"link-asset-{index}", compact=True)
            for index, item in enumerate(self.text_fields):
                yield Input(placeholder=f"{setting_label(item.path)}"
                            + (" (required)" if item.required and item.path != "runtime.scratch" else " (optional)"),
                            id=f"link-setting-{index}", compact=True)
            yield Static("", classes="keys", id="link-keys")

    def on_mount(self) -> None:
        self.query_one("#link-directory", Input).focus()
        self.replan()

    def request(self) -> ToolRequest:
        directory = self.query_one("#link-directory", Input).value.strip()
        assets = {asset.id: Path(value) for index, asset in enumerate(self.recipe.assets)
                  if (value := self.query_one(f"#link-asset-{index}", Input).value.strip())}
        settings = {item.path: value for index, item in enumerate(self.text_fields)
                    if (value := self.query_one(f"#link-setting-{index}", Input).value.strip())}
        return ToolRequest(recipe=self.key, project=self.owner.project_path, link=True,
                           directory=Path(directory).expanduser() if directory else None,
                           assets=assets, settings=settings)

    @on(Input.Changed)
    def replan(self) -> None:
        self.version += 1
        self.plan = None
        self.run_worker(self.check(self.version, self.request()), exclusive=True, group="link-plan")

    async def check(self, version: int, request: ToolRequest) -> None:
        await asyncio.sleep(0.15)  # coalesce typing before touching a possibly remote filesystem
        try:
            plan = await asyncio.to_thread(plan_tool, request, self.recipe)
        except (OSError, ValueError) as error:
            plan = {"ok": False, "problems": [str(error)], "assets": [], "settings": [], "changes": [],
                    "approvals": []}
        if version == self.version:
            self.plan = plan
            self.draw(plan)

    def draw(self, plan: dict) -> None:
        out = Text()
        for row in (*plan["assets"], *plan["settings"]):
            asset = "action" in row  # settings rows carry a value, not a file path
            value = row["path"] if asset else row["value"]
            if not asset and not value and not row["issue"]:
                continue
            out.append("  ✗ " if row["issue"] else "  ✓ ", style=YELLOW if row["issue"] else GREEN)
            out.append(f"{row['label']}\n      ")
            out.append(row["issue"] or ("bundled with bindocracy" if row.get("bundled") and value is None
                                        else str(value)), style=YELLOW if row["issue"] else DIM)
            out.append("\n")
        for change in plan["changes"]:
            out.append(f"  ~ {change['field']}: {change['old']} → {change['new']}\n", style=DIM)
        for problem in plan["problems"]:
            out.append(f"  ✗ {problem}\n", style=RED)
        self.query_one("#link-checks", Static).update(out)
        self.query_one("#link-keys", Static).update(
            ("enter review approvals" if plan["approvals"] else "enter register") + "   esc cancel"
            if plan["ok"] else "fix the ✗ lines, then enter   esc cancel")

    @on(Input.Submitted)
    def submit(self) -> None:
        if self.plan is not None and self.plan["ok"]:
            self.dismiss(self.plan)


class Form(Box):
    """Labelled one-line fields; returns {key: text} on enter."""

    def __init__(self, title: str, fields: list[tuple[str, str, str, bool]], note: str = "", verb: str = "save"):
        super().__init__()
        self.heading, self.fields, self.note, self.verb = title, fields, note, verb

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="frame") as frame:
            frame.border_title = self.heading
            if self.note:
                yield Static(self.note + "\n", classes="label")
            for index, (_, label, value, disabled) in enumerate(self.fields):
                yield Static(label, classes="label")
                yield Input(value, id=f"form-{index}", compact=True, disabled=disabled)
            yield Static(f"enter {self.verb}   tab next field   esc cancel", classes="keys")

    def on_mount(self) -> None:
        for field in self.query(Input):
            if not field.disabled:
                field.focus()
                break

    @on(Input.Submitted)
    def submit(self) -> None:
        self.dismiss({key: self.query_one(f"#form-{index}", Input).value.strip()
                      for index, (key, _, _, _) in enumerate(self.fields)})


class Jobs(Box):
    """Every job with its reviewed command, errors and log; x cancels the selected one."""
    BINDINGS = (Binding("x", "cancel", "Cancel job"), Binding("X", "cancel_all", "Cancel all"),
                Binding("plus,equals_sign", "parallel(1)", show=False), Binding("minus", "parallel(-1)", show=False))

    def compose(self) -> ComposeResult:
        with Vertical(classes="frame") as frame:
            frame.border_title = "Jobs"
            yield OptionList(id="jobs-list")
            yield Static(id="jobs-detail")
            yield RichLog(id="jobs-log", markup=False, wrap=True, max_lines=1000)
            yield Static(classes="keys", id="jobs-keys")

    def on_mount(self) -> None:
        self.shown: tuple | None = None
        self.set_interval(0.5, self.draw)
        self.draw()

    def draw(self) -> None:
        jobs = self.app.batch.jobs
        listing = self.query_one("#jobs-list", OptionList)
        if listing.option_count != len(jobs):
            index = listing.highlighted
            listing.clear_options()
            listing.add_options([Option(self.app.job_line(job, 64), id=str(job.id)) for job in jobs])
            listing.highlighted = index if index is not None else (len(jobs) - 1 if jobs else None)
        else:
            for index, job in enumerate(jobs):
                listing.replace_option_prompt_at_index(index, self.app.job_line(job, 64))
        job = jobs[listing.highlighted] if jobs and listing.highlighted is not None else None
        self.query_one("#jobs-keys", Static).update(
            f"x cancel selected   X cancel all   +/- run {self.app.concurrency} at once   esc close")
        if job is None:
            self.query_one("#jobs-detail", Static).update(Text("No jobs yet.", style=DIM))
            return
        slurm = f"Slurm job {job.slurm_id} · {job.slurm_state} · " if job.slurm_id else ""
        self.query_one("#jobs-detail", Static).update(
            Text(job.error.splitlines()[0] if job.error else slurm + (job.step or job.state),
                 style=RED if job.state == "failed" else DIM))
        if self.shown != (job.id, job.log_version):
            log = self.query_one("#jobs-log", RichLog)
            log.clear()
            log.write(job.spec.review or " ".join(job.spec.command[2:]))
            if job.error:
                log.write(job.error)
            log.write("".join(job.logs))
            self.shown = (job.id, job.log_version)

    async def action_cancel(self) -> None:
        listing = self.query_one("#jobs-list", OptionList)
        if listing.highlighted is not None and self.app.batch.jobs:
            await self.app.batch.cancel(self.app.batch.jobs[listing.highlighted])

    async def action_cancel_all(self) -> None:
        await self.app.batch.cancel_all()

    def action_parallel(self, change: int) -> None:
        self.app.concurrency = min(16, max(1, self.app.concurrency + change))
        self.app.batch.start(self.app.concurrency)
        self.draw()


class SetupApp(App[tuple[Project, Path, list[dict]] | None]):
    """Inventory on the left, the selected item on the right, jobs always visible.

    ``completed`` holds only validated successful tool registrations.
    """

    TITLE = "Bindocracy · Tools"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    #top { height: 1; background: $surface; padding: 0 1; }
    .pane { border: round $line; padding: 0 1; }
    .pane:focus-within { border: round $secondary; }
    DataTable { background: $background; height: 1fr; overflow-x: hidden; }
    DataTable > .datatable--cursor { background: $cursor; color: $primary; text-style: bold; }
    DataTable > .datatable--header { background: $background; color: $dim; text-style: none; }
    #left { width: 50; }
    #detail-pane { width: 1fr; height: 1fr; }
    #jobs { height: 6; }
    #search { margin-bottom: 1; }
    """
    BINDINGS = (
        Binding("space", "mark", "Select", key_display="space"),
        Binding("l", "link", "Link"), Binding("i", "install", "Install"), Binding("t", "test", "Test"),
        Binding("m", "msa", "MSA", show=False), Binding("j", "jobs", "Jobs"),
        Binding("slash", "search", "Search", key_display="/", show=False),
        Binding("comma", "settings", "Settings", key_display=","),
        Binding("T", "theme", "Theme"), Binding("escape", "clear_marks", show=False),
        Binding("o", "open_recipe", "Recipe file", show=False), Binding("r", "reload", "Refresh", show=False),
        Binding("q,ctrl+q", "quit", "Quit", key_display="q"), Binding("ctrl+c", "quit", "Quit", show=False, priority=True),
    )

    def __init__(self, config: Path | None = None, project_dir: Path | None = None,
                 overrides: dict | None = None):
        super().__init__()
        for name, (text, strong, background, surface, accent, warning, error, dim, line, cursor, entry) \
                in THEMES.items():
            self.register_theme(Theme(
                name=f"bindocracy-{name}", primary=strong, secondary=accent, accent=accent, foreground=text,
                background=background, surface=surface, panel=surface, success=accent, warning=warning,
                error=error, dark=name != "paper",
                variables={"dim": dim, "line": line, "cursor": cursor, "field": entry}))
        self.palette = saved_theme()
        use_palette(self.palette)
        self.theme = f"bindocracy-{self.palette}"
        self.marked: set[str] = set()
        self.config = config
        self.user_environment = config is not None and config.resolve() == user_config_path().resolve()
        self.project_dir = project_dir
        self.overrides = dict(overrides or {})
        self.project: Project | None = None
        self.project_path: Path | None = None
        self.values: dict[str, str] = {}
        self.state: dict | None = None
        self.rows: list[dict] = []
        self.recipes: dict[str, Recipe] = {}
        self.current: str | None = None
        self.completed: list[dict] = []
        self.concurrency = 4
        self.batch = Batch(concurrency=self.concurrency, changed=self._job_changed,
                           prepare=self._prepare_job, validate=self._validate_job)

    def get_theme_variable_defaults(self) -> dict[str, str]:
        dim, line, cursor, entry = THEMES["forest"][7:]
        return {"dim": dim, "line": line, "cursor": cursor, "field": entry}

    def set_palette(self, name: str) -> None:
        """Apply a theme now, without saving it."""
        self.palette = name
        use_palette(name)
        self.theme = f"bindocracy-{name}"
        if self.is_mounted:
            self.fill()
            self.draw_jobs()

    def action_theme(self) -> None:
        def chosen(name: str | None) -> None:
            if name is None:
                return
            self.set_palette(name)
            try:
                _preferences().parent.mkdir(parents=True, exist_ok=True)
                _preferences().write_text(json.dumps({"theme": name}) + "\n")
            except OSError:
                self.notify("Could not save the theme; it applies to this session only.", severity="warning")
        self.push_screen(ThemePicker(self.palette), chosen)

    def compose(self) -> ComposeResult:
        yield Static(id="top")
        with Horizontal():
            with Vertical(id="left", classes="pane"):
                yield Input(placeholder="/ search", id="search", compact=True)
                yield DataTable(id="table", cursor_type="row")
            with VerticalScroll(id="detail-pane", classes="pane"):
                yield Static(id="detail")
        yield Static(id="jobs", classes="pane")
        yield Footer()

    async def on_mount(self) -> None:
        self.query_one("#left").border_title = getattr(self, "section", "tools")
        self.query_one("#jobs").border_title = "jobs"
        self.query_one("#table").focus()
        self.set_interval(0.5, self.draw_jobs)
        self.set_interval(15, lambda: self.run_worker(self.poll_slurm(), exclusive=True, group="slurm"))
        self.draw_jobs()
        self.draw_top()
        try:
            self.config, self.project, self.values = await asyncio.to_thread(
                _initial_state, self.config, self.project_dir, self.overrides)
            self.recipes = await asyncio.to_thread(shipped_recipes)
        except (OSError, ValueError) as error:
            self.notify(f"Configuration needs attention: {error}", severity="error", timeout=10)
        if self.project is None:
            self.action_settings()  # a new project starts with its settings
        else:
            self.project_path = self.config
            await self.reload()

    # ---- inventory ---------------------------------------------------------
    async def reload(self) -> None:
        if self.project_path is None:
            return
        try:
            state = await asyncio.to_thread(load_state, self.project_path)
        except (OSError, ValueError) as error:
            self.notify(f"Could not read the inventory: {error}", severity="error", timeout=10)
            return
        self.state, self.project, self.project_path, self.rows = state, state["project"], state["path"], state["rows"]
        self.fill()

    def action_reload(self) -> None:
        self.run_worker(self.reload(), exclusive=True, group="reload")

    def fill(self) -> None:
        query = self.query_one("#search", Input).value.casefold().strip()
        table = self.query_one("#table", DataTable)
        wide = self.size.width >= 100  # narrow terminals rely on the glyph alone
        table.clear(columns=True)
        table.add_columns("", "Name", *(["Status"] if wide else []))
        for row in self.rows:
            glyph, label, style = STATES[row["state"]]
            if query in f"{row['name']} {row['id']} {row['category']} {label}".casefold():
                name = Text("+ ", style=f"bold {GREEN}").append(row["name"]) if row["id"] in self.marked \
                    else row["name"]
                table.add_row(Text(glyph, style=COLOURS[style]), name,
                              *([Text(label, style=COLOURS[style])] if wide else []), key=row["id"])
        keys = [row.key.value for row in table.ordered_rows]
        if self.current in keys:
            table.move_cursor(row=keys.index(self.current))
        elif keys:
            self.current = keys[0]
        self.draw_top()
        self.draw_detail()

    def row(self, identifier: str | None = None) -> dict | None:
        return next((row for row in self.rows if row["id"] == (identifier or self.current)), None)

    def draw_top(self) -> None:
        top = Text(" tools  ", style="bold")
        top.append_text(self.top_counts())
        top.append_text(self.top_tail())
        self.query_one("#top", Static).update(top)

    def top_counts(self) -> Text:
        top = Text()
        wide = self.size.width >= 100
        for state, (glyph, label, style) in STATES.items():
            count = sum(row["state"] == state for row in self.rows)
            top.append(f"{glyph} {count}{' ' + label if wide else ''}  ", style=COLOURS[style])
        if self.marked:
            top.append(f"+ {len(self.marked)} selected: i install all, esc clear  ", style=f"bold {GREEN}")
        return top

    def top_tail(self) -> Text:
        top = Text()
        active = [job for job in self.batch.jobs if job.state in {"queued", "running"}]
        if active:
            top.append(f"⟳ {len(active)} job{'s' if len(active) > 1 else ''}", style=GREEN)
        top.append(f"   {self.project_path or ''}", style=DIM)
        return top

    def draw_detail(self) -> None:
        row = self.row()
        pane = self.query_one("#detail-pane")
        pane.border_title = row["name"] if row else ""
        self.query_one("#detail", Static).update(self.detail(row) if row else Text(
            "Nothing matches the search." if self.rows else "Loading…", style=DIM))

    def detail(self, row: dict) -> Text:
        glyph, label, style = STATES[row["state"]]
        out = Text()
        out.append(f"{glyph} {label}", style=f"bold {COLOURS[style]}")
        if row["state"] != "not_installed":
            out.append(f" · {row['note']}", style=YELLOW if row["state"] == "needs_fix" else DIM)
        kind, _, name = row["id"].partition(":")
        if kind == "weights":
            bundle = weight_bundles()[name]
            out.append("\n" + ("enter download" if row["state"] != "installed" else "enter verify again"), style=GREEN)
            out.append(f"\n\n{bundle.description}\n{bundle.runtime_note}\n\n")
            out.append(f"Download  {_size(bundle.download_bytes)}\nUsed by   {bundle.tool}\n"
                       f"License   {bundle.license.name}\n")
        elif row["id"] == "msa":
            out.append("\nm " + ("edit" if row["state"] != "not_installed" else "set up"), style=GREEN)
            out.append("\n\nLink an existing ColabFold search image, database and cache.\n"
                       "Nothing is downloaded, built or submitted.\n")
        else:
            tool = next((item for item in self.state["catalog"]["tools"] if item["id"] == row["id"]), {})
            recipes = [item for item in self.state["catalog"]["recipes"] if item["tool"] == row["id"]]
            installable = [item for item in recipes if not item["link_only"]]
            hints = {"not_installed": ("i install   " if installable else "") + ("l link existing" if recipes else ""),
                     "needs_fix": "l fix paths", "installed": "t GPU test   l relink", "ready": "t test again"}
            out.append("\n" + (hints[row["state"]] or "bundled with bindocracy; nothing to install"), style=GREEN)
            out.append(f"\n\n{tool.get('description', '')}\n")
            for issue in tool.get("issues", []):
                out.append(f"\n✗ {issue}", style=YELLOW)
            if installable and row["state"] == "not_installed":
                out.append("\nInstall options\n", style="bold")
                for item in installable:
                    out.append(f"  {item['id']}", style="")
                    out.append(f"  {', '.join(item['install_methods'])}\n", style=DIM)
            tested = {key: item for key, item in (recipes[0]["requirements"] if recipes else {}).items()
                      if item["status"] == "tested_profile"}
            if tested:
                out.append("\nTested with (not a minimum)\n", style="bold")
                for key, item in tested.items():
                    out.append(f"  {key.replace('_', ' ')}: {item['value']}\n", style=DIM)
            if tool.get("repository_url"):
                out.append(f"Upstream  {tool['repository_url']}\n", style=DIM)
        if row["locations"]:
            out.append("\nFiles\n", style="bold")
            for key, value in row["locations"].items():
                out.append(f"  {key.split('.')[-1]}\n", style=DIM)
                out.append(f"    {value}\n")
        return out

    @on(DataTable.RowHighlighted, "#table")
    def highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is not None and event.row_key.value is not None:
            self.current = event.row_key.value
            self.draw_detail()

    @on(DataTable.RowSelected, "#table")
    def selected(self) -> None:
        self.activate()

    def activate(self) -> None:
        """Enter on a row: the most likely next step for its state."""
        row = self.row()
        if row is None:
            return
        if row["id"].startswith("weights:"):
            self.action_install()
        elif row["id"] == "msa":
            self.action_msa()
        elif row["state"] == "not_installed":
            installable = any(not item["link_only"] for item in self.state["catalog"]["recipes"]
                              if item["tool"] == row["id"])
            self.action_install() if installable else self.action_link()
        elif row["state"] == "needs_fix":
            self.action_link()
        else:
            self.action_test()

    @on(Input.Changed, "#search")
    def search_changed(self) -> None:
        self.fill()

    @on(Input.Submitted, "#search")
    def search_done(self) -> None:
        self.query_one("#table").focus()

    def action_search(self) -> None:
        self.query_one("#search").focus()

    def check_action(self, action: str, parameters) -> bool:
        return action == "quit" or not isinstance(self.screen, ModalScreen)

    def on_resize(self) -> None:
        if self.is_mounted:
            self.query_one("#left").styles.width = 50 if self.size.width >= 100 else 36
            if self.rows:
                self.fill()
            self.draw_top()

    # ---- jobs --------------------------------------------------------------
    def job_line(self, job: Job, width: int) -> Text:
        out = Text(f"{job.spec.label[:26]:<27}")
        if job.state == "running":
            elapsed = int(time.monotonic() - (job.started or time.monotonic()))
            slurm = f"slurm {job.slurm_id} {job.slurm_state} · " if job.slurm_id else ""
            if job.total:
                out.append(_bar(job.done or 0, job.total, 14), style=GREEN)
                out.append(f" {100 * (job.done or 0) / job.total:3.0f}%  ")
                out.append(f"{_size(job.done)}/{_size(job.total)}  {slurm}{job.step}"[:max(0, width - 48)],
                           style=DIM)
            elif job.slurm_state.startswith("queued"):
                out.append("◷ in queue ", style=YELLOW)
                out.append(f"{elapsed // 60}:{elapsed % 60:02d}  {slurm}"[:max(0, width - 38)], style=DIM)
            else:
                out.append("⟳ running ", style=GREEN)
                out.append(f"{elapsed // 60}:{elapsed % 60:02d}  {slurm}{job.step}"[:max(0, width - 38)],
                           style=DIM)
        elif job.state == "succeeded":
            out.append("✓ done", style=GREEN)
        elif job.state == "failed":
            out.append("✗ failed  ", style=RED)
            out.append((job.error.splitlines() or [""])[0][:max(0, width - 38)], style=DIM)
        else:
            out.append(job.state, style=DIM)
        return out

    def draw_jobs(self) -> None:
        out = Text()
        width = self.size.width - 4
        for job in self.batch.jobs[-4:]:
            out.append_text(self.job_line(job, width))
            out.append("\n")
        if not self.batch.jobs:
            out.append("No jobs. Anything you start shows its progress here.", style=DIM)
        self.query_one("#jobs", Static).update(out)

    async def poll_slurm(self) -> None:
        """Ask the scheduler why a waiting job waits; srun itself only says 'queued'."""
        waiting = [job for job in self.batch.jobs
                   if job.state == "running" and job.slurm_id and job.slurm_state.startswith("queued")]
        squeue = shutil.which("squeue")
        if not waiting or squeue is None:
            return

        def ask() -> dict[str, str]:
            try:
                done = subprocess.run([squeue, "-h", "-j", ",".join(job.slurm_id for job in waiting),
                                       "-o", "%i|%T|%r"], capture_output=True, text=True, timeout=10, check=False)
            except (OSError, subprocess.SubprocessError):
                return {}
            return {row[0]: f"queued ({row[2]})" for line in done.stdout.splitlines()
                    if len(row := line.strip().split("|")) == 3 and row[1] == "PENDING"}
        states = await asyncio.to_thread(ask)
        for job in waiting:
            if job.slurm_state.startswith("queued") and job.slurm_id in states:
                job.slurm_state = states[job.slurm_id]
        self.draw_jobs()

    def queue(self, spec: JobSpec) -> bool:
        try:
            self.batch.add(spec)
            self.batch.start(self.concurrency)
        except ValueError as error:
            self.notify(str(error), severity="error")
            return False
        self.notify(f"{spec.label} started")
        return True

    async def _prepare_job(self, job: Job) -> None:
        if job.spec.plan is not None:
            await asyncio.to_thread(recheck_plan, job.spec.plan)
        elif job.spec.kind == "gpu-test":
            current = await asyncio.to_thread(gpu_test_plan, job.spec.tool, job.spec.project)
            if plan_digest(current) != job.spec.command[-1]:
                raise ValueError("Installation or resources changed; review the GPU test again.")

    async def _validate_job(self, job: Job, result: dict) -> None:
        spec = job.spec
        if spec.plan is not None:
            await asyncio.to_thread(confirm_registration, spec.plan, result)
        elif spec.kind == "weights":
            if result.get("model") != spec.weight_id or Path(result.get("directory", "")) != spec.directory:
                raise ValueError("CLI result does not match the reviewed model and directory")
        elif spec.kind == "msa":
            project, _ = await asyncio.to_thread(project_api.load_project, spec.project, validate_installation=False)
            if project.msa is None or project.msa.model_dump(mode="json") != result.get("msa"):
                raise ValueError("CLI result does not match saved MSA settings")

    def _job_changed(self, job: Job) -> None:
        if not self.is_mounted or not self.is_running:
            return
        if job.state in {"succeeded", "failed", "cancelled"} and job.finished is not None:
            if job.state == "succeeded" and job.spec.plan is not None and job.result not in self.completed:
                self.completed.append(job.result)
            if not getattr(job, "announced", False):
                job.announced = True
                self.notify(f"{job.spec.label}: " + ("done" if job.state == "succeeded" else
                                                      f"{job.state} — j for details"),
                            severity="information" if job.state == "succeeded" else "warning")
                self.action_reload()
        self.draw_jobs()
        self.draw_top()

    def action_jobs(self) -> None:
        self.push_screen(Jobs())

    # ---- link / install ----------------------------------------------------
    def recipe_choices(self, tool: str, *, link: bool) -> list[tuple[str, str]]:
        names = {item["id"]: item["display_name"] for item in self.state["catalog"]["recipes"]}
        keys = [key for key, recipe in self.recipes.items() if recipe.tool == tool
                and (link or any(asset.type != "local" for asset in recipe.assets))]
        local = [key for key in keys if all(asset.type == "local" for asset in self.recipes[key].assets)]
        if link and local:
            keys = local
        return sorted((key, f"{key} — {names.get(key, 'local recipe file')}") for key in keys)

    def with_recipe(self, *, link: bool, then) -> None:
        row = self.row()
        if row is None or self.state is None or ":" in row["id"] or row["id"] == "msa":
            return
        choices = self.recipe_choices(row["id"], link=link)
        if not choices:
            self.notify(f"No {'link' if link else 'install'} recipe ships for {row['name']}. "
                        "Press o to open a reviewed recipe file.", severity="warning")
        elif len(choices) == 1:
            then(choices[0][0])
        else:
            self.push_screen(Choose(f"{'Link' if link else 'Install'} {row['name']} — which recipe?", choices),
                             lambda key: then(key) if key else None)

    def action_link(self) -> None:
        self.with_recipe(link=True, then=self.link_recipe)

    def link_recipe(self, key: str) -> None:
        self.push_screen(Link(self, key, self.recipes[key]), self.review_plan)

    def can_mark(self, row: dict) -> bool:
        return row["id"].startswith("weights:") or (
            row["id"] != "msa" and bool(self.recipe_choices(row["id"], link=False)))

    def action_mark(self) -> None:
        row = self.row()
        if row is None or self.state is None:
            return
        if not self.can_mark(row):
            self.notify(f"{row['name']} has nothing to download or build; use l to link it.", severity="warning")
            return
        self.marked ^= {row["id"]}
        table = self.query_one("#table", DataTable)
        position = table.cursor_row
        self.fill()
        table.move_cursor(row=min(position + 1, table.row_count - 1))

    def action_clear_marks(self) -> None:
        if self.marked:
            self.marked.clear()
            self.fill()

    def install_marked(self) -> None:
        """One review for every selected tool and weight bundle; then they all become jobs."""
        rows = [row for row in self.rows if row["id"] in self.marked]
        tools = [row for row in rows if ":" not in row["id"]]
        chosen: dict[str, str] = {}

        def pick(index: int) -> None:  # ask only where a tool ships several recipes
            if index == len(tools):
                self.run_worker(self.review_marked(chosen, [row["id"].partition(":")[2] for row in rows
                                                            if ":" in row["id"]]),
                                exclusive=True, group="install-plan")
                return
            row = tools[index]
            choices = self.recipe_choices(row["id"], link=False)

            def picked(key: str | None) -> None:
                if key:
                    chosen[row["id"]] = key
                    pick(index + 1)
            if len(choices) == 1:
                picked(choices[0][0])
            else:
                self.push_screen(Choose(f"Install {row['name']} — which recipe?", choices), picked)
        pick(0)

    async def review_marked(self, chosen: dict[str, str], weights: list[str]) -> None:
        lines, approvals, starts, places = [], [], [], {}
        for tool, key in chosen.items():
            try:
                plan = await asyncio.to_thread(plan_tool, ToolRequest(
                    recipe=key, project=self.project_path, link=False), self.recipes[key])
                problems = plan_problems(plan)
            except (OSError, ValueError) as error:
                plan, problems = None, [str(error)]
            if problems:
                lines.append(("skip", f"{tool} → {problems[0]}", ""))
                continue
            known = plan["download"] and plan["download"]["text"] != "unknown"
            lines.append(("install", f"{tool} · {key}", plan["download"]["text"] if known else ""))
            places.setdefault(str(installation_root(self.project, None)), "")
            if plan["build"]:
                build = plan["build"]
                where = f"{build['where']} · {build['cpus']} CPU · {build['memory_gb']} GiB · {build['walltime']}"
                lines.append(("build on", where, ""))
            if plan["approvals"]:
                approvals.append({"id": tool, "text": f"{tool}: " + "; ".join(
                    item["text"] for item in plan["approvals"])})
            starts.append(lambda plan=plan: self.start_plan(plan, {item["id"] for item in plan["approvals"]}))
        for name in weights:
            bundle = weight_bundles()[name]
            target = bundle.tool if bundle.tool == "of3_upstream" else "scorer"
            directory = Path(lookup(self.project.tools.get(target, {}), "runtime.weights")
                             or self.project.images_dir / "weights").expanduser().resolve()
            review = self.weights_review(name, directory, target)
            lines.append(review["lines"][0])
            places[review["lines"][1][1]] = review["lines"][1][2]
            if review["approvals"]:
                approvals.append({"id": f"weights:{name}", "text": f"{name} weights: " + "; ".join(
                    item["text"] for item in review["approvals"])})
            starts.append(lambda review=review: self.queue(review["spec"]))
        lines += [("into", place, free) for place, free in places.items()]
        if not starts:
            self.push_screen(Confirm("Install selected", lines, [], ["Nothing selected can start."]))
            return

        def decided(approved) -> None:
            if approved is not None:
                self.marked.clear()
                self.fill()
                for start in starts:
                    start()
        self.push_screen(Confirm(f"Install {len(starts)} selected", lines, approvals,
                                 verb=f"start {len(starts)} jobs"), decided)

    def action_install(self) -> None:
        if self.marked:
            self.install_marked()
            return
        row = self.row()
        if row is not None and row["id"].startswith("weights:"):
            self.weights(row["id"].partition(":")[2])
        else:
            self.with_recipe(link=False, then=lambda key: self.install_recipe(key))

    def install_recipe(self, key: str, **options) -> None:
        """Plan an install; ``options`` are the ToolRequest fields edited in the review."""
        async def plan() -> None:
            try:
                result = await asyncio.to_thread(plan_tool, ToolRequest(
                    recipe=key, project=self.project_path, link=False, **options), self.recipes[key])
            except (OSError, ValueError) as error:
                self.notify(str(error), severity="error", timeout=10)
                return
            self.review_plan(result, options)
        self.run_worker(plan(), exclusive=True, group="install-plan")

    def edit_options(self, plan: dict, options: dict) -> None:
        """Where it is installed and, for source builds, what the build job requests."""
        build = plan["build"]
        fields = [("root", f"Tool library to install into (blank: {installation_root(self.project, None)})",
                   str(options.get("root") or ""), False)]
        if build:
            fields += [("build_cpus", "Build CPUs", str(build["cpus"]), False),
                       ("build_memory_gb", "Build RAM (GiB)", str(build["memory_gb"]), False),
                       ("build_walltime", "Build walltime (HH:MM:SS)", str(build["walltime"]), False),
                       ("builder", "Container builder: singularity or apptainer", build["builder"], False),
                       ("fakeroot", "Build with --fakeroot: yes or no", "yes" if build["fakeroot"] else "no", False)]

        def chosen(values: dict | None) -> None:
            if values is None:
                self.review_plan(plan, options)
                return
            changed = {key: value for key, value in options.items() if key == "local_build"}
            try:
                if values["root"]:
                    changed["root"] = Path(values["root"]).expanduser()
                if build:
                    changed.update(build_cpus=int(values["build_cpus"]),
                                   build_memory_gb=int(values["build_memory_gb"]),
                                   build_walltime=values["build_walltime"], builder=values["builder"],
                                   fakeroot=values["fakeroot"].casefold() in {"yes", "y", "true", "1"})
            except ValueError:
                self.notify("CPUs and RAM must be whole numbers. Nothing changed.", severity="error")
                self.review_plan(plan, options)
                return
            self.install_recipe(plan["recipe"], **changed)
        self.push_screen(Form(f"Options · {plan['tool']}", fields, verb="review again",
                              note="These apply to this installation only."), chosen)

    def review_plan(self, plan: dict | None, options: dict | None = None) -> None:
        """Show what a plan does and collect its approvals; then it becomes a job."""
        if plan is None:
            return
        options = options or {}
        link = plan["mode"] == "link"
        if link and plan["ok"] and not plan["approvals"]:
            self.start_plan(plan, set())
            return
        lines = []
        for row in plan["assets"]:
            lines.append((row["action"], f"{row['label']} → {row['issue'] or row['path']}", ""))
        for change in plan["changes"]:
            lines.append(("change", f"{change['field']}: {change['old']} → {change['new']}", ""))
        if plan["download"]:
            lines.append(("download", plan["download"]["text"], f"{plan['download']['free_text']} free"))
        if plan["build"]:
            build = plan["build"]
            where = f"{build['where']} · {build['cpus']} CPU · {build['memory_gb']} GiB · {build['walltime']}"
            lines.append(("build on", where, ""))
            lines.append(("with", f"{build['builder']}{' --fakeroot' if build['fakeroot'] else ''}", ""))
        extras = {}
        if not link:
            extras["e"] = "edit options"
            if plan["build"] is not None:
                extras["o"] = "build on Slurm" if options.get("local_build") else "build on this machine"

        def decided(approved) -> None:
            if approved == "e":
                self.edit_options(plan, options)
            elif approved == "o":
                self.install_recipe(plan["recipe"], **{**options, "local_build": not options.get("local_build")})
            elif approved is not None:
                self.start_plan(plan, approved)
        self.push_screen(
            Confirm(f"{'Link' if link else 'Install'} {plan['tool']} · {plan['recipe']}", lines,
                    plan["approvals"], plan_problems(plan), verb="register" if link else "start",
                    extras=extras), decided)

    def start_plan(self, plan: dict, approved: set[str]) -> None:
        try:
            command = plan_command(plan, approved)
        except ValueError as error:
            self.notify(str(error), severity="error")
            return
        self.queue(JobSpec(
            key=f"tool:{plan['project']}:{plan['tool']}", label=f"{plan['mode']} · {plan['tool']}",
            command=tuple(command), project=Path(plan["project"]), tool=plan["tool"], kind=plan["mode"],
            plan=plan, review=" ".join(command[2:])))

    def action_open_recipe(self) -> None:
        def loaded(path: str | None) -> None:
            if not path:
                return
            try:
                recipe = load_recipe_choice(path)
            except (OSError, ValueError) as error:
                self.notify(f"Recipe needs attention: {error}", severity="error", timeout=10)
                return
            self.recipes[path] = recipe
            if all(asset.type == "local" for asset in recipe.assets):
                self.link_recipe(path)
            else:
                self.install_recipe(path)
        self.push_screen(Ask("Open a reviewed recipe file", "Path to a recipe .yaml"), loaded)

    # ---- GPU test ----------------------------------------------------------
    def action_test(self) -> None:
        row = self.row()
        if row is None or ":" in row["id"] or row["id"] == "msa":
            return
        if row["state"] in {"not_installed", "needs_fix"}:
            self.notify("Install or fix this tool first.", severity="warning")
            return

        async def plan() -> None:
            try:
                result = await asyncio.to_thread(gpu_test_plan, row["id"], self.project_path)
            except (OSError, ValueError) as error:
                self.notify(str(error), severity="warning", timeout=10)
                return
            lines = [("", line, "") for line in describe_plan(result).splitlines()]

            def approved(value) -> None:
                if value is not None:
                    self.queue(JobSpec(
                        key=f"gpu:{self.project_path}:{row['id']}", label=f"GPU test · {row['id']}",
                        command=(*CLI, "tools", "test", row["id"], "--project", str(self.project_path),
                                 "--approve", "--expected-plan", plan_digest(result)),
                        project=self.project_path, tool=row["id"], kind="gpu-test",
                        review=describe_plan(result)))
            self.push_screen(Confirm(f"GPU test · {row['name']}", lines,
                                     [{"id": "submit", "text": "Submit this one-GPU Slurm job"}], verb="submit"),
                             approved)
        self.run_worker(plan(), exclusive=True, group="gpu-plan")

    # ---- weights -----------------------------------------------------------
    def weights(self, name: str) -> None:
        bundle = weight_bundles()[name]
        tool = bundle.tool
        registered = lookup(self.project.tools.get(tool, {}), "runtime.weights")
        fields = [("directory", "Weights directory (added to; existing files are never overwritten)",
                   str(registered or self.project.images_dir / "weights"), False)]
        if tool != "of3_upstream":
            fields.append(("tool", "Register with: scorer or mosaic", "scorer", False))

        def chosen(values: dict | None) -> None:
            if values is None or not values["directory"]:
                return
            directory = Path(values["directory"]).expanduser().resolve()
            target = values.get("tool", tool)
            if target not in {"scorer", "mosaic", "of3_upstream"}:
                self.notify("Register with scorer or mosaic.", severity="error")
                return
            review = self.weights_review(name, directory, target)
            self.push_screen(Confirm(f"Download weights · {name}", review["lines"], review["approvals"],
                                     verb="download"),
                             lambda value: self.queue(review["spec"]) if value is not None else None)
        self.push_screen(Form(f"Weights · {name}", fields, note=bundle.runtime_note, verb="review"), chosen)

    def weights_review(self, name: str, directory: Path, target: str) -> dict:
        """What downloading one weight bundle does, its approvals and the job that does it."""
        bundle = weight_bundles()[name]
        current = lookup(self.project.tools.get(target, {}), "runtime.weights")
        estimate = estimate_storage(weight_ids=(name,), directory=directory)
        lines = [("download", f"{name} · {bundle.description}", _size(bundle.download_bytes)),
                 ("into", str(directory), f"{_size(estimate['free_bytes'])} free"),
                 ("for", target, "registered after download" if target in self.project.tools
                  else "not installed yet: link its image afterwards")]
        approvals = []
        if bundle.license.acceptance_required:
            approvals.append({"id": "license", "flag": "--accept-license",
                              "text": f"License: {bundle.license.name} — {bundle.license.url}"})
        if current and Path(current).resolve() != directory:
            approvals.append({"id": "replace", "flag": "--replace-registration",
                              "text": f"Point {target} at this directory instead of {current}"})
        spec = JobSpec(
            key=f"weights:{self.project_path}:{name}", label=f"weights · {name}",
            command=(*CLI, "weights-install", name, "--project", str(self.project_path),
                     "--directory", str(directory), "--tool", target, *(item["flag"] for item in approvals)),
            project=self.project_path, tool=target, kind="weights", weight_id=name,
            directory=directory, review=f"{name} → {directory} ({target})")
        return {"lines": lines, "approvals": approvals, "spec": spec}

    # ---- MSA ---------------------------------------------------------------
    def action_msa(self) -> None:
        if self.project is None:
            return
        data = self.project.msa.model_dump(mode="json") if self.project.msa else {
            name: item.default for name, item in MsaConfig.model_fields.items() if not item.is_required()}
        if self.project.msa is None:
            data["resources"] = data["resources"].model_dump(mode="json")
        fields = [(option, label, str(lookup(data, key) or ""), False) for key, option, label in _MSA_FIELDS]

        def chosen(values: dict | None) -> None:
            if values is None:
                return
            missing = [label for (_, option, label) in _MSA_FIELDS if not values[option]]
            if missing:
                self.notify(f"Required: {missing[0]}. Nothing saved.", severity="error")
                return
            command = [*CLI, "msa-setup", "--project", str(self.project_path)]
            for option, value in values.items():
                command += [f"--{option}", value]
            command += ["--runtime", data["runtime"], "--use-env" if data["use_env"] else "--no-use-env"]
            self.queue(JobSpec(key=f"msa:{self.project_path}", label="MSA setup", command=tuple(command),
                               project=self.project_path, tool="msa", kind="msa",
                               review="Check and save MSA image, database and cache paths"))
        self.push_screen(Form("MSA setup · existing files only", fields, verb="check and save",
                              note="Nothing is downloaded, built or submitted. Searches use the GPU account "
                                   "from settings."), chosen)

    # ---- settings ----------------------------------------------------------
    def action_settings(self) -> None:
        fixed_cache = self.user_environment and bool(os.environ.get("BINDOCRACY_CACHE"))
        fields = []
        for key, label, _ in _PROJECT_FIELDS:
            if key == "project_dir" and self.user_environment:
                continue
            value = self.values.get(key, "")
            if key == "images_dir" and self.user_environment:
                value = str(cache_path(Path(value))) if value else str(cache_path())
                label += " — set by BINDOCRACY_CACHE" if fixed_cache else ""
            fields.append((key, label, value, key == "images_dir" and fixed_cache))
        self.push_screen(Form(
            f"Settings · {self.config or 'new project'}", fields,
            note="Scheduler fields are optional: browsing and linking need no Slurm account."),
            lambda values: self.run_worker(self.save_settings(values), exclusive=True, group="settings")
            if values is not None else (self.exit(None) if self.project is None else None))

    async def save_settings(self, values: dict) -> None:
        overrides = dict(self.overrides)
        scheduling = any(values.get(key) for key in ("cluster.account", "cluster.default_partition",
                                                     "site.controller.account", "site.controller.partition"))
        if self.user_environment and not scheduling:
            overrides.update(cluster=None, site=None)
        try:
            for key, _, kind in _PROJECT_FIELDS:
                if key not in values or (self.user_environment and key.startswith("site.") and not scheduling):
                    continue
                value = values[key]
                if self.user_environment and scheduling and key == "site.controller.account" and not value:
                    value = values["cluster.account"]
                if value:
                    overrides[key] = kind(value)
            if self.user_environment:
                self.project, self.project_path = await asyncio.to_thread(
                    initialize, config=self.config, overrides=overrides)
            else:
                self.project, self.project_path = await asyncio.to_thread(
                    _save_project, self.config, self.project_dir, overrides, self.project_path)
        except (OSError, ValueError) as error:
            self.notify(f"Settings need attention: {error}", severity="error", timeout=10)
            self.values.update(values)
            self.action_settings()
            return
        self.config = self.project_path
        self.values.update(values)
        self.values["images_dir"] = str(self.project.images_dir)
        self.notify(f"Saved {self.project_path}")
        await self.reload()

    # ---- leaving -----------------------------------------------------------
    async def action_quit(self) -> None:
        active = [job for job in self.batch.jobs if job.state in {"queued", "running"}]
        if active and not isinstance(self.screen, ModalScreen):
            def decided(value) -> None:
                if value is not None:
                    self.run_worker(self.leave())
            self.push_screen(Confirm(
                "Quit", [("running", job.spec.label, "") for job in active],
                [{"id": "cancel", "text": f"Cancel {len(active)} unfinished job(s) and quit"}], verb="quit"), decided)
        else:
            await self.leave()

    async def leave(self) -> None:
        await self.batch.close()
        self.exit((self.project, self.project_path, self.completed) if self.project is not None else None)

    async def on_unmount(self) -> None:
        await self.batch.close()  # never orphan an owned download or build


def run_setup_tui(config: Path | None = None, project_dir: Path | None = None,
                  overrides: dict | None = None, section: str = "tools",
                  welcome: bool = False) -> tuple[Project, Path, list[dict]]:
    """Open the terminal app: tools, targets and campaigns share one screen."""
    from bindocracy.workspace_tui import WorkspaceApp

    result = WorkspaceApp(config=config, project_dir=project_dir, overrides=overrides, section=section,
                          welcome=welcome).run()
    if result is None:
        raise ValueError("Setup cancelled before saving a project; no installation started")
    return result
