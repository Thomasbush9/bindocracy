"""Targets and campaigns beside the tool manager: one terminal app for the workflow.

Sections share the tool manager's layout (list, detail, jobs) and its rule:
anything that registers, writes or submits is a reviewed job running the public
CLI. This module only reads state and collects input.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import yaml
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Input, Select, SelectionList, Static, TextArea

from bindocracy.launches.run_config_tui import RunConfigurationScreen
from bindocracy.provisioning import tui as base
from bindocracy.provisioning.batch import JobSpec
from bindocracy.provisioning.tui import CLI, Box, Confirm, SetupApp

SECTIONS = ("tools", "targets", "campaigns")
_TOOL_ACTIONS = {"mark", "link", "install", "test", "msa", "open_recipe"}
_SECTION_ACTIONS = {"targets": {"new", "add", "campaign"}, "campaigns": {"new", "edit", "start", "results"}}
_DRAFT = {"EDITABLE", "DISABLED"}
_ACTIVE = {"RUNNING", "SUBMITTED", "SUBMITTING", "PREPARING", "COMPLETING", "WAITING", "PENDING",
           "WAITING_FOR_DEPENDENCIES"}


def run_state(state: str) -> tuple[str, str, str]:
    """Glyph, label and colour name for a run state reported by ``status``."""
    if state == "EDITABLE":
        return "○", "draft", "dim"
    if state == "DISABLED":
        return "–", "disabled", "dim"
    if state in {"DONE", "COMPLETED"}:
        return "✓", "done", "green"
    if state in {"WAITING", "PENDING", "WAITING_FOR_DEPENDENCIES"}:
        return "◷", "queued", "yellow"
    if state in _ACTIVE:
        return "⟳", "submitted" if state == "SUBMITTED" else "running", "green"
    if state in {"STOPPED", "CANCELLED"}:
        return "■", state.lower(), "yellow"
    if state == "UNKNOWN":
        return "?", "unknown", "yellow"
    return "✗", state.lower().replace("_", " "), "red"


def load_workspace(project) -> dict:
    """Registered targets, registered campaigns and their authored runs; read-only."""
    from bindocracy.launches.status import _roots, status_report
    from bindocracy.onboarding.targets import _sequence, load_target

    targets = []
    directory = project.project_dir / "targets"
    for manifest in sorted(directory.glob("*.yaml")) if directory.is_dir() else []:
        row = {"id": manifest.stem, "manifest": str(manifest)}
        try:
            target = load_target(project, manifest.stem)
            row.update(state="ok", target=target.model_dump(mode="json"),
                       sequence=_sequence(target.sequence_fasta))
        except (OSError, ValueError) as error:
            row.update(state="needs_fix", error=str(error))
        targets.append(row)
    roots, errors = _roots(project.project_dir)
    runs = []
    if roots:
        try:
            report = status_report(project.project_dir)
            runs, errors = report["authored_runs"], report["errors"]
        except (OSError, ValueError, RuntimeError) as error:
            errors = [*errors, f"Run status is unavailable: {error}"]
    campaigns = []
    for root in roots:
        item = {"directory": str(root), "name": root.name, "target": None, "error": None,
                "runs": [run for run in runs if run["campaign_directory"] == str(root)]}
        try:
            data = yaml.safe_load((root / "campaign.yaml").read_text())
            item.update(name=data["name"], target=data["target"]["name"], site=data.get("site") or {})
        except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
            item["error"] = f"Campaign is unavailable: {error}"
        campaigns.append(item)
    return {"targets": targets, "campaigns": campaigns,
            "errors": [error for error in errors if not error.startswith("No campaign")]}


class Sheet(Box):
    """Mixed fields in one dialog; returns {key: value}.

    Field kinds: text (one line), area (pasted multi-line text), choice (one of),
    multi (any of). ``ctrl+s`` submits from anywhere; enter submits from a text field.
    """
    BINDINGS = (Binding("ctrl+s", "submit", show=False, priority=True),)
    DEFAULT_CSS = """
    Sheet .frame Input { margin-bottom: 0; background: $field; }
    Sheet TextArea { height: 5; background: $field; border: none; padding: 0 1; }
    Sheet SelectionList { height: auto; max-height: 7; border: none; background: $field; padding: 0; }
    Sheet SelectionList:focus { border: none; }
    Sheet SelectionList > .option-list--option-highlighted { background: $cursor; color: $primary; }
    Sheet SelectionList > .selection-list--button { color: $field; background: $field; }
    Sheet SelectionList > .selection-list--button-highlighted { color: $cursor; background: $cursor; }
    Sheet SelectionList > .selection-list--button-selected { color: $secondary; background: $field; }
    Sheet SelectionList > .selection-list--button-selected-highlighted { color: $secondary; background: $cursor; }
    Sheet Select { margin-bottom: 0; }
    Sheet SelectCurrent { background: $field; border: none; }
    Sheet .keys { dock: bottom; background: $surface; }
    Sheet > .frame { padding: 1 2 0 2; }
    """

    def __init__(self, title: str, fields: list[dict], note: str = "", verb: str = "continue"):
        super().__init__()
        self.heading, self.fields, self.note, self.verb = title, fields, note, verb

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="frame") as frame:
            frame.border_title = self.heading
            if self.note:
                yield Static(self.note + "\n", classes="label", markup=False)
            for index, field in enumerate(self.fields):
                identifier, value, kind = f"sheet-{index}", field.get("value", ""), field.get("kind", "text")
                yield Static(field["label"], classes="label", markup=False)
                if kind == "area":
                    yield TextArea(value, id=identifier)
                elif kind == "choice":
                    yield Select([(label, key) for key, label in field["options"]], value=value,
                                 allow_blank=False, id=identifier)
                elif kind == "multi":
                    yield SelectionList(*[(label, key, key in value) for key, label in field["options"]],
                                        id=identifier)
                else:
                    yield Input(value, id=identifier, compact=True)
            multi = any(field.get("kind") == "multi" for field in self.fields)
            yield Static(f"ctrl+s {self.verb}   tab next field{'   space toggle' if multi else ''}   esc cancel",
                         classes="keys")

    def on_mount(self) -> None:
        self.query_one("#sheet-0").focus()

    @on(Input.Submitted)
    def action_submit(self) -> None:
        values = {}
        for index, field in enumerate(self.fields):
            widget = self.query_one(f"#sheet-{index}")
            values[field["key"]] = (list(widget.selected) if isinstance(widget, SelectionList)
                                    else widget.text.strip() if isinstance(widget, TextArea)
                                    else widget.value if isinstance(widget, Select) else widget.value.strip())
        self.dismiss(values)


class Report(Box):
    """Read-only text, scrollable."""
    DEFAULT_CSS = "Report > .frame { width: 96%; max-height: 90%; }"

    def __init__(self, title: str, text: Text):
        super().__init__()
        self.heading, self.text = title, text

    def compose(self) -> ComposeResult:
        with VerticalScroll(classes="frame") as frame:
            frame.border_title = self.heading
            yield Static(self.text)
            yield Static("esc close", classes="keys")


class Welcome(Box):
    """First-run page and ``?`` help: what the app is for and how far setup has got."""
    BINDINGS = (Binding("enter", "dismiss('settings')", show=False),)
    DEFAULT_CSS = """
    Welcome .keys { dock: bottom; background: $surface; }
    Welcome > .frame { padding: 1 2 0 2; }
    """

    def __init__(self, steps: list[tuple[bool, str, str]]):
        super().__init__()
        self.steps = steps

    def compose(self) -> ComposeResult:
        out = Text(no_wrap=True, overflow="ellipsis")
        out.append("Design protein binders with many models, from one place.\n\n")
        for key, name, what in (("1", "tools", "generators, scorers and model weights"),
                                ("2", "targets", "your target: add its files or predict it"),
                                ("3", "campaigns", "runs: generators + scorers, start, results")):
            out.append(f"  {key} {name:<10}", style=f"bold {base.GREEN}")
            out.append(f" {what}\n")
        out.append("\nGetting started\n", style="bold")
        for done, label, state in self.steps:
            out.append(f"  {'✓' if done else '○'} ", style=base.GREEN if done else base.YELLOW)
            out.append(f"{label:<10}")
            out.append(f" {state}\n", style=base.DIM)
        out.append("\nAnything that downloads, builds or submits shows a review first.\n", style=base.DIM)
        with VerticalScroll(classes="frame") as frame:
            frame.border_title = "Welcome to Bindocracy"
            yield Static(out)
            yield Static("enter set storage and Slurm   esc look around first   ? shows this again", classes="keys")


class RunEditor(RunConfigurationScreen):
    """The per-tool run editor, returning to the workspace instead of ending the app."""

    DEFAULT_CSS = """
    RunEditor Header { display: none; }
    RunEditor #editor-toolbar, RunEditor #configuration-actions { height: 1; margin: 1 1 0 1; padding: 0; }
    RunEditor Button { margin-right: 2; }
    RunEditor Input { border: none; height: 1; padding: 0 1; background: $field; }
    RunEditor #configuration-fields Input { margin-bottom: 1; }
    RunEditor Label { color: $dim; }
    RunEditor Checkbox { border: none; background: $background; padding: 0; margin-bottom: 1; }
    RunEditor Select { margin-bottom: 1; }
    RunEditor SelectCurrent { border: none; background: $field; }
    """

    def on_mount(self) -> None:
        for button in self.query(Button):
            button.compact = True

    def finish(self, result) -> None:
        self.dismiss(result)


class WorkspaceApp(SetupApp):
    """Tools, targets and campaigns: the same list / detail / jobs screen for each."""

    TITLE = "Bindocracy"
    BINDINGS = (
        Binding("1", "section('tools')", show=False), Binding("2", "section('targets')", show=False),
        Binding("3", "section('campaigns')", show=False),
        Binding("n", "new", "New"), Binding("a", "add", "Add files"), Binding("c", "campaign", "Campaign"),
        Binding("e", "edit", "Edit"), Binding("s", "start", "Start"), Binding("v", "results", "Results"),
        Binding("question_mark", "help", "Help", key_display="?"),
    )

    def __init__(self, config: Path | None = None, project_dir: Path | None = None,
                 overrides: dict | None = None, section: str = "tools", welcome: bool = False):
        super().__init__(config=config, project_dir=project_dir, overrides=overrides)
        if section not in SECTIONS:
            raise ValueError(f"Unknown section {section!r}; choose from {', '.join(SECTIONS)}")
        self.section = section
        self.currents: dict[str, str | None] = {}
        self.workspace: dict | None = None
        self.wanted: str | None = None
        self.welcome = welcome  # show the welcome page once, after the first load

    def on_mount(self) -> None:  # Textual also runs the tool manager's own on_mount
        self.set_interval(30, self.watch_runs)

    # ---- sections ----------------------------------------------------------
    def action_section(self, name: str) -> None:
        if name == self.section:
            return
        self.currents[self.section] = self.current
        self.section, self.current = name, self.currents.get(name)
        self.query_one("#left").border_title = name
        with self.prevent(Input.Changed):
            self.query_one("#search", Input).value = ""
        self.query_one("#table").focus()
        self.refresh_bindings()
        self.fill()

    def check_action(self, action: str, parameters) -> bool:
        if not super().check_action(action, parameters):
            return False
        if self.covered:  # the run editor has its own keys; typing there must not reach the home screen
            return action == "quit"
        if action in _TOOL_ACTIONS:
            return self.section == "tools"
        if any(action in actions for actions in _SECTION_ACTIONS.values()):
            return action in _SECTION_ACTIONS.get(self.section, ())
        return True

    async def reload(self) -> None:
        await super().reload()
        await self.reload_workspace()

    async def reload_workspace(self) -> None:
        if self.project is None:
            return
        try:
            self.workspace = await asyncio.to_thread(load_workspace, self.project)
        except (OSError, ValueError) as error:
            self.notify(f"Could not read targets and campaigns: {error}", severity="error", timeout=10)
            return
        if self.section != "tools":
            self.fill()
        else:
            self.draw_top()
        if self.welcome and not isinstance(self.screen, ModalScreen):
            self.welcome = False
            self.action_help()

    def action_help(self) -> None:
        project, workspace = self.project, self.workspace or {"targets": [], "campaigns": []}
        if project is None:
            return
        installed = {category: [row["id"] for row in self.rows if row["category"] == category
                                and row["state"] in {"installed", "ready"}]
                     for category in ("Generation", "Scoring")}
        runs = sum(len(campaign["runs"]) for campaign in workspace["campaigns"])
        cluster = project.cluster
        home = str(Path.home())
        storage = str(project.images_dir)
        steps = [
            (True, "Storage", "~" + storage[len(home):] if storage.startswith(home + "/") else storage),
            (cluster is not None, "Slurm", f"{cluster.account} on {cluster.default_partition}" if cluster
             else "not set (only needed to build, test and run)"),
            (bool(installed["Generation"] and installed["Scoring"]), "Tools",
             (f"{len(installed['Generation'])} generators, {len(installed['Scoring'])} scorers installed"
              if installed["Generation"] or installed["Scoring"] else "none yet: 1, then i installs, l links")),
            (bool(workspace["targets"]), "Target",
             ", ".join(target["id"] for target in workspace["targets"]) or "none yet: 2, then n predicts, a adds files"),
            (runs > 0, "Campaign", f"{len(workspace['campaigns'])} campaigns, {runs} runs" if workspace["campaigns"]
             else "none yet: 2, then c on a target"),
        ]
        self.push_screen(Welcome(steps), lambda choice: self.action_settings() if choice == "settings" else None)

    def watch_runs(self) -> None:
        """Submitted runs change without any job of ours finishing."""
        if self.section != "campaigns" or isinstance(self.screen, ModalScreen) or self.workspace is None:
            return
        if any(run["state"] in _ACTIVE for campaign in self.workspace["campaigns"] for run in campaign["runs"]):
            self.run_worker(self.reload_workspace(), exclusive=True, group="workspace")

    def items(self) -> list[dict]:
        """Rows of the current section: id, name, glyph, label, colour and the record behind them."""
        workspace = self.workspace or {"targets": [], "campaigns": []}
        rows = []
        if self.section == "targets":
            for target in workspace["targets"]:
                ok = target["state"] == "ok"
                rows.append({"id": target["id"], "name": target["id"], "glyph": "●" if ok else "▲",
                             "label": f"{len(target['sequence'])} aa" if ok else "needs fix",
                             "style": base.GREEN if ok else base.YELLOW, "kind": "target", "data": target})
        else:
            for campaign in workspace["campaigns"]:
                rows.append({"id": f"c|{campaign['directory']}", "name": campaign["name"], "glyph": "▸",
                             "label": campaign["error"] and "unavailable" or f"target {campaign['target']}",
                             "style": base.YELLOW if campaign["error"] else base.DIM, "kind": "campaign",
                             "data": campaign})
                for run in campaign["runs"]:
                    glyph, label, style = run_state(run["state"])
                    rows.append({"id": f"r|{campaign['directory']}|{run['name']}", "name": f"  {run['name']}",
                                 "glyph": glyph, "label": label,
                                 "style": {"green": base.GREEN, "yellow": base.YELLOW, "red": base.RED,
                                           "dim": base.DIM}[style],
                                 "kind": "run", "data": run, "campaign": campaign})
        return rows

    def item(self) -> dict | None:
        return next((row for row in self.items() if row["id"] == self.current), None)

    @property
    def covered(self) -> bool:
        """The full-screen run editor hides the home screen; nothing there can be drawn."""
        return isinstance(self.screen, RunConfigurationScreen)

    def draw_jobs(self) -> None:
        if not self.covered:
            super().draw_jobs()

    def fill(self) -> None:
        if self.covered:
            return
        if self.section == "tools":
            super().fill()
            return
        query = self.query_one("#search", Input).value.casefold().strip()
        table = self.query_one("#table", DataTable)
        wide = self.size.width >= 100
        table.clear(columns=True)
        table.add_columns("", "Name", *(["Status"] if wide else []))
        for row in self.items():
            if query in f"{row['name']} {row['label']}".casefold():
                name = Text(row["name"], style="bold") if row["kind"] == "campaign" else row["name"]
                table.add_row(Text(row["glyph"], style=row["style"]), name,
                              *([Text(row["label"], style=row["style"])] if wide else []), key=row["id"])
        keys = [row.key.value for row in table.ordered_rows]
        if self.wanted in keys:  # a row this session just created: move to it once it exists
            self.current, self.wanted = self.wanted, None
        if self.current in keys:
            table.move_cursor(row=keys.index(self.current))
        elif keys:
            self.current = keys[0]
        self.draw_top()
        self.draw_detail()

    def draw_top(self) -> None:
        if self.covered:
            return
        top = Text(" ")
        for index, name in enumerate(SECTIONS, 1):
            top.append(f"{index} {name}", style=f"bold {base.GREEN}" if name == self.section else base.DIM)
            top.append("   ")
        if self.section == "tools":
            top.append_text(self.top_counts())
        elif self.workspace is not None:
            runs = [run for campaign in self.workspace["campaigns"] for run in campaign["runs"]]
            active = sum(run["state"] in _ACTIVE for run in runs)
            def count(number: int, noun: str) -> str:
                return f"{number} {noun}{'' if number == 1 else 's'}"
            top.append(count(len(self.workspace["targets"]), "target") if self.section == "targets" else
                       f"{count(len(self.workspace['campaigns']), 'campaign')} · {count(len(runs), 'run')}"
                       + (f" · {active} active" if active else ""), style=base.DIM)
            top.append("  ")
        top.append_text(self.top_tail())
        self.query_one("#top", Static).update(top)

    def draw_detail(self) -> None:
        if self.covered:
            return
        if self.section == "tools":
            super().draw_detail()
            return
        row = self.item()
        self.query_one("#detail-pane").border_title = row["name"].strip() if row else ""
        self.query_one("#detail", Static).update(self.workspace_detail(row))

    def workspace_detail(self, row: dict | None) -> Text:
        out = Text()
        if self.workspace is None:
            return out.append("Loading…", style=base.DIM)
        if row is None:
            if self.section == "targets":
                out.append("No targets yet.\n\n", style="bold")
                out.append("n  predict one from a sequence (MSA search + structure prediction on Slurm)\n"
                           "a  add existing target files (structure, FASTA, optional MSA)\n", style=base.GREEN)
            else:
                out.append("No campaigns yet.\n\n", style="bold")
                out.append("A campaign belongs to one target: press 2, choose a target, then c.\n", style=base.GREEN)
            for error in self.workspace["errors"]:
                out.append(f"\n✗ {error}", style=base.YELLOW)
            return out
        data = row["data"]
        if row["kind"] == "target":
            if data["state"] != "ok":
                out.append("▲ needs fix\n\n", style=f"bold {base.YELLOW}")
                out.append(data["error"] + "\n", style=base.YELLOW)
                return out.append(f"\nManifest\n  {data['manifest']}\n", style=base.DIM)
            target, sequence = data["target"], data["sequence"]
            out.append(f"● ready · {len(sequence)} aa · chain {target['chain_id']}", style=f"bold {base.GREEN}")
            out.append("\nc new campaign for this target\n", style=base.GREEN)
            used = [campaign["name"] for campaign in self.workspace["campaigns"] if campaign["target"] == data["id"]]
            out.append(f"\nCampaigns  {', '.join(used) or 'none yet'}\n")
            out.append(f"Hotspots   {', '.join(target['hotspots']) or 'none'}\n")
            out.append("\nSequence\n", style="bold")
            out.append(f"  {sequence[:64]}{'…' if len(sequence) > 64 else ''}\n", style=base.DIM)
            out.append("\nFiles\n", style="bold")
            for key in ("sequence_fasta", "structure_cif", "structure_pdb", "msa"):
                if target.get(key):
                    out.append(f"  {key.replace('_', ' ')}\n", style=base.DIM)
                    out.append(f"    {target[key]}\n")
        elif row["kind"] == "campaign":
            if data["error"]:
                out.append(data["error"] + "\n", style=base.YELLOW)
            counts: dict[str, int] = {}
            for run in data["runs"]:
                label = run_state(run["state"])[1]
                counts[label] = counts.get(label, 0) + 1
            out.append(f"target {data['target']}", style="bold")
            out.append(f" · {len(data['runs'])} runs"
                       + (f" ({', '.join(f'{count} {label}' for label, count in counts.items())})" if counts else ""),
                       style=base.DIM)
            out.append("\nn new run   s start all enabled runs   v results\n", style=base.GREEN)
            if not data["runs"]:
                out.append("\nNo runs yet. A run pairs generators with scorers; n creates a draft,\n"
                           "which nothing submits until you start it.\n")
            out.append(f"\nDirectory\n  {data['directory']}\n", style=base.DIM)
        else:
            glyph, label, style = run_state(data["state"])
            colour = {"green": base.GREEN, "yellow": base.YELLOW, "red": base.RED, "dim": base.DIM}[style]
            out.append(f"{glyph} {label}", style=f"bold {colour}")
            out.append(f" · campaign {row['campaign']['name']}\n", style=base.DIM)
            out.append("e edit   s start" if data["state"] == "EDITABLE" else
                       "e edit (enable it there to start)" if data["state"] == "DISABLED" else
                       "v results   s attach / resume", style=base.GREEN)
            out.append("\n")
            if data.get("error"):
                out.append(f"\n✗ {data['error']}\n", style=base.YELLOW)
            try:
                document = yaml.safe_load(Path(data["config"]).read_text())
                for role in ("generators", "scorers"):
                    out.append(f"\n{role.capitalize():<11}{', '.join(document.get(role, {})) or 'none'}")
                out.append("\n")
            except (OSError, yaml.YAMLError, AttributeError, TypeError):
                pass
            if data.get("stages"):
                out.append("\nStages\n", style="bold")
                for stage in data["stages"]:
                    mark, text, tone = run_state(stage.get("state", "UNKNOWN"))
                    tone = {"green": base.GREEN, "yellow": base.YELLOW, "red": base.RED, "dim": base.DIM}[tone]
                    out.append(f"  {mark} ", style=tone)
                    out.append(f"{stage.get('name', '?'):<24}")
                    out.append(f"{text}\n", style=tone)
                    if stage.get("error"):
                        out.append(f"      {stage['error']}\n", style=base.YELLOW)
            out.append(f"\nConfiguration\n  {data['config']}\n", style=base.DIM)
        return out

    def activate(self) -> None:
        if self.section == "tools":
            super().activate()
            return
        row = self.item()
        if row is None:
            return
        if row["kind"] == "target":
            self.action_campaign()
        elif row["kind"] == "campaign":
            self.action_new()
        elif row["data"]["state"] in _DRAFT:
            self.action_edit()
        else:
            self.action_results()

    def job(self, key: str, label: str, *command: str, kind: str) -> bool:
        return self.queue(JobSpec(key=key, label=label, command=(*CLI, *command), project=self.project_path,
                                  tool="", kind=kind))

    # ---- targets -----------------------------------------------------------
    def action_new(self) -> None:
        if self.project is None:
            return
        if self.section == "targets":
            self.new_target()
        else:
            self.new_run()

    def new_target(self, values: dict | None = None) -> None:
        from bindocracy.onboarding.model_inventory import scorer_models
        from bindocracy.onboarding.target_creation import TargetCreationConfig, target_sequence

        project = self.project
        runtime = project.tools.get("scorer", {}).get("runtime")
        try:
            models = {row["name"]: row for row in scorer_models(runtime)} if runtime else {}
        except (OSError, ValueError) as error:
            self.notify(f"Scorer weights could not be read: {error}", severity="error")
            return
        missing = ("an installed scorer with model weights (1 tools)" if not models else
                   "MSA setup (1 tools, then m)" if project.msa is None else
                   "Slurm settings (press ,)" if project.cluster is None else None)
        if missing:
            self.notify(f"Predicting a target needs {missing}. Or press a to add existing files.",
                        severity="error", timeout=10)
            return
        predictors = [(f"{name}:{variant}", f"{name} ({variant})") for name, row in models.items()
                      for variant in row["variants"]] + [(name, name) for name, row in models.items()
                                                         if not row["variants"]]
        defaults = project.resources.model_dump(mode="json")
        initial = {"name": "", "sequence": "", "fasta": "", "predictor": predictors[0][0], "recycling_steps": "3",
                   "sampling_steps": "", "seed": "42", "cpus": str(defaults.get("cpus", "")),
                   "memory_gb": str(defaults.get("memory_gb", "")), "walltime": str(defaults.get("walltime", "")),
                   "output": "", **(values or {})}
        labels = (("name", "Target name", "text"), ("sequence", "Protein sequence or FASTA text (paste)", "area"),
                  ("fasta", "…or a FASTA file path", "text"), ("predictor", "Predictor (installed weights)", "choice"),
                  ("recycling_steps", "Recycling steps", "text"),
                  ("sampling_steps", "Diffusion sampling steps (leave blank for af2)", "text"),
                  ("seed", "Seed", "text"), ("cpus", "Prediction CPUs", "text"),
                  ("memory_gb", "Prediction RAM (GiB)", "text"), ("walltime", "Prediction walltime (HH:MM:SS)", "text"),
                  ("output", "Output directory (blank: ./NAME here)", "text"))
        fields = [{"key": key, "label": label, "kind": kind, "value": initial[key],
                   **({"options": predictors} if kind == "choice" else {})} for key, label, kind in labels]

        def chosen(values: dict | None) -> None:
            if values is None:
                return
            try:
                name = values["name"]
                if not name:
                    raise ValueError("Give the target a name.")
                output = Path(values["output"]).expanduser().absolute() if values["output"] else Path.cwd() / name
                model, _, variant = values["predictor"].partition(":")
                predictor = {"name": model, "recycling_steps": int(values["recycling_steps"]),
                             "seed": int(values["seed"]), "num_samples": 1,
                             "use_target_msa": models[model]["accepts_target_msa"]}
                if variant:
                    predictor["variant"] = variant
                if values["sampling_steps"]:
                    predictor["sampling_steps"] = int(values["sampling_steps"])
                data = {"output": str(output), "predictor": predictor,
                        "resources": {"gpus": 1, "cpus": int(values["cpus"]), "memory_gb": int(values["memory_gb"]),
                                      "walltime": values["walltime"]}}
                if values["fasta"]:
                    data["fasta"] = str(Path(values["fasta"]).expanduser().resolve())
                if values["sequence"]:
                    data["sequence"] = values["sequence"]
                settings = TargetCreationConfig.model_validate({
                    **data, "runtime": runtime, "msa": project.msa.model_dump(mode="json"),
                    "cluster": project.cluster.model_dump(mode="json")})
                length = len(target_sequence(settings))
            except (OSError, ValueError) as error:
                self.notify(f"{str(error).splitlines()[-1] if 'validation error' in str(error) else error}",
                            severity="error", timeout=10)
                self.new_target(values)
                return
            config = output.with_name(output.name + ".creation.yaml")
            resources = data["resources"]
            lines = [("predict", f"{name} · {length} aa with {values['predictor'].replace(':', ' ')}", ""),
                     ("search", "its MSA in the configured ColabFold database", ""),
                     ("submit", f"Slurm jobs as {project.cluster.account} on {project.cluster.default_partition}",
                      f"1 GPU · {resources['cpus']} CPU · {resources['memory_gb']} GB · {resources['walltime']}"),
                     ("write", str(config), "replaces the existing file" if config.exists() else ""),
                     ("into", str(output), "")]

            def approved(result) -> None:
                if not isinstance(result, set):
                    return
                try:
                    config.parent.mkdir(parents=True, exist_ok=True)
                    config.write_text(yaml.safe_dump(data, sort_keys=False))
                except OSError as error:
                    self.notify(f"Could not write {config}: {error}", severity="error")
                    return
                self.job(f"target:{name}", f"create target {name}", "create-target", name, "--config", str(config),
                         "--project", str(self.project_path), "--wait", kind="target")
            self.push_screen(Confirm(f"Create target {name}", lines, [
                {"id": "submit", "text": "Submit the MSA search and the structure prediction to Slurm"}]), approved)
        self.push_screen(Sheet("New target from a sequence", fields, verb="review",
                               note="Nothing is submitted before the review. Closing the app does not cancel "
                                    "submitted jobs; creating the same target again attaches to them."), chosen)

    def action_add(self) -> None:
        if self.project is None:
            return

        def chosen(values: dict | None) -> None:
            if values is None:
                return
            if not values["name"] or not values["directory"]:
                self.notify("A name and a directory are required. Nothing registered.", severity="error")
                return
            command = ["target-add", values["name"], "--directory", str(Path(values["directory"]).expanduser()),
                       "--project", str(self.project_path), "--non-interactive"]
            for option in ("chain", "hotspots"):
                if values[option]:
                    command += [f"--{option}", values[option]]
            self.job(f"target:{values['name']}", f"add target {values['name']}", *command, kind="target")
        self.push_screen(Sheet("Add existing target files", [
            {"key": "name", "label": "Target name"},
            {"key": "directory", "label": "Directory with the structure, FASTA and optional MSA"},
            {"key": "chain", "label": "Chain (blank when the structure has one chain)"},
            {"key": "hotspots", "label": "Hotspot residues, comma-separated (blank: none chosen)"},
        ], verb="register", note="Files are referenced where they are, not copied. No jobs are submitted."), chosen)

    def action_campaign(self) -> None:
        row = self.item()
        if row is None or row["kind"] != "target" or self.project is None:
            return
        if row["data"]["state"] != "ok":
            self.notify("Fix this target's files before creating a campaign.", severity="error")
            return
        name = row["id"]

        def chosen(values: dict | None) -> None:
            if values is None:
                return
            if not values["directory"]:
                self.notify("A campaign directory is required.", severity="error")
                return
            command = ["new-campaign", str(Path(values["directory"]).expanduser()), "--target", name,
                       "--project", str(self.project_path), "--non-interactive"]
            if values["hotspots"]:
                command += ["--hotspots", values["hotspots"]]
            if self.job(f"campaign:{values['directory']}", f"new campaign for {name}", *command, kind="campaign"):
                self.wanted = f"c|{Path(values['directory']).expanduser().resolve()}"
                self.action_section("campaigns")
        self.push_screen(Sheet(f"New campaign · target {name}", [
            {"key": "directory", "label": "Campaign directory (new; never overwritten)",
             "value": str(Path.cwd() / f"{name}-campaign")},
            {"key": "hotspots", "label": "Hotspot residues, comma-separated (blank: the target's own)"},
        ], verb="create", note="Creates campaign.yaml, an empty database and runs/. No jobs are submitted."), chosen)

    # ---- campaigns and runs ------------------------------------------------
    def campaign_of(self, row: dict | None) -> dict | None:
        if row is None or row["kind"] not in {"campaign", "run"}:
            return None
        return row["data"] if row["kind"] == "campaign" else row["campaign"]

    def new_run(self) -> None:
        campaign = self.campaign_of(self.item())
        if campaign is None:
            self.notify("Choose a campaign first. Create one from 2 targets with c.", severity="warning")
            return
        self.run_worker(self._new_run(campaign), exclusive=True, group="dialog")

    async def _new_run(self, campaign: dict) -> None:
        from bindocracy.launches.runs import installed_tools

        directory = Path(campaign["directory"])
        try:
            choices = await asyncio.to_thread(installed_tools, directory)
        except Exception as error:  # noqa: BLE001 - any unreadable campaign is reported, never fatal
            self.notify(f"This campaign's tools could not be read: {error}", severity="error", timeout=10)
            return
        if not choices["generators"] or not choices["scorer_choices"]:
            self.notify("A run needs an installed generator and a scorer: see 1 tools.", severity="error", timeout=10)
            return
        models = ", ".join(row["name"] + (f" ({', '.join(row['variants'])})" if row["variants"] else "")
                           for row in choices["scorer_models"]) or "none"
        taken = {run["name"] for run in campaign["runs"]}
        name = next(value for value in ("screen", *(f"screen{index}" for index in range(2, 1000)))
                    if value not in taken)

        def chosen(values: dict | None) -> None:
            if values is None:
                return
            if not (values["name"] and values["generators"] and values["scorers"]
                    and values["binder_length"].isdecimal() and int(values["binder_length"]) > 0):
                self.notify("A run needs a name, a generator, a scorer and a positive binder length.",
                            severity="error")
                return
            command = ["new-run", values["name"], "--directory", str(directory),
                       "--binder-length", values["binder_length"]]
            for option, selected in (("--generator", values["generators"]), ("--scorer", values["scorers"])):
                for value in selected:
                    command += [option, value]
            self.wanted = f"r|{campaign['directory']}|{values['name']}"
            self.job(f"run:{directory}:{values['name']}", f"new run {values['name']}", *command, kind="run")
        self.push_screen(Sheet(f"New run · campaign {campaign['name']}", [
            {"key": "name", "label": "Run name", "value": name},
            {"key": "binder_length", "label": "Binder length (residues)"},
            {"key": "generators", "label": "Generators (installed)", "kind": "multi", "value": [],
             "options": [(value, value) for value in choices["generators"]]},
            {"key": "scorers", "label": "Scorers", "kind": "multi", "value": [],
             "options": [(value, value) for value in choices["scorer_choices"]]},
        ], verb="create draft",
            note=f"Installed scorer models: {models}\nA draft submits nothing. Edit each tool's budget and "
                 "settings with e, then start it with s."), chosen)

    def action_edit(self) -> None:
        row = self.item()
        if row is None or row["kind"] != "run":
            return
        if row["data"]["state"] not in _DRAFT:
            self.notify("A submitted run is frozen. Create a new run (n) to change settings.", severity="warning")
            return
        self.run_worker(self._edit(Path(row["campaign"]["directory"]), row["data"]["name"]),
                        exclusive=True, group="dialog")

    async def _edit(self, directory: Path, name: str) -> None:
        from bindocracy.launches.run_configuration import read_configuration

        try:
            document = await asyncio.to_thread(read_configuration, directory, name)
        except Exception as error:  # noqa: BLE001 - shown to the user; the editor stays closed
            self.notify(f"This run could not be opened: {error}", severity="error", timeout=10)
            return

        def saved(result) -> None:
            self.fill()
            self.draw_jobs()
            if result is not None:
                self.notify(f"Saved {name}. No jobs submitted.")
                self.action_reload()
        self.push_screen(RunEditor(directory, name, document, original=document), saved)

    def action_start(self) -> None:
        row = self.item()
        campaign = self.campaign_of(row)
        if campaign is None:
            return
        if row["kind"] == "run":
            if row["data"]["state"] == "DISABLED":
                self.notify("This run is disabled. Enable it in the editor (e) first.", severity="warning")
                return
            name, what = row["data"]["name"], f"run {row['data']['name']}"
        else:
            enabled = [run["name"] for run in campaign["runs"] if run["state"] != "DISABLED"]
            if not enabled:
                self.notify("This campaign has no enabled runs. Create one with n.", severity="warning")
                return
            name, what = "all", f"{len(enabled)} runs: {', '.join(enabled)}"
        site = campaign.get("site") or {}
        submitted = row["kind"] == "run" and row["data"]["state"] not in _DRAFT
        lines = [("attach to" if submitted else "submit", f"{what} → campaign {campaign['name']}", ""),
                 ("limits", (f"at most {site.get('max_workers', '?')} workers and "
                             f"{site.get('max_total_gpus', '?')} GPUs at once in this campaign"), ""),
                 ("budget", "per-tool walltime, GPUs and sampling as saved in the run", ""),
                 ("into", campaign["directory"], "")]

        def approved(result) -> None:
            if isinstance(result, set):
                self.job(f"start:{campaign['directory']}:{name}", f"start {what.split(':')[0]}", "run", name,
                         "--directory", campaign["directory"], kind="start")
        self.push_screen(Confirm(f"Start {what.split(':')[0]}", lines, [
            {"id": "submit", "text": "Submit the controller and its GPU worker jobs to Slurm"}],
            verb="attach" if submitted else "submit"), approved)

    def action_results(self) -> None:
        campaign = self.campaign_of(self.item())
        if campaign is not None:
            self.run_worker(self._results(campaign), exclusive=True, group="dialog")

    async def _results(self, campaign: dict) -> None:
        from bindocracy.launches.results import render_results, results_report

        def read() -> str:
            return render_results(results_report(Path(campaign["directory"]), limit=20))
        try:
            text = await asyncio.to_thread(read)
        except Exception as error:  # noqa: BLE001 - a locked or missing database is reported, never fatal
            self.notify(f"Results are unavailable: {error}", severity="error", timeout=10)
            return
        self.push_screen(Report(f"Results · {campaign['name']}", Text.from_ansi(text)))
