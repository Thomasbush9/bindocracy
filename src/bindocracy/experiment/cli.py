"""Initialize and verify the manual, zero-GPU newline-count experiment."""

from pathlib import Path
from typing import Annotated

import typer
import yaml

from bindocracy.cli_output import emit, fail
from bindocracy.experiment.prepare import prepare
from bindocracy.experiment.verify import verify

app = typer.Typer(help=__doc__)


@app.command("init")
def initialize(
    work: Annotated[Path, typer.Argument(help="New directory on shared storage; must not exist.")],
    account: Annotated[str | None, typer.Option(help="Your Slurm account; requires --partition.")] = None,
    partition: Annotated[str | None, typer.Option(help="Your Slurm CPU partition.")] = None,
    site: Annotated[Path | None, typer.Option(help="CPU site YAML instead of account and partition.")] = None,
    source: Annotated[Path | None, typer.Option("--input", help="Count LF bytes in this shared file.")] = None,
):
    """Prepare the CPU example without running it or contacting Slurm."""
    try:
        index = prepare(work, source, site, account=account, partition=partition)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        fail(exc, code="experiment_init_error")
    emit({"index": index, "site": index.with_name("site.yaml")}, text=str(index))


@app.command("verify")
def verify_command(work: Path):
    """Check task, collection and stored LF count against the prepared reference."""
    try:
        result = verify(work)
    except (OSError, ValueError, KeyError) as exc:
        fail(exc, code="experiment_verify_error")
    emit(result)


def register(root: typer.Typer) -> None:
    root.add_typer(app, name="experiment")
