"""Prepare the CPU example locally, or supply a CPU site for Slurm."""

import sys

from bindocracy.experiment.cli import app

if __name__ == "__main__":
    args = sys.argv[1:]
    # Historical checkout-only local invocation uses inert scheduler labels.
    if not any(arg.split("=", 1)[0] in {"--account", "--partition", "--site"} for arg in args):
        args += ["--account", "local", "--partition", "local"]
    app(args=["init", *args])
