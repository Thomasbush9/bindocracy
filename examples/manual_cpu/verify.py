"""Verify the stored result of the manual CPU example."""

import sys

from bindocracy.experiment.cli import app

if __name__ == "__main__":
    app(args=["verify", *sys.argv[1:]])
