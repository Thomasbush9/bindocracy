"""A managed function: count LF bytes, without interpreting the file format."""

import argparse
import hashlib
from pathlib import Path

from bindocracy_io import run_scoring


def count(_row, args):
    digest = hashlib.sha256()
    count_lf = 0
    with args.file.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            count_lf += block.count(b"\n")
    if digest.hexdigest() != args.sha256:
        raise ValueError("input contents changed since preparation")
    return {"lf": count_lf}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    run_scoring(count, parser=parser)


if __name__ == "__main__":
    main()
