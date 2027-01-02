"""Opt-in machine-readable progress on stderr for a supervising interface.

Set ``BINDOCRACY_EVENTS=1`` to receive one ``@@bindocracy {json}`` line per event,
interleaved with ordinary log text. Without it nothing extra is written.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

PREFIX = "@@bindocracy "
_last = 0.0


def emit(event: str, *, throttle: bool = False, **fields) -> None:
    global _last
    if os.environ.get("BINDOCRACY_EVENTS") != "1":
        return
    now = time.monotonic()
    if throttle and now - _last < 0.25:
        return
    _last = now
    sys.stderr.write(PREFIX + json.dumps({"event": event, **fields}) + "\n")
    sys.stderr.flush()


@contextmanager
def follow(path: Path):
    """While the block runs, copy lines appended to ``path`` to stderr.

    A Slurm step writes its log (and its progress events) to a shared file, not to
    the submitting process; this is how a supervising interface sees them live.
    Does nothing unless events are enabled.
    """
    if os.environ.get("BINDOCRACY_EVENTS") != "1":
        yield
        return
    stop = threading.Event()

    def pump() -> None:
        position, rest = 0, b""
        while True:
            last = stop.is_set()
            try:
                with path.open("rb") as source:
                    source.seek(position)
                    data = source.read()
            except OSError:
                data = b""
            position += len(data)
            *lines, rest = (rest + data).split(b"\n")
            if last and rest:
                lines, rest = [*lines, rest], b""
            if lines:
                sys.stderr.write("".join(line.decode(errors="replace") + "\n" for line in lines))
                sys.stderr.flush()
            if last:
                return
            stop.wait(0.5)

    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def parse(line: str) -> dict | None:
    """Return the event carried by a stderr line, or None for ordinary log text."""
    if not line.startswith(PREFIX):
        return None
    try:
        value = json.loads(line[len(PREFIX):])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) and isinstance(value.get("event"), str) else None
