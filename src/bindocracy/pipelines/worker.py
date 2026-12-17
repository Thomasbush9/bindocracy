"""Internal Slurm CPU controller entrypoint; stage execution stays in campaigns."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from bindocracy.pipelines.execution import tick
from bindocracy.pipelines.planning import load_pipeline


def run(plan_path: Path, attempt_id: str, *, scheduler=None, clock=time.time, sleep=time.sleep) -> int:
    plan = load_pipeline(plan_path, verify=False)
    while True:
        report = tick(plan_path, attempt_id, scheduler=scheduler, clock=clock)
        print(json.dumps(report), flush=True)
        if report["state"] == "COMPLETED":
            return 0
        remaining = report["deadline_at"] - clock()
        if (report["state"] in {"BLOCKED", "FAILED", "DEADLINE", "PREPARATION_FAILED"}
                and (not report["outstanding"] or remaining <= 0)):
            return 2
        sleep(max(0, min(plan["pipeline"]["poll_seconds"], remaining)))


def main() -> int:
    try:
        plan_path, attempt_id = sys.argv[1:]
        return run(Path(plan_path), attempt_id)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"Pipeline controller stopped: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
