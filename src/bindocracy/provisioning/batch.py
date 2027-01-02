"""A bounded queue of reviewed CLI commands, with one process group per job."""
from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import events
from .schema import Recipe

_SRUN = re.compile(r"srun: job (\d+) (queued and waiting for resources|has been allocated resources)")


@dataclass(frozen=True)
class JobSpec:
    key: str
    label: str
    command: tuple[str, ...]
    project: Path
    tool: str
    recipe: Recipe | None = None
    weight_id: str | None = None
    directory: Path | None = None
    review: str = ""
    controller: dict | None = None
    kind: str = ""                 # link | install | weights | gpu-test | msa
    plan: dict | None = None       # the reviewed plan this command came from


@dataclass
class Job:
    id: int
    spec: JobSpec
    state: str = "queued"
    error: str = ""
    result: dict | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=256))
    log_version: int = 0
    step: str = ""                 # latest progress event: what, and how far
    slurm_id: str = ""             # scheduler job behind this job, once known
    slurm_state: str = ""          # queued (reason) | running on NODE
    done: int | None = None
    total: int | None = None
    started: float | None = None
    finished: float | None = None
    cancel_requested: bool = False
    process: asyncio.subprocess.Process | None = None
    task: asyncio.Task | None = None
    io: asyncio.Future | None = None
    stop_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


async def stop_process(process: asyncio.subprocess.Process | None, io: asyncio.Future | None,
                       lock: asyncio.Lock) -> None:
    """Signal the owned group (including srun), drain pipes, then escalate."""
    async with lock:
        if process is None or (process.returncode is not None and (io is None or io.done())):
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

        async def stopped():
            await process.wait()
            if io is not None:
                await asyncio.shield(io)

        try:
            await asyncio.wait_for(stopped(), timeout=5)
        except TimeoutError:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await process.wait()
            if io is not None:
                await asyncio.shield(io)


def command_result(code: int, stdout: bytes, stderr: str) -> dict:
    if code:
        message = stderr or stdout.decode(errors="replace")
        decoder = json.JSONDecoder()
        for index, character in enumerate(message):
            if character != "{":
                continue
            try:
                error, end = decoder.raw_decode(message, index)
            except json.JSONDecodeError:
                continue
            if (not message[end:].strip() and isinstance(error, dict) and error.get("ok") is False
                    and isinstance(error.get("error"), dict)):
                message = str(error["error"].get("message", message))
                break
        raise ValueError(f"CLI exited {code}: {message}")
    payload = json.loads(stdout)
    if not isinstance(payload, dict) or payload.get("ok") is not True or not isinstance(payload.get("result"), dict):
        raise ValueError("CLI did not return a successful result")
    return payload["result"]


class Batch:
    """Explicit launch; adding work never starts it until Start queue is pressed."""

    def __init__(self, *, concurrency: int = 2, changed: Callable[[Job], None] | None = None,
                 prepare: Callable[[Job], Awaitable[None]] | None = None,
                 validate: Callable[[Job, dict], Awaitable[None]] | None = None):
        self.jobs: list[Job] = []
        self.concurrency = self._limit(concurrency)
        self.changed = changed or (lambda job: None)
        self.prepare = prepare
        self.validate = validate
        self._ready: set[int] = set()
        self._closing = False

    @staticmethod
    def _limit(value: int) -> int:
        if not 1 <= value <= 32:
            raise ValueError("Concurrency must be between 1 and 32 jobs")
        return value

    def add(self, spec: JobSpec) -> Job:
        if self._closing:
            raise ValueError("Queue is closing")
        if any(job.spec.key == spec.key and job.state in {"queued", "running"} for job in self.jobs):
            raise ValueError(f"Already queued or running: {spec.label}")
        job = Job(len(self.jobs) + 1, spec)
        self.jobs.append(job)
        self.changed(job)
        return job

    def start(self, concurrency: int) -> None:
        self.concurrency = self._limit(concurrency)
        if self._closing:
            return
        self._ready.update(job.id for job in self.jobs if job.state == "queued")
        self._pump()

    def _pump(self) -> None:
        if self._closing:
            return
        available = self.concurrency - sum(job.state == "running" for job in self.jobs)
        for job in self.jobs:
            if available <= 0:
                break
            if job.state != "queued" or job.id not in self._ready:
                continue
            self._ready.remove(job.id)
            job.state = "running"
            job.task = asyncio.create_task(self._run(job))
            available -= 1
            self.changed(job)

    async def _stderr(self, job: Job) -> None:
        # Progress events are whole lines; everything else is kept as log text.
        while line := await job.process.stderr.readline():
            text = line.decode(errors="replace")
            event = events.parse(text)
            if event is None:
                job.logs.append(text)
                job.log_version += 1
                if match := _SRUN.match(text):  # srun announces the allocation's queue state
                    job.slurm_id = match[1]
                    job.slurm_state = "queued" if match[2].startswith("queued") else "running"
            elif event["event"] == "slurm":
                job.slurm_id = str(event.get("job", job.slurm_id))
                job.slurm_state = f"{event.get('state', 'running')} on {event['node']}" if event.get("node") \
                    else str(event.get("state", ""))
            elif event["event"] in {"progress", "step"}:
                job.step = str(event.get("step", job.step))
                job.done, job.total = event.get("done"), event.get("total")
            self.changed(job)

    async def _run(self, job: Job) -> None:
        readers = []
        try:
            if self.prepare is not None:
                await self.prepare(job)
            if job.cancel_requested:
                return
            job.started = time.monotonic()
            job.process = await asyncio.create_subprocess_exec(
                *job.spec.command, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                start_new_session=True, limit=1024 * 1024,
                env={**os.environ, "BINDOCRACY_EVENTS": "1"})
            readers = [asyncio.create_task(job.process.stdout.read()),
                       asyncio.create_task(self._stderr(job))]
            job.io = asyncio.gather(*readers)
            if job.cancel_requested:
                await stop_process(job.process, job.io, job.stop_lock)
            stdout, _ = await asyncio.shield(job.io)
            code = await job.process.wait()
            if job.cancel_requested:
                return
            result = command_result(code, stdout, "".join(job.logs))
            if self.validate is not None:
                await self.validate(job, result)
            if not job.cancel_requested:
                job.result = result
                job.state = "succeeded"
        except asyncio.CancelledError:
            job.cancel_requested = True
        except (OSError, ValueError) as error:
            job.error = str(error)
            job.state = "failed"
        finally:
            await stop_process(job.process, job.io, job.stop_lock)
            for reader in readers:
                if not reader.done():
                    reader.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            if job.cancel_requested:
                job.state = "cancelled"
                job.result = None
                job.error = "Cancelled; completed assets or registrations may remain. No success reported."
            job.finished = time.monotonic()
            self.changed(job)
            self._pump()

    async def cancel(self, job: Job) -> None:
        if job.state not in {"queued", "running"}:
            return
        job.cancel_requested = True
        self._ready.discard(job.id)
        if job.state == "queued":
            job.state = "cancelled"
            job.error = "Cancelled before launch; no process started."
            self.changed(job)
        else:
            await stop_process(job.process, job.io, job.stop_lock)
            if job.task is not None:
                await asyncio.shield(job.task)

    async def cancel_all(self) -> None:
        # Mark every job before awaiting anything: a finishing job must not launch
        # another queued command during cancellation.
        self._ready.clear()
        await asyncio.gather(*(self.cancel(job) for job in self.jobs))

    async def close(self) -> None:
        self._closing = True
        await self.cancel_all()

    async def wait(self) -> None:
        while tasks := [job.task for job in self.jobs if job.task and not job.task.done()]:
            await asyncio.gather(*tasks)
