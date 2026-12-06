"""Small shared filesystem/provenance helpers; no model or database imports."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

WORKSPACE = Path('/n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design')
ROOT = Path('/n/netscratch/kempner_bsabatini_lab/Lab/tbush/dio3-esmfold2-full-20261115')
GENERATION = ROOT.parent / 'dio3-generators-20261105'
PREVIOUS = ROOT.parent / 'chai1-confhard2-20261103/scoring/esmfold2'
DURABLE = WORKSPACE / 'dio3-esmfold2-full-20261115-archive'
SOURCE = WORKSPACE / 'dio3-generators-20261105-archive/database-5faf73da8e217334608db116276701dc5e6334d145eb9e897ee0717be1010639.duckdb'
TOKENS = 'ARNDCQEGHILKMFPSTWYV'


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def allocated():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('This operation requires a Slurm allocation; no login-node scans')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_lines(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)
