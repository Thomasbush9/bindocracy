#!/usr/bin/env python3
"""Persistent ESMFold2Full worker using frozen driver functions, not its exit code.

Run inside the previous frozen mosaic container via scoring.sbatch. Fixed worker
slots own strided small shards; flock prevents duplicate ownership and releases on
process/node death. Restart the same array to resume; valid predictions are never
folded again. Scientific failures remain explicit, not selectively resampled.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import tarfile
import time
import traceback
from pathlib import Path

from common import ROOT, allocated, atomic_json, digest, load, now, require

STOP = False


def stop(signum, frame):
    global STOP
    STOP = True


def audit_pose(path, design, target, condition, read_chains):
    import numpy as np
    chains = read_chains(path)
    binders = [c for c, v in chains.items() if v['sequence'] == design['sequence']]
    require(len(binders) == 1, 'Binder exact sequence mismatch or ambiguous chain')
    binder = binders[0]
    distance, target_chain = None, None
    if condition == 'complex':
        targets = [c for c, v in chains.items() if v['sequence'] == target['sequence']]
        require(len(chains) == 2 and len(targets) == 1 and targets[0] != binder, 'Complex exact target sequence mismatch')
        target_chain = targets[0]
        b = np.concatenate(chains[binder]['residues'])
        t = np.concatenate([chains[target_chain]['residues'][p - 1] for p in target['intended_hotspot_positions_one_based']])
        # Bound temporary memory even for long binders/hotspot patches.
        distance = math.sqrt(min(float(np.min(np.sum((b[i:i + 128, None] - t[None, :]) ** 2, axis=-1))) for i in range(0, len(b), 128)))
    else:
        require(len(chains) == 1, 'Monomer contains extra protein chains')
    return {'binder_chain': binder, 'target_chain': target_chain, 'binder_length': len(design['sequence']),
            'target_length': target['length'] if target_chain else None,
            'minimum_intended_hotspot_heavy_atom_distance_A': distance, 'structure_sha256': digest(path)}


def resume_journal(path):
    """Discard only an interrupted final write, never an interior corrupt record."""
    records = {}
    if not path.exists():
        return records
    with path.open('r+b') as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                require(not stream.read(1), 'Interior incomplete journal record')
                stream.truncate(position)
                break
            row = json.loads(line)
            key = (row['index'], row['condition'], row['replicate'])
            require(key not in records, 'Duplicate prediction in journal')
            records[key] = row
    return records


def pack(stage, archive):
    inventory = {str(p.relative_to(stage)): digest(p) for p in sorted(stage.rglob('*')) if p.is_file()}
    temporary = archive.with_suffix(archive.suffix + '.building')
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(temporary, 'w:gz', compresslevel=1) as tar:
        for member in inventory:
            tar.add(stage / member, arcname=member, recursive=False)
    # Verify the compressed stream and every member before removing owned staging.
    seen = {}
    with tarfile.open(temporary, 'r:gz') as tar:
        for member in tar:
            require(member.isfile() and member.name in inventory and member.name not in seen, 'Unexpected archive member')
            with tar.extractfile(member) as stream:
                seen[member.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    require(seen == inventory, 'Archive roundtrip hash mismatch')
    with temporary.open('rb') as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, archive)
    return digest(archive), inventory


class Engine:
    def __init__(self, root, protocol):
        import jax
        require(jax.default_backend() == 'gpu', 'Refusing CPU model execution')
        sys.path.insert(0, str(root / 'runtime'))
        import score_designs
        from structure_validation import read_chains
        self.driver = score_designs
        self.read_chains = read_chains
        self.jax = jax
        self.key = jax.random.key(protocol['seed'])
        self.model = score_designs.load_model('esmfold2')
        self.length = None
        self.attempts = 0

    def score(self, design, protocol, root, stage, existing, stream, deadline):
        import jax.numpy as jnp
        sequence = design['sequence']
        target = protocol['targets'][design['target_key']]
        all_keys = [(design['index'], condition, sample) for condition in protocol['readers'] for sample in range(3)]
        if all(key in existing for key in all_keys):
            return True
        if len(sequence) != self.length or self.attempts % protocol['clear_cache_every'] == 0:
            self.jax.clear_caches()
            self.length = len(sequence)
        self.attempts += 1
        pssm = self.jax.nn.one_hot(jnp.array([self.driver.TOKENS.index(aa) for aa in sequence]), 20)
        for condition in protocol['readers']:
            features, feature_error = None, None
            for sample in range(3):
                key = (design['index'], condition, sample)
                if key in existing:
                    continue
                if STOP or time.monotonic() >= deadline:
                    return False
                started = time.monotonic()
                row = {'index': design['index'], 'design_id': design['design_id'], 'source_run_id': design['run_id'],
                       'native_id': design['native_id'], 'generator': design['generator'], 'arm': design['arm'],
                       'source_stage': design['source_stage'], 'qualification': design['qualification'],
                       'recovery_canary': design['recovery_canary'], 'condition': condition, 'replicate': sample,
                       'metrics': {}, 'structure': None, 'failed': None, 'verified_at': now()}
                phase = 'execution'
                try:
                    if features is None and feature_error is None:
                        try:
                            features, _ = self.driver.build_features(self.model, name='esmfold2', seq=sequence,
                                target=target['sequence'], msa_path=root / 'inputs/target.a3m' if condition == 'complex' else None, condition=condition)
                        except Exception as exc:  # noqa: BLE001 - record backend errors for all affected replicates
                            feature_error = exc
                    if feature_error:
                        raise feature_error
                    output = self.driver.fold('esmfold2', self.model, pssm, features, sample=sample, key=self.key,
                                              recycling=protocol['recycling'], sampling=protocol['sampling_steps'])
                    # Save all poses even if downstream metric/sequence validation fails.
                    canonical = f'structures/{condition}/design-{design["index"]:06d}_s{sample}.pdb'
                    row['structure'] = self.driver.save_structure(output, stage / canonical, stage)
                    require(row['structure'] == canonical, 'Missing or noncanonical saved structure')
                    values = self.driver.metrics(pssm, output, condition=condition, binder_length=len(sequence), key=self.key)
                    require(isinstance(values, dict) and values, 'Missing metrics')
                    row['metrics'] = {k: None if v is None or not math.isfinite(v) else float(v) for k, v in values.items()}
                    phase = 'validation'
                    row.update(audit_pose(stage / canonical, design, target, condition, self.read_chains))
                    del output
                except Exception as exc:
                    if phase != 'validation' or isinstance(exc, OSError):
                        raise RuntimeError(f'Retryable prediction execution failure for {key}: {exc}') from exc
                    row['failed'] = f'{type(exc).__name__}: {exc}'
                    traceback.print_exc()
                row['seconds'] = round(time.monotonic() - started, 3)
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                existing[key] = row
        return True


def process_shard(root, item, protocol, engine, deadline, smoke=False, smoke_designs=7):
    manifest_path = root / item['manifest']
    require(digest(manifest_path) == item['manifest_sha256'], 'Frozen shard manifest changed')
    manifest = load(manifest_path)
    protocol_hash = digest(root / 'protocol.json')
    require(manifest['protocol_sha256'] == protocol_hash, 'Shard protocol hash mismatch')
    rows = manifest['rows'][:smoke_designs] if smoke else manifest['rows']
    shard_id = item['shard_id']
    result = root / ('smoke-results' if smoke else 'results') / shard_id
    result.mkdir(parents=True, exist_ok=True)
    receipt_path = result / 'receipt.json'
    if receipt_path.exists():
        receipt = load(receipt_path)
        require(receipt['protocol_sha256'] == protocol_hash and receipt['manifest_sha256'] == item['manifest_sha256'], 'Completed shard provenance changed')
        require(receipt['design_count'] == len(rows), 'Completed smoke size changed; use separate root for different smoke')
        require(digest(root / receipt['archive']) == receipt['archive_sha256'], 'Completed archive changed')
        return engine, receipt['verified'], True
    stage = root / 'staging' / ('smoke' if smoke else shard_id)
    stage.mkdir(parents=True, exist_ok=True)
    marker = stage / 'owner.json'
    owner = {'root': str(root), 'shard_id': shard_id, 'manifest_sha256': item['manifest_sha256'], 'protocol_sha256': protocol_hash}
    if marker.exists():
        require(load(marker) == owner, 'Staging owner mismatch')
    else:
        require(not any(stage.iterdir()), 'Unowned staging files')
        atomic_json(marker, owner)
    journal = stage / 'predictions.jsonl'
    existing = resume_journal(journal)
    designs = {d['index']: d for d in rows}
    expected = {(d['index'], c, s) for d in rows for c in protocol['readers'] for s in range(3)}
    require(set(existing) <= expected, 'Unexpected prediction journal identity')
    # Restart trusts neither an unvalidated PDB nor just a status file.
    for row in existing.values():
        require(row['design_id'] == designs[row['index']]['design_id'], 'Journal source ID mismatch')
        if not row['failed']:
            require(digest(stage / row['structure']) == row['structure_sha256'], 'Resumed validated structure changed')
    execution_errors = []
    with journal.open('a') as stream:
        for design in rows:
            if STOP or time.monotonic() >= deadline:
                return engine, False, False
            if design['invalid_reason']:
                for condition in protocol['readers']:
                    for sample in range(3):
                        key = (design['index'], condition, sample)
                        if key not in existing:
                            row = {'index': design['index'], 'design_id': design['design_id'], 'condition': condition,
                                   'replicate': sample, 'metrics': {}, 'structure': None, 'failed': design['invalid_reason'],
                                   'seconds': 0, 'verified_at': now()}
                            stream.write(json.dumps(row) + '\n')
                            stream.flush()
                            os.fsync(stream.fileno())
                            existing[key] = row
                continue
            needed = any((design['index'], c, s) not in existing for c in protocol['readers'] for s in range(3))
            if needed and engine is None:
                engine = Engine(root, protocol)
            if needed:
                try:
                    if not engine.score(design, protocol, root, stage, existing, stream, deadline):
                        return engine, False, False
                except RuntimeError as exc:
                    # A difficult design must not strand the rest of this shard.
                    execution_errors.append({'design_id': design['design_id'], 'error': str(exc)})
                    traceback.print_exc()
    if execution_errors:
        atomic_json(result / 'execution-errors.json', {'observed_at': now(), 'retryable': True, 'errors': execution_errors})
        raise RuntimeError(f'{len(execution_errors)} designs have unfinished retryable predictions')
    require(set(existing) == expected, 'Incomplete prediction ledger cannot be finalized')
    good = [r for r in existing.values() if not r['failed']]
    failed = [r for r in existing.values() if r['failed']]
    complete_designs = sum(all(not existing[(d['index'], c, s)]['failed'] for c in protocol['readers'] for s in range(3)) for d in rows)
    archive = root / 'archives' / ('smoke' if smoke else item['generator']) / ('smoke' if smoke else item['arm']) / f'{shard_id}.tar.gz'
    # Full metadata inside archive, plus small durable journal/receipt outside for incremental ingestion.
    atomic_json(stage / 'manifest.json', {**manifest, 'rows': rows})
    archive_hash, inventory = pack(stage, archive)
    shutil.copyfile(journal, result / 'predictions.jsonl')
    receipt = {'schema_version': 1, 'shard_id': shard_id, 'verified': not failed, 'terminal': True,
               'protocol_sha256': protocol_hash, 'manifest': item['manifest'], 'manifest_sha256': item['manifest_sha256'],
               'design_count': len(rows), 'verified_designs': complete_designs, 'expected_predictions': len(expected),
               'verified_predictions': len(good), 'failed_predictions': len(failed), 'missing_predictions': 0,
               'scientific_nulls': sum(v is None for r in good for v in r['metrics'].values()),
               'archive': str(archive.relative_to(root)), 'archive_sha256': archive_hash, 'archive_size': archive.stat().st_size,
               'archive_members': inventory, 'predictions_sha256': digest(result / 'predictions.jsonl'),
               'finished_at': now(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    atomic_json(receipt_path, receipt)
    # Only this shard's owned stage, after verified roundtrip and published receipt.
    require(load(marker) == owner and stage.parent == root / 'staging', 'Unsafe staging cleanup')
    try:
        shutil.rmtree(stage)
    except OSError as exc:
        # Scoring is already committed. Keep maintenance failure explicit without
        # turning validated predictions into a retryable scoring failure.
        atomic_json(result / 'cleanup.json', {
            'observed_at': now(), 'state': 'pending', 'scoring_complete': True,
            'stage': str(stage.relative_to(root)), 'errno': exc.errno,
            'error': f'{type(exc).__name__}: {exc}',
            'receipt_sha256': digest(receipt_path),
        })
        print(f'Shard {shard_id}: scoring committed; staging cleanup pending', file=sys.stderr)
        traceback.print_exc()
    return engine, not failed, True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--worker-index', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    p.add_argument('--workers', type=int, default=100)
    p.add_argument('--hours', type=float, default=71)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--smoke-designs', type=int, default=7)
    p.add_argument('--one-shard', action='store_true', help='Array task index selects one frozen shard')
    a = p.parse_args()
    allocated()
    root = a.root.resolve()
    prepared = load(root / 'prepared.json')
    protocol = load(root / 'protocol.json')
    require(digest(root / 'protocol.json') == prepared['protocol_sha256'], 'Frozen protocol changed')
    require(digest(root / 'inputs/target.fasta') == protocol['target_fasta_sha256'], 'Frozen target changed')
    require(digest(root / 'inputs/target.a3m') == protocol['target_msa_sha256'], 'Frozen MSA changed')
    for name, sha in protocol['runtime_files'].items():
        require(digest(root / 'runtime' / name) == sha, 'Frozen driver changed')
    require(a.hours > 0 and a.smoke_designs > 0, 'Positive runtime/smoke count required')
    if a.smoke:
        require(a.worker_index == 0, 'Smoke uses one GPU only')
        require(a.smoke_designs <= prepared['smoke_designs'], 'Insufficient diverse smoke designs')
        items = [{'shard_id': 'smoke', 'manifest': 'smoke.json', 'manifest_sha256': prepared['smoke_sha256']}]
    else:
        require(a.workers == prepared['workers'], 'Worker concurrency contract changed')
        require(digest(root / 'shards.json') == prepared['shards_sha256'], 'Frozen shard index changed')
        shards = load(root / 'shards.json')
        if a.one_shard:
            require(0 <= a.worker_index < len(shards), 'Shard array index out of range')
            items = [shards[a.worker_index]]
        else:
            require(0 <= a.worker_index < a.workers, 'Worker slot out of range')
            items = shards[a.worker_index::a.workers]
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGUSR1, stop)
    deadline = time.monotonic() + a.hours * 3600
    engine, failures, completed = None, [], []
    for item in items:
        if STOP or time.monotonic() >= deadline:
            break
        try:
            with (root / 'locks' / (item['shard_id'] + '.lock')).open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    failures.append({'shard_id': item['shard_id'], 'error': 'Another live worker owns shard'})
                    continue
                engine, verified, terminal = process_shard(root, item, protocol, engine, deadline, a.smoke, a.smoke_designs)
                if terminal:
                    completed.append(item['shard_id'])
                    if not verified:
                        failures.append({'shard_id': item['shard_id'], 'error': 'Explicit failed prediction records'})
                else:
                    break
        except Exception as exc:  # noqa: BLE001 - persist shard failures for recovery
            failures.append({'shard_id': item['shard_id'], 'error': f'{type(exc).__name__}: {exc}'})
            atomic_json(root / 'results' / item['shard_id'] / 'error.json',
                        {'observed_at': now(), 'retryable': True, 'error': failures[-1]['error']})
            traceback.print_exc()
        atomic_json(root / 'logs' / f'worker-{"smoke" if a.smoke else a.worker_index}.json',
                    {'observed_at': now(), 'completed_shards': completed, 'failures': failures, 'assigned_shards': len(items)})
    status = {'observed_at': now(), 'completed_shards': completed, 'failures': failures, 'assigned_shards': len(items),
              'complete': len(completed) == len(items), 'verified': len(completed) == len(items) and not failures}
    atomic_json(root / 'logs' / f'worker-{"smoke" if a.smoke else a.worker_index}.json', status)
    print(json.dumps(status), flush=True)
    return 0 if status['verified'] else 1 if failures else 75


if __name__ == '__main__':
    raise SystemExit(main())
