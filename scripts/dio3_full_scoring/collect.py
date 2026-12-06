#!/usr/bin/env python3
"""Single-writer incremental import into the ready durable native CampaignStore.

Run only in Slurm. Never opens the DB before backup-ready.json. Each archive is
verified and imported transactionally once, preserving prediction rows, every
replicate metric, strict three-replicate aggregates, source IDs and artifact URIs.
A final audit names missing designs; scheduler COMPLETED is not scientific success.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from common import (
    DURABLE,
    ROOT,
    WORKSPACE,
    allocated,
    atomic_json,
    digest,
    json_lines,
    load,
    now,
    require,
)

record_source = Path(__file__).parent / 'source'
sys.path.insert(0, str(record_source if record_source.is_dir() else WORKSPACE / 'bindocracy/src'))


def insert_record(con, table, record):
    values = record.model_dump(mode='json', exclude_none=False)
    columns = list(values)
    for key, value in values.items():
        if isinstance(value, (dict, list)):
            values[key] = json.dumps(value, allow_nan=False)
    con.execute(f'INSERT INTO {table} ({",".join(columns)}) VALUES ({",".join("?" for _ in columns)})', list(values.values()))


def bulk_insert(con, table, rows, types, root):
    if not rows:
        return
    fd, name = tempfile.mkstemp(prefix='collector-', suffix='.jsonl', dir=root / 'scratch')
    try:
        with os.fdopen(fd, 'w') as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
        schema = '{' + ','.join(f"'{key}':'{value}'" for key, value in types.items()) + '}'
        columns = ','.join(types)
        con.execute(f'INSERT INTO {table} ({columns}) SELECT {columns} FROM read_json(?, columns={schema}, format=\'newline_delimited\')', [name])
    finally:
        os.unlink(name)


def metric_direction(name):
    if name.endswith(('_A', '_rg')) or 'pae' in name:
        return 'min'
    if any(x in name for x in ('plddt', 'ptm', 'ipsae', 'rank_composite')):
        return 'max'
    return 'none'


def ingest(con, root, item, protocol_hash, config_id):
    from bindocracy.store.records import RunRecord, stable_id
    result = root / 'results' / item['shard_id']
    receipt_path = result / 'receipt.json'
    receipt_hash = digest(receipt_path)
    existing = con.execute('SELECT receipt_sha256 FROM esmfold2_imports WHERE shard_id=?', [item['shard_id']]).fetchone()
    if existing:
        require(existing[0] == receipt_hash, 'Previously imported shard receipt changed')
        return False
    receipt = load(receipt_path)
    require(receipt['terminal'] and receipt['protocol_sha256'] == protocol_hash, 'Nonterminal or wrong protocol receipt')
    require(receipt['manifest_sha256'] == item['manifest_sha256'] == digest(root / item['manifest']), 'Frozen design manifest mismatch')
    require(receipt['manifest'] == item['manifest'], 'Manifest identity mismatch')
    archive = root / receipt['archive']
    require(archive.resolve().is_relative_to((root / 'archives').resolve()), 'Archive escapes campaign')
    require(digest(archive) == receipt['archive_sha256'], 'Archive hash mismatch')
    require(digest(result / 'predictions.jsonl') == receipt['predictions_sha256'], 'Prediction journal changed')
    designs = {d['index']: d for d in load(root / item['manifest'])['rows']}
    rows = list(json_lines(result / 'predictions.jsonl'))
    expected = {(index, condition, sample) for index in designs for condition in ('complex', 'monomer') for sample in range(3)}
    observed = {(r['index'], r['condition'], r['replicate']) for r in rows}
    require(observed == expected and len(rows) == len(expected), 'Incomplete or duplicate prediction ledger')
    require(len(designs) == receipt['design_count'] == item['design_count'], 'Design count mismatch')
    good = [r for r in rows if not r['failed']]
    require(len(good) == receipt['verified_predictions'] and len(rows) - len(good) == receipt['failed_predictions'], 'Receipt counts disagree with prediction evidence')
    for row in rows:
        require(row['design_id'] == designs[row['index']]['design_id'], 'Stable source ID mismatch')
        if not row['failed']:
            require(receipt['archive_members'].get(row['structure']) == row['structure_sha256'], 'Structure member mapping mismatch')
            require(row['metrics'] and all(v is None or isinstance(v, (int, float)) and math.isfinite(v) for v in row['metrics'].values()), 'Invalid scientific metric')
    run_id = stable_id('dio3-esmfold2-full-shard', protocol_hash, item['shard_id'])
    run = RunRecord(run_id=run_id, name=f'{root.name}-{item["shard_id"]}', tool='esmfold2', kind='evaluate',
                    model_config_id=config_id, status='succeeded' if receipt['verified'] else 'partial',
                    n_requested=len(designs), n_attempted=len(designs), n_produced=receipt['verified_designs'],
                    count_details={k: receipt[k] for k in ('expected_predictions', 'verified_predictions', 'failed_predictions', 'scientific_nulls')},
                    workflow_metadata={'protocol_sha256': protocol_hash, 'source_stage': item['source_stage'], 'arm': item['arm'],
                                       'generator': item['generator'], 'receipt_sha256': receipt_hash},
                    output_uri=str(archive), finished_at=receipt['finished_at'])
    measured = receipt['finished_at']
    metrics, artifacts, predictions = [], [], []
    grouped = defaultdict(list)
    def metric(design_id, name, value, replicate, status, details):
        metrics.append({'metric_id': stable_id('metric', run_id, design_id, name, str(replicate)), 'run_id': run_id,
                        'design_id': design_id, 'name': name, 'value': value, 'unit': 'angstrom' if name.endswith('_A') else None,
                        'direction': metric_direction(name), 'replicate': replicate, 'status': status, 'details': details, 'measured_at': measured})
    for row in rows:
        did, condition, sample = row['design_id'], row['condition'], row['replicate']
        prefix = 'esmfold2.' + condition + '.'
        predictions.append({'shard_id': item['shard_id'], 'design_id': did, 'condition': condition, 'replicate': sample,
                            'protocol_sha256': protocol_hash, 'record': row})
        metric(did, prefix + 'prediction_valid', None if row['failed'] else 1.0, sample,
               'failed' if row['failed'] else 'ok', {'failure': row['failed'], 'archive': str(archive), 'structure': row['structure']})
        values = dict(row['metrics'])
        if condition == 'complex':
            values['minimum_intended_hotspot_heavy_atom_distance_A'] = row.get('minimum_intended_hotspot_heavy_atom_distance_A')
        grouped[(did, condition)].append((values, row['failed']))
        for name, value in values.items():
            status = 'failed' if row['failed'] else 'missing' if value is None else 'ok'
            metric(did, prefix + name, value if status == 'ok' else None, sample, status,
                   {'failure': row['failed'], 'structure': row['structure'], 'protocol_sha256': protocol_hash})
        if row['structure']:
            member_hash = receipt['archive_members'].get(row['structure'])
            require(member_hash, 'Saved structure missing from archive inventory')
            uri = str(archive) + '#' + row['structure']
            artifacts.append({'artifact_id': stable_id('artifact', run_id, uri), 'run_id': run_id, 'design_id': did,
                              'kind': 'predicted_structure', 'uri': uri, 'media_type': 'chemical/x-pdb', 'sha256': member_hash,
                              'size_bytes': None, 'metadata': {'archive': str(archive), 'archive_sha256': receipt['archive_sha256'],
                              'member': row['structure'], 'condition': condition, 'replicate': sample, 'verified': not row['failed']}, 'created_at': measured})
    for (did, condition), samples in grouped.items():
        names = set().union(*(values.keys() for values, failed in samples))
        for name in names:
            values = [v.get(name) if not failure else None for v, failure in samples]
            complete = len(values) == 3 and all(v is not None for v in values)
            for operation in ('mean', 'min', 'max'):
                value = (sum(values) / 3 if operation == 'mean' else min(values) if operation == 'min' else max(values)) if complete else None
                metric(did, f'esmfold2.{condition}.{operation}.{name}', value, 0, 'ok' if complete else 'missing',
                       {'aggregation': operation, 'required_replicates': 3, 'observed_nonnull': sum(v is not None for v in values), 'partial_aggregate': False})
    artifacts.append({'artifact_id': stable_id('artifact', run_id, str(archive)), 'run_id': run_id, 'design_id': None,
                      'kind': 'verified_structure_archive', 'uri': str(archive), 'media_type': 'application/gzip',
                      'sha256': receipt['archive_sha256'], 'size_bytes': receipt['archive_size'], 'metadata': receipt, 'created_at': measured})
    con.execute('BEGIN TRANSACTION')
    try:
        insert_record(con, 'runs', run)
        bulk_insert(con, 'esmfold2_predictions', predictions, {'shard_id': 'VARCHAR', 'design_id': 'VARCHAR', 'condition': 'VARCHAR',
                    'replicate': 'INTEGER', 'protocol_sha256': 'VARCHAR', 'record': 'JSON'}, root)
        bulk_insert(con, 'metrics', metrics, {'metric_id': 'VARCHAR', 'run_id': 'VARCHAR', 'design_id': 'VARCHAR', 'name': 'VARCHAR',
                    'value': 'DOUBLE', 'unit': 'VARCHAR', 'direction': 'VARCHAR', 'replicate': 'INTEGER', 'status': 'VARCHAR',
                    'details': 'JSON', 'measured_at': 'TIMESTAMPTZ'}, root)
        bulk_insert(con, 'artifacts', artifacts, {'artifact_id': 'VARCHAR', 'run_id': 'VARCHAR', 'design_id': 'VARCHAR', 'kind': 'VARCHAR',
                    'uri': 'VARCHAR', 'media_type': 'VARCHAR', 'sha256': 'VARCHAR', 'size_bytes': 'BIGINT', 'metadata': 'JSON',
                    'created_at': 'TIMESTAMPTZ'}, root)
        con.execute('INSERT INTO esmfold2_imports VALUES (?,?,?,?,?,?,?,?)', [item['shard_id'], receipt_hash, protocol_hash,
                    receipt['design_count'], receipt['verified_designs'], receipt['verified_predictions'], receipt['failed_predictions'], measured])
        con.execute('COMMIT')
    except BaseException:
        con.execute('ROLLBACK')
        raise
    return True


def summarize(con, root, prepared, shards, errors, final=False):
    imported = con.execute('SELECT shard_id,design_count,verified_designs,verified_predictions,failed_predictions FROM esmfold2_imports').fetchall()
    imported_ids = {r[0] for r in imported}
    missing = [item for item in shards if item['shard_id'] not in imported_ids]
    verified = sum(r[2] for r in imported)
    good_predictions = sum(r[3] for r in imported)
    failed_predictions = sum(r[4] for r in imported)
    pending_predictions = prepared['expected_predictions'] - good_predictions - failed_predictions
    result = {'observed_at': now(), 'campaign': root.name, 'stage': 'scoring', 'model': 'ESMFold2Full',
              'state': 'COMPLETE' if not missing and not failed_predictions and not errors else 'PARTIAL',
              'unit': 'raw designs with six validated predictions', 'planned': prepared['raw_count'], 'valid': verified,
              'terminal_designs': sum(r[1] for r in imported), 'explicit_failed_predictions': failed_predictions,
              'verified_predictions': good_predictions, 'expected_predictions': prepared['expected_predictions'],
              'missing_predictions': pending_predictions, 'invalid_sequences': prepared['invalid_sequence_count'],
              'imported_shards': len(imported), 'total_shards': len(shards), 'missing_shards': [i['shard_id'] for i in missing],
              'all_shards_terminal': not missing, 'complete': not missing and not failed_predictions and not errors,
              'collector_errors': errors, 'scheduler_success_is_not_validation': True}
    atomic_json(root / 'progress.json', result)
    if final:
        with (root / 'missing_designs.jsonl').open('w') as stream:
            for item in missing:
                error_path = root / 'results' / item['shard_id'] / 'error.json'
                reason = load(error_path) if error_path.exists() else {'error': 'No committed terminal shard receipt'}
                for design in load(root / item['manifest'])['rows']:
                    stream.write(json.dumps({'design_id': design['design_id'], 'index': design['index'], 'shard_id': item['shard_id'],
                                             'generator': design['generator'], 'arm': design['arm'], 'expected_predictions': 6,
                                             'status': 'missing', 'reason': reason}) + '\n')
        atomic_json(root / 'final-verification.json', result)
    return result


def open_database(database, root):
    import duckdb
    memory_mb = int(os.environ.get('SLURM_MEM_PER_NODE', '16384')) * 3 // 4
    require(memory_mb > 0, 'Collector needs a bounded positive memory allocation')
    spill = root / 'scratch' / 'duckdb-spill'
    spill.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(database, config={'threads': '4', 'memory_limit': f'{memory_mb}MB',
                                            'temp_directory': str(spill), 'checkpoint_threshold': '4GB'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--durable', type=Path, default=DURABLE)
    p.add_argument('--watch', action='store_true')
    p.add_argument('--hours', type=float, default=71)
    p.add_argument('--interval', type=float, default=120)
    p.add_argument('--final', action='store_true')
    a = p.parse_args()
    allocated()
    require(a.hours > 0 and a.interval > 0, 'Positive watch timing required')
    root = a.root.resolve()
    deadline = time.monotonic() + a.hours * 3600
    ready_path = a.durable / 'backup-ready.json'
    while not ready_path.exists():
        atomic_json(root / 'collector-status.json', {'observed_at': now(), 'state': 'BLOCKED', 'reason': 'Waiting for backup-ready.json'})
        if not a.watch or time.monotonic() >= deadline:
            return 75
        time.sleep(min(a.interval, max(0, deadline - time.monotonic())))
    ready = load(ready_path)
    require(ready['ready'] and Path(ready['database']).resolve() == (a.durable / 'campaign.duckdb').resolve(), 'Invalid ready publication')
    prepared = load(root / 'prepared.json')
    protocol = load(root / 'protocol.json')
    protocol_hash = digest(root / 'protocol.json')
    require(protocol_hash == prepared['protocol_sha256'], 'Protocol changed')
    require(digest(root / 'shards.json') == prepared['shards_sha256'], 'Shard index changed')
    shards = load(root / 'shards.json')
    from bindocracy.store.records import ConfigRecord
    with (a.durable / 'collector.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        con = open_database(ready['database'], root)
        con.execute('CREATE TABLE IF NOT EXISTS esmfold2_imports (shard_id VARCHAR PRIMARY KEY,receipt_sha256 VARCHAR,protocol_sha256 VARCHAR,design_count BIGINT,verified_designs BIGINT,verified_predictions BIGINT,failed_predictions BIGINT,imported_at TIMESTAMPTZ)')
        con.execute('CREATE TABLE IF NOT EXISTS esmfold2_predictions (shard_id VARCHAR,design_id VARCHAR REFERENCES designs(design_id),condition VARCHAR,replicate INTEGER,protocol_sha256 VARCHAR,record JSON,PRIMARY KEY(shard_id,design_id,condition,replicate))')
        config = ConfigRecord(general_name=root.name, general_schema_version=1,
                              general_config_json={'campaign': root.name, 'source_database': prepared['source_database'], 'cohort': protocol['cohort_policy']},
                              model_name='esmfold2-full', tool='esmfold2', model_schema_version=1, model_config_json=protocol,
                              rationale=protocol['cohort_policy'])
        if not con.execute('SELECT 1 FROM configs WHERE model_config_id=?', [config.model_config_id]).fetchone():
            insert_record(con, 'configs', config)
        commits_since_reopen = 0
        try:
            while True:
                errors = []
                for item in shards:
                    if not (root / 'results' / item['shard_id'] / 'receipt.json').exists():
                        continue
                    try:
                        inserted = ingest(con, root, item, protocol_hash, config.model_config_id)
                    except Exception as exc:  # noqa: BLE001 - record this shard's failure without dropping others
                        errors.append({'shard_id': item['shard_id'], 'error': f'{type(exc).__name__}: {exc}'})
                        continue
                    if inserted:
                        result = summarize(con, root, prepared, shards, errors)
                        status = {'observed_at': now(), 'state': 'RUNNING',
                                  'last_committed_shard': item['shard_id'],
                                  'imported_shards': result['imported_shards'],
                                  'valid': result['valid'], 'errors': errors}
                        atomic_json(root / 'collector-status.json', status)
                        print(json.dumps(status), flush=True)
                        commits_since_reopen += 1
                        # Keep per-shard WAL commits; amortize expensive index
                        # checkpoints while periodically releasing ART caches.
                        if commits_since_reopen >= 32:
                            con.close()
                            con = open_database(ready['database'], root)
                            commits_since_reopen = 0
                result = summarize(con, root, prepared, shards, errors, final=a.final)
                con.execute('CHECKPOINT')
                atomic_json(root / 'collector-status.json', {'observed_at': now(), 'state': 'COMPLETE' if result['all_shards_terminal'] else 'RUNNING',
                                                            'imported_shards': result['imported_shards'], 'errors': errors})
                print(json.dumps(result), flush=True)
                if result['all_shards_terminal'] or not a.watch or time.monotonic() >= deadline:
                    if result['all_shards_terminal']:
                        summarize(con, root, prepared, shards, errors, final=True)
                    break
                time.sleep(min(a.interval, max(0, deadline - time.monotonic())))
        finally:
            con.close()
    return int(bool(result['collector_errors']) or (a.final and not result['complete']))


if __name__ == '__main__':
    raise SystemExit(main())
