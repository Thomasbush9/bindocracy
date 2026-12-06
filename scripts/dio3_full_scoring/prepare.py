#!/usr/bin/env python3
"""Freeze the complete raw DIO3 census in an allocation; never submit jobs.

Original qualification is excluded; recovery canaries belonging to the final
production census remain included and explicitly labelled. No score/quality gate.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from common import (
    GENERATION,
    PREVIOUS,
    ROOT,
    SOURCE,
    TOKENS,
    allocated,
    atomic_json,
    digest,
    load,
    now,
    require,
)


def prepare(a):
    allocated()
    import duckdb
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / 'prepared.json').exists():
            raise ValueError('Already frozen: reuse prepared.json; do not overwrite a live cohort')
        campaign = load(a.generation / 'campaign.json')
        census_path = a.generation / 'control/generation-final-census.json'
        census = load(census_path)
        expected = {(u['stage_id'], u['arm'], u['generator']): u['retained_raw_candidates'] for u in census['units']}
        require(len(expected) == len(census['units']) == 126, 'Expected all126 census strata')
        require(sum(expected.values()) == 751080, 'Final raw census must be751080')
        target_path = a.generation / 'assets/target/target.fasta'
        target = ''.join(x.strip() for x in target_path.read_text().splitlines() if not x.startswith('>'))
        require(len(target) == 201 and hashlib.sha256(target.encode()).hexdigest() == campaign['target_sequence_sha256'], 'Authoritative target sequence mismatch')
        msa_path = a.generation / 'assets/target/target.a3m'
        msa_lines = [x.strip() for x in msa_path.read_text().splitlines() if x.strip() and not x.startswith('#')]
        require(msa_lines[0].startswith('>'), 'Invalid A3M')
        query = []
        for line in msa_lines[1:]:
            if line.startswith('>'):
                break
            query.append(line)
        query = ''.join(c for c in ''.join(query) if not c.islower() and c not in '-.')
        require(query == target, 'Target MSA query differs from full201 target')
        targets = {}
        for stage in campaign['stages']:
            if stage.get('qualification'):
                continue
            for arm in stage['arms']:
                key = stage['id'] + '--' + arm['id']
                hotspots = arm['hotspots']
                require(hotspots and all(isinstance(p, int) and 1 <= p <= len(target) for p in hotspots), 'Invalid hotspot positions')
                targets[key] = {'sequence': target, 'length': len(target), 'intended_hotspot_positions_one_based': hotspots}
        for folder in ('inputs', 'runtime', 'manifests', 'results', 'staging', 'locks', 'logs', 'scratch'):
            (root / folder).mkdir(exist_ok=True)
        for source, destination in ((target_path, root / 'inputs/target.fasta'), (msa_path, root / 'inputs/target.a3m')):
            shutil.copyfile(source, destination)
        runtime_files = {}
        for name in ('score_designs.py', 'structure_validation.py', 'mosaic-exec.sh'):
            source = a.previous / 'runtime' / name
            shutil.copyfile(source, root / 'runtime' / name)
            runtime_files[name] = digest(root / 'runtime' / name)
        previous_provenance = load(a.previous / 'provenance.json')
        runtime_complete = a.previous / 'runtime_complete'
        # The frozen package tree is reused, not copied per worker or silently upgraded.
        for entry in previous_provenance['files']:
            if entry['path'].startswith('runtime_complete/'):
                require(digest(a.previous / entry['path']) == entry['sha256'], 'Previous frozen runtime changed: ' + entry['path'])
        protocol = {'schema_version': 1, 'model': 'esmfold2', 'model_class': 'ESMFold2Full', 'checkpoint': 'biohub/ESMFold2',
                    'seed': 42, 'recycling': 3, 'resolved_recycling_steps': 2, 'sampling_steps': 25, 'num_samples': 3,
                    'readers': ['complex', 'monomer'], 'target_msa': True, 'binder_msa': False, 'cysteines_allowed': True,
                    'maximum_concurrent_gpus': a.workers, 'clear_cache_every': 25, 'targets': targets,
                    'target_fasta_sha256': digest(root / 'inputs/target.fasta'), 'target_msa_sha256': digest(root / 'inputs/target.a3m'),
                    'runtime_files': runtime_files, 'runtime_complete': str(runtime_complete), 'previous': str(a.previous),
                    'previous_provenance_sha256': digest(a.previous / 'provenance.json'),
                    'scientific_null_policy': 'Retain nulls; no imputation or quality filtering',
                    'cohort_policy': 'All final126 raw census strata; original qualification excluded; recovery canaries retained with labels',
                    'distance_convention': 'Minimum binder heavy atom to intended hotspot heavy atom; target sequence1based',
                    'sampler': load(a.previous / 'protocol.json')['sampler']}
        atomic_json(root / 'protocol.json', protocol)
        protocol_hash = digest(root / 'protocol.json')
        con = duckdb.connect(str(a.source), read_only=True)
        con.execute('SET threads=4')
        con.execute("SET memory_limit='10GB'")
        con.execute('CREATE TEMP TABLE selected_strata(source_stage VARCHAR, arm VARCHAR, generator VARCHAR)')
        con.executemany('INSERT INTO selected_strata VALUES (?,?,?)', list(expected))
        observed = {tuple(row[:3]): row[3] for row in con.execute('SELECT source_stage,arm,generator,count(*) FROM generation_candidates JOIN selected_strata USING(source_stage,arm,generator) GROUP BY ALL').fetchall()}
        require(all(observed.get(k, 0) == v for k, v in expected.items()), f'Census discrepancy: {[(k,v,observed.get(k,0)) for k,v in expected.items() if observed.get(k,0)!=v]}')
        columns = ['candidate_id', 'run_id', 'native_id', 'source_stage', 'arm', 'generator', 'qualification', 'recovery_canary', 'sequence', 'input_status', 'family_id', 'target_sequence', 'hotspots']
        cursor = con.execute('SELECT ' + ','.join(columns) + ' FROM generation_candidates JOIN selected_strata USING(source_stage,arm,generator) ORDER BY generator,arm,source_stage,length(sequence),candidate_id')
        shards, chunk, group = [], [], None
        counts = Counter()
        smoke_candidates = defaultdict(dict)
        ordinal = 0
        def flush():
            if not chunk:
                return
            shard_id = f'{len(shards):05d}'
            relative = f'manifests/{shard_id}.json'
            atomic_json(root / relative, {'shard_id': shard_id, 'protocol_sha256': protocol_hash, 'rows': chunk})
            shards.append({'shard_id': shard_id, 'manifest': relative, 'manifest_sha256': digest(root / relative),
                           'generator': chunk[0]['generator'], 'arm': chunk[0]['arm'], 'source_stage': chunk[0]['source_stage'],
                           'design_count': len(chunk), 'valid_sequences': sum(r['invalid_reason'] is None for r in chunk)})
            chunk.clear()
        invalid_path = root / 'invalid_sequences.jsonl'
        with invalid_path.open('w') as invalid:
            while batch := cursor.fetchmany(2048):
                for values in batch:
                    row = dict(zip(columns, values))
                    row['design_id'] = row.pop('candidate_id')
                    row['index'] = ordinal
                    ordinal += 1
                    key = (row['generator'], row['arm'], row['source_stage'])
                    if key != group:
                        flush()
                        group = key
                    target_key = row['source_stage'] + '--' + row['arm']
                    require(row.pop('target_sequence') == target, 'Native target differs from full201')
                    hotspot = row.pop('hotspots')
                    if isinstance(hotspot, str):
                        hotspot = json.loads(hotspot)
                    require(hotspot['indexing'] == 'target_sequence_1based' and hotspot['residues'] == targets[target_key]['intended_hotspot_positions_one_based'], 'Native hotspot convention mismatch')
                    require(not row['qualification'] or row['recovery_canary'], 'Original qualification leaked into census')
                    row['target_key'] = target_key
                    sequence = row['sequence']
                    bad = sorted(set(sequence or '') - set(TOKENS))
                    row['invalid_reason'] = ('missing_sequence' if not sequence else 'nonstandard_residues:' + ''.join(bad) if bad else None)
                    counts['raw'] += 1
                    counts['recovery_canary'] += bool(row['recovery_canary'])
                    counts['invalid_sequences'] += row['invalid_reason'] is not None
                    if row['invalid_reason']:
                        invalid.write(json.dumps(row, allow_nan=False) + '\n')
                    else:
                        # Length extremes from every generator, later round-robin selected.
                        candidates = smoke_candidates[row['generator']]
                        if 'min' not in candidates or len(sequence) < len(candidates['min']['sequence']):
                            candidates['min'] = row
                        if 'max' not in candidates or len(sequence) >= len(candidates['max']['sequence']):
                            candidates['max'] = row
                    chunk.append(row)
                    if len(chunk) == a.shard_size:
                        flush()
            flush()
            invalid.flush()
            os.fsync(invalid.fileno())
        con.close()
        require(counts['raw'] == 751080, 'Raw export count mismatch')
        # Round-robin across generator/arm groups prevents one generator monopolizing workers.
        groups = defaultdict(list)
        for item in shards:
            groups[(item['generator'], item['arm'])].append(item)
        ordered = []
        while any(groups.values()):
            for key in sorted(groups):
                if groups[key]:
                    ordered.append(groups[key].pop(0))
        atomic_json(root / 'shards.json', ordered)
        smoke, seen = [], set()
        for extreme in ('min', 'max'):
            for generator in sorted(smoke_candidates):
                row = smoke_candidates[generator][extreme]
                if row['design_id'] not in seen:
                    seen.add(row['design_id'])
                    smoke.append(row)
        atomic_json(root / 'smoke.json', {'shard_id': 'smoke', 'protocol_sha256': protocol_hash, 'rows': smoke})
        report = {'prepared_at': now(), 'source_database': str(a.source.resolve()), 'source_size': a.source.stat().st_size,
                  'census_sha256': digest(census_path), 'protocol_sha256': protocol_hash, 'shards_sha256': digest(root / 'shards.json'),
                  'invalid_sequences_sha256': digest(invalid_path), 'smoke_sha256': digest(root / 'smoke.json'),
                  'raw_count': counts['raw'], 'valid_sequence_count': counts['raw'] - counts['invalid_sequences'],
                  'invalid_sequence_count': counts['invalid_sequences'], 'recovery_canary_count': counts['recovery_canary'],
                  'expected_predictions': 6 * counts['raw'], 'expected_valid_sequence_predictions': 6 * (counts['raw'] - counts['invalid_sequences']),
                  'shard_count': len(shards), 'workers': a.workers, 'smoke_designs': len(smoke),
                  'strata': [{'source_stage': k[0], 'arm': k[1], 'generator': k[2], 'expected': v, 'observed': observed.get(k, 0)} for k, v in expected.items()]}
        atomic_json(root / 'prepared.json', report)
        print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--generation', type=Path, default=GENERATION)
    p.add_argument('--source', type=Path, default=SOURCE, help='Immutable verified native database')
    p.add_argument('--previous', type=Path, default=PREVIOUS)
    p.add_argument('--shard-size', type=int, default=256)
    p.add_argument('--workers', type=int, default=100)
    a = p.parse_args()
    require(1 <= a.workers <= 100 and 1 <= a.shard_size <= 256, 'workers1..100, shard-size1..256')
    prepare(a)


if __name__ == '__main__':
    main()
