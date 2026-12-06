#!/usr/bin/env python3
"""Freeze every omitted qualification design and available optimized child.

Use an allocated GPU job. Never open or mutate the live primary scoring database.
The supplemental native database contains the scored designs and their parents;
parent rows provide lineage only and are not added to the scoring manifest.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import shutil
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from collect import bulk_insert, insert_record
from common import DURABLE, ROOT, SOURCE, TOKENS, allocated, atomic_json, digest, load, now, require

from bindocracy.store.records import ConfigRecord, DesignRecord, RunRecord, stable_id


def prepare(a):
    allocated()
    require(os.environ.get('SLURM_JOB_GPUS') or os.environ.get('SLURM_GPUS_ON_NODE'), 'Preparation requires a GPU allocation')
    import duckdb
    root, durable = a.root.resolve(), a.durable.resolve()
    require(root != a.primary.resolve() and durable != a.primary_durable.resolve(), 'Supplement must not mutate primary campaign')
    root.mkdir(parents=True, exist_ok=True)
    durable.mkdir(parents=True, exist_ok=True)
    with (root / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (root / 'prepared.json').exists() and not (durable / 'campaign.duckdb').exists(), 'Supplement already published')
        for folder in ('inputs', 'runtime', 'manifests', 'results', 'staging', 'locks', 'logs', 'scratch', 'control'):
            (root / folder).mkdir(exist_ok=True)
        baseline = load(a.primary / 'prepared.json')
        require(baseline['raw_count'] == 751080 and Path(baseline['source_database']).resolve() == a.source.resolve(), 'Primary source changed')
        require(digest(a.primary / 'protocol.json') == baseline['protocol_sha256'], 'Primary protocol changed')
        protocol = copy.deepcopy(load(a.primary / 'protocol.json'))
        for name in ('target.fasta', 'target.a3m'):
            shutil.copyfile(a.primary / 'inputs' / name, root / 'inputs' / name)
        require(digest(root / 'inputs/target.fasta') == protocol['target_fasta_sha256'], 'Target mismatch')
        require(digest(root / 'inputs/target.a3m') == protocol['target_msa_sha256'], 'MSA mismatch')
        for name, sha in protocol['runtime_files'].items():
            shutil.copyfile(a.primary / 'runtime' / name, root / 'runtime' / name)
            require(digest(root / 'runtime' / name) == sha, 'Scorer driver changed')
        ready = load(a.primary_durable / 'backup-ready.json')
        archive_path = a.primary_durable / 'optimization-evidence.tar.gz'
        require(ready['ready'] and digest(archive_path) == ready['optimization_archive_sha256'], 'Optimization backup changed')
        wanted = {'collection.json', 'designs.json', 'campaign.json'}
        saved = {}
        opt_inputs = root / 'inputs/optimization'
        opt_inputs.mkdir(exist_ok=True)
        with tarfile.open(archive_path, 'r|gz') as archive:
            for member in archive:
                if member.name in wanted:
                    require(member.isfile() and member.size <= 512 * 1024**2 and member.name not in saved, 'Invalid archived manifest')
                    with archive.extractfile(member) as stream:
                        data = stream.read()
                    (opt_inputs / member.name).write_bytes(data)
                    saved[member.name] = json.loads(data)
                archive.members.clear()
                if set(saved) == wanted:
                    break
        require(set(saved) == wanted, 'Missing archived optimization manifests')
        children = saved['designs.json']
        require(len(children) == saved['collection.json']['available_children'] == 20132, 'Optimized-child count changed')
        require(len({r['child_id'] for r in children}) == len(children), 'Duplicate optimized identity')
        require(all(r['design_id'] == r['child_id'] and r['sequence'] is not None for r in children), 'Unavailable optimized sequence')
        source_sha = digest(a.source)
        require(source_sha == a.source.stem.removeprefix('database-'), 'Immutable native source checksum mismatch')
        database = durable / 'campaign.duckdb'
        temporary = durable / f"campaign.preparing-{os.environ['SLURM_JOB_ID']}.duckdb"
        require(not temporary.exists(), 'Previous incomplete preparation needs inspection')
        con = duckdb.connect(str(temporary), config={'threads': '4', 'memory_limit': '12GB', 'temp_directory': str(root / 'scratch/duckdb-prepare')})
        try:
            source_literal = "'" + str(a.source).replace("'", "''") + "'"
            con.execute(f'ATTACH {source_literal} AS native (READ_ONLY)')
            destination = con.execute('SELECT current_database()').fetchone()[0].replace('"', '""')
            con.execute(f'COPY FROM DATABASE native TO "{destination}" (SCHEMA)')
            con.execute('INSERT INTO _meta SELECT * FROM native._meta')
            require(con.execute('SELECT count(*) FROM native.generation_candidates').fetchone()[0] == 754060, 'Source census changed')
            con.execute('CREATE TEMP TABLE production_strata(source_stage VARCHAR,arm VARCHAR,generator VARCHAR)')
            con.executemany('INSERT INTO production_strata VALUES (?,?,?)', [(r['source_stage'], r['arm'], r['generator']) for r in baseline['strata']])
            con.execute('CREATE TEMP TABLE production_ids AS SELECT candidate_id FROM native.generation_candidates JOIN production_strata USING(source_stage,arm,generator)')
            require(con.execute('SELECT count(*),count(DISTINCT candidate_id) FROM production_ids').fetchone() == (751080, 751080), 'Production cohort identity mismatch')
            columns = ['candidate_id', 'run_id', 'native_id', 'source_stage', 'arm', 'generator', 'qualification', 'recovery_canary', 'sequence', 'input_status', 'family_id', 'target_sequence', 'hotspots']
            qualification = [dict(zip(columns, values)) for values in con.execute('SELECT ' + ','.join(columns) + ' FROM native.generation_candidates WHERE candidate_id NOT IN (SELECT candidate_id FROM production_ids)').fetchall()]
            require(len(qualification) == 2980 and all(r['qualification'] and not r['recovery_canary'] for r in qualification), 'Unexpected nonproduction designs')
            parent_ids = sorted({r['parent_design_id'] for r in children})
            con.execute('CREATE TEMP TABLE parent_ids(design_id VARCHAR PRIMARY KEY)')
            con.executemany('INSERT INTO parent_ids VALUES (?)', [(x,) for x in parent_ids])
            parents = {values[0]: dict(zip(columns, values)) for values in con.execute('SELECT ' + ','.join(columns) + ' FROM native.generation_candidates WHERE candidate_id IN (SELECT design_id FROM parent_ids)').fetchall()}
            require(len(parents) == len(parent_ids) == 10066, 'Missing optimized-parent lineage')
            require(con.execute('SELECT count(*) FROM parent_ids JOIN production_ids ON design_id=candidate_id').fetchone()[0] == len(parent_ids), 'Optimized parents not in production cohort')
            con.execute('CREATE TEMP TABLE child_ids(design_id VARCHAR PRIMARY KEY)')
            con.executemany('INSERT INTO child_ids VALUES (?)', [(r['child_id'],) for r in children])
            require(con.execute('SELECT count(*) FROM child_ids JOIN native.designs USING(design_id)').fetchone()[0] == 0, 'Optimized identities overlap native designs')
            require(con.execute('SELECT count(*) FROM native.runs WHERE parent_run_id IS NOT NULL').fetchone()[0] == 0, 'Unexpected native run ancestry requires ordered import')
            con.execute('INSERT INTO configs SELECT * FROM native.configs')
            con.execute('INSERT INTO runs SELECT * FROM native.runs')
            con.execute('INSERT INTO run_supersessions SELECT * FROM native.run_supersessions')
            con.execute('INSERT INTO designs SELECT * FROM native.designs WHERE design_id IN (SELECT design_id FROM parent_ids) OR design_id NOT IN (SELECT candidate_id FROM production_ids)')
            configuration = ConfigRecord(general_name='dio3-confhard2-20261109', general_schema_version=1,
                general_config_json={'archive': str(archive_path), 'sha256': ready['optimization_archive_sha256']},
                model_name='mosaic-confhard-contact2', tool='mosaic', model_schema_version=1,
                model_config_json=saved['campaign.json'], rationale='Preserve available optimized children and immutable source IDs')
            insert_record(con, 'configs', configuration)
            optimization_run = stable_id('supplement-optimization-import', ready['optimization_archive_sha256'])
            insert_record(con, 'runs', RunRecord(run_id=optimization_run, name='dio3-confhard2-20261109', tool='mosaic', kind='optimize',
                model_config_id=configuration.model_config_id, status='partial', n_requested=20160, n_produced=len(children),
                count_details={'available_children': len(children), 'missing_children': 28},
                workflow_metadata={'source_archive': str(archive_path), 'collection': saved['collection.json']}))
            rows, native_children = [], []
            reference_target = next(iter(protocol['targets'].values()))['sequence']

            def target_key(row, stage, residues=None):
                require(row['target_sequence'] == reference_target, 'Source target differs from frozen full201')
                hotspot = row['hotspots'] if isinstance(row['hotspots'], dict) else json.loads(row['hotspots'])
                require(hotspot['indexing'] == 'target_sequence_1based', 'Unknown hotspot indexing')
                positions = hotspot['residues']
                if residues is not None:
                    require(positions == residues, 'Optimization and parent hotspots differ')
                require(positions and all(isinstance(p, int) and 1 <= p <= len(reference_target) for p in positions), 'Invalid hotspot')
                key = stage + '--' + row['arm']
                value = {'sequence': reference_target, 'length': len(reference_target), 'intended_hotspot_positions_one_based': positions}
                require(key not in protocol['targets'] or protocol['targets'][key] == value, 'Conflicting target definition')
                protocol['targets'][key] = value
                return key

            for native in qualification:
                row = dict(native)
                row['design_id'] = row.pop('candidate_id')
                row['target_key'] = target_key(native, row['source_stage'])
                row.update(cohort='qualification', parent_design_id=None)
                row.pop('target_sequence')
                row.pop('hotspots')
                rows.append(row)
            for child in children:
                parent = parents[child['parent_design_id']]
                arm = saved['campaign.json']['arms'][child['arm']]
                require(child['arm'] == parent['arm'] and child['generator'] == parent['generator'], 'Child family differs from parent')
                require(arm['target_length'] == 201 and arm['indexing'] == 'target_sequence_1based', 'Optimization target convention changed')
                key = target_key(parent, 'optimization_confhard2', arm['residues'])
                native_children.append(DesignRecord(design_id=child['child_id'], run_id=optimization_run,
                    parent_design_id=child['parent_design_id'], native_id=child['child_id'], candidate_type='sequence',
                    sequence=child['sequence'], seed=child['seed'], metadata={'optimization': child, 'source_archive': str(archive_path),
                    'generator': child['generator'], 'arm': child['arm'], 'parent_family_id': parent['family_id']}).model_dump(mode='json'))
                rows.append({'design_id': child['child_id'], 'run_id': optimization_run, 'native_id': child['child_id'],
                    'source_stage': 'optimization_confhard2', 'arm': child['arm'], 'generator': child['generator'],
                    'qualification': False, 'recovery_canary': False, 'sequence': child['sequence'], 'input_status': 'available_optimized_child',
                    'family_id': parent['family_id'], 'parent_design_id': child['parent_design_id'], 'parent_source_stage': parent['source_stage'],
                    'target_key': key, 'cohort': 'optimized_child', 'optimization_loss': child['loss']})
            bulk_insert(con, 'designs', native_children, {'design_id': 'VARCHAR', 'run_id': 'VARCHAR', 'parent_design_id': 'VARCHAR',
                'native_id': 'VARCHAR', 'candidate_type': 'VARCHAR', 'sequence': 'VARCHAR', 'length': 'INTEGER', 'seed': 'BIGINT',
                'status': 'VARCHAR', 'metadata': 'JSON', 'created_at': 'TIMESTAMPTZ'}, root)
            require(len(rows) == len({r['design_id'] for r in rows}) == 23112, 'Supplement not a disjoint identity set')
            require(con.execute('SELECT count(*) FROM designs').fetchone()[0] == 33178, 'Supplement lineage DB census mismatch')
            require(con.execute('SELECT count(*) FROM designs d JOIN native.designs n USING(design_id) WHERE d.sequence IS DISTINCT FROM n.sequence OR d.metadata IS DISTINCT FROM n.metadata').fetchone()[0] == 0, 'Native sequence or intrinsic metadata changed')
            con.execute('DETACH native')
            con.execute('CHECKPOINT')
        finally:
            con.close()
        protocol.update(maximum_concurrent_gpus=a.workers,
            cohort_policy='All 2980 original qualification designs and 20132 available optimized children; no quality filtering; production parent IDs are metadata only',
            primary_protocol_sha256=baseline['protocol_sha256'])
        atomic_json(root / 'protocol.json', protocol)
        protocol_hash = digest(root / 'protocol.json')
        rows.sort(key=lambda r: (r['cohort'], r['generator'], r['arm'], len(r['sequence'] or ''), r['design_id']))
        for index, row in enumerate(rows):
            row['index'] = index
            bad = sorted(set(row['sequence'] or '') - set(TOKENS))
            row['invalid_reason'] = 'missing_sequence' if not row['sequence'] else 'nonstandard_residues:' + ''.join(bad) if bad else None
        # Real production canaries: one per added cohort, never scored twice.
        canaries = [next(r for r in rows if r['cohort'] == cohort) for cohort in ('qualification', 'optimized_child')]
        canary_ids = {r['design_id'] for r in canaries}
        chunks = [[r] for r in canaries]
        groups = defaultdict(list)
        for row in rows:
            if row['design_id'] not in canary_ids:
                groups[(row['cohort'], row['generator'], row['arm'], row['source_stage'])].append(row)
        for key in sorted(groups):
            group = groups[key]
            chunks.extend(group[start:start + 256] for start in range(0, len(group), 256))
        shards = []
        for index, chunk in enumerate(chunks):
            shard_id = f'{index:05d}'
            relative = f'manifests/{shard_id}.json'
            atomic_json(root / relative, {'shard_id': shard_id, 'protocol_sha256': protocol_hash, 'rows': chunk})
            shards.append({'shard_id': shard_id, 'manifest': relative, 'manifest_sha256': digest(root / relative),
                'generator': chunk[0]['generator'], 'arm': chunk[0]['arm'], 'source_stage': chunk[0]['source_stage'],
                'design_count': len(chunk), 'valid_sequences': sum(r['invalid_reason'] is None for r in chunk)})
        atomic_json(root / 'shards.json', shards)
        atomic_json(root / 'smoke.json', {'shard_id': 'smoke', 'protocol_sha256': protocol_hash, 'rows': canaries})
        with (root / 'invalid_sequences.jsonl').open('w') as stream:
            for row in rows:
                if row['invalid_reason']:
                    stream.write(json.dumps(row) + '\n')
        counts = Counter(r['cohort'] for r in rows)
        strata = Counter((r['source_stage'], r['arm'], r['generator']) for r in rows)
        report = {'prepared_at': now(), 'source_database': str(a.source), 'source_sha256': source_sha,
            'source_optimization_archive': str(archive_path), 'optimization_archive_sha256': ready['optimization_archive_sha256'],
            'primary_root': str(a.primary), 'primary_design_count': 751080, 'combined_design_count': 774192,
            'raw_count': len(rows), 'cohort_counts': dict(counts), 'metadata_only_parents': len(parent_ids),
            'valid_sequence_count': sum(r['invalid_reason'] is None for r in rows),
            'invalid_sequence_count': sum(r['invalid_reason'] is not None for r in rows), 'recovery_canary_count': 0,
            'expected_predictions': len(rows) * 6, 'workers': a.workers, 'shard_count': len(shards), 'smoke_designs': len(canaries),
            'protocol_sha256': protocol_hash, 'shards_sha256': digest(root / 'shards.json'), 'smoke_sha256': digest(root / 'smoke.json'),
            'disjoint_from_primary_verified': True, 'complete_source_coverage_verified': True,
            'strata': [{'source_stage': k[0], 'arm': k[1], 'generator': k[2], 'expected': n, 'observed': n} for k, n in sorted(strata.items())]}
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, database)
        atomic_json(durable / 'backup-ready.json', {'ready': True, 'database': str(database), 'published_at': now(),
            'database_sha256_at_publication': digest(database), 'source_database': str(a.source), 'source_sha256': source_sha,
            'optimization_archive_sha256': ready['optimization_archive_sha256'], 'cohort_counts': dict(counts),
            'metadata_only_parents': len(parent_ids), 'primary_database_untouched': True})
        atomic_json(root / 'prepared.json', report)
        atomic_json(durable / 'cohort-prepared.json', report)
        print(json.dumps({k: v for k, v in report.items() if k != 'strata'}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--durable', type=Path, required=True)
    p.add_argument('--primary', type=Path, default=ROOT)
    p.add_argument('--primary-durable', type=Path, default=DURABLE)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--workers', type=int, default=96)
    a = p.parse_args()
    require(1 <= a.workers <= 96, 'Supplement worker slots must fit priority GPU QoS')
    prepare(a)


if __name__ == '__main__':
    main()
