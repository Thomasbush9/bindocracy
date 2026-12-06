"""CPU-only shard finalization: cleanup cannot invalidate committed predictions."""
import errno
import importlib.util
import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts/dio3_full_scoring'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = load_module('dio3_cleanup_test_common', SCRIPTS / 'common.py')
with patch.dict('sys.modules', {'common': common}):
    worker = load_module('dio3_cleanup_test_worker', SCRIPTS / 'worker.py')


class CommittedShardCleanup(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.protocol = {'readers': ['complex', 'monomer'], 'cohort_policy': 'fixture'}
        common.atomic_json(self.root / 'protocol.json', self.protocol)
        self.stage = self.root / 'staging/00000'
        self.stage.mkdir(parents=True)
        design = {'index': 0, 'design_id': 'cached-design', 'invalid_reason': None}
        manifest = {'shard_id': '00000', 'protocol_sha256': common.digest(self.root / 'protocol.json'), 'rows': [design]}
        (self.root / 'manifests').mkdir()
        common.atomic_json(self.root / 'manifests/00000.json', manifest)
        self.item = {'shard_id': '00000', 'manifest': 'manifests/00000.json',
                     'manifest_sha256': common.digest(self.root / 'manifests/00000.json'),
                     'generator': 'fixture', 'arm': 'site'}
        common.atomic_json(self.stage / 'owner.json', {'root': str(self.root), 'shard_id': '00000',
            'manifest_sha256': self.item['manifest_sha256'], 'protocol_sha256': manifest['protocol_sha256']})
        rows = []
        for condition in self.protocol['readers']:
            for replicate in range(3):
                relative = f'structures/{condition}/sample-{replicate}.pdb'
                path = self.stage / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('ATOM      1  CA  ALA B   1       1.000   0.000   0.000  1.00 90.00           C\nEND\n')
                rows.append({'index': 0, 'design_id': 'cached-design', 'condition': condition,
                    'replicate': replicate, 'failed': None, 'structure': relative,
                    'structure_sha256': common.digest(path), 'metrics': {'plddt': 90.0}})
        (self.stage / 'predictions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def test_cleanup_failure_preserves_committed_predictions_and_cache(self):
        with (
            patch.object(worker.shutil, 'rmtree', side_effect=OSError(errno.ENOTEMPTY, 'Directory not empty', 'monomer')),
            redirect_stderr(io.StringIO()),
        ):
            result = worker.process_shard(self.root, self.item, self.protocol, None, time.monotonic() + 60)
        self.assertEqual(result, (None, True, True))
        receipt = common.load(self.root / 'results/00000/receipt.json')
        self.assertEqual((receipt['verified_predictions'], receipt['missing_predictions'], receipt['failed_predictions']), (6, 0, 0))
        self.assertEqual(common.digest(self.root / receipt['archive']), receipt['archive_sha256'])
        cleanup = common.load(self.root / 'results/00000/cleanup.json')
        self.assertEqual((cleanup['state'], cleanup['errno'], cleanup['scoring_complete']), ('pending', errno.ENOTEMPTY, True))
        with patch.object(worker, 'Engine', side_effect=AssertionError('Committed predictions must not load a model')):
            self.assertEqual(worker.process_shard(self.root, self.item, self.protocol, None, time.monotonic() + 60), (None, True, True))

    def test_corrupt_prediction_still_blocks_publication(self):
        (self.stage / 'structures/complex/sample-0.pdb').write_text('corrupted')
        with self.assertRaises(ValueError):
            worker.process_shard(self.root, self.item, self.protocol, None, time.monotonic() + 60)
        self.assertFalse((self.root / 'results/00000/receipt.json').exists())
        self.assertTrue(self.stage.exists())

    def test_committed_import_is_visible_before_later_shard_interrupts(self):
        import sys

        import duckdb

        from bindocracy.store import create_database
        from bindocracy.store.records import ConfigRecord, DesignRecord, RunRecord
        with patch.object(sys, 'path', list(sys.path)), patch.dict('sys.modules', {'common': common}):
            collector = load_module('dio3_cleanup_test_collector', SCRIPTS / 'collect.py')
        self.item.update(design_count=1, source_stage='generation')
        worker.process_shard(self.root, self.item, self.protocol, None, time.monotonic() + 60)
        durable = self.root / 'durable'
        durable.mkdir()
        (self.root / 'scratch').mkdir()
        database = create_database(durable / 'campaign.duckdb')
        config = ConfigRecord(general_name='fixture', general_schema_version=1, general_config_json={},
                              model_name='fixture', tool='fixture', model_schema_version=1, model_config_json={})
        run = RunRecord(name='fixture', tool='fixture', kind='generate', model_config_id=config.model_config_id)
        with duckdb.connect(str(database)) as con:
            collector.insert_record(con, 'configs', config)
            collector.insert_record(con, 'runs', run)
            collector.insert_record(con, 'designs', DesignRecord(design_id='cached-design', run_id=run.run_id,
                                    native_id='fixture', candidate_type='sequence', sequence='A'))
        common.atomic_json(durable / 'backup-ready.json', {'ready': True, 'database': str(database)})
        # The second shard is interrupted before its receipt can be read.
        second = {**self.item, 'shard_id': '00001'}
        common.atomic_json(self.root / 'results/00001/receipt.json', {})
        common.atomic_json(self.root / 'shards.json', [self.item, second])
        common.atomic_json(self.root / 'prepared.json', {
            'protocol_sha256': common.digest(self.root / 'protocol.json'),
            'shards_sha256': common.digest(self.root / 'shards.json'),
            'source_database': 'fixture', 'raw_count': 2, 'expected_predictions': 12,
            'invalid_sequence_count': 0})
        real_ingest = collector.ingest
        def interrupt_later(con, root, item, *args):
            if item['shard_id'] == '00001':
                raise KeyboardInterrupt
            return real_ingest(con, root, item, *args)
        with (
            patch.object(collector, 'ingest', side_effect=interrupt_later),
            patch.object(sys, 'argv', ['collect', '--root', str(self.root), '--durable', str(durable)]),
            patch.dict('os.environ', {'SLURM_JOB_ID': 'fixture', 'SLURM_MEM_PER_NODE': '2048'}),
            self.assertRaises(KeyboardInterrupt),
        ):
            collector.main()
        with duckdb.connect(str(database), read_only=True) as con:
            self.assertEqual(con.execute('SELECT count(*) FROM esmfold2_predictions').fetchone(), (6,))
            self.assertEqual(con.execute(
                "SELECT value FROM metrics WHERE design_id='cached-design' AND name='esmfold2.complex.mean.plddt'"
            ).fetchone(), (90.0,))
        progress = common.load(self.root / 'progress.json')
        self.assertEqual((progress['valid'], progress['imported_shards'], progress['missing_shards']), (1, 1, ['00001']))
        self.assertFalse(progress['complete'])


if __name__ == '__main__':
    unittest.main()
