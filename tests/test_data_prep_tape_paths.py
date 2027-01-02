"""真机全链路脚本的路径判断与「建完删中间 tape」逻辑。

这两处都会决定一份几 GB 的目录留不留，写错就是把好数据删了或者把成功的跑判成失败。
"""
import hashlib
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

from beatfcn.data_prep import tape
from beatfcn.data_prep.prepare import rooted
from scripts.data_prep_e2e import find_tape


class RootedPathTests(unittest.TestCase):
    def test_absolute_manifest_is_not_glued_under_root(self):
        self.assertEqual(rooted('/abs/manifest.jsonl'), Path('/abs/manifest.jsonl'))

    def test_relative_manifest_hangs_off_the_corpus_root(self):
        from beatfcn.data_prep import prepare
        original = prepare.ROOT
        try:
            prepare.set_root('/data')
            self.assertEqual(rooted('manifest/charts.jsonl'), Path('/data/manifest/charts.jsonl'))
        finally:
            prepare.set_root(original)


class AdmissionTests(unittest.TestCase):
    def test_matches_training_manifest_admission(self):
        from beatfcn.data_prep.tape import manifest_row_admitted
        base = dict(status='parsed', kept=True, source='phira')
        self.assertTrue(manifest_row_admitted(base))
        self.assertFalse(manifest_row_admitted(dict(base, kept=False)))
        self.assertTrue(manifest_row_admitted(dict(base, kept=False,
            quarantine_reasons=['duplicate_object'])))
        self.assertFalse(manifest_row_admitted(dict(base, kept=False,
            quarantine_reasons=['corrupt'])))
        self.assertTrue(manifest_row_admitted(dict(status='parsed', kept=True,
            source='osu', approved=1)))
        self.assertFalse(manifest_row_admitted(dict(status='parsed', kept=True,
            source='osu', approved=4)))
        self.assertFalse(manifest_row_admitted(dict(base, status='failed')))


class ManifestBackfillTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_arrays(self, values, *, folder=None):
        import numpy as np
        from beatfcn.train.same_onset_filter import RULE
        folder = folder or (self.out / 'targets' / 'chart-folder')
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {'native.npy': values, 'filtered.npy': values,
                  'removed.npy': np.zeros(len(values), dtype=bool)}
        for name, value in arrays.items():
            np.save(folder / name, value)
        files = {name: dict(bytes=(folder / name).stat().st_size,
                            sha256=hashlib.sha256((folder / name).read_bytes()).hexdigest())
                 for name in arrays}
        return folder, files, RULE

    def write_fixture(self, chart_id='phira:123', canonical_sha=None):
        canonical = self.out / 'canon' / 'phira' / '123.json'
        canonical.parent.mkdir(parents=True, exist_ok=True)
        doc = dict(chart_id=chart_id, source='phira', native_id='123', mode='phira',
                   title='Song', artist='Artist', audio_sha256='a' * 64, audio_sec=123.4,
                   codec='mp3', audio_ext='mp3',
                   diagnostics=dict(offset=dict(status='ok', n=1, delta_ms=0, conf=5.0,
                       edge=False, agree0=1.0, agree_delta=1.0, agree_counts=[1] * 401)))
        canonical.write_text(json.dumps(doc), encoding='utf-8')
        sha = canonical_sha or hashlib.sha256(canonical.read_bytes()).hexdigest()
        import numpy as np
        folder, files, rule = self._write_arrays(np.array([[1_000_000, 1_000_000, 0, -1]], dtype=np.int64))
        (folder / 'receipt.json').write_text(json.dumps(dict(
            chart_id=chart_id, audio_sha256='a' * 64, split='val',
            canonical_sha256=sha, mode='phira', targets_prepared=True,
            rule=rule, files=files, statistics=dict(model_shift_us=0, clock_verified=False))), encoding='utf-8')
        return canonical

    def _overwrite_filtered(self, values):
        import numpy as np
        folder = self.out / 'targets' / 'chart-folder'
        receipt_path = folder / 'receipt.json'
        receipt = json.loads(receipt_path.read_text())
        np.save(folder / 'filtered.npy', values)
        receipt['files']['filtered.npy'] = dict(
            bytes=(folder / 'filtered.npy').stat().st_size,
            sha256=hashlib.sha256((folder / 'filtered.npy').read_bytes()).hexdigest())
        receipt_path.write_text(json.dumps(receipt))

    def test_writes_admitted_manifest_rows_from_existing_targets(self):
        from scripts.ingest_phira_dataset import write_manifest_from_db
        self.write_fixture()
        result = write_manifest_from_db(self.out)
        self.assertEqual(result['rows'], 1)
        self.assertEqual(result['skipped'], [])
        manifest = self.out / 'manifest' / 'charts.jsonl'
        self.assertEqual(result['path'], str(manifest))
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row['chart_id'], row['source'], row['native_id'], row['split']),
                         ('phira:123', 'phira', '123', 'val'))
        self.assertEqual(row['audio_sha256'], 'a' * 64)
        self.assertTrue(tape.manifest_row_admitted(row))
        self.assertEqual((row['title'], row['artist'], row['audio_sec']), ('Song', 'Artist', 123.4))
        self.assertEqual(set(row), {'chart_id', 'source', 'native_id', 'status', 'kept', 'quarantine_reasons',
                                    'split', 'audio_sha256', 'canonical_sha256', 'mode', 'title', 'artist',
                                    'audio_sec', 'codec', 'audio_ext'})
        self.assertEqual((result['clock_mode'], result['rebaked']), ('original', 0))
        self.assertTrue(row['kept'])

    def test_manifest_only_ignores_acoustic_quarantine_and_protects_existing_manifest(self):
        from scripts.ingest_phira_dataset import main
        canonical = self.write_fixture()
        doc = json.loads(canonical.read_text())
        doc['diagnostics']['offset'] = dict(status='too_few_notes')
        canonical.write_text(json.dumps(doc))
        path = self.out / 'targets' / 'chart-folder' / 'receipt.json'
        receipt = json.loads(path.read_text())
        receipt['canonical_sha256'] = hashlib.sha256(canonical.read_bytes()).hexdigest()
        path.write_text(json.dumps(receipt))
        args = ['--manifest-only', '--out', str(self.out)]
        with patch('beatfcn.ingest.pipeline.apply_offset_decisions', side_effect=AssertionError), \
                patch('beatfcn.train.full_database.prepare_chart', side_effect=AssertionError):
            self.assertEqual(main(args), 0)
            manifest = self.out / 'manifest' / 'charts.jsonl'
            before = manifest.read_bytes()
            row = json.loads(before)
            self.assertTrue(row['kept'])
            self.assertEqual(row['quarantine_reasons'], [])
            self.assertNotIn('offset_decision', row)
            self.assertNotIn('offset', row)
            for stats in ({'model_shift_us': 40_000}, {}, {'model_shift_us': False}):
                path.write_text(json.dumps(dict(receipt, statistics=stats)))
                with self.assertRaisesRegex(ValueError, 'model_shift_us'):
                    main(args + ['--clock-mode', 'original'])
                self.assertEqual(manifest.read_bytes(), before)

    def test_backfill_applies_offset_decision_and_rebakes_targets(self):
        from scripts.ingest_phira_dataset import write_manifest_from_db
        import numpy as np
        canonical = self.out / 'canon' / 'phira' / '123.json'
        canonical.parent.mkdir(parents=True, exist_ok=True)
        agree = [0] * 401
        agree[200] = 80          # baseline at c=0: 0.8
        agree[240] = 100         # candidate at c+r=+40ms: 1.0, gain 0.2 >= 0.15
        doc = dict(chart_id='phira:123', source='phira', native_id='123', mode='phira',
                   source_format='rpe_json', title='Song', artist='Artist',
                   audio_sha256='a' * 64, audio_sec=123.4, codec='mp3', audio_ext='mp3',
                   events=[dict(event_id='e0', onset_us=1_000_000, end_us=1_000_000, type='tap',
                       location=dict(kind='line', line_id='0', side='above', native_x=0.0), fake=False)],
                   diagnostics=dict(offset=dict(status='ok', n=100, delta_ms=40, conf=5.0,
                       edge=False, agree0=0.8, agree_delta=1.0, agree_counts=agree)))
        canonical.write_text(json.dumps(doc), encoding='utf-8')
        sha = hashlib.sha256(canonical.read_bytes()).hexdigest()
        values = np.array([[1_000_000, 1_000_000, 0, -1]], dtype=np.int64)
        from beatfcn.train.full_database import safe_key
        folder, files, rule = self._write_arrays(
            values, folder=self.out / 'targets' / safe_key('phira:123:' + sha))
        (folder / 'receipt.json').write_text(json.dumps(dict(
            chart_id='phira:123', audio_sha256='a' * 64, split='val',
            canonical_sha256=sha, mode='phira', targets_prepared=True,
            rule=rule, files=files,
            statistics=dict(model_shift_us=0, clock_verified=False))), encoding='utf-8')
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        result = write_manifest_from_db(self.out, clock_mode='original')
        self.assertEqual((result['rows'], result['rebaked']), (1, 0))
        self.assertEqual(before, {p.name: p.read_bytes() for p in folder.iterdir()})
        self.assertNotIn('offset_decision', json.loads((self.out / 'manifest' / 'charts.jsonl').read_text()))
        result = write_manifest_from_db(self.out, clock_mode='acoustic')
        self.assertEqual((result['rows'], result['rebaked']), (1, 1))
        row = json.loads((self.out / 'manifest' / 'charts.jsonl').read_text())
        self.assertEqual(row['offset_decision']['action'], 'shift')
        self.assertEqual(row['offset_decision']['decision_version'], 2)
        self.assertNotIn('agree_counts', row['offset'])
        self.assertEqual(row['offset_decision']['shift_ms'], 40)
        receipt = json.loads((folder / 'receipt.json').read_text())
        self.assertEqual(receipt['statistics']['model_shift_us'], 40_000)
        self.assertTrue(receipt['statistics']['clock_verified'])
        target = np.load(folder / 'filtered.npy')
        self.assertEqual(int(target[0, 0]), 1_040_000)
        # A regular ZIP rerun reaches prepare_chart before manifest-only checks.
        # An existing research database must be left intact in either entry point.
        from beatfcn.train.full_database import prepare_chart
        original = dict(chart_id='phira:123', audio_sha256='a' * 64, split='val')
        shifted = {p.name: p.read_bytes() for p in folder.iterdir()}
        with self.assertRaisesRegex(ValueError, 'model_shift_us=40000, expected 0'):
            prepare_chart(original, canonical, self.out)
        with self.assertRaisesRegex(ValueError, 'model_shift_us=40000, expected 0'):
            write_manifest_from_db(self.out)
        self.assertEqual(shifted, {p.name: p.read_bytes() for p in folder.iterdir()})

    def test_rejects_target_events_beyond_audio_clock_and_quantization_collisions(self):
        from scripts.ingest_phira_dataset import write_manifest_from_db
        import numpy as np
        self.write_fixture()
        # audio_sec=123.4 -> events past 123_400_000 us must not enter manifest
        self._overwrite_filtered(np.array([[123_500_000, 123_500_000, 0, -1]], dtype=np.int64))
        result = write_manifest_from_db(self.out)
        self.assertEqual(result['rows'], 0)
        self.assertIn('outside audio clock', result['skipped'][0]['why'])
        # Two identical tap onsets quantize to the same millisecond event.
        self._overwrite_filtered(np.array([
            [1_000_000, 1_000_000, 0, -1], [1_000_001, 1_000_001, 0, -1]], dtype=np.int64))
        result = write_manifest_from_db(self.out)
        self.assertEqual(result['rows'], 0)
        self.assertIn('model_view_quarantine', result['skipped'][0]['why'])

    def test_rejects_old_rule_overfull_same_onset_and_missing_hash_receipts(self):
        from scripts.ingest_phira_dataset import write_manifest_from_db
        import numpy as np
        self.write_fixture()
        folder = self.out / 'targets' / 'chart-folder'
        receipt_path = folder / 'receipt.json'
        receipt = json.loads(receipt_path.read_text())
        # old filtering rule is rejected even if the arrays look admissible
        receipt['rule'] = {'id': 'all-events-1s-gt12-drag-only-v2'}
        receipt_path.write_text(json.dumps(receipt))
        result = write_manifest_from_db(self.out)
        self.assertEqual(result['rows'], 0)
        self.assertIn('filtering rule', result['skipped'][0]['why'])
        # current rule but incomplete hash closure is rejected
        folder, files, rule = self._write_arrays(np.array([[1_000_000, 1_000_000, 0, -1]], dtype=np.int64))
        incomplete = dict(files)
        incomplete.pop('filtered.npy')
        receipt.update(rule=rule, files=incomplete)
        receipt_path.write_text(json.dumps(receipt))
        result = write_manifest_from_db(self.out)
        self.assertEqual(result['rows'], 0)
        self.assertIn('closure', result['skipped'][0]['why'])
        # current rule + matching hashes but five objects at one exact onset is rejected
        folder, files, rule = self._write_arrays(np.array([[1_000_000, 1_000_000, 0, -1]] * 5, dtype=np.int64))
        receipt.update(rule=rule, files=files)
        receipt_path.write_text(json.dumps(receipt))
        result = write_manifest_from_db(self.out)
        self.assertEqual(result['rows'], 0)
        self.assertIn('same-onset keep4', result['skipped'][0]['why'])

    def test_skips_receipt_whose_canonical_digest_no_longer_matches(self):
        from scripts.ingest_phira_dataset import write_manifest_from_db
        self.write_fixture(canonical_sha='0' * 64)
        result = write_manifest_from_db(self.out)
        self.assertEqual(result['rows'], 0)
        self.assertEqual(result['skipped'][0]['why'], 'canonical sha mismatch')
        self.assertEqual((self.out / 'manifest' / 'charts.jsonl').read_text(), '')


class FeaturesPathTests(unittest.TestCase):
    def test_direct_feature_store_is_kept_and_parent_descends_to_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            sha = 'a' * 64
            store = parent / 'features' / sha
            store.mkdir(parents=True)
            (store / 'receipt.json').write_text('{}')
            self.assertEqual(tape.resolve_features_dir(parent), (parent / 'features').resolve())
            self.assertEqual(tape.resolve_features_dir(parent / 'features'),
                             (parent / 'features').resolve())
            empty = parent / 'empty'
            empty.mkdir()
            self.assertEqual(tape.resolve_features_dir(empty), empty)


class FindTapeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base = self.root / 'full-database-v1' / 'native-v2-tape'
        self.phrase = self.root / 'full-database-v1' / 'native-v2-tape-phrase'

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, path, payload=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload or {'complete': True, 'skipped': []}))

    def test_limit_run_names_its_file(self):
        self.write(self.base / 'tape-limit1.json')
        self.assertEqual(find_tape(self.root, 1), self.base / 'tape-limit1.json')
        self.assertIsNone(find_tape(self.root, 0))

    def test_limit_phrase_tape_wins_over_its_base_but_not_full_phrase(self):
        self.write(self.base / 'tape-limit3.json')
        self.write(self.phrase / 'tape.json')
        # A full phrase tape is not a result for a limited run.
        self.assertEqual(find_tape(self.root, 3), self.base / 'tape-limit3.json')
        limit_phrase = self.root / 'full-database-v1' / 'native-v2-tape-limit3-phrase'
        self.write(limit_phrase / 'tape.json')
        self.assertEqual(find_tape(self.root, 3), limit_phrase / 'tape.json')
        self.assertEqual(find_tape(self.root, 0), self.phrase / 'tape.json')

    def test_missing_tape_returns_none(self):
        self.assertIsNone(find_tape(self.root, 0))


class ResolveTapeTests(unittest.TestCase):
    """生产配方入口：优先训练乐段版 tape，乐段版不完整就报错，绝不悄悄退回硬切版。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base = self.root / 'full-database-v1' / 'native-v2-tape'
        self.phrase = self.root / 'full-database-v1' / 'native-v2-tape-phrase'
        from scripts.build_l322m_production import resolve_tape
        self.resolve = resolve_tape

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))

    def test_phrase_tape_wins_after_base_was_deleted(self):
        self.write(self.phrase / 'tape.json', {'complete': True, 'skipped': [], 'limit': None,
                                               'source_tape_sha256': 'a'*64, 'charts': []})
        self.assertEqual(self.resolve(self.base / 'tape.json'), self.phrase / 'tape.json')

    def test_base_tape_used_when_no_phrase_exists(self):
        self.write(self.base / 'tape.json', {'complete': True, 'skipped': []})
        self.assertEqual(self.resolve(self.base / 'tape.json'), self.base / 'tape.json')

    def test_incomplete_phrase_tape_is_an_error_not_a_fallback(self):
        self.write(self.phrase / 'tape.json', {'complete': False, 'skipped': [{'chart_id': 'x'}]})
        self.write(self.base / 'tape.json', {'complete': True, 'skipped': []})
        with self.assertRaises(SystemExit):
            self.resolve(self.base / 'tape.json')

    def test_missing_both_is_an_error(self):
        with self.assertRaises(SystemExit):
            self.resolve(self.base / 'tape.json')

    def test_limited_smoke_phrase_tape_is_rejected_for_production(self):
        self.write(self.phrase / 'tape.json',
                   {'complete': True, 'skipped': [], 'limit': 1, 'charts': []})
        with self.assertRaises(SystemExit):
            self.resolve(self.base / 'tape.json')

    def test_old_phrase_tape_without_limit_field_is_rejected(self):
        self.write(self.phrase / 'tape.json',
                   {'complete': True, 'skipped': [], 'source_tape_sha256': 'a'*64, 'charts': []})
        with self.assertRaises(SystemExit):
            self.resolve(self.base / 'tape.json')

    def test_direct_phrase_path_checks_source_hash(self):
        self.write(self.base / 'tape.json', {'complete': True, 'skipped': [], 'limit': None})
        self.write(self.phrase / 'tape.json',
                   {'complete': True, 'skipped': [], 'source_tape_sha256': 'not-current',
                    'limit': None, 'charts': []})
        with self.assertRaises(SystemExit):
            self.resolve(self.phrase / 'tape.json')

    def test_direct_phrase_path_valid_full_tape_is_accepted(self):
        self.write(self.phrase / 'tape.json',
                   {'complete': True, 'skipped': [], 'source_tape_sha256': 'a'*64,
                    'limit': None, 'charts': []})
        self.assertEqual(self.resolve(self.phrase / 'tape.json'), self.phrase / 'tape.json')

    def test_stale_phrase_tape_with_wrong_source_hash_is_rejected(self):
        self.write(self.base / 'tape.json', {'complete': True, 'skipped': [], 'limit': None})
        self.write(self.phrase / 'tape.json',
                   {'complete': True, 'skipped': [], 'source_tape_sha256': 'not-current',
                    'limit': None, 'charts': []})
        with self.assertRaises(SystemExit):
            self.resolve(self.base / 'tape.json')

    def test_phrase_chart_set_mismatch_is_rejected_even_with_matching_sha(self):
        base_payload = {'complete': True, 'skipped': [], 'limit': None,
                        'charts': [{'chart_id': 'phira:1'}]}
        self.write(self.base / 'tape.json', base_payload)
        digest = hashlib.sha256((self.base / 'tape.json').read_bytes()).hexdigest()
        self.write(self.phrase / 'tape.json',
                   {'complete': True, 'skipped': [], 'source_tape_sha256': digest,
                    'limit': None, 'charts': [{'chart_id': 'phira:2'}]})
        with self.assertRaises(SystemExit):
            self.resolve(self.base / 'tape.json')


class ProductionInvariantTests(unittest.TestCase):
    def test_scale_config_enables_grad_checkpointing_before_prep(self):
        from scripts import build_l322m_production as prod
        config = prod.production_scale_config({'config': {'d': 1024}})
        self.assertTrue(config['grad_checkpointing'])
        self.assertEqual(config['d'], 1024)

    def test_mode_ratio_validation_accepts_pure_phira_and_rejects_bad_shapes(self):
        from scripts import build_l322m_production as prod
        prod.validate_mode_ratio('1:0')
        prod.validate_mode_ratio('3:1')
        for bad in ('3', '0:0', '-1:1', 'a:b'):
            with self.assertRaises(SystemExit):
                prod.validate_mode_ratio(bad)

    def test_checkpoint_cadence_must_leave_room_for_an_intermediate_checkpoint(self):
        from scripts import build_l322m_production as prod
        prod.validate_checkpoint_cadence(480, 240)
        prod.validate_checkpoint_cadence(2400, 500)
        with self.assertRaises(SystemExit):
            prod.validate_checkpoint_cadence(480, 500)
        with self.assertRaises(SystemExit):
            prod.validate_checkpoint_cadence(480, 480)
        with self.assertRaises(SystemExit):
            prod.validate_checkpoint_cadence(480, 0)

    def test_prepare_checkpoint_cadence_defaults_inside_the_stage_and_rejects_explicit_noop(self):
        from scripts.prepare_native_counterfactual_training import resolve_checkpoint_cadence
        self.assertEqual(resolve_checkpoint_cadence(2400), 500)
        self.assertEqual(resolve_checkpoint_cadence(480), 240)
        self.assertEqual(resolve_checkpoint_cadence(2), 1)
        self.assertEqual(resolve_checkpoint_cadence(480, 120), 120)
        self.assertEqual(resolve_checkpoint_cadence(480, 0), 0)
        for bad in (480, 500):
            with self.assertRaises(ValueError):
                resolve_checkpoint_cadence(480, bad)
        with self.assertRaises(ValueError):
            resolve_checkpoint_cadence(480, -1)

    def test_stage_preflight_rejects_overwriting_parent_plan_or_products(self):
        from scripts import build_l322m_production as prod
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent_plan = root / 'stage01-plan.json'
            parent_plan.write_text('{}')
            parent = dict(id='stage01', output='/data/evolve/stage01-training.json',
                          checkpoint_dir='/data/evolve/stage01-checkpoints')
            recipe = dict(name='stage02', output='/data/evolve/stage02-training.json',
                          checkpoint_dir='/data/evolve/stage02-checkpoints')
            name, paths = prod.preflight_stage_paths(recipe, parent, parent_plan,
                root / 'stage02-plan.json', root / 'stage02-exposure.json')
            self.assertEqual(name, 'stage02')
            self.assertTrue(paths['plan_output'].is_absolute())
            bad = dict(recipe, plan_output=str(parent_plan),
                       exposure=str(root / 'stage02-exposure.json'))
            with self.assertRaises(SystemExit):
                prod.preflight_stage_paths(bad, parent, parent_plan, parent_plan,
                                           root / 'stage02-exposure.json')
            same_output = dict(recipe, output=parent['output'])
            with self.assertRaises(SystemExit):
                prod.preflight_stage_paths(same_output, parent, parent_plan,
                                           root / 'stage02-plan.json', root / 'stage02-exposure.json')
            with self.assertRaises(SystemExit):
                prod.preflight_stage_paths(dict(recipe, name='stage01'), parent, parent_plan,
                                           root / 'stage02-plan.json', root / 'stage02-exposure.json')

    def test_explicit_empty_mel_stats_does_not_inherit_base_mel(self):
        from scripts import build_l322m_production as prod
        base = {'mel_normalization': {'path': '/data/mel.json'}}
        self.assertIsNone(prod.select_mel_stats({'mel_stats': ''}, base))
        self.assertEqual(prod.select_mel_stats({}, base), '/data/mel.json')

    def test_final_plan_rejects_legacy_vocab_bf16_and_mel(self):
        from scripts import build_l322m_production as prod
        good = dict(data_contract_version=2,
                    vocabulary={'relative_blocks': True, 'tail_query': True},
                    mel_normalization='none', autocast='fp16')
        prod.validate_production_invariants(good, autocast='fp16', uses_mel=False)
        for key, value in (('vocabulary', {}),
                           ('vocabulary', {'relative_blocks': True, 'tail_query': False}),
                           ('autocast', 'bf16'),
                           ('mel_normalization', {'path': '/data/mel.json'}),
                           ('data_contract_version', 1),
                           ('reference_intensity', {'source': 'audio'})):
            broken = dict(good, **{key: value})
            with self.assertRaises(SystemExit):
                prod.validate_production_invariants(broken, autocast='fp16', uses_mel=False)


class TapeBuildRemovalTests(unittest.TestCase):
    """A successful full phrase rebuild may delete the fixed-grid tape; a limited
    smoke build must never overwrite the full phrase tape or delete the base."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.output = self.root / 'native-v2-tape'
        self.output.mkdir(parents=True)
        (self.output / 'tape.json').write_text(json.dumps(
            {'complete': True, 'charts': [{'chart_id': 'phira:1'}], 'limit': None}))
        (self.output / 'tape-limit1.json').write_text(json.dumps(
            {'complete': True, 'charts': [{'chart_id': 'phira:1'}], 'limit': 1}))
        (self.output / 'keep-me.npz').write_bytes(b'x')
        manifest = self.root / 'manifest' / 'charts.jsonl'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(dict(chart_id='phira:1', status='parsed',
            kept=True, source='phira', split='train', audio_sha256='a'*64)) + '\n')
        self.commands = []
        self.envs = []

    def tearDown(self):
        self._tmp.cleanup()

    def run_build(self, *, limit=0, phrase_complete=True, phrase_skipped=(), rebuild_code=0,
                  keep_base=False, phrase_chart_id='phira:1', data_root=None, features_root=None,
                  core_us=0):
        phrase = Path(str(self.output) + ('-phrase' if not limit else f'-limit{limit}-phrase'))

        def fake_run(cmd, **kwargs):
            self.commands.append(list(cmd))
            self.envs.append(dict(kwargs.get('env') or {}))
            if 'scripts.build_full_native_tape' in cmd:
                return SimpleNamespace(returncode=0)
            phrase.mkdir(parents=True, exist_ok=True)
            (phrase / 'tape.json').write_text(json.dumps(
                {'complete': phrase_complete, 'skipped': list(phrase_skipped),
                 'charts': [{'chart_id': phrase_chart_id}]}))
            return SimpleNamespace(returncode=rebuild_code)

        original, tape.subprocess.run = tape.subprocess.run, fake_run
        try:
            return tape.build(data_root=data_root or str(self.root),
                              targets_root=str(self.root / 'targets'),
                              features_root=features_root or str(self.root / 'features'),
                              output=str(self.output), workers=1, limit=limit,
                              repo=str(self.root), keep_base=keep_base, core_us=core_us)
        finally:
            tape.subprocess.run = original

    def test_complete_full_rebuild_removes_the_fixed_grid_tape(self):
        result = self.run_build(limit=0)
        self.assertEqual(result['returncode'], 0)
        self.assertTrue(result.get('base_removed'))
        self.assertFalse(self.output.exists())
        self.assertTrue((Path(f'{self.output}-phrase') / 'tape.json').is_file())

    def test_complete_limit_rebuild_keeps_base_and_full_phrase_untouched(self):
        full_phrase = Path(f'{self.output}-phrase')
        full_phrase.mkdir(parents=True)
        sentinel = json.dumps({'complete': True, 'limit': None, 'charts': [{'chart_id': 'phira:9'}]})
        (full_phrase / 'tape.json').write_text(sentinel)
        result = self.run_build(limit=1)
        self.assertEqual(result['returncode'], 0)
        self.assertFalse(result.get('base_removed'))
        self.assertTrue((self.output / 'keep-me.npz').is_file())
        self.assertEqual((full_phrase / 'tape.json').read_text(), sentinel)
        limit_phrase = Path(f'{self.output}-limit1-phrase')
        self.assertTrue((limit_phrase / 'tape.json').is_file())
        self.assertEqual(result['phrase_output'], str(limit_phrase))

    def test_relative_data_root_and_custom_features_dir_are_resolved_absolute(self):
        custom = self.root / 'custom-mert-cache'
        self.run_build(limit=0, data_root='.', features_root=str(custom))
        build_cmd, rebuild_cmd = self.commands
        self.assertEqual(build_cmd[build_cmd.index('--manifest') + 1],
                         str(self.root.resolve() / 'manifest' / 'charts.jsonl'))
        self.assertEqual(build_cmd[build_cmd.index('--output') + 1], str(self.output.resolve()))
        self.assertIn('--features-dir', rebuild_cmd)
        self.assertEqual(rebuild_cmd[rebuild_cmd.index('--features-dir') + 1],
                         str(custom.resolve()))
        self.assertNotIn('--features-root', rebuild_cmd)

    def test_core_us_reaches_base_build_and_phrase_rebuild(self):
        result = self.run_build(limit=0, core_us=8_000_000)
        self.assertEqual(result['returncode'], 0)
        build_cmd, rebuild_cmd = self.commands
        self.assertEqual(self.envs[0].get('BEATFCN_CORE_US'), '8000000')
        self.assertEqual(self.envs[1].get('BEATFCN_CORE_US'), '8000000')
        self.assertEqual(rebuild_cmd[rebuild_cmd.index('--core-us') + 1], '8000000')

    def test_core_us_cli_flag_is_forwarded_and_negative_rejected(self):
        from scripts import data_prep
        captured = {}
        original_build, original_write = tape.build, data_prep._write
        tape.build = lambda **kwargs: captured.update(kwargs) or {'returncode': 0}
        data_prep._write = lambda *args, **kwargs: None
        try:
            data_prep.main(['tape', '--data-root', str(self.root), '--core-us', '8000000'])
        finally:
            tape.build, data_prep._write = original_build, original_write
        self.assertEqual(captured.get('core_us'), 8_000_000)
        with self.assertRaises(ValueError):
            original_build(data_root=str(self.root), core_us=-1)

    def test_missing_manifest_fails_closed_without_spawning_builder(self):
        (self.root / 'manifest' / 'charts.jsonl').unlink()
        called = []

        def fake_run(cmd, **kwargs):
            called.append(cmd)
            return SimpleNamespace(returncode=0)

        original, tape.subprocess.run = tape.subprocess.run, fake_run
        try:
            result = tape.build(data_root=str(self.root), output=str(self.output),
                                features_root=str(self.root / 'features'), workers=1,
                                repo=str(self.root))
        finally:
            tape.subprocess.run = original
        self.assertEqual(result['returncode'], 1)
        self.assertEqual(result['failure'], 'manifest missing')
        self.assertEqual(called, [])
        self.assertTrue((self.output / 'keep-me.npz').is_file())

    def test_skipped_charts_keep_the_fixed_grid_tape(self):
        result = self.run_build(limit=0, phrase_skipped=[{'chart_id': 'phira:1', 'reason': 'boom'}])
        self.assertFalse(result.get('base_removed'))
        self.assertTrue((self.output / 'keep-me.npz').is_file())

    def test_keep_base_flag_keeps_it_even_when_complete(self):
        result = self.run_build(limit=0, keep_base=True)
        self.assertFalse(result.get('base_removed'))
        self.assertTrue((self.output / 'keep-me.npz').is_file())

    def test_failed_rebuild_keeps_the_fixed_grid_tape(self):
        result = self.run_build(limit=0, rebuild_code=1, phrase_skipped=[{'chart_id': 'x'}])
        self.assertEqual(result['returncode'], 1)
        self.assertTrue((self.output / 'keep-me.npz').is_file())

    def test_incomplete_base_tape_blocks_rebuild_and_keeps_base(self):
        (self.output / 'tape.json').write_text(json.dumps(
            {'complete': False, 'charts': [], 'failures': [{'reason': 'missing_chart'}]}))
        result = self.run_build(limit=0)
        self.assertEqual(result['returncode'], 1)
        self.assertFalse(result.get('base_removed'))
        self.assertTrue((self.output / 'keep-me.npz').is_file())

    def test_phrase_with_different_chart_set_does_not_delete_base(self):
        result = self.run_build(limit=0, phrase_chart_id='phira:2')
        self.assertFalse(result.get('base_removed'))
        self.assertTrue((self.output / 'keep-me.npz').is_file())
