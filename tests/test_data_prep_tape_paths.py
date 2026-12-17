"""真机全链路脚本的路径判断与「建完删中间 tape」逻辑。

这两处都会决定一份几 GB 的目录留不留，写错就是把好数据删了或者把成功的跑判成失败。
"""
import hashlib
import json
import subprocess
import tempfile
import unittest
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

    def test_phrase_tape_wins_over_base(self):
        self.write(self.base / 'tape-limit3.json')
        self.write(self.phrase / 'tape.json')
        self.assertEqual(find_tape(self.root, 3), self.phrase / 'tape.json')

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
    """A successful phrase rebuild may delete the fixed-grid tape; anything else must keep it."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.output = self.root / 'native-v2-tape'
        self.output.mkdir(parents=True)
        (self.output / 'tape-limit1.json').write_text(json.dumps(
            {'complete': True, 'charts': [{'chart_id': 'phira:1'}]}))
        (self.output / 'keep-me.npz').write_bytes(b'x')

    def tearDown(self):
        self._tmp.cleanup()

    def run_build(self, *, phrase_complete=True, phrase_skipped=(), rebuild_code=0, keep_base=False):
        phrase = Path(f'{self.output}-phrase')

        def fake_run(cmd, **_kwargs):
            if 'scripts.build_full_native_tape' in cmd:
                return SimpleNamespace(returncode=0)
            phrase.mkdir(parents=True, exist_ok=True)
            (phrase / 'tape.json').write_text(json.dumps(
                {'complete': phrase_complete, 'skipped': list(phrase_skipped),
                 'charts': [{'chart_id': 'phira:1'}]}))
            return SimpleNamespace(returncode=rebuild_code)

        original, tape.subprocess.run = tape.subprocess.run, fake_run
        try:
            return tape.build(data_root=str(self.root), targets_root=str(self.root / 'targets'),
                              features_root=str(self.root / 'features'), output=str(self.output),
                              workers=1, limit=1, repo=str(self.root), keep_base=keep_base)
        finally:
            tape.subprocess.run = original

    def test_complete_rebuild_removes_the_fixed_grid_tape(self):
        result = self.run_build()
        self.assertEqual(result['returncode'], 0)
        self.assertTrue(result.get('base_removed'))
        self.assertFalse(self.output.exists())
        self.assertTrue((Path(f'{self.output}-phrase') / 'tape.json').is_file())

    def test_skipped_charts_keep_the_fixed_grid_tape(self):
        result = self.run_build(phrase_skipped=[{'chart_id': 'phira:1', 'reason': 'boom'}])
        self.assertFalse(result.get('base_removed'))
        self.assertTrue((self.output / 'keep-me.npz').is_file())

    def test_keep_base_flag_keeps_it_even_when_complete(self):
        result = self.run_build(keep_base=True)
        self.assertFalse(result.get('base_removed'))
        self.assertTrue((self.output / 'keep-me.npz').is_file())

    def test_failed_rebuild_keeps_the_fixed_grid_tape(self):
        result = self.run_build(rebuild_code=1, phrase_skipped=[{'chart_id': 'x'}])
        self.assertEqual(result['returncode'], 1)
        self.assertTrue((self.output / 'keep-me.npz').is_file())

    def test_incomplete_base_tape_blocks_rebuild_and_keeps_base(self):
        (self.output / 'tape-limit1.json').write_text(json.dumps(
            {'complete': False, 'charts': [], 'failures': [{'reason': 'missing_chart'}]}))
        result = self.run_build()
        self.assertEqual(result['returncode'], 1)
        self.assertFalse(result.get('base_removed'))
        self.assertTrue((self.output / 'keep-me.npz').is_file())

    def test_phrase_with_different_chart_set_does_not_delete_base(self):
        phrase = Path(f'{self.output}-phrase')
        result = None
        original = tape.subprocess.run

        def fake_run(cmd, **kwargs):
            if 'scripts.build_full_native_tape' in cmd:
                return SimpleNamespace(returncode=0)
            phrase.mkdir(parents=True, exist_ok=True)
            (phrase / 'tape.json').write_text(json.dumps(
                {'complete': True, 'skipped': [], 'charts': [{'chart_id': 'phira:2'}]}))
            return SimpleNamespace(returncode=0)

        tape.subprocess.run = fake_run
        try:
            result = tape.build(data_root=str(self.root), targets_root=str(self.root / 'targets'),
                                features_root=str(self.root / 'features'), output=str(self.output),
                                workers=1, limit=1, repo=str(self.root))
        finally:
            tape.subprocess.run = original
        self.assertFalse(result.get('base_removed'))
        self.assertTrue((self.output / 'keep-me.npz').is_file())
