"""本地小规模试跑 -> 全量重跑 时，旧批次标记和派生 target 收据不能把人挡在门外。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beatfcn.data_prep import prepare
from beatfcn.train import full_database as fd


class MarkerScopeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.original = prepare.ROOT
        prepare.set_root(self.root)
        folder = self.root / 'full-database-v1' / 'batches'
        folder.mkdir(parents=True)
        (folder / '0000.json').write_text(json.dumps(
            {'batch': 0, 'manifest_sha256': 'old-smoke-sha'}))

    def tearDown(self):
        prepare.set_root(self.original)
        self._tmp.cleanup()

    def test_stale_markers_from_smoke_manifest_are_ignored(self):
        self.assertEqual(prepare.load_markers('full-manifest-sha'), {})

    def test_matching_markers_are_loaded(self):
        loaded = prepare.load_markers('old-smoke-sha')
        self.assertEqual(set(loaded), {0})
        self.assertEqual(loaded[0]['manifest_sha256'], 'old-smoke-sha')

    def test_completed_raw_or_mel_report_from_old_manifest_is_recomputed(self):
        reports = self.root / 'full-database-v1' / 'reports'
        reports.mkdir(parents=True)
        destination = self.root / 'full-database-v1' / 'raw-content.jsonl'
        destination.write_text('{}\n')
        report = reports / 'raw-content-receipt-v1.json'
        report.write_text(json.dumps({'manifest_sha256': 'old-smoke-sha', 'complete': True}))
        self.assertIsNone(prepare.completed_report(report, destination, 'full-manifest-sha'))
        # Same manifest but broken destination still raises.
        report.write_text(json.dumps({'manifest_sha256': 'full-manifest-sha', 'complete': True,
                                      'sha256': 'not-the-file'}))
        with self.assertRaises(ValueError):
            prepare.completed_report(report, destination, 'full-manifest-sha')


class StaleTargetReceiptTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.audio = 'a' * 64
        self.canonical = self.root / 'canon' / 'osu' / '1.json'
        self.canonical.parent.mkdir(parents=True)
        self.canonical.write_text(json.dumps({'audio_sha256': self.audio, 'mode': 'mania_4k'}))
        self.output = self.root / 'targets'
        self._orig_event_arrays = fd.event_arrays

        def fake_event_arrays(document, row):
            raw = np.zeros((1, 4), dtype=np.int64)
            return raw, raw.copy(), np.zeros(1, dtype=bool), {'model_shift_us': 0}

        fd.event_arrays = fake_event_arrays

    def tearDown(self):
        fd.event_arrays = self._orig_event_arrays
        self._tmp.cleanup()

    def row(self, split):
        return {'chart_id': 'osu:1', 'audio_sha256': self.audio, 'split': split}

    def test_split_change_in_full_manifest_rebakes_the_target(self):
        first = fd.prepare_chart(self.row('train'), self.canonical, self.output)
        self.assertEqual(first['split'], 'train')
        second = fd.prepare_chart(self.row('val'), self.canonical, self.output)
        self.assertEqual(second['split'], 'val')
        self.assertEqual(second['canonical_sha256'], first['canonical_sha256'])

    def test_corrupted_target_with_same_identity_still_raises(self):
        fd.prepare_chart(self.row('train'), self.canonical, self.output)
        folder = next((self.output / 'targets').iterdir())
        (folder / 'native.npy').write_bytes(b'broken')
        with self.assertRaises(ValueError):
            fd.prepare_chart(self.row('train'), self.canonical, self.output)


if __name__ == '__main__':
    unittest.main()