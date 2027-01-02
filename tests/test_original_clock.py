"""Exercise both clock policies using small, isolated CPU fixtures."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from beatfcn.data_prep import ingest
from beatfcn.events.canonical import Event, LineLoc
from beatfcn.ingest.clock import preview_correction_ms
from beatfcn.train.data import load_manifest, model_shift_us, validate_target_clock
from scripts import capability_benchmark, data_prep, ingest_phira_dataset
from scripts.build_chart_preview import osu


class OriginalClockTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root/'manifest'/'charts.jsonl'
        self.row = dict(chart_id='phira:1', source='phira', native_id='1', title='A', mode='phira',
                        status='parsed', codec='mp3', audio_sec=45., audio_sha256='b'*64, kept=True, split='val')

    def test_shared_finalize_stats_and_stamps_ignore_cached_diagnostics(self):
        cached = self.root/'work'/'rows'/'phira'/'1.json'
        cached.parent.mkdir(parents=True)
        row = dict(self.row, source_format='rpe', p0_quarantine=[], validation_quarantine=[],
                   offset=dict(status='too_few_notes'), types={'tap': 1},
                   timing=dict(unreliable=False, triggers=[], n_segments=1, snap_rate=None))
        cached.write_text(json.dumps(row))
        with patch.object(ingest, 'ROOT', str(self.root)):
            result = ingest.finalize([dict(id=1)], {})
            record = json.loads(self.manifest.read_text())
            self.assertEqual(result['stats']['per_source']['phira']['kept'], 1)
            self.assertEqual(result['stats']['offset'], {})
            for obj in [record, result['stamps']['phira:1']]:
                self.assertTrue(obj['kept'])
                self.assertFalse(obj.keys() & {'offset', 'offset_decision', 'offset_disagreement'})
            self.assertEqual(json.loads(cached.read_text()), row)
            research = ingest.finalize([dict(id=1)], {}, clock_mode='acoustic')
            self.assertEqual(research['stamps']['phira:1']['quarantine_reasons'], ['offset_too_few_notes'])

    def test_data_prep_cli_preserves_explicit_opt_in(self):
        with patch.object(ingest, 'run') as run:
            data_prep.main(['ingest'])
            self.assertEqual(run.call_args.kwargs['clock_mode'], 'original')
            data_prep.main(['ingest', '--clock-mode', 'acoustic'])
            self.assertEqual(run.call_args.kwargs['clock_mode'], 'acoustic')

    def test_zip_entry_uses_canonical_event_time_even_with_cached_decision(self):
        meta = self.root/'meta.json'
        meta.write_text('[{"id":1}]')
        (self.root/'1_fixture.zip').touch()
        canonical = self.root/'canon'/'phira'/'1.json'
        canonical.parent.mkdir(parents=True)
        note = Event('note', 123_456, 234_567, 'hold', LineLoc('0', 'above', 0.))
        diagnostic = dict(status='too_few_notes')
        canonical.write_text(json.dumps(dict(self.row, source_format='phira_rpe', events=[note.to_json()],
                                             diagnostics=dict(offset=diagnostic))))
        cached = dict(self.row, offset=diagnostic, offset_decision=dict(decision_version=2, shift_ms=40, c_ms=16))
        with patch('beatfcn.ingest.pipeline.phira_zip_row', return_value=cached), \
                patch('tempfile.mkdtemp', return_value=str(self.root)):
            result = ingest_phira_dataset.main(['--zips', str(self.root), '--meta', str(meta),
                                                '--out', str(self.root)])
        self.assertEqual(result, 0)
        self.assertTrue(json.loads(self.manifest.read_text())['kept'])
        receipt = json.loads(next((self.root/'targets').glob('*/receipt.json')).read_text())
        self.assertEqual(receipt['statistics']['model_shift_us'], 0)
        self.assertFalse(receipt['statistics']['clock_verified'])
        self.assertEqual(np.load(receipt['target_path'])[0, :2].tolist(), [123_456, 234_567])

    def test_zero_shift_and_explicit_version_requirement(self):
        self.manifest.parent.mkdir()
        self.manifest.write_text(json.dumps(self.row))
        self.assertEqual(load_manifest(self.root), [self.row])
        self.assertEqual(model_shift_us(self.row, True), 0)
        self.assertEqual(model_shift_us(self.row, False), 0)
        with self.assertRaisesRegex(ValueError, 'require_offset_version=2.*original-clock'):
            load_manifest(self.root, require_offset_version=2)
        acoustic = dict(self.row, offset_decision=dict(decision_version=2, shift_ms=-55, c_ms=16))
        self.manifest.write_text(json.dumps(acoustic))
        self.assertEqual(load_manifest(self.root, require_offset_version=2), [acoustic])
        self.assertEqual(model_shift_us(acoustic, True), -39_000)
        self.assertEqual(preview_correction_ms(acoustic), 16)
        validate_target_clock(acoustic, dict(statistics=dict(model_shift_us=-39_000)))
        with self.assertRaisesRegex(ValueError, 'expected -39000'):
            validate_target_clock(acoustic, dict(statistics=dict(model_shift_us=0)))
        with self.assertRaisesRegex(ValueError, 'incomplete offset_decision'):
            validate_target_clock(dict(self.row, offset_decision={}), dict(statistics=dict(model_shift_us=0)))

    def test_compact_manifest_uses_canonical_counts_for_benchmark(self):
        canon = self.root/'canon'/'phira'/'1.json'
        canon.parent.mkdir(parents=True)
        canon.write_text(json.dumps(dict(events=[{}])))
        row = dict(self.row, canonical_sha256=hashlib.sha256(canon.read_bytes()).hexdigest())
        self.manifest.parent.mkdir()
        self.manifest.write_text(json.dumps(row))
        args = SimpleNamespace(rows=self.manifest, songs=1, seed=42)
        frozen = capability_benchmark.freeze(args)
        self.assertIn('zero model shift', frozen['audio_clock'])
        self.assertEqual(frozen['rows'][0]['benchmark_stratum'], 'density_lt2')
        self.assertFalse(capability_benchmark.eligible(dict(row, offset_decision=dict(decision_version=1))))
        self.assertFalse(capability_benchmark.eligible(dict(row, offset={})))
        canon.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Canonical hash mismatch'):
            capability_benchmark.freeze(args)

    def test_saved_preview_keeps_original_milliseconds(self):
        event = dict(type='tap', location=dict(lane=0), onset_us=123_000, end_us=123_000)
        self.assertIn('64,192,123,1,0,', osu(dict(self.row, artist='B'), [event], 'demo'))
        with self.assertRaisesRegex(ValueError, 'Incomplete acoustic'):
            preview_correction_ms(dict(self.row, offset_decision={}))
