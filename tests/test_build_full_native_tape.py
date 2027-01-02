import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beatfcn.audio.mert2 import SR
from beatfcn.train.same_onset_filter import RULE

ROOT = Path(__file__).resolve().parents[1]


def chart(root, features, name, audio, split, mode='phira', chart_id=None):
    folder = root/name
    folder.mkdir()
    onsets = np.arange(0, 9_000_000, 250_000, dtype=np.int64)
    values = np.stack([onsets, onsets, np.zeros_like(onsets), np.full_like(onsets, -1 if mode == 'phira' else 0)], 1)
    np.save(folder/'filtered.npy', values)
    files = {'filtered.npy': dict(bytes=(folder/'filtered.npy').stat().st_size,
                                  sha256=hashlib.sha256((folder/'filtered.npy').read_bytes()).hexdigest())}
    (folder/'receipt.json').write_text(json.dumps(dict(chart_id=chart_id or f'phira:{name}', audio_sha256=audio,
        split=split, mode=mode, canonical_sha256='c'*64, component='a:'+audio, rule=RULE,
        files=files, statistics=dict(model_shift_us=0))))
    (features/audio).mkdir(exist_ok=True)
    (features/audio/'receipt.json').write_text(json.dumps(dict(metadata=dict(real_samples=10*SR))))


class FullNativeTapeTests(unittest.TestCase):
    def run_builder(self, *extra, check=True, env=None):
        return subprocess.run([sys.executable, '-m', 'scripts.build_full_native_tape',
            '--targets-root', str(self.targets), '--features-root', str(self.features),
            '--output', str(self.output), '--workers', '2', *extra],
            cwd=ROOT, capture_output=True, text=True, check=check,
            env={**os.environ, **(env or {})})

    def test_parallel_resume_and_split_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.targets, self.features, self.output = tmp/'t', tmp/'f', tmp/'o'
            self.targets.mkdir(); self.features.mkdir()
            chart(self.targets, self.features, '1', 'a'*64, 'train')
            chart(self.targets, self.features, '2', 'b'*64, 'val')
            chart(self.targets, self.features, '3', 'a'*64, 'val')  # cross-split audio
            self.run_builder('--limit', '1')
            self.assertFalse((self.output/'tape.json').exists())
            self.assertTrue((self.output/'tape-limit1.json').exists())
            split_run = self.run_builder(check=False)
            self.assertEqual(split_run.returncode, 1)
            tape = json.loads((self.output/'tape.json').read_text())
            self.assertFalse(tape['complete'])
            self.assertEqual([c['chart_id'] for c in tape['charts']], ['phira:1', 'phira:2'])
            self.assertEqual(tape['skipped'][0]['reason'], 'audio_cross_split')
            first = (self.output/'phira-1-chart.json').stat().st_mtime_ns
            self.run_builder(check=False)  # resume: verified sidecar is reused, not rewritten
            self.assertEqual((self.output/'phira-1-chart.json').stat().st_mtime_ns, first)
            again = json.loads((self.output/'tape.json').read_text())
            self.assertEqual(again['charts'], tape['charts'])

    def test_sidecar_rebuilds_when_source_split_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.targets, self.features, self.output = tmp/'t', tmp/'f', tmp/'o'
            self.targets.mkdir(); self.features.mkdir()
            chart(self.targets, self.features, '1', 'a'*64, 'train')
            self.run_builder()
            sidecar = self.output/'phira-1-chart.json'
            first = sidecar.stat().st_mtime_ns
            self.assertEqual(json.loads((self.output/'tape.json').read_text())['charts'][0]['split'], 'train')
            receipt_path = self.targets/'1'/'receipt.json'
            receipt = json.loads(receipt_path.read_text())
            receipt['split'] = 'val'
            receipt_path.write_text(json.dumps(receipt))
            self.run_builder()
            self.assertNotEqual(sidecar.stat().st_mtime_ns, first)
            self.assertEqual(json.loads((self.output/'tape.json').read_text())['charts'][0]['split'], 'val')

    def test_stale_orphan_target_directory_is_ignored_using_manifest_and_canonical_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.targets, self.features, self.output = tmp/'t', tmp/'f', tmp/'o'
            self.targets.mkdir(); self.features.mkdir()
            audio = 'a'*64
            canonical = tmp/'canon'/'phira'/'1.json'
            canonical.parent.mkdir(parents=True)
            canonical.write_text(json.dumps({'audio_sha256': audio, 'mode': 'phira'}))
            current_sha = hashlib.sha256(canonical.read_bytes()).hexdigest()
            manifest = tmp/'charts.jsonl'
            manifest.write_text(json.dumps({'chart_id': 'phira:1', 'status': 'parsed',
                'kept': True, 'source': 'phira', 'split': 'train', 'audio_sha256': audio}) + '\n')
            chart(self.targets, self.features, '1', audio, 'train')
            old = self.targets/'000-old'
            (self.targets/'1').rename(old)
            new = self.targets/'zzz-new'
            shutil.copytree(old, new)
            receipt_path = new/'receipt.json'
            receipt = json.loads(receipt_path.read_text())
            receipt['canonical_sha256'] = current_sha
            receipt_path.write_text(json.dumps(receipt))
            # Old directory sorts first and has a different canonical sha; without
            # filtering it would win the chart_id de-duplication below.
            old_receipt = json.loads((old/'receipt.json').read_text())
            old_receipt['canonical_sha256'] = 'c'*64
            (old/'receipt.json').write_text(json.dumps(old_receipt))
            self.run_builder('--manifest', str(manifest), '--canonical-root', str(tmp/'canon'))
            tape = json.loads((self.output/'tape.json').read_text())
            self.assertEqual(tape['charts'][0]['canonical_sha256'], current_sha)
            self.assertEqual(tape['stale_targets'][0]['reason'], 'stale_canonical_sha')
            self.assertEqual(tape['skipped'], [])
            self.assertTrue(tape['complete'])
            self.assertEqual(tape['missing_charts'], [])

    def test_manifest_chart_with_only_stale_receipt_marks_tape_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.targets, self.features, self.output = tmp/'t', tmp/'f', tmp/'o'
            self.targets.mkdir(); self.features.mkdir()
            audio = 'a'*64
            canonical = tmp/'canon'/'phira'/'1.json'
            canonical.parent.mkdir(parents=True)
            canonical.write_text(json.dumps({'audio_sha256': audio}))
            manifest = tmp/'charts.jsonl'
            rows = [
                {'chart_id': 'phira:1', 'status': 'parsed', 'kept': True, 'source': 'phira',
                 'split': 'train', 'audio_sha256': audio},
                {'chart_id': 'phira:2', 'status': 'parsed', 'kept': True, 'source': 'phira',
                 'split': 'val', 'audio_sha256': 'b'*64},
            ]
            manifest.write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
            chart(self.targets, self.features, '1', audio, 'train')  # wrong canonical sha c*64
            build = self.run_builder('--manifest', str(manifest),
                                     '--canonical-root', str(tmp/'canon'), check=False)
            self.assertEqual(build.returncode, 1)
            tape = json.loads((self.output/'tape.json').read_text())
            self.assertFalse(tape['complete'])
            self.assertEqual({row['chart_id'] for row in tape['missing_charts']},
                             {'phira:1', 'phira:2'})
            self.assertEqual(tape['charts'], [])

    def test_manifest_rejects_archival_clock_before_cached_sidecar_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.targets, self.features, self.output = tmp/'t', tmp/'f', tmp/'o'
            self.targets.mkdir()
            self.features.mkdir()
            audio = 'a'*64
            canonical = tmp/'canon'/'phira'/'1.json'
            canonical.parent.mkdir(parents=True)
            canonical.write_text(json.dumps({'audio_sha256': audio}))
            chart(self.targets, self.features, '1', audio, 'train')
            path = self.targets/'1'/'receipt.json'
            receipt = json.loads(path.read_text())
            receipt.update(canonical_sha256=hashlib.sha256(canonical.read_bytes()).hexdigest(),
                           statistics=dict(model_shift_us=37_000))
            path.write_text(json.dumps(receipt))
            manifest = tmp/'charts.jsonl'
            row = dict(chart_id='phira:1', status='parsed', kept=True, source='phira',
                       split='train', audio_sha256=audio)
            manifest.write_text(json.dumps(dict(row, offset_decision=dict(
                decision_version=2, c_ms=17, shift_ms=20))))
            args = ['--manifest', str(manifest), '--canonical-root', str(tmp/'canon')]
            self.run_builder(*args)
            self.assertTrue((self.output/'phira-1-chart.json').is_file())
            manifest.write_text(json.dumps(row))
            result = self.run_builder(*args, check=False)
            self.assertEqual(result.returncode, 1)
            tape = json.loads((self.output/'tape.json').read_text())
            self.assertFalse(tape['complete'])
            self.assertEqual(tape['charts'], [])
            self.assertIn('model_shift_us=37000, expected 0', tape['failures'][0]['reason'])

    def test_old_sidecar_without_source_signature_is_rebuilt_and_upgraded(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.targets, self.features, self.output = tmp/'t', tmp/'f', tmp/'o'
            self.targets.mkdir(); self.features.mkdir()
            chart(self.targets, self.features, '1', 'a'*64, 'train')
            self.run_builder()
            sidecar = self.output/'phira-1-chart.json'
            payload = json.loads(sidecar.read_text())
            payload.pop('source_signature')
            sidecar.write_text(json.dumps(payload))
            self.run_builder()
            upgraded = json.loads(sidecar.read_text())
            self.assertEqual(upgraded['source_signature']['build_contract'], 3)


    def test_portable_relative_asset_paths_and_core_signature_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.targets, self.features, self.output = tmp/'t', tmp/'f', tmp/'o'
            self.targets.mkdir(); self.features.mkdir()
            chart(self.targets, self.features, '1', 'a'*64, 'train')
            self.run_builder(env={'BEATFCN_CORE_US': '8000000'})
            tape = json.loads((self.output/'tape.json').read_text())
            built = tape['charts'][0]
            self.assertEqual(built['target_path'], 'phira-1-targets.npz')
            self.assertEqual(built['token_path'], 'phira-1-tokens.npy')
            self.assertFalse(Path(built['target_path']).is_absolute())
            self.assertEqual(len(built['requests']), 2)  # 10 s song split at 8 s
            sidecar = self.output/'phira-1-chart.json'
            signature = json.loads(sidecar.read_text())['source_signature']
            self.assertEqual(signature['build_contract'], 3)
            self.assertEqual(signature['request_core_us'], 8_000_000)
            first_mtime = sidecar.stat().st_mtime_ns
            self.run_builder(env={'BEATFCN_CORE_US': '16000000'})
            rebuilt = json.loads((self.output/'tape.json').read_text())['charts'][0]
            self.assertEqual(len(rebuilt['requests']), 1)  # core change must rebuild sidecar
            self.assertNotEqual(sidecar.stat().st_mtime_ns, first_mtime)
            self.assertEqual(rebuilt['target_path'], 'phira-1-targets.npz')

    def test_limit_with_stale_canonical_errors_out_instead_of_writing_empty_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.targets, self.features, self.output = tmp/'t', tmp/'f', tmp/'o'
            self.targets.mkdir(); self.features.mkdir()
            audio = 'a'*64
            canonical = tmp/'canon'/'phira'/'1.json'
            canonical.parent.mkdir(parents=True)
            canonical.write_text(json.dumps({'audio_sha256': audio}))
            manifest = tmp/'charts.jsonl'
            manifest.write_text(json.dumps({'chart_id': 'phira:1', 'status': 'parsed',
                'kept': True, 'source': 'phira', 'split': 'train', 'audio_sha256': audio}) + '\n')
            chart(self.targets, self.features, '1', audio, 'train')  # wrong canonical sha
            build = self.run_builder('--limit', '1', '--manifest', str(manifest),
                                     '--canonical-root', str(tmp/'canon'), check=False)
            self.assertEqual(build.returncode, 1)
            tape = json.loads((self.output/'tape-limit1.json').read_text())
            self.assertFalse(tape['complete'])
            self.assertTrue(any(row.get('reason') == 'limit_not_met' for row in tape['failures']))


    def test_manifest_admission_filters_quarantined_and_unapproved(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.targets, self.features, self.output = tmp/'t', tmp/'f', tmp/'o'
            self.targets.mkdir(); self.features.mkdir()
            canonical_root = tmp/'canon'
            rows = [
                dict(chart_id='phira:1', audio='a'*64, mode='phira', kept=True,
                     source='phira', split='train'),
                dict(chart_id='phira:2', audio='b'*64, mode='phira', kept=False,
                     source='phira', split='train', quarantined=True,
                     quarantine_reasons=['corrupt']),
                dict(chart_id='osu:3', audio='c'*64, mode='mania_4k', kept=True,
                     source='osu', approved=4, split='train'),
                dict(chart_id='osu:4', audio='d'*64, mode='mania_4k', kept=True,
                     source='osu', approved=1, split='val'),
                dict(chart_id='phira:5', audio='e'*64, mode='phira', kept=False,
                     source='phira', split='train', status='failed'),
            ]
            for index, row in enumerate(rows, 1):
                chart(self.targets, self.features, str(index), row['audio'], row['split'],
                      mode=row['mode'], chart_id=row['chart_id'])
                source, native = row['chart_id'].split(':', 1)
                canonical = canonical_root/source/(native + '.json')
                canonical.parent.mkdir(parents=True, exist_ok=True)
                canonical.write_text(json.dumps({'chart_id': row['chart_id'],
                                                 'audio_sha256': row['audio']}))
                receipt_path = self.targets/str(index)/'receipt.json'
                receipt = json.loads(receipt_path.read_text())
                receipt['canonical_sha256'] = hashlib.sha256(canonical.read_bytes()).hexdigest()
                receipt_path.write_text(json.dumps(receipt))
            manifest = tmp/'manifest'/'charts.jsonl'
            manifest.parent.mkdir(parents=True)
            manifest.write_text('\n'.join(json.dumps(
                dict({k: v for k, v in row.items() if k != 'audio'},
                     status=row.get('status', 'parsed'), audio_sha256=row['audio']))
                for row in rows) + '\n')
            self.run_builder('--manifest', str(manifest),
                             '--canonical-root', str(canonical_root))
            tape = json.loads((self.output/'tape.json').read_text())
            self.assertTrue(tape['complete'])
            self.assertEqual({c['chart_id'] for c in tape['charts']}, {'phira:1', 'osu:4'})
            excluded = {row['chart_id'] for row in tape['stale_targets']
                        if row.get('reason') == 'not_admitted'}
            self.assertEqual(excluded, {'phira:2', 'osu:3'})
            self.assertEqual(tape['missing_charts'], [])

    def test_old_rule_receipt_is_rejected_not_relabeled(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.targets, self.features, self.output = tmp/'t', tmp/'f', tmp/'o'
            self.targets.mkdir(); self.features.mkdir()
            chart(self.targets, self.features, '1', 'a'*64, 'train')
            receipt_path = self.targets/'1'/'receipt.json'
            receipt = json.loads(receipt_path.read_text())
            receipt['rule'] = dict(id='all-events-1s-gt12-drag-only-v2')
            receipt_path.write_text(json.dumps(receipt))
            build = self.run_builder(check=False)
            self.assertEqual(build.returncode, 1)
            tape = json.loads((self.output/'tape.json').read_text())
            self.assertFalse(tape['complete'])
            self.assertEqual(tape['charts'], [])
            self.assertEqual(tape['drag_policy_id'], RULE['id'])
            self.assertIn('all-events-1s-gt12-drag-only-v2', tape['failures'][0]['reason'])
            self.assertIn(RULE['id'], tape['failures'][0]['reason'])

if __name__ == '__main__':
    unittest.main()
