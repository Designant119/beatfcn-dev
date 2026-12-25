"""Regression tests for the V1 pre-flight audit fixes (long audio, panel paths, receipts)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beatfcn.audio.mert2 import REVISION
from beatfcn.data_prep.tape import manifest_row_admitted
from beatfcn.events.canonical import Event, LaneLoc
from beatfcn.train.data import selected_for_training
from scripts.batch_extract_features import FEATURE_FILES, valid_complete_receipt
from scripts.ingest_phira_dataset import validate_receipt_for_tape
from scripts.prepare_local_request_tape import requests_for_chart


class LongAudioAdmissionTests(unittest.TestCase):
    def test_over_vocab_duration_rejected_by_all_admission_predicates(self):
        row = dict(status='parsed', kept=True, source='phira', split='val', audio_sec=1282.028)
        self.assertFalse(manifest_row_admitted(row))
        self.assertFalse(selected_for_training(row))
        self.assertTrue(manifest_row_admitted(dict(row, audio_sec=154.2)))
        self.assertTrue(selected_for_training(dict(row, audio_sec=154.2)))
        reason = validate_receipt_for_tape('/nonexistent', dict(mode='phira'), dict(audio_sec=1282.028))
        self.assertIn('exceeds event vocabulary', reason)


class PortableTapePanelTests(unittest.TestCase):
    def test_mert_panel_reads_relative_target_and_token_beside_tape(self):
        from beatfcn.train.mert_panel import MertRequestPanel
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tape_dir = root / 'data' / 'tape'
            tape_dir.mkdir(parents=True)
            audio = 'a' * 64
            features = root / 'mert' / audio
            features.mkdir(parents=True)
            frames = 450
            samples = 18 * 24000
            rng = np.random.default_rng(0)
            np.save(features / 'L12.npy', rng.normal(size=(frames, 1024)).astype(np.float16))
            np.save(features / 'L23.npy', rng.normal(size=(frames, 1024)).astype(np.float16))
            np.save(features / 'times_s.npy', (np.arange(frames) * 960 + 360) / 24000)
            np.save(features / 'intervals_s.npy', np.stack(
                (np.arange(frames) * 0.04, (np.arange(frames) + 1) * 0.04), axis=-1))
            np.save(features / 'mel10_complete.npy', rng.normal(size=(frames * 4, 128)).astype(np.float16))
            import hashlib
            files = {name: dict(bytes=(features / name).stat().st_size,
                                sha256=hashlib.sha256((features / name).read_bytes()).hexdigest())
                     for name in ('L12.npy', 'L23.npy', 'times_s.npy', 'intervals_s.npy', 'mel10_complete.npy')}
            (features / 'receipt.json').write_text(json.dumps(dict(complete=True, audio_sha256=audio,
                decoded_samples=samples, frames=frames,
                metadata=dict(real_samples=samples, revision=REVISION), files=files)))
            events = [Event('tap', 8_100_000, 8_100_000, 'tap', LaneLoc(0))]
            rows, tokens, targets = requests_for_chart(events, 'mania_4k', 18_000_000, 'train')
            np.save(tape_dir / 'tokens.npy', tokens)
            np.savez(tape_dir / 'targets.npz', **targets)
            chart = dict(requests=rows, chart_id='mania_4k:a', audio_sha256=audio,
                component='x', split='train', mode='mania_4k', stratum='test',
                duration_us=18_000_000, token_path='tokens.npy', target_path='targets.npz')
            (tape_dir / 'tape.json').write_text(json.dumps(dict(complete=True,
                failures=[], charts=[chart], longest_request_us=8_000_000)))
            panel = MertRequestPanel(root, 'data/tape/tape.json', root / 'mert')
            row = panel.row(0)
            self.assertEqual(row['inputs']['local'].shape[1], 300)  # 8 s core + 4 s halo, clipped at song start
            self.assertIn('sequence', row)


class ReceiptHardeningTests(unittest.TestCase):
    def test_injected_backend_receipt_is_not_trusted(self):
        from beatfcn.audio.mert2 import REVISION
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sha = 'f' * 64
            target = root / 'features' / sha
            target.mkdir(parents=True)
            files = {}
            for name in sorted(FEATURE_FILES):
                (target / name).write_bytes(b'x')
                files[name] = dict(bytes=1, sha256='0' * 64)
            receipt = dict(complete=True, audio_sha256=sha, decoded_samples=24000,
                frames=25, metadata=dict(real_samples=24000, revision=REVISION), files=files,
                backend='injected', draft_song=dict(extractor=dict(backend='injected:Fake')))
            (target / 'receipt.json').write_text(json.dumps(receipt))
            self.assertFalse(valid_complete_receipt(root, sha))


if __name__ == '__main__':
    unittest.main()
