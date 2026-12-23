"""Per-request MERT windows must not inherit one long tape phrase's global core."""
from dataclasses import asdict
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beatfcn.model import features as FE
from beatfcn.model.full_event_codec import EventVocabulary
from beatfcn.events.canonical import Event, LineLoc
from beatfcn.train.mert_features import MertFeatureStore
from beatfcn.train.mert_panel import MertRequestPanel
from scripts.prepare_local_request_tape import requests_for_chart


def make_features(root, seconds=120):
    audio = 'a' * 64
    folder = root / 'features' / audio
    folder.mkdir(parents=True)
    frames = seconds * 25
    rng = np.random.default_rng(7)
    for name in ('L12', 'L23'):
        np.save(folder / f'{name}.npy', rng.normal(size=(frames, 1024)).astype(np.float16))
    np.save(folder / 'times_s.npy', (np.arange(frames) * 0.04 + 0.02).astype(np.float32))
    np.save(folder / 'mel10_complete.npy', rng.normal(size=(frames * 4, 128)).astype(np.float16))
    (folder / 'receipt.json').write_text(json.dumps(dict(complete=True,
        metadata=dict(real_samples=seconds * 24000))))
    return audio


class RequestWindowTests(unittest.TestCase):
    def setUp(self):
        self._saved_core, self._saved_halo = FE.CORE_US, FE.HALO_US

    def tearDown(self):
        FE.set_halo_us(self._saved_halo)
        FE.set_core_us(self._saved_core)

    def test_halo_is_configurable_and_validated(self):
        with self.assertRaises(ValueError):
            FE.set_halo_us(-1)
        with self.assertRaises(ValueError):
            FE.set_halo_us(1_000)
        FE.set_halo_us(2_000_000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = make_features(root, seconds=60)
            per_request = MertFeatureStore(root, root / 'features', request_window=True)
            short = per_request.window(audio, 2_000_000, 6_000_000)
        # 4 s request + 2 s halo each side, clipped at song start: 8 s = 200 frames.
        self.assertEqual(short['local'].shape, (2, 200, 1, 1024))
        self.assertEqual(len(short['mel']), 800)

    def test_window_uses_each_request_length_instead_of_global_core(self):
        FE.set_core_us(96_000_000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = make_features(root, seconds=60)
            per_request = MertFeatureStore(root, root / 'features', request_window=True)
            legacy = MertFeatureStore(root, root / 'features')
            short = per_request.window(audio, 2_000_000, 6_000_000)
            wide = legacy.window(audio, 2_000_000, 6_000_000)
        # 4 s request + 4 s halo each side, clipped at song start: 10 s = 250 frames.
        self.assertEqual(short['local'].shape, (2, 250, 1, 1024))
        self.assertEqual(len(short['mel']), 1000)
        self.assertEqual(wide['local'].shape[1], 1500)  # legacy read to end of 60 s song

    def test_panel_accepts_a_phrase_longer_than_96s_without_touching_global_core(self):
        FE.set_core_us(8_000_000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = make_features(root, seconds=120)
            events = [Event('a', 10_000_000, 10_000_000, 'tap', LineLoc('rhythm', 'above', 0.)),
                      Event('b', 105_000_000, 105_000_000, 'tap', LineLoc('rhythm', 'above', 0.))]
            rows, tokens, targets = requests_for_chart(
                events, 'phira', 120_000_000, 'train', bounds=[100_000_000], core_us=0)
            np.save(root / 'tokens.npy', tokens)
            np.savez(root / 'targets.npz', **targets)
            chart = dict(requests=rows, chart_id='phira:long', audio_sha256=audio,
                         component='c:long', split='train', mode='phira', stratum='test',
                         duration_us=120_000_000, token_path='tokens.npy',
                         target_path='targets.npz')
            (root / 'tape.json').write_text(json.dumps(dict(
                complete=True, failures=[], vocabulary=asdict(EventVocabulary()),
                longest_request_us=100_000_000, charts=[chart])))
            panel = MertRequestPanel(root, 'tape.json', root / 'features', request_window=True)
            row = panel.row(0)
            self.assertEqual(FE.CORE_US, 8_000_000)
            self.assertEqual(row['inputs']['local'].shape[1], 2600)  # 100 s + 4 s halo, clipped left
            self.assertEqual(len(row['inputs']['mel']), 10400)
            short = panel.row(0, halo_us=2_000_000)
            self.assertEqual(short['inputs']['local'].shape[1], 2550)  # 100 s + 2 s halo
            self.assertEqual(len(short['inputs']['mel']), 10200)


if __name__ == '__main__':
    unittest.main()
