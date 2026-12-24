import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from beatfcn.train.event_density_drag_filter import RULE
from beatfcn.train.mel_normalization import MelNormalizedFeatures
from scripts.generate_control_arms import build_panel


class _Features:
    def window(self, audio, start_us, end_us, *, halo_us=None):
        return dict(mel=np.ones((1, 128), np.float32), mel_times=np.zeros(1, np.float32),
                    mel_valid=np.ones((1,), bool), value=7.)


class _Panel:
    manifest = dict(clock_contract='native-v1', drag_policy_id=RULE['id'])
    records = [
        dict(audio_sha256='train-audio', component='train-song', split='train'),
        dict(audio_sha256='val-audio', component='val-song', split='val'),
    ]

    def __init__(self, *args, **kwargs):
        self.features = _Features()


class ControlArmsMelNormalizationTests(unittest.TestCase):
    def plan(self, root, normalization):
        return dict(data_contract_version=2, tape='tape.json', mert_features='features',
                    mel_normalization=normalization, config={'intensity_dim': 3})

    def stats(self, root):
        value = dict(schema='train-mel-channel-v1', train_audios=['train-audio'], frames=1,
                     mean=[3.0] * 128, std=[2.0] * 128)
        path = root / 'mel-stats.json'
        path.write_text(json.dumps(value))
        return dict(path='mel-stats.json', sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def test_control_arms_apply_train_only_mel_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            norm = self.stats(root)
            with patch('beatfcn.train.training_panel.MertRequestPanel', _Panel):
                panel = build_panel(self.plan(root, norm), root=root)
            self.assertIsInstance(panel.features, MelNormalizedFeatures)
            window = panel.features.window('train-audio', 0, 100)
            np.testing.assert_allclose(window['mel'], (1.0 - 3.0) / 2.0)
            self.assertEqual(window['value'], 7.)

    def test_control_arms_keep_raw_features_when_normalization_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('beatfcn.train.training_panel.MertRequestPanel', _Panel):
                panel = build_panel(self.plan(root, 'none'), root=root)
            self.assertIsInstance(panel.features, _Features)


if __name__ == '__main__':
    unittest.main()
