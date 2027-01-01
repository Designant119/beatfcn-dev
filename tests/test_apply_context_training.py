"""apply_context_training must replay recorded production exposures before editing."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from beatfcn.train.counterfactual_exposure import build_exposure
from scripts.apply_context_training import apply


AUDIO = ['%064x' % (i + 1) for i in range(2)]


def records():
    return [dict(split='train' if i % 5 else 'val', mode='phira' if i % 3 else 'mania_4k',
                 audio_sha256=AUDIO[i % 2], request=dict(start_us=i)) for i in range(60)]


def pool_identity(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class ApplyContextTrainingTests(unittest.TestCase):
    def test_replays_recorded_mode_weights_before_applying_context(self):
        rows = records()
        train = [i for i, row in enumerate(rows) if row['split'] == 'train']
        mode_of = {i: rows[i]['mode'] for i in train}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = build_exposure(
                train, steps=30, seed=4, pool_identity=pool_identity(rows), song_chunk=2,
                song_of={i: rows[i]['audio_sha256'] for i in train},
                mode_weights={'phira': 1.5, 'mania_4k': 1.0}, mode_of=mode_of)
            (root / 'exposure.json').write_text(json.dumps(original))
            plan = dict(exposure='exposure.json', tape='unused', inputs_sha256={})
            new, exposure = apply(plan, root=root, history_context={}, records=rows)
        self.assertIsNone(exposure)
        self.assertEqual(new['history_context']['p'], .5)

    def test_legacy_opt_in_fills_unconditional_native_default(self):
        rows = records()
        train = [i for i, row in enumerate(rows) if row['split'] == 'train']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = build_exposure(
                train, steps=30, seed=4, pool_identity=pool_identity(rows), song_chunk=2,
                song_of={i: rows[i]['audio_sha256'] for i in train},
                unconditional_native=False)
            legacy.pop('unconditional_native', None)
            (root / 'exposure.json').write_text(json.dumps(legacy))
            plan = dict(exposure='exposure.json', tape='unused', inputs_sha256={})
            with self.assertRaisesRegex(ValueError, 'Legacy exposure'):
                apply(plan, root=root, history_context={}, records=rows)
            new, exposure = apply(plan, root=root, history_context={}, records=rows,
                                  allow_legacy_unconditional=True)
        self.assertIsNone(exposure)
        self.assertEqual(new['history_context']['p'], .5)


if __name__ == '__main__':
    unittest.main()
