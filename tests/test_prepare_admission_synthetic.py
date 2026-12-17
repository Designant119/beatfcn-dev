"""合成小 tape 跑一遍生产 plan 生成：准入 JSON、3:1 配比、词表和 mel 开关都要真打通。"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beatfcn.audio.mert2 import REVISION
from beatfcn.events.canonical import Event, LaneLoc, LineLoc
from beatfcn.train.event_density_drag_filter import RULE
from scripts.prepare_local_request_tape import requests_for_chart
from scripts import prepare_native_counterfactual_training as prep

ROOT = Path(__file__).resolve().parents[1]


def make_features(features_root, audio, frames=450, samples=18 * 24000):
    folder = features_root / audio
    folder.mkdir(parents=True)
    rng = np.random.default_rng(7)
    ids = np.arange(frames, dtype=np.int64) * 960
    values = {
        'L12.npy': rng.normal(size=(frames, 1024)).astype(np.float16),
        'L23.npy': rng.normal(size=(frames, 1024)).astype(np.float16),
        'times_s.npy': (ids + 360) / 24000,
        'intervals_s.npy': np.stack((ids, np.minimum(ids + 960, samples)), axis=-1) / 24000,
        'mel10_complete.npy': rng.normal(size=(frames * 4, 128)).astype(np.float16),
    }
    files = {}
    for name, value in values.items():
        np.save(folder / name, value, allow_pickle=False)
        files[name] = dict(bytes=(folder / name).stat().st_size,
            sha256=hashlib.sha256((folder / name).read_bytes()).hexdigest())
    (folder / 'receipt.json').write_text(json.dumps(
        {'complete': True, 'audio_sha256': audio, 'decoded_samples': samples,
         'frames': frames, 'metadata': {'revision': REVISION, 'real_samples': samples},
         'files': files}))


def add_chart(root, features_root, audio, mode, split, event, *, phira=False):
    make_features(features_root, audio)
    location = LineLoc('rhythm', 'above', 0.) if phira else LaneLoc(0)
    rows, tokens, targets = requests_for_chart([event], mode, 18_000_000, split)
    token_path = root / f'{audio[:6]}-tokens.npy'
    target_path = root / f'{audio[:6]}-targets.npz'
    np.save(token_path, tokens)
    np.savez(target_path, **targets)
    return dict(requests=rows, chart_id=f'{mode}:{audio[:6]}', audio_sha256=audio,
                component=f'a:{audio}', split=split, mode=mode, stratum='test',
                duration_us=18_000_000, token_path=str(token_path), target_path=str(target_path))


class SyntheticProductionPlanTests(unittest.TestCase):
    def test_prepare_generates_admissions_ratio_and_honours_vocabulary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            features_root = root / 'features'
            features_root.mkdir()
            charts = [
                add_chart(root, features_root, '1' * 64, 'mania_4k', 'train',
                          Event('tap', 8_100_000, 8_100_000, 'tap', LaneLoc(0))),
                add_chart(root, features_root, '2' * 64, 'phira', 'train',
                          Event('tap', 8_100_000, 8_100_000, 'tap', LineLoc('rhythm', 'above', 0.)),
                          phira=True),
                add_chart(root, features_root, '3' * 64, 'mania_4k', 'val',
                          Event('tap', 8_100_000, 8_100_000, 'tap', LaneLoc(0))),
            ]
            tape = root / 'tape.json'
            tape.write_text(json.dumps(dict(complete=True, failures=[], skipped=[],
                clock_contract='native-v1', drag_policy_id=RULE['id'], charts=charts)))
            scale = root / 'scale.json'
            scale.write_text(json.dumps({'config': {
                'd': 64, 'heads': 2, 'kv_heads': 1, 'ffn': 128, 'encoder_layers': 1,
                'decoder_layers': 1, 'tap_dim': 1024, 'taps': 2, 'bands': 1, 'band_slots': 1,
                'mel_bins': 128, 'intensity_dim': 3, 'qk_norm': True, 'timed_intensity': True,
                'grad_checkpointing': True}}))
            plan_path = root / 'plan.json'
            exposure_path = root / 'exposure.json'
            argv = [
                '--tape', str(tape), '--mert-features', str(features_root),
                '--scale-config', str(scale), '--name', 'synthetic',
                '--optimizer-updates', '2', '--accum-steps', '4',
                '--physical-microbatch', '1', '--efficiency-profile', 'none',
                '--base-plan', str(ROOT / 'plans' / 'base-plan-round5.json'),
                '--exposure', str(exposure_path), '--plan-output', str(plan_path),
                '--validation-count', '1', '--autocast', 'fp16', '--warmup-updates', '1',
                '--benchmark-every-updates', '0',
                '--vocabulary', json.dumps({'relative_blocks': True, 'tail_query': True}),
            ]
            prep.main(argv)
            plan = json.loads(plan_path.read_text())
            self.assertEqual(plan['autocast'], 'fp16')
            self.assertEqual(plan['mel_normalization'], 'none')
            self.assertEqual(plan['vocabulary'], {'relative_blocks': True, 'tail_query': True})
            self.assertEqual(plan['cpu_threads'], 4)
            health = json.loads(Path(plan['health']).read_text())
            self.assertTrue(health['passed'])
            self.assertTrue(all(all(v.values()) for v in health['finite'].values()))
            self.assertTrue(json.loads(Path(plan['features']).read_text())['complete'])
            self.assertEqual(plan['mode_weights'], {'mania_4k': 0.5, 'phira': 1.5})
            self.assertEqual(plan['counterfactual']['realized']['mode_mix']['target_fraction'],
                             {'mania_4k': 0.25, 'phira': 0.75})
            # Omitting --vocabulary must inherit the base plan's notalix layout,
            # not overwrite it with the legacy {} defaults.
            inherited = list(argv)
            index = inherited.index('--vocabulary')
            del inherited[index:index + 2]
            prep.main(inherited)
            inherited_plan = json.loads(plan_path.read_text())
            self.assertEqual(inherited_plan['vocabulary'],
                             {'relative_blocks': True, 'tail_query': True})

    def test_feature_admission_rejects_changed_or_missing_feature_files(self):
        with tempfile.TemporaryDirectory() as folder:
            features = Path(folder) / 'features'
            features.mkdir()
            audio = '4' * 64
            make_features(features, audio)
            self.assertEqual(prep.verify_feature_admission(features, [audio]), [])
            (features / audio / 'L12.npy').write_bytes(b'corrupt')
            errors = prep.verify_feature_admission(features, [audio])
            self.assertEqual(len(errors), 1)
            self.assertIn('feature', errors[0]['error'].lower())

    def test_prepare_direct_entry_rejects_limited_smoke_tape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tape = root / 'tape-limit1.json'
            tape.write_text(json.dumps({'complete': True, 'failures': [], 'skipped': [],
                                        'limit': 1, 'charts': []}))
            with self.assertRaises(SystemExit):
                prep.main(['--tape', str(tape), '--mert-features', str(root / 'features'),
                           '--scale-config', str(ROOT / 'plans' / 'base-plan-round5.json'),
                           '--exposure', str(root / 'e.json'), '--plan-output', str(root / 'p.json')])


if __name__ == '__main__':
    unittest.main()