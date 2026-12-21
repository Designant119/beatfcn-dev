"""官方隔离验证评估：同一实现、EMA 只读切换、验证集复用的身份校验。"""
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from beatfcn.train import heldout_evaluation as he
from beatfcn.train.ema import ParameterEMA
from scripts.evaluate_local_song_checkpoint import validation_indices_for


class FakePanel:
    def __init__(self):
        self.records = [dict(split='val', controls=np.zeros((1, 3), dtype=bool),
                             mode='phira', component='a', chart_id='phira:1',
                             request={'dummy': True})]

    def targets(self, index):
        return []


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, inputs, sequence, return_aux=False):
        return self.value


class HeldoutEvaluationTests(unittest.TestCase):
    def test_official_evaluator_reports_raw_and_ema_without_touching_weights(self):
        model = TinyModel()
        ema = ParameterEMA(model, .999)
        ema.shadow[0].fill_(5.0)
        ema.updates = 3
        plan = dict(
            config={'onset_head': False},
            validation_indices=[0],
            ema={'evaluate': True},
            counterfactual_cell_us=100_000,
            counterfactual_curve_cell_us=2_000_000,
        )
        curve = dict(intensity=np.zeros((1, 3), dtype=float),
                     intensity_times=np.zeros(1, dtype=float),
                     intensity_valid=np.ones(1, dtype=bool))

        def batch(indices):
            self.assertEqual(indices, [0])
            return ({'intensity': torch.ones(1, 3)}, {'dummy': torch.zeros(1)})

        with patch.object(he, 'event_loss', side_effect=lambda logits, sequence: logits), \
             patch.object(he, 'diagnostic_density_curves',
                          return_value=(curve, curve, curve)), \
             patch.object(he, 'event_request',
                          return_value=SimpleNamespace(start_us=0, end_us=1_000_000)):
            point = he.evaluate_validation(model, FakePanel(), plan,
                device='cpu', batch=batch, ema=ema)

        self.assertEqual(len(point['val']), 1)
        self.assertAlmostEqual(point['val'][0]['request_ce'], 2.0)
        self.assertAlmostEqual(point['val'][0]['ema_request_ce'], 5.0)
        self.assertAlmostEqual(point['mode_val_ce']['phira'], 2.0)
        self.assertAlmostEqual(point['mode_ema_val_ce']['phira'], 5.0)
        self.assertIsNone(model.value.grad)
        self.assertAlmostEqual(float(model.value.detach()), 2.0)

    def test_validation_reuse_requires_identical_tape_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'tape.json').write_bytes(b'same tape')
            (root / 'other.json').write_bytes(b'different tape')
            (root / 'plan-a.json').write_text(json.dumps(dict(
                tape='tape.json', validation_indices=[1, 0],
                validation_selection={'count': 2, 'seed': 7})))
            shared = root / 'plan-a.json'
            current = dict(tape='tape.json', validation_indices=[9])
            indices, selection, source = validation_indices_for(
                current, root=root, validation_from_plan=shared)
            self.assertEqual(indices, [1, 0])
            self.assertEqual(selection['seed'], 7)
            self.assertEqual(source['path'], str(shared.resolve()))
            with self.assertRaisesRegex(ValueError, 'different tape'):
                validation_indices_for(dict(tape='other.json'), root=root,
                                       validation_from_plan=shared)


if __name__ == '__main__':
    unittest.main()