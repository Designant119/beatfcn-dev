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


class ValidationEnrichmentTests(unittest.TestCase):
    def test_charter_timing_history_and_alternative_are_added_deterministically(self):
        import numpy as np
        import torch
        from beatfcn.train.heldout_evaluation import validation_enrichment
        from beatfcn.events.canonical import TYPES

        def arrays(step):
            onsets = np.arange(0, 32_000_000, step, dtype=np.int64)
            return {'onset_us': onsets, 'end_us': onsets,
                    'kind': np.zeros(len(onsets), np.int64), 'lane': np.full(len(onsets), -1, np.int64)}

        class Panel:
            charts = [
                dict(chart_id='phira:a', audio_sha256='a' * 64, mode='phira', split='val',
                     canonical_sha256='canon-a'),
                dict(chart_id='phira:b', audio_sha256='a' * 64, mode='phira', split='val',
                     canonical_sha256='canon-b'),
            ]
            records = [dict(split='val', chart_index=0, chart_id='phira:a',
                audio_sha256='a' * 64, mode='phira', controls=np.zeros((7, 6), np.float32),
                request=dict(mode='phira', start_us=8_000_000, end_us=16_000_000,
                             duration_us=32_000_000, known_carry=[]))]
            data = [arrays(500_000), arrays(750_000)]

            def _arrays(self, chart_index):
                return None, self.data[chart_index]

        with tempfile.TemporaryDirectory() as folder:
            table_path = Path(folder) / 'timing.json'
            table_path.write_text(json.dumps(dict(schema='chart-timing-table-v1',
                charts={'phira:a': {'status': 'valid', 'valid': True, 'segments': [[0, 500_000, 4]]}})))
            plan = dict(config={'beat_features': True}, seed=7,
                charter_timing={'path': str(table_path)},
                history_context=dict(p=.5),
                alternative_context=dict(p=.5))
            enrich = validation_enrichment(Panel(), plan)
            inputs = {'mel_times': torch.arange(40) * .01,
                      'mel_valid': torch.ones(40, dtype=torch.bool)}
            row = Panel.records[0]
            enriched = enrich(0, row, dict(inputs))
            self.assertIn('beat', enriched)
            self.assertEqual(tuple(enriched['beat'].shape), (40, 12))
            self.assertTrue(bool((enriched['beat'][:, 11] == 1).all()))
            self.assertIn('reference', enriched)
            # unknown window row + history/sibling region/event rows
            self.assertGreater(len(enriched['reference']), 2)
            self.assertTrue(torch.isfinite(enriched['reference']).all())

    def _batched_panel(self):
        from beatfcn.train.exposure_loader import make_vocabulary, request_sequence
        from beatfcn.train.local_request_panel import event_request

        def arrays(step):
            onsets = np.arange(0, 32_000_000, step, dtype=np.int64)
            return {'onset_us': onsets, 'end_us': onsets,
                    'kind': np.zeros(len(onsets), np.int64),
                    'lane': np.full(len(onsets), -1, np.int64)}

        class Panel:
            charts = [
                dict(chart_id='phira:a', audio_sha256='a' * 64, mode='phira', split='val',
                     canonical_sha256='canon-a'),
                dict(chart_id='phira:b', audio_sha256='a' * 64, mode='phira', split='val',
                     canonical_sha256='canon-b'),
            ]
            records = [dict(split='val', chart_index=0, chart_id='phira:a', component='a',
                audio_sha256='a' * 64, mode='phira', controls=np.zeros((7, 6), np.float32),
                request=dict(mode='phira', start_us=8_000_000, end_us=16_000_000,
                             duration_us=32_000_000, known_carry=[]))]
            data = [arrays(500_000), arrays(750_000)]

            def _arrays(self, chart_index):
                return None, self.data[chart_index]

            def targets(self, index):
                return []

            def sequence(self, index):
                request = event_request(self.records[index]['request'])
                return request_sequence(self, index, request, make_vocabulary({}),
                                        events=self.targets(index))

            def row(self, index, controls=None):
                local = 100
                times = np.arange(local) * .04 - 4 + .02
                mel = np.arange(local * 4) * .01 - 4 + .005
                return dict(inputs=dict(
                    local=np.ones((2, local, 1, 4), np.float32),
                    local_times=times.astype(np.float32), local_valid=np.ones(local, bool),
                    mel=np.ones((local * 4, 2), np.float32),
                    mel_times=mel.astype(np.float32), mel_valid=np.ones(local * 4, bool),
                    song=np.ones((6, 4), np.float32), song_times=np.zeros(6, np.float32),
                    song_valid=np.ones(6, bool), reference=np.zeros((1, 12), np.float32),
                    reference_times=np.zeros(1, np.float32), reference_valid=np.ones(1, bool),
                    controls=np.zeros((7, 6), np.float32), mode=np.asarray(1, np.int64)),
                    sequence=self.sequence(index))

        return Panel()

    def test_enrichment_accepts_real_batched_validation_inputs(self):
        from beatfcn.train.heldout_evaluation import (evaluate_validation,
            make_validation_batch, validation_enrichment)

        panel = self._batched_panel()
        with tempfile.TemporaryDirectory() as folder:
            table_path = Path(folder) / 'timing.json'
            table_path.write_text(json.dumps(dict(schema='chart-timing-table-v1',
                charts={'phira:a': {'status': 'valid', 'valid': True,
                                    'segments': [[0, 500_000, 4]]}})))
            plan = dict(config={'onset_head': False, 'beat_features': True, 'mel_bins': 2},
                seed=7, validation_indices=[0], counterfactual_cell_us=100_000,
                counterfactual_curve_cell_us=2_000_000,
                charter_timing={'path': str(table_path)},
                history_context=dict(p=.5),
                alternative_context=dict(p=.5))
            batch = make_validation_batch(panel, plan, 'cpu')
            inputs, _ = batch([0])
            self.assertEqual(tuple(inputs['mel_times'].shape), (1, 400))
            self.assertEqual(tuple(inputs['reference'].shape), (1, 1, 12))
            enrich = validation_enrichment(panel, plan)
            enriched = enrich(0, panel.records[0], dict(inputs))
            self.assertEqual(tuple(enriched['beat'].shape), (1, 400, 12))
            self.assertTrue(bool((enriched['beat'][0, :, 11] == 1).all()))
            self.assertEqual(enriched['reference'].ndim, 3)
            self.assertEqual(enriched['reference'].shape[0], 1)
            self.assertEqual(enriched['reference_times'].ndim, 2)
            self.assertEqual(enriched['reference_times'].shape[0], 1)
            self.assertEqual(enriched['reference_valid'].ndim, 2)
            self.assertEqual(enriched['reference_valid'].shape[0], 1)
            self.assertEqual(enriched['reference_valid'].dtype, torch.bool)

            class ShapeCheckingModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.value = torch.nn.Parameter(torch.tensor(2.0))

                def forward(self, inputs, sequence, return_aux=False):
                    b = inputs['mel_times'].shape[0]
                    self.assert_batch_dim(inputs, b)
                    return self.value

                @staticmethod
                def assert_batch_dim(inputs, b):
                    if tuple(inputs['beat'].shape) != (b, inputs['mel_times'].shape[1], 12):
                        raise AssertionError('beat lost its batch dimension')
                    if inputs['reference'].ndim != 3 or inputs['reference'].shape[0] != b:
                        raise AssertionError('reference lost its batch dimension')
                    if inputs['reference_times'].ndim != 2 or inputs['reference_times'].shape[0] != b:
                        raise AssertionError('reference_times lost its batch dimension')
                    if inputs['reference_valid'].ndim != 2 or inputs['reference_valid'].shape[0] != b:
                        raise AssertionError('reference_valid lost its batch dimension')
                    torch.cat((torch.zeros(b, 1, 12), inputs['reference']), 1)

            curve = dict(intensity=np.zeros((1, 3), dtype=float),
                         intensity_times=np.zeros(1, dtype=float),
                         intensity_valid=np.ones(1, dtype=bool))
            with patch.object(he, 'event_loss', side_effect=lambda logits, sequence: logits), \
                 patch.object(he, 'diagnostic_density_curves',
                              return_value=(curve, curve, curve)):
                point = evaluate_validation(ShapeCheckingModel(), panel, plan,
                    device='cpu', batch=batch)
            self.assertEqual(len(point['val']), 1)
            self.assertAlmostEqual(point['val'][0]['request_ce'], 2.0)
            # Empty dicts mean defaults (enabled), not falsy/off.
            empty_plan = dict(plan, history_context={}, alternative_context={})
            empty_plan.pop('charter_timing')
            enrich_empty = validation_enrichment(panel, empty_plan)
            self.assertIsNotNone(enrich_empty)
            base, _ = batch([0])
            enriched = enrich_empty(0, panel.records[0], dict(base))
            self.assertIn('reference', enriched)
            self.assertGreater(enriched['reference'].shape[1], 1)

    def test_validation_batch_uses_default_empty_onset_supervision(self):
        from beatfcn.train.heldout_evaluation import make_validation_batch
        panel = self._batched_panel()
        plan = dict(config={'onset_head': True, 'mel_bins': 2},
                    seed=7, validation_indices=[0], counterfactual_cell_us=100_000,
                    counterfactual_curve_cell_us=2_000_000)
        batch = make_validation_batch(panel, plan, 'cpu')
        _, sequence = batch([0])
        self.assertIn('onset_targets', sequence)
        self.assertIn('onset_valid', sequence)

    def test_enrichment_draws_with_phrase_condition_key_and_fixed_draw_zero(self):
        from beatfcn.train.counterfactual_exposure import phrase_key_map
        from beatfcn.train.heldout_evaluation import validation_enrichment

        arrays = dict(
            onset_us=np.array([1_000_000, 9_000_000, 17_000_000], np.int64),
            end_us=np.array([1_000_000, 9_000_000, 17_000_000], np.int64),
            kind=np.zeros(3, np.int64), lane=np.full(3, -1, np.int64))
        charts = [
            dict(chart_id='phira:a', audio_sha256='a' * 64, mode='phira', split='val',
                 canonical_sha256='canon-a', phrase_bounds=[16_000_000]),
            dict(chart_id='phira:b', audio_sha256='a' * 64, mode='phira', split='val',
                 canonical_sha256='canon-b'),
        ]
        records = []
        for start in (0, 8_000_000, 16_000_000):
            records.append(dict(
                split='val', chart_index=0, chart_id='phira:a',
                audio_sha256='a' * 64, mode='phira',
                controls=np.zeros((7, 6), np.float32),
                request=dict(mode='phira', start_us=start, end_us=start + 8_000_000,
                             duration_us=32_000_000, known_carry=[], copy_times=[])))
        records.append(dict(records[0], chart_index=1, chart_id='phira:b'))

        class Panel:
            pass
        panel = Panel()
        panel.charts, panel.records = charts, records
        panel._arrays = lambda chart_index: (None, arrays)

        keys = phrase_key_map(panel.records[:3], range(3), panel.charts)
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[1], keys[2])
        plan = dict(config={}, seed=7, history_context=dict(p=.5),
                    alternative_context=dict(p=.5))
        enrich = validation_enrichment(panel, plan)
        history_calls, alternative_calls = [], []
        import beatfcn.train.history_context as hc
        import beatfcn.train.alternative_context as ac
        real_history = hc.draw_history
        real_alternative = ac.draw_alternative

        def spy_history(settings, seed, request, key):
            history_calls.append((seed, request, key))
            return real_history(settings, seed, request, key)

        def spy_alternative(settings, seed, request, key):
            alternative_calls.append((seed, request, key))
            return real_alternative(settings, seed, request, key)

        inputs = {'mel_times': torch.arange(40) * .01,
                  'mel_valid': torch.ones(40, dtype=torch.bool)}
        with patch.object(hc, 'draw_history', spy_history), \
             patch.object(ac, 'draw_alternative', spy_alternative):
            for index in (0, 1):
                enrich(index, records[index], dict(inputs))
        self.assertEqual([call[1] for call in history_calls], [keys[0], keys[0]])
        self.assertEqual([call[2] for call in history_calls], [0, 0])
        self.assertEqual([call[1] for call in alternative_calls], [keys[0], keys[0]])
        self.assertEqual([call[2] for call in alternative_calls], [0, 0])
        self.assertEqual([call[0] for call in history_calls], [7, 7])
        with patch.object(hc, 'draw_history', spy_history):
            enrich(2, records[2], dict(inputs))
        self.assertEqual(history_calls[-1][1], keys[2])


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
