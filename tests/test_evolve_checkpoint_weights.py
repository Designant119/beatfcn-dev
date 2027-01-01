from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from beatfcn.model.full_event_model import FullEventConfig, FullEventModel
from beatfcn.train.exposure_loader import checkpoint_weights


def tiny_config():
    return FullEventConfig(d=16, heads=2, kv_heads=1, ffn=24, encoder_layers=1,
                           decoder_layers=2, tap_dim=8, taps=1, bands=1,
                           dropout=0., mel_bins=128, intensity_dim=3)


class EvolveCheckpointWeightsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.config = tiny_config()
        self.raw = FullEventModel(self.config).state_dict()
        self.ema = FullEventModel(self.config).state_dict()
        self.assertFalse(torch.equal(self.raw['output.weight'], self.ema['output.weight']))
        self.evolved = dict(schema='beatfcn.evolve-checkpoint.v1', config=asdict(self.config),
                            vocabulary={}, weights='ema', model=self.ema, raw=self.raw,
                            ema=dict(decay=.9, updates=3), updates=12)

    def test_evolve_checkpoint_selects_ema_from_model_and_raw_from_raw(self):
        state = checkpoint_weights(self.evolved, 'ema')
        self.assertTrue(all(torch.equal(v, self.ema[k]) for k, v in state.items()))
        state = checkpoint_weights(self.evolved, 'raw')
        self.assertTrue(all(torch.equal(v, self.raw[k]) for k, v in state.items()))

    def test_standard_checkpoint_layout_is_unchanged(self):
        standard = dict(config=asdict(self.config), vocabulary={}, model=self.raw,
                        ema=dict(decay=.9, updates=3, model=self.ema))
        self.assertTrue(all(torch.equal(v, self.ema[k]) for k, v in checkpoint_weights(standard, 'ema').items()))
        self.assertTrue(all(torch.equal(v, self.raw[k]) for k, v in checkpoint_weights(standard, 'raw').items()))
        with self.assertRaisesRegex(ValueError, 'no EMA state'):
            checkpoint_weights(dict(model=self.raw), 'ema')
        with self.assertRaisesRegex(ValueError, 'no raw weights'):
            checkpoint_weights(dict(schema='beatfcn.evolve-checkpoint.v1', model=self.ema), 'raw')

    def test_benchmark_checkpoint_setup_loads_both_evolve_weight_choices(self):
        from scripts import run_continuation_benchmark as cb
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root/'step-000012.pt'
            torch.save(self.evolved, checkpoint)
            tape = root/'tape.json'
            tape.write_text('{"complete": true}')
            tape_sha = __import__('hashlib').sha256(tape.read_bytes()).hexdigest()
            plan = root/'plan.json'
            plan.write_text(json.dumps(dict(id='p', config=asdict(self.config), vocabulary={},
                                            tape='tape.json', inputs_sha256={'tape.json': tape_sha},
                                            mel_normalization='none',
                                            counterfactual_cell_us=100_000)))
            for choice, expected in (('ema', self.ema), ('raw', self.raw)):
                args = SimpleNamespace(plan=plan, checkpoint=checkpoint, root=root,
                                       device='cpu', weights=choice,
                                       allow_legacy_plan_window=True)
                with patch('beatfcn.train.training_panel.build_training_panel', return_value=object()):
                    with self.assertWarnsRegex(RuntimeWarning, 'Legacy evolve checkpoint'):
                        model, _, identity, _, _ = cb.checkpoint_setup(args)
                self.assertEqual(identity['weights'], choice)
                self.assertEqual(identity['tape_sha256'], tape_sha)
                self.assertTrue(all(torch.equal(v.cpu(), expected[k]) for k, v in model.state_dict().items()))

    def test_benchmark_v2_checkpoint_run_loads_both_evolve_weight_choices(self):
        from scripts import run_benchmark_v2 as b2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root/'step-000012.pt'
            torch.save(self.evolved, checkpoint)
            plan = root/'plan.json'
            plan.write_text(json.dumps(dict(id='p', accum_steps=4)))
            teacher = root/'teacher.json'; teacher.write_text('{}')
            generation = root/'generation.json'; generation.write_text('{}')
            out = root/'runs'
            for choice, expected in (('ema', self.ema), ('raw', self.raw)):
                args = SimpleNamespace(plan=plan, checkpoint=checkpoint, root=root, device='cpu',
                                       max_wall_s=10., teacher_protocol=teacher,
                                       generation_protocol=generation, out_dir=out,
                                       max_batch_rows=4, seeds=1, field_temperature=None,
                                       charter_timing=None, onset_fusion=None, guidance=None,
                                       weights=choice, allow_legacy_plan_window=True)
                seen = {}
                def fake_screen(model, panel, spec, **kw):
                    seen['model'] = model
                    seen['update'] = kw.get('update')
                    return dict(complete=True)
                with patch('beatfcn.train.training_panel.build_training_panel', return_value=object()), \
                        patch('beatfcn.train.periodic_requirements.run_periodic_screen', fake_screen):
                    with self.assertWarnsRegex(RuntimeWarning, 'Legacy evolve checkpoint'):
                        b2.checkpoint_run(args)
                self.assertTrue(all(torch.equal(v.cpu(), expected[k]) for k, v in seen['model'].state_dict().items()))
                self.assertEqual(seen['update'], 12)

    def test_workflow_benchmark_checkpoint_model_loads_both_evolve_weight_choices(self):
        from scripts import run_workflow_benchmark as wb
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root/'step-000012.pt'
            torch.save(self.evolved, checkpoint)
            plan = root/'plan.json'
            plan.write_text(json.dumps(dict(id='p', config={}, vocabulary={}, halo_us=None,
                                            tape='tape.json', mel_normalization='none')))
            (root/'tape.json').write_text('{"complete": true}')
            for choice, expected in (('ema', self.ema), ('raw', self.raw)):
                args = SimpleNamespace(plan=plan, checkpoint=checkpoint, root=root,
                                       device='cpu', weights=choice, tape='tape.json',
                                       allow_legacy_plan_window=True)
                with patch('beatfcn.train.training_panel.build_training_panel',
                           return_value=SimpleNamespace(features=object())):
                    with self.assertWarnsRegex(RuntimeWarning, 'Legacy evolve checkpoint'):
                        model, _, identity, _, _ = wb.checkpoint_model(args)
                self.assertEqual(identity['plan_sha256'], wb.sha_file(plan))
                self.assertTrue(all(torch.equal(v.cpu(), expected[k]) for k, v in model.state_dict().items()))


if __name__ == '__main__':
    unittest.main()
