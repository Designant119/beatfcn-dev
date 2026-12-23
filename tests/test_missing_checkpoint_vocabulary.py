"""Legacy checkpoints without a vocabulary field mean the historical default layout."""
from copy import deepcopy
from dataclasses import asdict
import unittest

from beatfcn.model.full_event_codec import EventVocabulary
from beatfcn.model.full_event_model import FullEventConfig
from beatfcn.train.checkpoint_resume import validate_resume, validate_stage
from beatfcn.train.exposure_loader import checkpoint_vocabulary_matches
from scripts.evaluate_requirement_panel import build_model
from scripts.export_final_model import validate_plan_binding
from scripts.run_workflow_benchmark import validate_checkpoint_plan


NON_DEFAULT = dict(relative_blocks=True, tail_query=True)


class MissingCheckpointVocabularyTests(unittest.TestCase):
    def test_missing_field_means_default_not_skip(self):
        self.assertTrue(checkpoint_vocabulary_matches({}, {}))
        self.assertFalse(checkpoint_vocabulary_matches({}, NON_DEFAULT))

    def test_resume_rejects_missing_vocabulary_against_nondefault_plan(self):
        parent = dict(config={}, steps=300000, accum_steps=16, device='cuda',
                      seed=1, inputs_sha256={'data': 'frozen'}, loss={'type_weight': .1},
                      vocabulary=NON_DEFAULT)
        plan = dict(parent, compile_loss=True, output='new.json', max_train_wall_s=100,
                    resume_checkpoint=dict(sha256='checkpoint', parent_plan_sha256='parent'))
        saved = dict(config=asdict(FullEventConfig()), updates=1504,
                     progress=dict(updates=1504, optimizer_updates=94), optimizer={'state': {}},
                     cpu_rng='cpu', cuda_rng=['gpu'], plan_sha256='parent')
        with self.assertRaisesRegex(ValueError, 'vocabulary mismatch'):
            validate_resume(plan, parent, saved, parent_sha='parent', checkpoint_sha='checkpoint')

    def test_stage_rejects_missing_vocabulary_against_nondefault_plan(self):
        parent = dict(config={}, vocabulary=NON_DEFAULT, autocast='bf16',
                      optimizer={'weight_decay': .1, 'betas': [.9, .95]},
                      loss={'type_weight': .1, 'z_weight': 1e-4, 'first_token_weight': 1.},
                      mel_normalization='none', counterfactual_rates=[.5, 1.5, 2.],
                      counterfactual_cell_us=100_000, counterfactual_relative=True,
                      counterfactual_curve_cell_us=2_000_000,
                      counterfactual=dict(format='counterfactual-exposure-v2'),
                      ema={'decay': .999, 'evaluate': True}, onset_supervision=None,
                      seed=1, steps=8, accum_steps=4, optimizer_updates=2, learning_rate=1e-4,
                      learning_rate_schedule={'warmup_updates': 1, 'minimum_lr': 1e-5,
                                              'total_updates': 2},
                      tape='tape-a.json', mert_features='features-a', exposure='exposure-a.json',
                      inputs_sha256={'tape-a.json': 'hash-a'}, device='cpu',
                      output='stage1.json', checkpoint_dir='stage1-checkpoints')
        child = deepcopy(parent)
        child.update(id='stage2', tape='tape-b.json', mert_features='features-b',
                     exposure='exposure-b.json', inputs_sha256={'tape-b.json': 'hash-b'},
                     seed=2, steps=24, optimizer_updates=6, learning_rate=5e-5,
                     learning_rate_schedule={'warmup_updates': 2, 'minimum_lr': 1e-5,
                                             'total_updates': 6},
                     stage_from=dict(checkpoint='step.pt', parent_plan='parent.json',
                                     sha256='checkpoint', parent_plan_sha256='parent', updates=8))
        saved = dict(model={'weight': 1}, optimizer={'state': {}},
                     config=asdict(FullEventConfig()),
                     ema={'decay': .999, 'updates': 2}, scaler=None, updates=8,
                     progress={'updates': 8, 'optimizer_updates': 2},
                     plan_sha256='parent', cpu_rng='cpu-rng')
        with self.assertRaisesRegex(ValueError, 'Stage checkpoint vocabulary mismatch'):
            validate_stage(child, parent, saved, parent_sha='parent', checkpoint_sha='checkpoint')

    def test_export_and_workflow_reject_missing_vocabulary_against_nondefault_plan(self):
        plan = dict(id='p', config={}, vocabulary=NON_DEFAULT, halo_us=4_000_000)
        saved = dict(plan_sha256='plan-sha', config=asdict(FullEventConfig()),
                     progress=dict(halo_us=4_000_000))
        with self.assertRaisesRegex(SystemExit, 'vocabulary disagrees'):
            validate_plan_binding(saved, plan, 'plan-sha')
        with self.assertRaisesRegex(SystemExit, 'vocabulary disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')

    def test_requirement_eval_rejects_missing_vocabulary_against_nondefault_plan(self):
        config = dict(d=32, heads=4, kv_heads=2, ffn=48, encoder_layers=1, decoder_layers=2,
                      tap_dim=16, taps=2, bands=1, dropout=0.1, intensity_dim=3)
        plan = dict(config=config, vocabulary=NON_DEFAULT, halo_us=0)
        saved = dict(progress=dict(halo_us=0))
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            build_model(plan, saved)


if __name__ == '__main__':
    unittest.main()
