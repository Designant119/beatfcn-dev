"""两阶段换数据续训：锁定契约、可换字段和完整 checkpoint 身份校验。"""
from copy import deepcopy
from dataclasses import asdict
import json
import tempfile
import unittest
from pathlib import Path

import torch

from beatfcn.model.full_event_codec import EventVocabulary
from beatfcn.model.full_event_model import FullEventConfig
from beatfcn.train.checkpoint_resume import (file_sha, load_stage, validate_stage,
    validate_stage_parent)


def parent_plan():
    return dict(
        id='stage1', data_contract_version=2, config={}, vocabulary={},
        autocast='bf16', optimizer={'weight_decay': .1, 'betas': [.9, .95]},
        loss={'type_weight': .1, 'z_weight': 1e-4, 'first_token_weight': 1.,
              'onset_weight': .1},
        mel_normalization='none', counterfactual_rates=[.5, 1.5, 2.],
        counterfactual_cell_us=100_000, counterfactual_relative=True,
        counterfactual_curve_cell_us=2_000_000,
        counterfactual=dict(format='counterfactual-exposure-v2',
            treatment_mix=[{'name': 'native', 'multiplier': None, 'probability': 1.}],
            treatment_assignment='iid per (request, epoch)',
            condition_dropout={'all_probability': .2, 'curve_probability': .3,
                               'control_probability': .3},
            condition_source='own actual (edited) target: 2 s achieved-density curve + '
                             'recomputed 8x6 controls',
            curve_cell_us=2_000_000, render_cell_us=100_000,
            train_requests=10, epochs=1),
        ema={'decay': .999, 'evaluate': True}, onset_supervision=None,
        seed=1, steps=8, accum_steps=4, optimizer_updates=2,
        learning_rate=1e-4,
        learning_rate_schedule={'warmup_updates': 1, 'minimum_lr': 1e-5,
                                'total_updates': 2},
        tape='tape-a.json', mert_features='features-a', exposure='exposure-a.json',
        inputs_sha256={'tape-a.json': 'hash-a'}, device='cpu',
        output='stage1-report.json', checkpoint_dir='stage1-checkpoints')


def stage_child(parent):
    child = deepcopy(parent)
    child.update(id='stage2', tape='tape-b.json', mert_features='features-b',
                 exposure='exposure-b.json', inputs_sha256={'tape-b.json': 'hash-b'},
                 seed=2, steps=24, optimizer_updates=6, learning_rate=5e-5,
                 learning_rate_schedule={'warmup_updates': 2, 'minimum_lr': 1e-5,
                                         'total_updates': 6},
                 output='stage2-report.json', checkpoint_dir='stage2-checkpoints')
    child['counterfactual'] = dict(child['counterfactual'], train_requests=200, epochs=3,
                                   realized={'changed': True})
    child['stage_from'] = dict(checkpoint='stage1-checkpoints/step-0008.pt',
                               parent_plan='stage1-plan.json',
                               sha256='checkpoint', parent_plan_sha256='parent',
                               updates=8)
    return child


def saved_stage1(parent_sha='parent'):
    return dict(
        model={'weight': torch.zeros(1)}, optimizer={'state': {}},
        config=asdict(FullEventConfig()), vocabulary=asdict(EventVocabulary()),
        ema={'decay': .999, 'updates': 2}, scaler=None,
        updates=8, progress={'updates': 8, 'optimizer_updates': 2},
        plan_sha256=parent_sha, cpu_rng='cpu-rng')


def check(plan, parent, saved, *, parent_sha='parent', checkpoint_sha='checkpoint'):
    return validate_stage(plan, parent, saved, parent_sha=parent_sha,
                          checkpoint_sha=checkpoint_sha)


class StageTransitionTests(unittest.TestCase):
    def test_stage_allows_new_data_validation_budget_and_lr(self):
        parent = parent_plan()
        child = stage_child(parent)
        validate_stage_parent(child, parent)
        self.assertEqual(check(child, parent, saved_stage1()), 8)

    def test_stage_rejects_each_locked_contract_change(self):
        changes = [
            ('config', {'config': {'dropout': .2}}),
            ('vocabulary', {'vocabulary': {'relative_blocks': True}}),
            ('autocast', {'autocast': 'fp16'}),
            ('optimizer', {'optimizer': {'weight_decay': .2, 'betas': [.9, .95]}}),
            ('loss', {'loss': {'type_weight': .2, 'z_weight': 1e-4,
                               'first_token_weight': 1., 'onset_weight': .1}}),
            ('mel_normalization', {'mel_normalization': {'path': 'stats.json', 'sha256': 'x'}}),
            ('counterfactual_rates', {'counterfactual_rates': [.5, 2.]}),
            ('counterfactual_cell_us', {'counterfactual_cell_us': 200_000}),
            ('counterfactual_relative', {'counterfactual_relative': False}),
            ('counterfactual_curve_cell_us', {'counterfactual_curve_cell_us': 1_000_000}),
            ('ema', {'ema': {'decay': .99, 'evaluate': True}}),
            ('counterfactual', {'counterfactual': dict(parent_plan()['counterfactual'],
                condition_dropout={'all_probability': .1, 'curve_probability': .3,
                                   'control_probability': .3})}),
            ('data_contract_version', {'data_contract_version': 1}),
            ('onset_supervision', {'onset_supervision': {'scope': 'core'}}),
        ]
        parent = parent_plan()
        for locked_field, change in changes:
            child = stage_child(parent)
            child.update(change)
            with self.subTest(field=locked_field):
                with self.assertRaisesRegex(ValueError, 'Stage changes locked field: ' + locked_field):
                    validate_stage_parent(child, parent)

    def test_stage_rejects_bad_identity_progress_and_weights_only(self):
        parent = parent_plan()
        child = stage_child(parent)
        cases = []
        bad = saved_stage1(); bad['plan_sha256'] = 'other'
        cases.append(('parent plan', bad, 'parent', 'checkpoint'))
        cases.append(('identity', saved_stage1(), 'parent', 'other-checkpoint'))
        bad = saved_stage1(); bad['progress'] = {'updates': 8, 'optimizer_updates': 1}
        cases.append(('optimizer boundary', bad, 'parent', 'checkpoint'))
        bad = saved_stage1(); bad['updates'] = 6; bad['progress'] = {'updates': 6, 'optimizer_updates': 1}
        cases.append(('optimizer boundary', bad, 'parent', 'checkpoint'))
        bad = saved_stage1(); bad['optimizer'] = None
        cases.append(('optimizer and RNG', bad, 'parent', 'checkpoint'))
        bad = saved_stage1(); bad['model'] = None
        cases.append(('full checkpoint', bad, 'parent', 'checkpoint'))
        for message, saved, parent_sha, checkpoint_sha in cases:
            with self.subTest(message=message, updates=saved.get('updates')):
                with self.assertRaisesRegex(ValueError, message):
                    check(child, parent, saved, parent_sha=parent_sha,
                          checkpoint_sha=checkpoint_sha)
        bad = stage_child(parent)
        bad['stage_from'] = dict(bad['stage_from'], updates=12)
        with self.assertRaisesRegex(ValueError, 'optimizer boundary'):
            check(bad, parent, saved_stage1())

    def test_stage_rejects_microbatch_change_with_dropout(self):
        parent = parent_plan()
        child = stage_child(parent)
        child['physical_microbatch_requests'] = 4
        with self.assertRaisesRegex(ValueError, 'physical_microbatch_requests.*dropout'):
            validate_stage_parent(child, parent)
        with self.assertRaisesRegex(ValueError, 'physical_microbatch_requests.*dropout'):
            check(child, parent, saved_stage1())
        child['physical_microbatch_requests'] = 2
        validate_stage_parent(child, parent)
        self.assertEqual(check(child, parent, saved_stage1()), 8)
        parent_same = parent_plan()
        parent_same['physical_microbatch_requests'] = 2
        child_same = stage_child(parent_same)
        child_same['physical_microbatch_requests'] = 2
        validate_stage_parent(child_same, parent_same)
        self.assertEqual(check(child_same, parent_same, saved_stage1()), 8)
        parent_zero = parent_plan()
        parent_zero['config'] = {'dropout': 0.}
        child_zero = stage_child(parent_zero)
        child_zero['config'] = {'dropout': 0.}
        child_zero['physical_microbatch_requests'] = 4
        validate_stage_parent(child_zero, parent_zero)
        saved = saved_stage1()
        saved['config']['dropout'] = 0.
        self.assertEqual(check(child_zero, parent_zero, saved), 8)

    def test_stage_requires_ema_and_gpu_auxiliary_state_when_plans_use_it(self):
        parent = parent_plan()
        child = stage_child(parent)
        missing_ema = saved_stage1(); missing_ema['ema'] = None
        with self.assertRaisesRegex(ValueError, 'EMA'):
            check(child, parent, missing_ema)
        gpu_parent = parent_plan()
        gpu_parent.update(device='cuda', autocast='fp16')
        gpu = stage_child(gpu_parent)
        missing_cuda = saved_stage1()
        with self.assertRaisesRegex(ValueError, 'CUDA RNG'):
            check(gpu, gpu_parent, missing_cuda)
        missing_scaler = saved_stage1(); missing_scaler['cuda_rng'] = ['gpu']
        with self.assertRaisesRegex(ValueError, 'GradScaler'):
            check(gpu, gpu_parent, missing_scaler)
        complete = saved_stage1(); complete['cuda_rng'] = ['gpu']; complete['scaler'] = {'scale': 1.}
        self.assertEqual(check(gpu, gpu_parent, complete), 8)

    def test_load_stage_verifies_hashes_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parent_path = root / 'stage1-plan.json'
            parent = parent_plan()
            parent_path.write_text(json.dumps(parent))
            checkpoint_path = root / 'stage1-checkpoints' / 'step-0008.pt'
            checkpoint_path.parent.mkdir(parents=True)
            torch.save(saved_stage1(parent_sha=file_sha(parent_path)), checkpoint_path)
            child = stage_child(parent)
            child['stage_from'] = dict(
                checkpoint='stage1-checkpoints/step-0008.pt', parent_plan='stage1-plan.json',
                sha256=file_sha(checkpoint_path), parent_plan_sha256=file_sha(parent_path),
                updates=8)
            loaded = load_stage(root, child)
            self.assertEqual(loaded['updates'], 8)
            good_checkpoint = checkpoint_path.read_bytes()
            checkpoint_path.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                load_stage(root, child)
            checkpoint_path.write_bytes(good_checkpoint)
            parent_path.write_bytes(b'changed plan')
            with self.assertRaisesRegex(ValueError, 'parent plan identity'):
                load_stage(root, child)


if __name__ == '__main__':
    unittest.main()