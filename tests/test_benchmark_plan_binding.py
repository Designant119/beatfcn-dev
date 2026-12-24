from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from beatfcn.model.full_event_model import FullEventConfig
from beatfcn.train.checkpoint_resume import validate_checkpoint_plan


class BenchmarkPlanBindingTests(unittest.TestCase):
    def fixture(self):
        plan = dict(id='p', config={}, vocabulary={}, halo_us=4_000_000)
        saved = dict(plan_sha256='plan-sha', config=asdict(FullEventConfig()),
                     vocabulary={}, progress=dict(halo_us=4_000_000), updates=8)
        return saved, plan

    def test_matching_plan_and_explicit_default_halo_pass(self):
        saved, plan = self.fixture()
        validate_checkpoint_plan(saved, plan, 'plan-sha')
        plan['halo_us'] = None
        saved['progress']['halo_us'] = None
        validate_checkpoint_plan(saved, plan, 'plan-sha')

    def test_standard_checkpoint_mismatches_are_rejected(self):
        saved, plan = self.fixture()
        with self.assertRaisesRegex(ValueError, 'exact --plan'):
            validate_checkpoint_plan(saved, plan, 'other-sha')
        saved, plan = self.fixture()
        saved['config'] = dict(saved['config'], d=12345)
        with self.assertRaisesRegex(ValueError, 'config disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')
        saved, plan = self.fixture()
        plan['vocabulary'] = dict(relative_blocks=True, tail_query=True)
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')
        saved, plan = self.fixture()
        saved['progress']['halo_us'] = 0
        with self.assertRaisesRegex(ValueError, 'halo_us disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')

    def test_evolve_checkpoint_checks_only_vocabulary(self):
        plan = dict(id='p', config={}, vocabulary={}, halo_us=0)
        saved = dict(schema='beatfcn.evolve-checkpoint.v1', config={'d': 1},
                     vocabulary={}, updates=12)
        validate_checkpoint_plan(saved, plan, 'any-plan-sha')
        saved['vocabulary'] = dict(relative_blocks=True, tail_query=True)
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            validate_checkpoint_plan(saved, plan, 'any-plan-sha')

    def test_both_benchmark_entry_points_reject_unrelated_plan(self):
        from scripts import run_benchmark_v2 as b2
        from scripts import run_continuation_benchmark as cb
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root/'step-000008.pt'
            saved, _ = self.fixture()
            saved['plan_sha256'] = 'different-plan'
            torch.save(saved, checkpoint)
            plan = root/'plan.json'
            plan.write_text(json.dumps(dict(id='p', config={}, vocabulary={},
                                            halo_us=4_000_000, tape='tape.json',
                                            mel_normalization='none', accum_steps=4)))
            teacher = root/'teacher.json'; teacher.write_text('{}')
            generation = root/'generation.json'; generation.write_text('{}')
            args_b2 = SimpleNamespace(plan=plan, checkpoint=checkpoint, root=root,
                device='cpu', max_wall_s=10., teacher_protocol=teacher,
                generation_protocol=generation, out_dir=root/'runs',
                max_batch_rows=4, seeds=1, field_temperature=None,
                charter_timing=None, onset_fusion=None, guidance=None, weights='raw')
            with self.assertRaisesRegex(SystemExit, 'exact --plan'):
                b2.checkpoint_run(args_b2)
            args_cb = SimpleNamespace(plan=plan, checkpoint=checkpoint, root=root,
                                      device='cpu', weights='raw')
            with self.assertRaisesRegex(SystemExit, 'exact --plan'):
                cb.checkpoint_setup(args_cb)


if __name__ == '__main__':
    unittest.main()