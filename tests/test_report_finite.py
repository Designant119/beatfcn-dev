"""fp16 溢出时 GradScaler 会让训练继续，report JSON 不能被 inf/nan 搞崩。"""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from types import SimpleNamespace

from scripts.run_local_song_baseline import (ROOT, checkpoint_due, checkpoint_number,
    diagnostic_density_curves, evaluation_due, existing_checkpoint_matches,
    finite_or_none, portable_path, write_json)


class PortablePathTests(unittest.TestCase):
    def test_repo_path_is_stored_relative(self):
        self.assertEqual(portable_path(ROOT / 'reports' / 'x.json'), 'reports/x.json')

    def test_production_data_path_stays_absolute(self):
        # Production checkpoint/output paths live under /data, outside the repo;
        # Path.relative_to(ROOT) used to raise right after saving the checkpoint.
        path = Path('/data/evolve/l322m-production-checkpoints/step-2000.pt')
        self.assertEqual(portable_path(path), str(path))
        self.assertEqual(ROOT / portable_path(path), path)

    def test_existing_checkpoint_reused_only_for_same_step_and_plan(self):
        import torch
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'step-9600.pt'
            torch.save({'updates': 9600, 'plan_sha256': 'plan-a'}, path)
            self.assertTrue(existing_checkpoint_matches(path, 9600, 'plan-a'))
            self.assertFalse(existing_checkpoint_matches(path, 9000, 'plan-a'))
            self.assertFalse(existing_checkpoint_matches(path, 9600, 'plan-b'))
            torch.save([1, 2, 3], path)  # readable by torch but not a checkpoint dict
            self.assertFalse(existing_checkpoint_matches(path, 9600, 'plan-a'))
            path.write_bytes(b'not a checkpoint')
            self.assertFalse(existing_checkpoint_matches(path, 9600, 'plan-a'))

    def test_checkpoint_pruning_sorts_steps_numerically_not_lexicographically(self):
        names = [Path('step-2000.pt'), Path('step-10000.pt'), Path('step-9000.pt')]
        self.assertEqual([p.name for p in sorted(names, key=lambda p: (checkpoint_number(p), p.name))],
                         ['step-2000.pt', 'step-9000.pt', 'step-10000.pt'])
        self.assertEqual(checkpoint_number(Path('light-step-0250.pt')), 250)


class FiniteReportTests(unittest.TestCase):
    def test_nonfinite_values_become_none(self):
        self.assertIsNone(finite_or_none(float('inf')))
        self.assertIsNone(finite_or_none(float('-inf')))
        self.assertIsNone(finite_or_none(float('nan')))

    def test_finite_values_are_kept_as_float(self):
        self.assertEqual(finite_or_none(3), 3.0)
        self.assertEqual(finite_or_none(1.25), 1.25)

    def test_sanitized_report_round_trips_through_write_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.json'
            before = dict(gradient_norm=float('inf'), latest_train_objective=float('nan'), ok=1.5)
            write_json(path, {key: finite_or_none(value) for key, value in before.items()})
            after = json.loads(path.read_text())
            self.assertIsNone(after['gradient_norm'])
            self.assertIsNone(after['latest_train_objective'])
            self.assertEqual(after['ok'], 1.5)
            self.assertTrue(math.isfinite(after['ok']))


class ProductionCadenceAndCurveTests(unittest.TestCase):
    def test_heavy_checkpoints_follow_checkpoint_every_not_eval_cadence(self):
        plan = dict(checkpoint_every=2000,
                    checkpoints=[2000, 4000, 6000, 8000],
                    eval_checkpoints=[1000, 2000, 3000, 4000, 6000, 8000, 9000])
        self.assertFalse(checkpoint_due(plan, 1000))
        self.assertTrue(checkpoint_due(plan, 2000))
        self.assertFalse(checkpoint_due(plan, 3000))
        self.assertTrue(checkpoint_due(plan, 4000))
        self.assertFalse(checkpoint_due(plan, 2000, stepped=False))
        self.assertTrue(evaluation_due(plan, 1000))
        self.assertTrue(evaluation_due(plan, 2000))
        self.assertFalse(evaluation_due(plan, 5000))

    def test_legacy_plan_without_eval_checkpoints_keeps_old_cadence(self):
        plan = dict(checkpoint_every=2000, checkpoints=[1000, 2000])
        self.assertTrue(checkpoint_due(plan, 1000))
        self.assertTrue(evaluation_due(plan, 1000))
        self.assertTrue(checkpoint_due(plan, 2000))
        self.assertFalse(checkpoint_due(plan, 1000, stepped=False))

    def test_diagnostic_curves_are_valid_and_mutate_only_density(self):
        events = [SimpleNamespace(onset_us=t) for t in range(8_000_000, 12_000_000, 250_000)]
        request = SimpleNamespace(start_us=8_000_000, end_us=16_000_000)
        baseline, zero, shuffled = diagnostic_density_curves(
            events, request, cell_us=100_000, curve_cell_us=2_000_000)
        self.assertEqual(baseline['intensity'].shape, (80, 3))
        self.assertTrue(baseline['intensity_valid'].all())
        self.assertTrue(zero['intensity_valid'].all())
        self.assertTrue(shuffled['intensity_valid'].all())
        self.assertTrue((zero['intensity'][:, 0] == 0).all())
        self.assertFalse(np.array_equal(baseline['intensity'][:, 0],
                                        shuffled['intensity'][:, 0]))
        np.testing.assert_array_equal(shuffled['intensity'][:, 0],
                                      baseline['intensity'][::-1, 0])
        np.testing.assert_array_equal(shuffled['intensity'][:, 1:],
                                      baseline['intensity'][:, 1:])
        np.testing.assert_array_equal(shuffled['intensity_times'],
                                      baseline['intensity_times'])


if __name__ == '__main__':
    unittest.main()