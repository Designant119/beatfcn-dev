"""fp16 溢出时 GradScaler 会让训练继续，report JSON 不能被 inf/nan 搞崩。"""
import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts.run_local_song_baseline import (ROOT, checkpoint_number,
    existing_checkpoint_matches, finite_or_none, portable_path, write_json)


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


if __name__ == '__main__':
    unittest.main()