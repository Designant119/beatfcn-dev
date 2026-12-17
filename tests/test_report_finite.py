"""fp16 溢出时 GradScaler 会让训练继续，report JSON 不能被 inf/nan 搞崩。"""
import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts.run_local_song_baseline import finite_or_none, write_json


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