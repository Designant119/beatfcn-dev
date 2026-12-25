import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beatfcn.train.same_onset_filter import RULE

ROOT = Path(__file__).resolve().parents[1]


class PhraseTapeRuleBindingTests(unittest.TestCase):
    def test_tape_builders_require_hash_closure_and_keep4_arrays(self):
        from scripts.build_full_native_tape import chart_events, source_signature
        from scripts.rebuild_native_tape_mert import events_from
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'target'
            folder.mkdir()
            values = np.array([[1_000_000, 1_000_000, 0, -1]] * 5, dtype=np.int64)
            np.save(folder / 'filtered.npy', values)
            receipt = dict(rule=RULE, split='train', canonical_sha256='c' * 64, files={})
            with self.assertRaisesRegex(ValueError, 'lacks a filtered.npy sha256'):
                source_signature(folder, receipt, features_receipt_sha256='f' * 64,
                                 request_core_us=8_000_000)
            with self.assertRaisesRegex(ValueError, 'same-onset keep4'):
                chart_events(folder / 'filtered.npy', 'phira')
            archive = Path(tmp) / 'targets.npz'
            np.savez(archive, onset_us=values[:, 0], end_us=values[:, 1],
                     kind=values[:, 2].astype(np.int8), lane=values[:, 3].astype(np.int8))
            with self.assertRaisesRegex(ValueError, 'same-onset keep4'):
                events_from(str(archive), 'phira')

    def test_old_rule_source_tape_is_rejected_before_rebuilding(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp/'tape.json'
            source.write_text(json.dumps(dict(
                complete=True, failures=[], missing_charts=[], skipped=[],
                drag_policy_id='all-events-1s-gt12-drag-only-v2', charts=[])))
            features = tmp/'features'
            features.mkdir()
            output = tmp/'output'
            run = subprocess.run([sys.executable, '-m', 'scripts.rebuild_native_tape_mert',
                '--tape', str(source), '--features-dir', str(features), '--output', str(output)],
                cwd=ROOT, capture_output=True, text=True, env=os.environ.copy())
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('all-events-1s-gt12-drag-only-v2', run.stderr)
            self.assertIn(RULE['id'], run.stderr)
            self.assertFalse((output/'tape.json').exists())


if __name__ == '__main__':
    unittest.main()