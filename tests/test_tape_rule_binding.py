import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from beatfcn.train.same_onset_filter import RULE

ROOT = Path(__file__).resolve().parents[1]


class PhraseTapeRuleBindingTests(unittest.TestCase):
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