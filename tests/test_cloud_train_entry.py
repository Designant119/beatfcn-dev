import json
import tempfile
import unittest
from pathlib import Path

from scripts.cloud_train_entry import _prepare_plan, _rewrite


class CloudTrainEntryTests(unittest.TestCase):
    def test_rewrite_replaces_only_the_data_prefix(self):
        value = {'tape': '/data/x/tape.json', 'other': '/data2/y', 'list': ['/data/z', 1]}
        self.assertEqual(_rewrite(value, '/data', '/mnt/data'), {
            'tape': '/mnt/data/x/tape.json', 'other': '/data2/y', 'list': ['/mnt/data/z', 1]})

    def test_prepare_plan_keeps_native_data_root_untouched(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'tape.json').write_text('{}')
            (root / 'features').mkdir()
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps({
                'tape': str(root / 'tape.json'),
                'mert_features': str(root / 'features'),
                'output': str(root / 'out' / 'model.pt'),
                'checkpoint_dir': str(root / 'ckpt')}))
            plan, staged = _prepare_plan(plan_path, '/data')
            self.assertEqual(staged, plan_path)
            self.assertEqual(plan['tape'], str(root / 'tape.json'))
            # output is a file: its parent must exist. checkpoint_dir is created by the driver.
            self.assertTrue((root / 'out').is_dir())

    def test_prepare_plan_rebases_data_root_and_checks_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'tape.json').write_text('{}')
            (root / 'features').mkdir()
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps({
                'tape': '/data/tape.json',
                'mert_features': '/data/features',
                'output': '/data/out/model.pt'}))
            plan, staged = _prepare_plan(plan_path, str(root))
            self.assertEqual(staged.name, 'plan.data-root.json')
            self.assertEqual(plan['tape'], str(root / 'tape.json'))
            self.assertEqual(plan['mert_features'], str(root / 'features'))
            self.assertTrue((root / 'out').is_dir())

    def test_prepare_plan_rejects_missing_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps({
                'tape': str(root / 'missing-tape.json'),
                'mert_features': str(root / 'missing-features')}))
            with self.assertRaisesRegex(SystemExit, 'missing'):
                _prepare_plan(plan_path, '/data')


if __name__ == '__main__':
    unittest.main()
