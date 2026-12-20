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

    def test_rewrite_also_rewrites_path_keys_like_inputs_sha256(self):
        value = {'inputs_sha256': {'/data/tape.json': 'abc', '/other/file': 'def'},
                 '/data/token': 'xyz'}
        self.assertEqual(_rewrite(value, '/data', '/mnt/data'), {
            'inputs_sha256': {'/mnt/data/tape.json': 'abc', '/other/file': 'def'},
            '/mnt/data/token': 'xyz'})
        with self.assertRaises(ValueError):
            _rewrite({'/data/x': 1, '/mnt/data/x': 2}, '/data', '/mnt/data')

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


    def test_prepare_plan_does_not_stage_when_no_data_prefix_needs_rewrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'tape.json').write_text('{}')
            (root / 'features').mkdir()
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps({
                'tape': str(root / 'tape.json'),
                'mert_features': str(root / 'features'),
                'output': str(root / 'out' / 'model.pt')}))
            plan, staged = _prepare_plan(plan_path, str(root))
            self.assertEqual(staged, plan_path)
            self.assertFalse((root / 'plan.data-root.json').exists())

    def test_prepare_plan_rebases_data_root_and_checks_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'tape.json').write_text('{}')
            (root / 'features').mkdir()
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps({
                'tape': '/data/tape.json',
                'mert_features': '/data/features',
                'inputs_sha256': {'/data/tape.json': 'abc', '/data/features/x': 'def'},
                'output': '/data/out/model.pt'}))
            plan, staged = _prepare_plan(plan_path, str(root))
            self.assertEqual(staged.name, 'plan.data-root.json')
            self.assertEqual(plan['tape'], str(root / 'tape.json'))
            self.assertEqual(plan['mert_features'], str(root / 'features'))
            self.assertEqual(plan['inputs_sha256'], {
                str(root / 'tape.json'): 'abc', str(root / 'features' / 'x'): 'def'})
            self.assertTrue((root / 'out').is_dir())

    def test_prepare_plan_resolves_relative_inputs_against_repo(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'inputs').mkdir()
            (root / 'inputs' / 'tape.json').write_text('{}')
            (root / 'features').mkdir()
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps({
                'tape': 'inputs/tape.json', 'mert_features': 'features',
                'output': 'out/model.pt'}))
            plan, staged = _prepare_plan(plan_path, '/data', repo=root)
            self.assertEqual(staged, plan_path)
            self.assertEqual(plan['tape'], 'inputs/tape.json')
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
