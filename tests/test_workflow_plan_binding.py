from dataclasses import asdict
import unittest

from beatfcn.model.full_event_codec import EventVocabulary
from beatfcn.model.full_event_model import FullEventConfig
from scripts.run_workflow_benchmark import validate_checkpoint_plan


class WorkflowCheckpointPlanTests(unittest.TestCase):
    def fixture(self):
        plan = dict(id='p', config={}, vocabulary={}, halo_us=4_000_000)
        saved = dict(plan_sha256='plan-sha', config=asdict(FullEventConfig()),
                     vocabulary=asdict(EventVocabulary()),
                     progress=dict(halo_us=4_000_000))
        return saved, plan

    def test_matching_plan_passes(self):
        saved, plan = self.fixture()
        validate_checkpoint_plan(saved, plan, 'plan-sha')

    def test_explicit_zero_halo_passes(self):
        saved, plan = self.fixture()
        plan['halo_us'] = 0
        saved['progress']['halo_us'] = 0
        validate_checkpoint_plan(saved, plan, 'plan-sha')

    def test_unrelated_plan_is_rejected(self):
        saved, plan = self.fixture()
        with self.assertRaisesRegex(SystemExit, 'exact --plan'):
            validate_checkpoint_plan(saved, plan, 'other-sha')

    def test_config_vocabulary_and_halo_mismatches_are_rejected(self):
        saved, plan = self.fixture()
        saved['config'] = dict(saved['config'], d=12345)
        with self.assertRaisesRegex(SystemExit, 'config disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')
        saved, plan = self.fixture()
        plan['vocabulary'] = dict(relative_blocks=True)
        with self.assertRaisesRegex(SystemExit, 'vocabulary disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')
        saved, plan = self.fixture()
        saved['progress']['halo_us'] = 0
        with self.assertRaisesRegex(SystemExit, 'halo_us disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')

    def test_evolve_metadata_is_checked_and_legacy_warns(self):
        plan = dict(id='p', config={}, vocabulary={}, request_window=False, halo_us=4_000_000)
        legacy = dict(schema='beatfcn.evolve-checkpoint.v1', config={'d': 1},
                      vocabulary={}, updates=12)
        with self.assertRaisesRegex(SystemExit, 'allow-legacy-plan-window'):
            validate_checkpoint_plan(legacy, plan, 'plan-sha')
        with self.assertWarnsRegex(RuntimeWarning, 'metadata'):
            validate_checkpoint_plan(legacy, plan, 'plan-sha',
                                     allow_legacy_plan_window=True)
        saved = dict(legacy, window_mode='legacy', halo_us=4_000_000,
                     base_plan_sha256='base-plan-sha',
                     base_plan_halo_us=4_000_000, halo_range_us=None,
                     song_style=None, base_plan_halo_range_us=None,
                     base_plan_song_style=None)
        validate_checkpoint_plan(saved, plan, 'base-plan-sha')
        with self.assertRaisesRegex(SystemExit, 'window_mode'):
            validate_checkpoint_plan(dict(saved, window_mode='request'), plan, 'base-plan-sha')
        with self.assertRaisesRegex(SystemExit, 'halo_us'):
            validate_checkpoint_plan(saved, dict(plan, halo_us=0), 'base-plan-sha')
        # A saved effective halo override is valid against the pinned base plan.
        validate_checkpoint_plan(dict(saved, halo_us=2_000_000), plan, 'base-plan-sha')
        with self.assertRaisesRegex(SystemExit, 'base_plan_sha256'):
            validate_checkpoint_plan(saved, plan, 'other-plan-sha')


if __name__ == '__main__':
    unittest.main()
