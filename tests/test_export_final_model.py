from dataclasses import asdict
import unittest

from beatfcn.model.full_event_codec import EventVocabulary
from beatfcn.model.full_event_model import FullEventConfig
from scripts.export_final_model import validate_plan_binding


class ExportPlanBindingTests(unittest.TestCase):
    def fixture(self):
        plan = dict(id='p', config={}, vocabulary={}, halo_us=4_000_000)
        saved = dict(plan_sha256='plan-sha', config=asdict(FullEventConfig()),
                     vocabulary=asdict(EventVocabulary()),
                     progress=dict(halo_us=4_000_000))
        return saved, plan

    def test_matching_plan_passes(self):
        saved, plan = self.fixture()
        self.assertEqual(validate_plan_binding(saved, plan, 'plan-sha'), 4_000_000)

    def test_explicit_zero_halo_passes(self):
        saved, plan = self.fixture()
        plan['halo_us'] = 0
        saved['progress']['halo_us'] = 0
        self.assertEqual(validate_plan_binding(saved, plan, 'plan-sha'), 0)

    def test_unrelated_plan_is_rejected(self):
        saved, plan = self.fixture()
        with self.assertRaisesRegex(SystemExit, 'exact --plan'):
            validate_plan_binding(saved, plan, 'other-sha')

    def test_config_vocabulary_and_halo_mismatches_are_rejected(self):
        saved, plan = self.fixture()
        saved['config'] = dict(saved['config'], d=12345)
        with self.assertRaisesRegex(SystemExit, 'config disagrees'):
            validate_plan_binding(saved, plan, 'plan-sha')
        saved, plan = self.fixture()
        plan['vocabulary'] = dict(relative_blocks=True)
        with self.assertRaisesRegex(SystemExit, 'vocabulary disagrees'):
            validate_plan_binding(saved, plan, 'plan-sha')
        saved, plan = self.fixture()
        saved['progress']['halo_us'] = 0
        with self.assertRaisesRegex(SystemExit, 'halo_us disagrees'):
            validate_plan_binding(saved, plan, 'plan-sha')


if __name__ == '__main__':
    unittest.main()
