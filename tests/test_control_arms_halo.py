import unittest
from unittest.mock import patch

from beatfcn.train.event_density_drag_filter import RULE

from beatfcn.model import features as FE
from scripts.generate_control_arms import build_panel


class ControlArmsHaloTests(unittest.TestCase):
    def setUp(self):
        self.previous = FE.HALO_US

    def tearDown(self):
        FE.set_halo_us(self.previous)

    def panel(self, plan):
        calls = []

        class FakePanel:
            manifest = dict(clock_contract='native-v1', drag_policy_id=RULE['id'])
            records = []

            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))

        with patch('beatfcn.train.training_panel.MertRequestPanel', FakePanel):
            build_panel(dict(data_contract_version=2, tape='tape.json', mert_features='features', mel_normalization='none', **plan), root='repo')
        return calls[0]

    def test_control_arms_uses_plan_halo(self):
        self.panel({'halo_us': 2_000_000})
        self.assertEqual(FE.HALO_US, 2_000_000)
        self.assertEqual(FE.LOCAL_CELLS, (FE.CORE_US + 4_000_000) // FE.CELL_US)

    def test_control_arms_preserves_explicit_zero_halo(self):
        self.panel({'halo_us': 0})
        self.assertEqual(FE.HALO_US, 0)

    def test_control_arms_null_halo_resolves_to_default_four_seconds(self):
        self.panel({'halo_us': None})
        self.assertEqual(FE.HALO_US, 4_000_000)

    def test_control_arms_rejects_unaligned_halo(self):
        with self.assertRaisesRegex(ValueError, 'multiple of one 40 ms cell'):
            self.panel({'halo_us': 1_000})


if __name__ == '__main__':
    unittest.main()
