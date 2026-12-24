import unittest
from unittest.mock import patch

from beatfcn.train.event_density_drag_filter import RULE

from scripts.generate_control_arms import build_panel


class ControlArmsPanelWindowTests(unittest.TestCase):
    def test_control_arms_forward_mert_request_window(self):
        calls = []

        class FakePanel:
            manifest = dict(clock_contract='native-v1', drag_policy_id=RULE['id'])
            records = []

            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))

        with patch('beatfcn.train.training_panel.MertRequestPanel', FakePanel):
            build_panel({'data_contract_version': 2, 'tape': 'tape.json', 'mert_features': 'features', 'mel_normalization': 'none',
                         'request_window': True}, root='repo')
        self.assertEqual(calls[0][0], ('repo', 'tape.json', 'features'))
        self.assertIs(calls[0][1]['request_window'], True)

    def test_control_arms_default_legacy_window(self):
        calls = []

        class FakePanel:
            manifest = dict(clock_contract='native-v1', drag_policy_id=RULE['id'])
            records = []

            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))

        with patch('beatfcn.train.training_panel.MertRequestPanel', FakePanel):
            build_panel({'data_contract_version': 2, 'tape': 'tape.json', 'mert_features': 'features',
                         'mel_normalization': 'none'}, root='repo')
        self.assertIs(calls[0][1]['request_window'], False)

    def test_control_arms_reject_local_request_window(self):
        with self.assertRaisesRegex(ValueError, 'requires mert_features'):
            build_panel({'data_contract_version': 2, 'tape': 'tape.json', 'features': 'features',
                         'request_window': True}, root='repo')


if __name__ == '__main__':
    unittest.main()