"""Explicit null halo_us in plans means the 4 s default on training/evaluation paths."""
from pathlib import Path
import unittest
from unittest.mock import patch

from beatfcn.model import features as FE
from beatfcn.train.training_panel import build_training_panel
from scripts.evaluate_local_song_checkpoint import validate_checkpoint_halo


class NullHaloPlanTests(unittest.TestCase):
    def setUp(self):
        self._halo = FE.HALO_US
        FE.set_halo_us(FE.default_halo_us())

    def tearDown(self):
        FE.set_halo_us(self._halo)

    def test_resolve_halo_maps_missing_and_null_to_default_and_preserves_zero(self):
        self.assertEqual(FE.resolve_halo_us(None), 4_000_000)
        self.assertEqual(FE.resolve_halo_us(), 4_000_000)
        self.assertEqual(FE.resolve_halo_us(0), 0)
        self.assertEqual(FE.resolve_halo_us(2_000_000), 2_000_000)

    def test_training_panel_uses_four_seconds_for_null_plan_halo(self):
        class DummyMertPanel:
            manifest = {}
            records = []

        plan = dict(halo_us=None, data_contract_version=1, legacy_replay=True,
                    mert_features='features', tape='tape.json')
        with patch('beatfcn.train.training_panel.MertRequestPanel',
                   return_value=DummyMertPanel()) as constructor:
            panel = build_training_panel(Path('.'), plan)
        self.assertIsNotNone(panel)
        self.assertEqual(constructor.call_args.kwargs, {'request_window': False})
        self.assertEqual(FE.HALO_US, 4_000_000)

    def test_checkpoint_halo_validation_treats_null_and_missing_as_default(self):
        validate_checkpoint_halo({'halo_us': None}, {})
        validate_checkpoint_halo({}, {'progress': {'halo_us': 4_000_000}})
        validate_checkpoint_halo({'halo_us': 0}, {'progress': {'halo_us': 0}})
        with self.assertRaisesRegex(ValueError, 'halo_us disagrees'):
            validate_checkpoint_halo({'halo_us': None}, {'progress': {'halo_us': 0}})
        with self.assertRaisesRegex(ValueError, 'halo_us disagrees'):
            validate_checkpoint_halo({'halo_us': 2_000_000}, {})


if __name__ == '__main__':
    unittest.main()