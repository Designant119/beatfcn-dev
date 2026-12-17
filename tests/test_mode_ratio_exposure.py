"""生产训练暴露的 phira:mania_4k 槽位配比（默认 3:1），不能由语料大小决定。"""
import unittest

from beatfcn.train.counterfactual_exposure import build_exposure, exposure_summary
from scripts.prepare_native_counterfactual_training import mode_ratio_weights


def make_records(n_phira, n_mania):
    return ([{'mode': 'phira'}] * n_phira) + ([{'mode': 'mania_4k'}] * n_mania)


class ModeRatioWeightTests(unittest.TestCase):
    def test_balanced_pool_gets_unit_weights(self):
        records = make_records(30, 10)
        weights = mode_ratio_weights(records, list(range(len(records))))
        self.assertEqual(weights, {'mania_4k': 1.0, 'phira': 1.0})

    def test_realized_slots_stay_three_to_one_on_a_skewed_pool(self):
        records = make_records(80, 20)
        train = list(range(len(records)))
        weights = mode_ratio_weights(records, train)
        mode_of = {i: row['mode'] for i, row in enumerate(records)}
        exposure = build_exposure(train, steps=400, seed=3, mode_weights=weights, mode_of=mode_of)
        mix = exposure_summary(exposure)['mode_mix']
        self.assertAlmostEqual(mix['exposure_fraction']['phira'], 0.75, delta=0.03)
        self.assertAlmostEqual(mix['exposure_fraction']['mania_4k'], 0.25, delta=0.03)

    def test_single_mode_pool_rejects_explicit_ratio_that_needs_the_other_mode(self):
        records = make_records(20, 0)
        with self.assertRaisesRegex(ValueError, 'lacks'):
            mode_ratio_weights(records, list(range(20)))

    def test_zero_weight_mode_may_be_absent(self):
        records = make_records(20, 0)
        weights = mode_ratio_weights(records, list(range(20)), '1:0')
        self.assertEqual(weights, {'phira': 1.0})

    def test_invalid_ratios_rejected(self):
        records = make_records(10, 10)
        train = list(range(20))
        with self.assertRaises(ValueError):
            mode_ratio_weights(records, train, '3')
        with self.assertRaises(ValueError):
            mode_ratio_weights(records, train, '0:0')
        with self.assertRaises(ValueError):
            mode_ratio_weights(records, train, '-1:1')


if __name__ == '__main__':
    unittest.main()