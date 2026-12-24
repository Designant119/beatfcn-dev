import math
import unittest

import numpy as np

from beatfcn.train.counterfactual_exposure import build_exposure
from beatfcn.train.event_conditions import CONTROL_FIELDS
from beatfcn.train.exposure_loader import CounterfactualExposureDataset, normalize_level_curve
from tests.test_alternative_context import SiblingPanel, DURATION


def slots(exposure):
    for step in exposure['steps']:
        keys = step.get('occurrences', step['epochs'])
        for slot, index in enumerate(step['indices']):
            yield step, slot, index, keys[slot]


class LevelCurveTest(unittest.TestCase):
    def sample(self, dataset, step, slot, index):
        return dataset.sample(index, step['rates'][slot], edit_seed=step['edit_seeds'][slot],
                              curve_specified=step['curve_specified'][slot],
                              specified_fields=step['specified_condition_fields'][slot])

    def test_settings(self):
        self.assertIsNone(normalize_level_curve(None))
        self.assertEqual(normalize_level_curve({'p': .35}), {'p': .35})
        with self.assertRaises(ValueError):
            normalize_level_curve({'p': 2})
        with self.assertRaises(ValueError):
            normalize_level_curve({'q': .1})

    def test_off_and_p0_identical_and_on_gives_constant_song_level(self):
        panel = SiblingPanel()
        exposure = build_exposure(list(range(len(panel.records))), steps=60, seed=4)
        off = CounterfactualExposureDataset(panel, exposure, microbatch=4)
        zero = CounterfactualExposureDataset(panel, exposure, microbatch=4, level_curve={'p': 0.})
        on = CounterfactualExposureDataset(panel, exposure, microbatch=4, level_curve={'p': 1.})
        applied = 0
        checked_control = 0
        for step, slot, index, _ in slots(exposure):
            a, _ = self.sample(off, step, slot, index)
            b, _ = self.sample(zero, step, slot, index)
            for k in a['inputs']:
                np.testing.assert_array_equal(a['inputs'][k], b['inputs'][k])
            c, audit = self.sample(on, step, slot, index)
            if step['curve_specified'][slot]:
                applied += 1
                self.assertTrue(audit.get('level_curve'))
                rows = np.asarray(c['inputs']['intensity'])[np.asarray(c['inputs']['intensity_valid'], bool)]
                self.assertGreater(len(rows), 0)
                self.assertTrue(np.allclose(rows[:, 0], rows[0, 0]))   # one constant density level (cols 1-2 = cell times)
                from beatfcn.train.event_conditions import CONTROL_FIELDS
                density_i = CONTROL_FIELDS.index('density_notes_per_second')
                other = [i for i in range(len(CONTROL_FIELDS)) if i != density_i]
                np.testing.assert_array_equal(c['inputs']['controls'][other], a['inputs']['controls'][other])
                if density_i in step['specified_condition_fields'][slot]:
                    checked_control += 1
                    self.assertEqual(c['inputs']['controls'][density_i, 2], 1.)
                    expected = math.log1p(audit['level_density']) / math.log1p(64.)
                    self.assertAlmostEqual(float(c['inputs']['controls'][density_i, 0]), expected, places=5)
                else:
                    np.testing.assert_array_equal(c['inputs']['controls'][density_i],
                                                  a['inputs']['controls'][density_i])
                np.testing.assert_array_equal(c['sequence']['tokens'] if 'tokens' in c['sequence'] else 0,
                                              a['sequence']['tokens'] if 'tokens' in a['sequence'] else 0)
            else:
                self.assertNotIn('level_curve', audit)
        self.assertGreater(applied, 0)
        self.assertGreater(checked_control, 0)

    def test_level_density_counts_all_heads_on_multipress_chart(self):
        panel = SiblingPanel()
        a = panel.arrays[0]
        onsets = np.unique(a['onset_us'][a['kind'] == 0])
        rows = [(int(t), int(t), 0, lane) for t in onsets for lane in range(4)]
        panel.arrays[0] = {k: np.asarray([r[i] for r in rows], np.int64)
                           for i, k in enumerate(('onset_us', 'end_us', 'kind', 'lane'))}
        for record in panel.records:
            if record['chart_index'] == 0:
                start, end = record['request']['start_us'], record['request']['end_us']
                record['target_start'] = int(np.searchsorted(panel.arrays[0]['onset_us'], start))
                record['target_stop'] = int(np.searchsorted(panel.arrays[0]['onset_us'], end))
                record['request']['known_carry'] = []
        exposure = build_exposure(list(range(len(panel.records))), steps=8, seed=4)
        dataset = CounterfactualExposureDataset(panel, exposure, microbatch=4, level_curve={'p': 1.})
        index = next(i for i, row in enumerate(panel.records) if row['chart_index'] == 0)
        density_i = CONTROL_FIELDS.index('density_notes_per_second')
        sample, audit = dataset.sample(index, None, edit_seed=0, curve_specified=True,
                                       specified_fields=[density_i])
        expected = len(panel.arrays[0]['onset_us']) / (DURATION / 1e6)
        self.assertAlmostEqual(audit['level_density'], expected)
        self.assertTrue(audit['level_curve'])
        control = sample['inputs']['controls'][density_i]
        self.assertEqual(control[2], 1.)
        self.assertAlmostEqual(float(control[0]), math.log1p(expected) / math.log1p(64.), places=5)


if __name__ == '__main__':
    unittest.main()
