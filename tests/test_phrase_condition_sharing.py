"""Sub-requests cut from one musical phrase share one condition configuration."""
import unittest

import numpy as np

from beatfcn.events.canonical import Event, LaneLoc
from beatfcn.train.counterfactual_exposure import build_exposure, phrase_key_map
from beatfcn.train.event_conditions import CONTROL_FIELDS
from beatfcn.train.exposure_loader import CounterfactualExposureDataset
from scripts.prepare_local_request_tape import requests_for_chart
from tests.test_alternative_context import SiblingPanel


def slots_by_epoch(exposure):
    out = {}
    for step in exposure['steps']:
        keys = step.get('occurrences', step['epochs'])
        for slot, index in enumerate(step['indices']):
            out.setdefault((step['epochs'][slot], index), []).append(
                (step, slot, keys[slot]))
    return out


class PhraseConditionSharingTests(unittest.TestCase):
    def test_dense_phrase_split_keeps_one_phrase_identity(self):
        events = [Event(f't{i}', i * 1_000, i * 1_000, 'tap', LaneLoc(0)) for i in range(5_000)]
        rows, _, _ = requests_for_chart(events, 'mania_4k', 5_100_000, 'train')
        self.assertGreater(len(rows), 1)
        self.assertEqual({(r['phrase_index'], r['phrase_start_us'], r['phrase_end_us']) for r in rows},
                         {(0, 0, 5_100_000)})

    def test_subrequests_of_one_phrase_share_treatment_edit_and_dropout(self):
        phrase_of = {0: 42, 1: 42, 2: 7, 3: 9}
        for mode_weights, mode_of in ((None, None), ({'phira': 1.0}, {i: 'phira' for i in range(4)})):
            exposure = build_exposure(list(range(4)), steps=80, seed=11,
                                      unconditional_native=False, phrase_of=phrase_of,
                                      mode_weights=mode_weights, mode_of=mode_of)
            grouped = slots_by_epoch(exposure)
            checked = 0
            for epoch in range(len(exposure['steps'])):
                a = grouped.get((epoch, 0))
                b = grouped.get((epoch, 1))
                if not a or not b:
                    continue
                self.assertEqual(len(a), len(b))
                for (sa, ka, key_a), (sb, kb, key_b) in zip(a, b):
                    self.assertEqual(key_a, key_b)
                    for field in ('treatments', 'rates', 'edit_seeds', 'unconditional',
                                  'curve_specified', 'specified_condition_fields'):
                        self.assertEqual(sa[field][ka], sb[field][kb], field)
                checked += 1
            self.assertGreater(checked, 0)

    def test_phrase_key_map_derives_phrase_from_chart_bounds_for_old_tapes(self):
        panel = SiblingPanel()
        panel.charts[0]['phrase_bounds'] = [10_000_000]
        keys = phrase_key_map(panel.records, [0, 1, 2], panel.charts)
        self.assertEqual(keys[0], keys[1])  # windows [0,8s) and [8s,16s) share phrase [0,10s)
        self.assertNotEqual(keys[1], keys[2])  # [16s,24s) is in phrase [10s,32s)

    def test_dataset_shares_level_curve_and_halo_across_phrase_subrequests(self):
        panel = SiblingPanel()
        for index in (0, 1):
            panel.records[index]['phrase_index'] = 0
            panel.records[index]['phrase_start_us'] = 0
            panel.records[index]['phrase_end_us'] = 32_000_000
        keys = phrase_key_map(panel.records, range(len(panel.records)), panel.charts)
        self.assertEqual(keys[0], keys[1])
        exposure = build_exposure(list(range(len(panel.records))), steps=8, seed=5,
                                  phrase_of=keys)
        dataset = CounterfactualExposureDataset(panel, exposure, microbatch=4,
                                                level_curve={'p': 1.0},
                                                halo_range_us=[1_000_000, 2_000_000])
        density_index = CONTROL_FIELDS.index('density_notes_per_second')
        first, a0 = dataset.sample(0, 1.5, edit_seed=123, curve_specified=True,
                                   specified_fields=[density_index])
        second, a1 = dataset.sample(1, 1.5, edit_seed=123, curve_specified=True,
                                    specified_fields=[density_index])
        self.assertEqual(a0['halo_us'], a1['halo_us'])
        self.assertTrue(a0.get('level_curve') and a1.get('level_curve'))
        self.assertEqual(a0['level_density'], a1['level_density'])
        np.testing.assert_array_equal(first['inputs']['controls'], second['inputs']['controls'])
        np.testing.assert_allclose(first['inputs']['intensity'], second['inputs']['intensity'])


if __name__ == '__main__':
    unittest.main()
