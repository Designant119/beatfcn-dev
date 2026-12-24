import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from beatfcn.events.canonical import TYPES
from beatfcn.train.full_database import event_arrays, prepare_chart, safe_key
from beatfcn.train.same_onset_filter import RULE, cap_same_onset_mask


def phira_document(types):
    return {
        'mode': 'phira', 'source_format': 'phira', 'format_version': '1',
        'native_id': 'test-chart', 'source_sha256': 'f' * 64,
        'audio_sha256': 'a' * 64,
        'events': [
            {'event_id': f'e{i}', 'onset_us': 1_000_000, 'end_us': 1_000_000,
             'type': kind,
             'location': {'kind': 'line', 'line_id': 'rhythm', 'side': 'above', 'native_x': 0.0}}
            for i, kind in enumerate(types)
        ],
    }


class SameOnsetCapTests(unittest.TestCase):
    def test_four_or_fewer_objects_are_untouched(self):
        onsets = np.array([100, 100, 100, 100, 200, 200, 200], dtype=np.int64)
        removed, overflow = cap_same_onset_mask(onsets, np.zeros(len(onsets), int))
        self.assertFalse(removed.any())
        self.assertEqual(overflow, [])

    def test_overfull_onset_keeps_first_four_in_input_order(self):
        onsets = np.array([100] * 7, dtype=np.int64)
        # Type order deliberately differs: selection must ignore type priority.
        kinds = np.array([3, 0, 1, 2, 3, 0, 1], dtype=np.int64)
        removed, overflow = cap_same_onset_mask(onsets, kinds)
        np.testing.assert_array_equal(removed, [False, False, False, False, True, True, True])
        self.assertEqual(overflow, [(100, 7, 3)])

    def test_later_objects_are_removed_even_when_onsets_are_unsorted(self):
        # Seven objects at 900 and five at 100; input order is interleaved.
        onsets = np.array([900, 100, 900, 100, 900, 100, 900, 100, 900, 100, 900, 900], dtype=np.int64)
        removed, overflow = cap_same_onset_mask(onsets)
        np.testing.assert_array_equal(
            removed,
            [False, False, False, False, False, False, False, False, True, True, True, True])
        self.assertEqual(overflow, [(100, 5, 1), (900, 7, 3)])

    def test_exact_onset_only_and_more_than_four_removes_only_the_excess(self):
        onsets = np.array([1000] * 9 + [1001] * 4, dtype=np.int64)
        removed, overflow = cap_same_onset_mask(onsets)
        np.testing.assert_array_equal(
            removed, [False, False, False, False, True, True, True, True, True] + [False] * 4)
        self.assertEqual(overflow, [(1000, 9, 5)])

    def test_duplicate_objects_at_same_position_count_separately(self):
        # No coordinates are passed because identical objects still consume slots.
        removed, overflow = cap_same_onset_mask([5, 5, 5, 5, 5], [3, 3, 3, 3, 3])
        self.assertEqual(int(removed.sum()), 1)
        self.assertEqual(overflow, [(5, 5, 1)])

    def test_empty_input_and_invalid_arguments(self):
        removed, overflow = cap_same_onset_mask([], [])
        self.assertEqual(len(removed), 0)
        self.assertEqual(overflow, [])
        with self.assertRaises(ValueError):
            cap_same_onset_mask(np.zeros((2, 2), int))
        with self.assertRaises(ValueError):
            cap_same_onset_mask([1.5, 1.5])
        with self.assertRaises(ValueError):
            cap_same_onset_mask([1, 2], [1])
        with self.assertRaises(ValueError):
            cap_same_onset_mask([1, 2], max_events=0)
        with self.assertRaises(ValueError):
            cap_same_onset_mask([1, 2], max_events=True)


class SameOnsetDatabaseTests(unittest.TestCase):
    def test_event_arrays_caps_all_types_and_reports_removals(self):
        doc = phira_document(('drag', 'tap', 'hold', 'flick', 'drag', 'tap'))
        row = {'offset_decision': {'decision_version': 2, 'shift_ms': 0, 'c_ms': 0},
               'clock_calibration': 'verified'}
        raw, clean, removed, stats = event_arrays(doc, row)
        self.assertEqual(raw.shape, (6, 4))
        np.testing.assert_array_equal(removed, [False, False, False, False, True, True])
        np.testing.assert_array_equal(clean[:4, 2], [TYPES.index(t) for t in ('drag', 'tap', 'hold', 'flick')])
        self.assertEqual(stats['native_events'], 6)
        self.assertEqual(stats['filtered_events'], 4)
        self.assertEqual(stats['removed_events'], 2)
        self.assertEqual(stats['capped_onsets'], 1)
        self.assertEqual(stats['removed_types'], {'tap': 1, 'drag': 1})
        self.assertEqual(stats['types_after'], {'tap': 1, 'hold': 1, 'flick': 1, 'drag': 1})

    def test_prepare_chart_writes_new_closure_and_rebakes_old_rule(self):
        doc = phira_document(('tap', 'hold', 'flick', 'drag', 'tap', 'drag'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canonical = root / 'chart.json'
            canonical.write_text(json.dumps(doc))
            row = {'chart_id': 'phira:test-chart', 'audio_sha256': 'a' * 64, 'split': 'train'}
            first = prepare_chart(row, canonical, root)
            self.assertEqual(first['rule'], RULE)
            self.assertEqual(set(first['files']), {'native.npy', 'filtered.npy', 'removed.npy'})
            self.assertEqual(first['statistics']['removed_events'], 2)
            folder = root / 'targets' / safe_key(row['chart_id'] + ':' + first['canonical_sha256'])
            self.assertTrue((folder / 'removed.npy').is_file())
            # Simulate a stale derived array from the retired drag-only v2 bake.
            stale = folder / 'removed_drag.npy'
            stale.write_bytes(b'old')
            receipt_path = folder / 'receipt.json'
            prior = json.loads(receipt_path.read_text())
            prior['rule'] = {'id': 'all-events-1s-gt12-drag-only-v2'}
            receipt_path.write_text(json.dumps(prior))
            rebuilt = prepare_chart(row, canonical, root)
            self.assertEqual(rebuilt['rule']['id'], 'same-onset-keep4-json-order-v1')
            self.assertFalse(stale.exists())
            self.assertEqual(set(rebuilt['files']), {'native.npy', 'filtered.npy', 'removed.npy'})
            # A repeat call verifies and returns the committed receipt unchanged.
            self.assertEqual(prepare_chart(row, canonical, root), rebuilt)


if __name__ == '__main__':
    unittest.main()