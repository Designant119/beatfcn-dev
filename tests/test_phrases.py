"""MERT phrase boundary picking must ignore zero/negative non-peaks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beatfcn.audio.phrases import bounds_from_features, pick_boundaries


class PickBoundariesTests(unittest.TestCase):
    def test_zero_and_negative_frames_are_not_picked_as_peaks(self):
        times = np.arange(0, 40, 0.5)
        nov = np.zeros(times.size, dtype=np.float32)
        nov[(times == 5.0) | (times == 15.0) | (times == 25.0)] = 2.0
        nov[times == 10.0] = -3.0
        picked = pick_boundaries(nov, times, min_gap_s=6.0, max_count=10)
        self.assertEqual(picked, [5.0, 15.0, 25.0])

    def test_none_count_keeps_all_separated_positive_peaks(self):
        times = np.arange(0, 200, 0.5)
        nov = np.zeros(times.size, dtype=np.float32)
        for t in range(10, 190, 10):
            nov[times == t] = 1.0 + t / 1000.0
        self.assertEqual(len(pick_boundaries(nov, times, min_gap_s=6.0, max_count=5)), 5)
        self.assertEqual(len(pick_boundaries(nov, times, min_gap_s=6.0, max_count=None)), 18)

    def test_flat_or_all_negative_novelty_has_no_boundaries(self):
        times = np.arange(0, 40, 0.5)
        self.assertEqual(pick_boundaries(np.zeros_like(times), times), [])
        self.assertEqual(pick_boundaries(-np.ones_like(times), times), [])
        sparse = np.zeros_like(times)
        sparse[times == 5.0] = 1.0
        # Positive peak fewer than max_count is returned alone, not padded with
        # zero-valued frames near the 2-4s edge band.
        self.assertEqual(pick_boundaries(sparse, times, max_count=10), [5.0])

    def test_uncapped_pick_does_not_slice_ramps_or_plateaus_at_min_gap(self):
        times = np.arange(0, 60, 0.5)
        ramp = times.astype(np.float32) * 0.1 + 0.1
        self.assertEqual(pick_boundaries(ramp, times, min_gap_s=2.0, max_count=None), [])
        plateau = np.zeros(times.size, dtype=np.float32)
        plateau[(times >= 10.0) & (times <= 18.0)] = 1.0
        self.assertEqual(pick_boundaries(plateau, times, min_gap_s=2.0, max_count=None), [18.0])


class BoundsFromFeaturesTests(unittest.TestCase):
    def write_features(self, root, frames=300, boundary=150):
        folder = root / ('a' * 64)
        folder.mkdir(parents=True)
        features = np.zeros((frames, 8), dtype=np.float32)
        features[:boundary, 0] = 1.0
        features[boundary:, 1] = 1.0
        for name in ('L12.npy', 'L23.npy'):
            np.save(folder / name, features)
        np.save(folder / 'times_s.npy', np.arange(frames, dtype=np.float32) * 0.04)
        return folder

    def test_direct_features_dir_finds_positive_interior_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_features(root)
            bounds_us, record = bounds_from_features(
                root, 'a' * 64, 12_000_000, stride=4, radius_frames=3, sigma=1.0,
                count=10, gap=1.0, direct_dir=True)
            self.assertTrue(bounds_us)
            self.assertTrue(all(2_000_000 < b < 10_000_000 for b in bounds_us))
            self.assertGreaterEqual(record['refinements'], 0)

    def test_legacy_layout_still_reads_features_subdirectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'features'
            self.write_features(root)
            bounds_us, record = bounds_from_features(
                root.parent, 'a' * 64, 12_000_000, stride=4, radius_frames=3,
                sigma=1.0, count=10, gap=1.0)
            self.assertTrue(bounds_us)
            self.assertGreater(record['pooled_frames'], 0)


if __name__ == '__main__':
    unittest.main()