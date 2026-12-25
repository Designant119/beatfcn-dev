"""Safety guards for long training runs: rollback checkpoints and skipped updates."""
import unittest

from scripts.run_local_song_baseline import (
    MIN_FULL_CHECKPOINT_KEEP,
    record_optimizer_update_health,
    retained_checkpoint_count,
)


class TrainingSafetyGuardTests(unittest.TestCase):
    def test_positive_checkpoint_keep_has_a_three_checkpoint_floor(self):
        self.assertEqual(MIN_FULL_CHECKPOINT_KEEP, 3)
        self.assertEqual(retained_checkpoint_count({'checkpoint_keep': 1}), 3)
        self.assertEqual(retained_checkpoint_count({'checkpoint_keep': 3}), 3)
        self.assertEqual(retained_checkpoint_count({'checkpoint_keep': 5}), 5)

    def test_zero_or_missing_checkpoint_keep_still_means_keep_all(self):
        self.assertEqual(retained_checkpoint_count({}), 0)
        self.assertEqual(retained_checkpoint_count({'checkpoint_keep': 0}), 0)

    def test_skipped_amp_updates_are_recorded_and_consecutive_count_resets(self):
        report = {}
        record_optimizer_update_health(report, 12, False)
        record_optimizer_update_health(report, 16, False)
        self.assertTrue(report['last_optimizer_update_skipped'])
        self.assertEqual(report['skipped_optimizer_updates'], 2)
        self.assertEqual(report['consecutive_skipped_optimizer_updates'], 2)
        self.assertEqual(report['skipped_optimizer_update_steps'], [12, 16])

        record_optimizer_update_health(report, 20, True)
        self.assertFalse(report['last_optimizer_update_skipped'])
        self.assertEqual(report['skipped_optimizer_updates'], 2)
        self.assertEqual(report['consecutive_skipped_optimizer_updates'], 0)
        self.assertEqual(report['skipped_optimizer_update_steps'], [12, 16])

    def test_skipped_step_log_keeps_only_the_latest_fifty(self):
        report = {}
        for step in range(1, 61):
            record_optimizer_update_health(report, step, False)
        self.assertEqual(report['skipped_optimizer_updates'], 60)
        self.assertEqual(report['consecutive_skipped_optimizer_updates'], 60)
        self.assertEqual(report['skipped_optimizer_update_steps'], list(range(11, 61)))


if __name__ == '__main__':
    unittest.main()