"""Safety guards for long training runs: rollback checkpoints and skipped updates."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_local_song_baseline import (
    MIN_FULL_CHECKPOINT_KEEP,
    archive_checkpoint,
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

    def test_archive_keeps_exactly_one_permanent_checkpoint_per_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoints = Path(tmp) / 'checkpoints'
            checkpoints.mkdir()
            archive_dir = checkpoints / 'archive'
            archive_dir.mkdir()
            old_archive = archive_dir / 'step-0005.pt'
            old_archive.write_bytes(b'old archive')
            first = checkpoints / 'step-0010.pt'
            first.write_bytes(b'first checkpoint')
            target = archive_checkpoint(
                first, {'id': 'run-a'}, 'plan-sha-a', 10, checkpoint_sha256='checkpoint-sha-10')
            self.assertEqual(target, archive_dir / 'step-0010.pt')
            self.assertEqual(target.read_bytes(), b'first checkpoint')
            self.assertFalse(old_archive.exists())
            meta = json.loads((archive_dir / 'archive.json').read_text())
            self.assertEqual(meta['plan_id'], 'run-a')
            self.assertEqual(meta['step'], 10)
            self.assertEqual(meta['sha256'], 'checkpoint-sha-10')

            second = checkpoints / 'step-0020.pt'
            second.write_bytes(b'second checkpoint')
            target = archive_checkpoint(
                second, {'id': 'run-a'}, 'plan-sha-a', 20, checkpoint_sha256='checkpoint-sha-20')
            self.assertEqual(target, archive_dir / 'step-0020.pt')
            self.assertEqual(target.read_bytes(), b'second checkpoint')
            self.assertEqual(sorted(p.name for p in archive_dir.glob('step-*.pt')),
                             ['step-0020.pt'])
            meta = json.loads((archive_dir / 'archive.json').read_text())
            self.assertEqual(meta['step'], 20)
            self.assertEqual(meta['sha256'], 'checkpoint-sha-20')


if __name__ == '__main__':
    unittest.main()