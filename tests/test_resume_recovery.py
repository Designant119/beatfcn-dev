"""Crash after an eval/benchmark report save must resume from the last full checkpoint."""
import unittest

from scripts.run_local_song_baseline import (restore_resume_report,
    resume_loader_start)


class ResumeReconciliationTests(unittest.TestCase):
    def report(self):
        return dict(plan_sha256='plan-a', updates=1000, phase='heldout_teacher_diagnostic',
                    checkpoint='inputs/run/checkpoints/step-0960.pt',
                    checkpoint_sha256='sha-960', curve=[dict(step=900), dict(step=1000)],
                    optimizer_updates=250, previous_error='old crash')

    def saved(self):
        return dict(updates=960, plan_sha256='plan-a',
                    progress=dict(plan_sha256='plan-a', updates=960, optimizer_updates=240,
                                  phase='training', checkpoint='inputs/run/checkpoints/step-0480.pt',
                                  checkpoint_sha256='sha-480', curve=[dict(step=900)]))

    def test_loader_uses_checkpoint_pointer_not_ahead_report_counter(self):
        report = self.report()
        self.assertEqual(resume_loader_start(report), 960)
        report['checkpoint'] = None
        self.assertEqual(resume_loader_start(report), 1000)

    def test_report_ahead_rolls_back_to_checkpoint_progress(self):
        report = self.report()
        restored = restore_resume_report(report, self.saved(),
            checkpoint=report['checkpoint'], checkpoint_sha=report['checkpoint_sha256'])
        self.assertEqual(restored['updates'], 960)
        self.assertEqual(restored['optimizer_updates'], 240)
        self.assertEqual([point['step'] for point in restored['curve']], [900])
        self.assertEqual(restored['checkpoint'], report['checkpoint'])
        self.assertEqual(restored['checkpoint_sha256'], report['checkpoint_sha256'])
        self.assertEqual(restored['resume_rollback'],
                         dict(report_updates=1000, checkpoint_updates=960))

    def test_matching_report_is_kept_unchanged(self):
        report = self.report()
        report['updates'] = 960
        saved = self.saved()
        self.assertIs(restore_resume_report(report, saved,
            checkpoint=report['checkpoint'], checkpoint_sha=report['checkpoint_sha256']), report)

    def test_mismatched_or_older_checkpoint_still_rejected(self):
        report = self.report()
        saved = self.saved()
        saved['updates'] = 900
        with self.assertRaisesRegex(ValueError, 'counts differ'):
            restore_resume_report(report, saved,
                checkpoint=report['checkpoint'], checkpoint_sha=report['checkpoint_sha256'])
        saved = self.saved()
        saved['updates'] = 1040
        with self.assertRaisesRegex(ValueError, 'counts differ'):
            restore_resume_report(report, saved,
                checkpoint=report['checkpoint'], checkpoint_sha=report['checkpoint_sha256'])
        report['plan_sha256'] = 'other-plan'
        with self.assertRaisesRegex(ValueError, 'counts differ'):
            restore_resume_report(report, self.saved(),
                checkpoint=report['checkpoint'], checkpoint_sha=report['checkpoint_sha256'])


if __name__ == '__main__':
    unittest.main()
