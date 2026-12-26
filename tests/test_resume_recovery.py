"""Crash after an eval/benchmark report save must resume from the last full checkpoint."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_local_song_baseline as baseline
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

    def test_resume_report_without_checkpoint_pointer_is_rejected_cleanly(self):
        # A hard kill/preemption after the first preflight save but before the
        # first full checkpoint leaves checkpoint=null and no "error" field.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root/'training.json'
            (root/'health.json').write_text(json.dumps({'passed': True}))
            (root/'features.json').write_text(json.dumps({'complete': True}))
            (root/'exposure.json').write_text(json.dumps(dict(
                steps=[dict(effective_update=1, indices=[0, 1, 2, 3])],
                pool_identity=__import__('hashlib').sha256(b'[]').hexdigest())))
            plan = dict(id='x', output=str(output), inputs_sha256={}, code_sha256={},
                health=str(root/'health.json'), features=str(root/'features.json'),
                seed=1, cpu_threads=1, steps=1, accum_steps=1, learning_rate=1e-3,
                data_contract_version=2, config=dict(d=8, heads=2, kv_heads=1, ffn=16,
                    encoder_layers=1, decoder_layers=1, tap_dim=4, taps=2, bands=1, band_slots=1),
                exposure=str(root/'exposure.json'), physical_microbatch_requests=4,
                device='cpu', max_train_wall_s=10, tape='tape.json', vocabulary={})
            plan_path = root/'plan.json'
            plan_path.write_text(json.dumps(plan))
            plan_sha = baseline.sha(plan_path)
            output.write_text(json.dumps(dict(plan_sha256=plan_sha, complete=False,
                updates=0, checkpoint=None, checkpoint_sha256=None)))

            class FakeFeatures:
                records = {}

            class FakePanel:
                records = []
                charts = []
                features = FakeFeatures()

            with patch('beatfcn.train.training_panel.build_training_panel',
                       return_value=FakePanel()):
                with self.assertRaisesRegex(ValueError, 'no complete checkpoint'):
                    baseline.run(plan_path, resume=True)


if __name__ == '__main__':
    unittest.main()
