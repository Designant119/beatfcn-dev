from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

from beatfcn.model.full_event_codec import EventVocabulary
from beatfcn.model.full_event_model import FullEventConfig, FullEventModel
from scripts import export_final_model
from scripts.export_final_model import validate_plan_binding


class ExportPlanBindingTests(unittest.TestCase):
    def fixture(self):
        plan = dict(id='p', config={}, vocabulary={}, halo_us=4_000_000)
        saved = dict(plan_sha256='plan-sha', config=asdict(FullEventConfig()),
                     vocabulary=asdict(EventVocabulary()),
                     progress=dict(halo_us=4_000_000))
        return saved, plan

    def test_matching_plan_passes(self):
        saved, plan = self.fixture()
        self.assertEqual(validate_plan_binding(saved, plan, 'plan-sha'), 4_000_000)

    def test_explicit_zero_halo_passes(self):
        saved, plan = self.fixture()
        plan['halo_us'] = 0
        saved['progress']['halo_us'] = 0
        self.assertEqual(validate_plan_binding(saved, plan, 'plan-sha'), 0)

    def test_unrelated_plan_is_rejected(self):
        saved, plan = self.fixture()
        with self.assertRaisesRegex(SystemExit, 'exact --plan'):
            validate_plan_binding(saved, plan, 'other-sha')

    def test_config_vocabulary_and_halo_mismatches_are_rejected(self):
        saved, plan = self.fixture()
        saved['config'] = dict(saved['config'], d=12345)
        with self.assertRaisesRegex(SystemExit, 'config disagrees'):
            validate_plan_binding(saved, plan, 'plan-sha')
        saved, plan = self.fixture()
        plan['vocabulary'] = dict(relative_blocks=True)
        with self.assertRaisesRegex(SystemExit, 'vocabulary disagrees'):
            validate_plan_binding(saved, plan, 'plan-sha')
        saved, plan = self.fixture()
        saved['progress']['halo_us'] = 0
        with self.assertRaisesRegex(SystemExit, 'halo_us disagrees'):
            validate_plan_binding(saved, plan, 'plan-sha')


class ExportEvolveCheckpointTests(unittest.TestCase):
    def fixture(self, tmp):
        config = FullEventConfig(d=16, heads=2, kv_heads=1, ffn=24, encoder_layers=1,
                                 decoder_layers=2, tap_dim=8, taps=1, bands=1,
                                 dropout=0., mel_bins=128, intensity_dim=3)
        torch.manual_seed(11)
        raw = FullEventModel(config).state_dict()
        ema = FullEventModel(config).state_dict()
        self.assertFalse(torch.equal(raw['output.weight'], ema['output.weight']))
        plan = Path(tmp)/'plan.json'
        plan.write_text(json.dumps(dict(id='p', config={}, vocabulary={}, request_window=True,
                                        halo_us=2_000_000, accum_steps=4,
                                        tape='missing-tape.json')))
        plan_sha = __import__('hashlib').sha256(plan.read_bytes()).hexdigest()
        checkpoint = Path(tmp)/'step-000012.pt'
        torch.save(dict(schema='beatfcn.evolve-checkpoint.v1', id='r1', config=asdict(config),
                        vocabulary={}, weights='ema', model=ema, raw=raw,
                        ema=dict(decay=.9, updates=3), updates=12, init='base.pt',
                        window_mode='request', halo_us=2_000_000,
                        base_plan_sha256=plan_sha), checkpoint)
        return checkpoint, plan, raw, ema

    def test_evolve_plan_binding_checks_metadata_and_legacy_warns(self):
        legacy = dict(schema='beatfcn.evolve-checkpoint.v1', config=dict(d=999),
                      vocabulary=asdict(EventVocabulary()))
        plan = dict(config={}, vocabulary={}, halo_us=None, request_window=False)
        with self.assertRaisesRegex(SystemExit, 'allow-legacy-plan-window'):
            validate_plan_binding(legacy, plan, 'any-sha')
        with self.assertWarnsRegex(RuntimeWarning, 'metadata'):
            self.assertEqual(validate_plan_binding(legacy, plan, 'any-sha',
                                                   allow_legacy_plan_window=True), 4_000_000)
        saved = dict(legacy, window_mode='request', halo_us=2_000_000,
                     base_plan_sha256='base-plan-sha',
                     halo_range_us=None, song_style=None,
                     base_plan_halo_us=2_000_000, base_plan_halo_range_us=None,
                     base_plan_song_style=None)
        matching = dict(plan, request_window=True, halo_us=2_000_000)
        self.assertEqual(validate_plan_binding(saved, matching, 'base-plan-sha'), 2_000_000)
        with self.assertRaisesRegex(SystemExit, 'window_mode'):
            validate_plan_binding(saved, plan, 'base-plan-sha')
        with self.assertRaisesRegex(SystemExit, 'halo_us'):
            validate_plan_binding(saved, dict(matching, halo_us=0), 'base-plan-sha')
        with self.assertRaisesRegex(SystemExit, 'base_plan_sha256'):
            validate_plan_binding(saved, matching, 'other-plan-sha')
        # Legacy checkpoints lacking base_plan_halo_us accept the saved
        # effective halo when the base plan SHA pins the plan file.
        old = dict(legacy, window_mode='request', halo_us=2_000_000,
                   base_plan_sha256='base-plan-sha')
        base_plan = dict(plan, request_window=True, halo_us=4_000_000)
        with self.assertWarnsRegex(RuntimeWarning, 'base_plan_halo_us'):
            self.assertEqual(validate_plan_binding(old, base_plan, 'base-plan-sha'),
                             2_000_000)
        with self.assertRaisesRegex(SystemExit, 'base_plan_sha256'):
            validate_plan_binding(old, base_plan, 'other-plan-sha')
        plan['vocabulary'] = dict(relative_blocks=True)
        with self.assertRaisesRegex(SystemExit, 'vocabulary disagrees'):
            validate_plan_binding(saved, plan, 'base-plan-sha')

    def test_main_exports_both_evolve_weight_choices(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, plan, raw, ema = self.fixture(tmp)
            for choice, expected in (('ema', ema), ('raw', raw)):
                out = Path(tmp)/f'final-{choice}.pt'
                argv = ['export_final_model', '--checkpoint', str(checkpoint), '--plan', str(plan),
                        '--out', str(out), '--weights', choice]
                from unittest.mock import patch
                with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()):
                    export_final_model.main()
                exported = torch.load(out, map_location='cpu', weights_only=False)
                self.assertEqual(exported['schema'], 'beatfcn.final-model.v1')
                self.assertEqual(exported['weights'], choice)
                self.assertEqual(exported['provenance']['optimizer_updates'], 12)
                self.assertEqual(exported['provenance']['exposure_steps'], 48)
                self.assertEqual(exported['provenance']['window_mode'], 'request')
                self.assertEqual(exported['provenance']['halo_us'], 2_000_000)
                self.assertTrue(all(torch.equal(exported['model'][k], expected[k].to(exported['model'][k].dtype))
                                    for k in expected))

    def test_export_records_halo_override_provenance_for_draft_song(self):
        import hashlib
        from unittest.mock import patch
        import scripts.draft_song as ds
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint, plan, raw, ema = self.fixture(tmp)
            # Rewrite the checkpoint with the base-plan halo recorded so the
            # 2s effective halo is a validated spec override of the 4s base plan.
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            saved.update(base_plan_halo_us=4_000_000, halo_range_us=None,
                         song_style=None, base_plan_halo_range_us=None,
                         base_plan_song_style=None)
            torch.save(saved, checkpoint)
            plan_doc = json.loads(plan.read_text())
            plan_doc['halo_us'] = 4_000_000
            plan.write_text(json.dumps(plan_doc))
            plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
            saved['base_plan_sha256'] = plan_sha
            torch.save(saved, checkpoint)
            out = Path(tmp)/'final.pt'
            argv = ['export_final_model', '--checkpoint', str(checkpoint), '--plan', str(plan),
                    '--out', str(out), '--weights', 'ema']
            with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()):
                export_final_model.main()
            exported = torch.load(out, map_location='cpu', weights_only=False)
            provenance = exported['provenance']
            self.assertEqual(provenance['halo_us'], 2_000_000)
            self.assertEqual(provenance['base_plan_halo_us'], 4_000_000)
            self.assertTrue(provenance['halo_us_overridden'])
            self.assertEqual(provenance['halo_us_source'], 'spec_override')
            _, identity, _ = ds.load_model(out, 'cpu')
            resolved_sha, identity = ds.reconcile_plan_identity(
                identity, plan, plan_doc)
            self.assertEqual(ds.resolved_halo_us(plan_doc, identity, resolved_sha),
                             2_000_000)
            # A modified plan file (different SHA) is still rejected.
            modified = Path(tmp)/'modified.json'
            modified.write_text(json.dumps(dict(plan_doc, halo_us=2_000_000)))
            with self.assertRaisesRegex(SystemExit, 'exact training plan'):
                ds.reconcile_plan_identity(identity, modified,
                                           json.loads(modified.read_text()))
            # A normal non-override model keeps plan-halo behavior.
            normal = dict(exported, provenance=dict(
                provenance, halo_us=4_000_000, halo_us_overridden=False,
                halo_us_source='plan'))
            normal_path = Path(tmp)/'normal.pt'
            torch.save(normal, normal_path)
            _, normal_identity, _ = ds.load_model(normal_path, 'cpu')
            sha_n, normal_identity = ds.reconcile_plan_identity(
                normal_identity, plan, plan_doc)
            self.assertEqual(ds.resolved_halo_us(plan_doc, normal_identity, sha_n),
                             4_000_000)
            with self.assertRaisesRegex(SystemExit, 'halo_us'):
                ds.validate_plan_identity(dict(normal_identity, halo_us=2_000_000),
                                          plan, plan_doc)


if __name__ == '__main__':
    unittest.main()
