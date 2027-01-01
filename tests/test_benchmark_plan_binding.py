from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from beatfcn.model.full_event_model import FullEventConfig
from beatfcn.train.checkpoint_resume import validate_checkpoint_plan


class BenchmarkPlanBindingTests(unittest.TestCase):
    def fixture(self):
        plan = dict(id='p', config={}, vocabulary={}, halo_us=4_000_000)
        saved = dict(plan_sha256='plan-sha', config=asdict(FullEventConfig()),
                     vocabulary={}, progress=dict(halo_us=4_000_000), updates=8)
        return saved, plan

    def test_matching_plan_and_explicit_default_halo_pass(self):
        saved, plan = self.fixture()
        validate_checkpoint_plan(saved, plan, 'plan-sha')
        plan['halo_us'] = None
        saved['progress']['halo_us'] = None
        validate_checkpoint_plan(saved, plan, 'plan-sha')

    def test_standard_checkpoint_mismatches_are_rejected(self):
        saved, plan = self.fixture()
        with self.assertRaisesRegex(ValueError, 'exact --plan'):
            validate_checkpoint_plan(saved, plan, 'other-sha')
        saved, plan = self.fixture()
        saved['config'] = dict(saved['config'], d=12345)
        with self.assertRaisesRegex(ValueError, 'config disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')
        saved, plan = self.fixture()
        plan['vocabulary'] = dict(relative_blocks=True, tail_query=True)
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')
        saved, plan = self.fixture()
        saved['progress']['halo_us'] = 0
        with self.assertRaisesRegex(ValueError, 'halo_us disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')

    def test_legacy_config_missing_later_defaults_matches_in_all_binders(self):
        saved, plan = self.fixture()
        for key in ('beat_features', 'onset_head', 'timed_intensity'):
            saved['config'].pop(key, None)
        validate_checkpoint_plan(saved, plan, 'plan-sha')
        from scripts.run_workflow_benchmark import validate_checkpoint_plan as workflow_bind
        from scripts.export_final_model import validate_plan_binding
        workflow_bind(saved, plan, 'plan-sha')
        validate_plan_binding(saved, plan, 'plan-sha')
        saved['config']['dropout'] = .5
        with self.assertRaisesRegex(ValueError, 'config disagrees'):
            validate_checkpoint_plan(saved, plan, 'plan-sha')

    def test_evolve_checkpoint_checks_only_vocabulary(self):
        plan = dict(id='p', config={}, vocabulary={}, halo_us=0)
        saved = dict(schema='beatfcn.evolve-checkpoint.v1', config={'d': 1},
                     vocabulary={}, updates=12)
        with self.assertRaisesRegex(ValueError, 'allow-legacy-plan-window'):
            validate_checkpoint_plan(saved, plan, 'any-plan-sha')
        with self.assertWarnsRegex(RuntimeWarning, 'metadata'):
            validate_checkpoint_plan(saved, plan, 'any-plan-sha',
                                     allow_legacy_plan_window=True)
        saved['vocabulary'] = dict(relative_blocks=True, tail_query=True)
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            validate_checkpoint_plan(saved, plan, 'any-plan-sha',
                                     allow_legacy_plan_window=True)

    def test_evolve_checkpoint_metadata_must_match_plan(self):
        plan = dict(id='p', config={}, vocabulary={}, request_window=False, halo_us=4_000_000)
        saved = dict(schema='beatfcn.evolve-checkpoint.v1', config={'d': 1},
                     vocabulary={}, updates=12, window_mode='legacy',
                     halo_us=4_000_000, base_plan_sha256='base-plan-sha',
                     base_plan_halo_us=4_000_000, halo_range_us=None,
                     song_style=None, base_plan_halo_range_us=None,
                     base_plan_song_style=None)
        validate_checkpoint_plan(saved, plan, 'base-plan-sha')
        with self.assertRaisesRegex(ValueError, 'window_mode'):
            validate_checkpoint_plan(dict(saved, window_mode='request'), plan, 'base-plan-sha')
        # A saved effective halo override is valid against the pinned base plan.
        validate_checkpoint_plan(dict(saved, halo_us=2_000_000), plan, 'base-plan-sha')
        # Legacy checkpoints without base_plan_halo_us accept the effective halo
        # with a warning when base_plan_sha256 pins the plan file.
        legacy = dict(saved, halo_us=2_000_000)
        for key in ('base_plan_halo_us', 'halo_range_us', 'song_style',
                    'base_plan_halo_range_us', 'base_plan_song_style'):
            legacy.pop(key, None)
        with self.assertWarnsRegex(RuntimeWarning, 'base_plan_halo_us'):
            validate_checkpoint_plan(legacy, plan, 'base-plan-sha')
        with self.assertRaisesRegex(ValueError, 'base_plan_sha256'):
            validate_checkpoint_plan(saved, plan, 'other-plan-sha')
        with self.assertRaisesRegex(ValueError, 'window_mode'):
            validate_checkpoint_plan(saved, dict(plan, request_window=True), 'base-plan-sha')
        with self.assertRaisesRegex(ValueError, 'halo_us'):
            validate_checkpoint_plan(saved, dict(plan, halo_us=0), 'base-plan-sha')

    def test_benchmark_v2_checkpoint_run_records_weights_and_plan_root(self):
        from unittest.mock import patch
        from scripts import run_benchmark_v2 as b2
        from beatfcn.model.full_event_codec import EventVocabulary
        from beatfcn.model.full_event_model import FullEventModel
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.manual_seed(0)
            cfg = asdict(FullEventConfig(d=8, heads=2, kv_heads=1, ffn=16,
                encoder_layers=1, decoder_layers=1, tap_dim=4, taps=2, bands=1,
                band_slots=1, dropout=0.))
            model = FullEventModel(FullEventConfig(**cfg), EventVocabulary())
            checkpoint = root / 'step-000008.pt'
            plan_path = root / 'plan.json'
            plan_path.write_text(json.dumps(dict(id='p', config=cfg, vocabulary={},
                halo_us=4_000_000, tape='tape.json', mel_normalization='none',
                accum_steps=4, inputs_sha256={}), indent=1))
            plan_sha = __import__('hashlib').sha256(plan_path.read_bytes()).hexdigest()
            torch.save(dict(plan_sha256=plan_sha, config=cfg, vocabulary={},
                model=model.state_dict(), ema=dict(decay=.999, model=model.state_dict()),
                progress=dict(halo_us=4_000_000), updates=8), checkpoint)
            teacher = root/'teacher.json'; teacher.write_text('{}')
            generation = root/'generation.json'; generation.write_text('{}')
            args = SimpleNamespace(plan=plan_path, checkpoint=checkpoint, root=root,
                device='cpu', max_wall_s=10., teacher_protocol=teacher,
                generation_protocol=generation, out_dir=root/'runs',
                max_batch_rows=4, seeds=1, field_temperature=None,
                charter_timing=None, onset_fusion=None, guidance=None, weights='ema')
            seen = {}
            def fake_screen(model, panel, plan, *, root, device, update, checkpoint):
                seen.update(root=root, checkpoint=checkpoint, plan_sha256=plan.get('plan_sha256'))
                return dict(path='x.json', complete=True)
            class FakePanel:
                features = SimpleNamespace(records={})
            with patch('beatfcn.train.training_panel.build_training_panel', return_value=FakePanel()), \
                 patch('beatfcn.train.periodic_requirements.run_periodic_screen', fake_screen):
                b2.checkpoint_run(args)
            self.assertEqual(seen['root'], root)
            self.assertEqual(seen['checkpoint']['weights'], 'ema')
            self.assertEqual(seen['plan_sha256'], plan_sha)

    def test_workflow_benchmark_binds_tape_to_plan_tape(self):
        from scripts.run_workflow_benchmark import validate_tape_binding
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tape = root / 'tape.json'; tape.write_text('{"tape": 1}')
            digest = __import__('hashlib').sha256(tape.read_bytes()).hexdigest()
            plan = dict(tape='tape.json', inputs_sha256={'tape.json': digest})
            self.assertEqual(validate_tape_binding(root, 'tape.json', plan), digest)
            other = root / 'other.json'; other.write_text('{"tape": 2}')
            with self.assertRaises(SystemExit):
                validate_tape_binding(root, 'other.json', plan)

    def test_workflow_tape_binding_rejects_modified_plan_tape_with_any_key_spelling(self):
        from scripts.run_workflow_benchmark import validate_tape_binding
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tape = root/'inputs'/'tape.json'
            tape.parent.mkdir()
            tape.write_bytes(b'original')
            old = __import__('hashlib').sha256(b'original').hexdigest()
            plan = dict(tape=str(tape), inputs_sha256={'inputs/tape.json': old})
            tape.write_bytes(b'modified')
            with self.assertRaisesRegex(SystemExit, 'modified tape'):
                validate_tape_binding(root, 'inputs/tape.json', plan)
            copy = root/'copy.json'
            copy.write_bytes(b'original')
            plan2 = dict(tape=str(tape), inputs_sha256={str(tape): old})
            with self.assertRaisesRegex(SystemExit, 'modified tape'):
                validate_tape_binding(root, 'copy.json', plan2)

    def test_workflow_tape_binding_legacy_plan_requires_plan_tape_file(self):
        from scripts.run_workflow_benchmark import validate_tape_binding
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            other = root/'other.json'
            other.write_text('{"tape": 2}')
            plan = dict(tape='missing.json')
            with self.assertRaisesRegex(SystemExit, 'tape'):
                validate_tape_binding(root, 'other.json', plan)
            tape = root/'tape.json'
            tape.write_text('{"tape": 1}')
            digest = __import__('hashlib').sha256(tape.read_bytes()).hexdigest()
            plan = dict(tape='tape.json')
            self.assertEqual(validate_tape_binding(root, 'tape.json', plan), digest)
            with self.assertRaisesRegex(SystemExit, 'not the tape'):
                validate_tape_binding(root, 'other.json', plan)

    def test_continuation_checkpoint_setup_rejects_modified_plan_tape(self):
        from unittest.mock import patch
        from scripts import run_continuation_benchmark as cb
        from beatfcn.model.full_event_codec import EventVocabulary
        from beatfcn.model.full_event_model import FullEventModel
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tape = root/'inputs'/'tape.json'
            tape.parent.mkdir()
            tape.write_bytes(b'original')
            old = __import__('hashlib').sha256(b'original').hexdigest()
            torch.manual_seed(0)
            cfg = FullEventConfig(d=8, heads=2, kv_heads=1, ffn=16, encoder_layers=1,
                                  decoder_layers=1, tap_dim=4, taps=2, bands=1, band_slots=1,
                                  dropout=0.)
            model = FullEventModel(cfg, EventVocabulary())
            plan_path = root/'plan.json'
            plan_path.write_text(json.dumps(dict(
                id='p', config=asdict(cfg), vocabulary={}, halo_us=4_000_000,
                tape=str(tape), inputs_sha256={'inputs/tape.json': old},
                mel_normalization='none', accum_steps=4)))
            plan_sha = __import__('hashlib').sha256(plan_path.read_bytes()).hexdigest()
            checkpoint = root/'step-0008.pt'
            torch.save(dict(plan_sha256=plan_sha, config=asdict(cfg), vocabulary={},
                            model=model.state_dict(),
                            ema=dict(decay=.999, model=model.state_dict()),
                            progress=dict(halo_us=4_000_000), updates=8), checkpoint)
            args = SimpleNamespace(plan=plan_path, checkpoint=checkpoint, root=root,
                                   device='cpu', weights='raw')
            tape.write_bytes(b'modified')
            with patch('beatfcn.train.training_panel.build_training_panel', return_value=object()):
                with self.assertRaisesRegex(SystemExit, 'digest|tape'):
                    cb.checkpoint_setup(args)

    def test_requirement_checkpoint_eval_normalizes_tape_key(self):
        from beatfcn.train.periodic_requirements import evaluate_training_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tape = root/'inputs'/'tape.json'
            tape.parent.mkdir()
            tape.write_bytes(b'original')
            old = __import__('hashlib').sha256(b'original').hexdigest()
            protocol = root/'protocol.json'
            protocol.write_text(json.dumps(dict(tape_sha256='0'*64)))
            checkpoint = root/'step-0004.pt'
            checkpoint.write_bytes(b'weights')
            plan = dict(accum_steps=4, tape=str(tape),
                        inputs_sha256={'inputs/tape.json': old},
                        requirement_eval=dict(protocol='protocol.json',
                                              protocol_sha256=__import__('hashlib').sha256(
                                                  protocol.read_bytes()).hexdigest()))
            report = dict(updates=4, optimizer_updates=1, checkpoint='step-0004.pt',
                          checkpoint_sha256=__import__('hashlib').sha256(
                              checkpoint.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, 'different data'):
                evaluate_training_checkpoint(None, None, plan, report, root=root,
                                             device='cpu', remaining_wall_s=200)

    def test_legacy_plan_without_digest_uses_actual_tape_in_all_entries(self):
        from unittest.mock import patch
        from beatfcn.train.checkpoint_resume import (file_sha, plan_tape_digest,
                                                     validate_checkpoint_plan)
        from beatfcn.train.periodic_requirements import evaluate_training_checkpoint
        from scripts import run_continuation_benchmark as cb
        from beatfcn.model.full_event_codec import EventVocabulary
        from beatfcn.model.full_event_model import FullEventModel
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tape = root/'tape.json'
            tape.write_text('{"complete": true}')
            digest = file_sha(tape)
            plan = dict(tape='tape.json')
            self.assertEqual(plan_tape_digest(root, plan), digest)
            with self.assertRaisesRegex(ValueError, 'tape'):
                plan_tape_digest(root, dict(tape='missing.json'))
            torch.manual_seed(0)
            cfg = FullEventConfig(d=8, heads=2, kv_heads=1, ffn=16, encoder_layers=1,
                                  decoder_layers=1, tap_dim=4, taps=2, bands=1,
                                  band_slots=1, dropout=0.)
            model = FullEventModel(cfg, EventVocabulary())
            plan_path = root/'plan.json'
            plan_path.write_text(json.dumps(dict(
                id='p', config=asdict(cfg), vocabulary={}, halo_us=4_000_000,
                tape='tape.json', mel_normalization='none', accum_steps=4)))
            plan_sha = __import__('hashlib').sha256(plan_path.read_bytes()).hexdigest()
            checkpoint = root/'step-0008.pt'
            torch.save(dict(plan_sha256=plan_sha, config=asdict(cfg), vocabulary={},
                model=model.state_dict(), ema=dict(decay=.999, model=model.state_dict()),
                progress=dict(halo_us=4_000_000), updates=8), checkpoint)
            args = SimpleNamespace(plan=plan_path, checkpoint=checkpoint, root=root,
                                   device='cpu', weights='raw')
            with patch('beatfcn.train.training_panel.build_training_panel',
                       return_value=object()):
                _, _, identity, _, _ = cb.checkpoint_setup(args)
            self.assertEqual(identity['tape_sha256'], digest)
            # Requirement eval accepts the legacy plan too, binding to actual tape bytes.
            protocol = root/'protocol.json'
            protocol.write_text(json.dumps(dict(tape_sha256=digest)))
            report = dict(updates=8, optimizer_updates=2, checkpoint='step-0008.pt',
                          checkpoint_sha256=file_sha(checkpoint), plan_sha256='ab'*32)
            req_plan = dict(accum_steps=4, tape=str(tape),
                            requirement_eval=dict(protocol='protocol.json',
                                protocol_sha256=file_sha(protocol),
                                history_dir='req', output='req/latest.json',
                                max_wall_s=200))
            def fake_screen(*args, **kwargs):
                kwargs['output'].write_text(json.dumps(dict(summary={}, all_cases_measured=True)))
                return dict(summary={}, all_cases_measured=True)
            with patch('beatfcn.train.periodic_requirements.run_requirement_screen',
                       side_effect=fake_screen):
                metadata = evaluate_training_checkpoint(None, None, req_plan, report,
                                                        root=root, device='cpu',
                                                        remaining_wall_s=200)
            self.assertTrue(Path(metadata['path']).is_file())

    def test_periodic_screen_checks_protocol_tape_for_legacy_plan(self):
        from beatfcn.train.checkpoint_resume import file_sha
        from beatfcn.train.periodic_requirements import run_periodic_screen
        from tests.test_benchmark_v2 import fixture
        model, panel = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tape = root/'tape.json'; tape.write_text('{"tape": 1}')
            digest = file_sha(tape)
            (root/'teacher.json').write_text(json.dumps(dict(tape_sha256='0'*64)))
            (root/'generation.json').write_text(json.dumps(dict(tape_sha256=digest)))
            plan = dict(tape='tape.json', benchmark_v2=dict(
                every_optimizer_updates=10, max_wall_s=120,
                teacher_protocol='teacher.json',
                teacher_protocol_sha256=file_sha(root/'teacher.json'),
                generation_protocol='generation.json',
                generation_protocol_sha256=file_sha(root/'generation.json'),
                history_dir='bench', latest_output='bench/latest.json'))
            with self.assertRaisesRegex(ValueError, 'different data'):
                run_periodic_screen(model, panel, plan, root=root, device='cpu',
                                    update=20, checkpoint=dict(path='x.pt', sha256='ab'*32))
            (root/'teacher.json').write_text(json.dumps(dict(tape_sha256=digest)))
            plan['benchmark_v2']['teacher_protocol_sha256'] = file_sha(root/'teacher.json')
            tape.unlink()
            with self.assertRaisesRegex(ValueError, 'tape'):
                run_periodic_screen(model, panel, plan, root=root, device='cpu',
                                    update=20, checkpoint=dict(path='x.pt', sha256='ab'*32))

    def test_periodic_screen_requires_protocol_tape_sha256(self):
        from beatfcn.train.checkpoint_resume import file_sha
        from beatfcn.train.periodic_requirements import run_periodic_screen
        from tests.test_benchmark_v2 import fixture
        model, panel = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tape = root/'tape.json'; tape.write_text('{"tape": 1}')
            digest = file_sha(tape)
            for missing in ('teacher.json', 'generation.json'):
                teacher = dict(tape_sha256=digest)
                generation = dict(tape_sha256=digest)
                (teacher if missing == 'teacher.json' else generation).pop('tape_sha256')
                (root/'teacher.json').write_text(json.dumps(teacher))
                (root/'generation.json').write_text(json.dumps(generation))
                plan = dict(tape='tape.json', benchmark_v2=dict(
                    every_optimizer_updates=10, max_wall_s=120,
                    teacher_protocol='teacher.json',
                    teacher_protocol_sha256=file_sha(root/'teacher.json'),
                    generation_protocol='generation.json',
                    generation_protocol_sha256=file_sha(root/'generation.json'),
                    history_dir='bench', latest_output='bench/latest.json'))
                with self.assertRaisesRegex(ValueError, 'tape_sha256|different data'):
                    run_periodic_screen(model, panel, plan, root=root, device='cpu',
                                        update=20, checkpoint=dict(path='x.pt', sha256='ab'*32))

    def test_workflow_resume_identity_includes_weights(self):
        from scripts.run_workflow_benchmark import resume_identity_matches
        identity = dict(path='ckpt.pt', sha256='s', plan='p', plan_sha256='ps', weights='ema')
        decoding = dict(rule='greedy_argmax_legal')
        previous = dict(decoding=decoding, checkpoint=dict(sha256='s', weights='ema'))
        self.assertTrue(resume_identity_matches(previous, identity, decoding))
        self.assertFalse(resume_identity_matches(previous, dict(identity, weights='raw'), decoding))

    def test_both_benchmark_entry_points_reject_unrelated_plan(self):
        from scripts import run_benchmark_v2 as b2
        from scripts import run_continuation_benchmark as cb
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root/'step-000008.pt'
            saved, _ = self.fixture()
            saved['plan_sha256'] = 'different-plan'
            torch.save(saved, checkpoint)
            plan = root/'plan.json'
            plan.write_text(json.dumps(dict(id='p', config={}, vocabulary={},
                                            halo_us=4_000_000, tape='tape.json',
                                            mel_normalization='none', accum_steps=4)))
            teacher = root/'teacher.json'; teacher.write_text('{}')
            generation = root/'generation.json'; generation.write_text('{}')
            args_b2 = SimpleNamespace(plan=plan, checkpoint=checkpoint, root=root,
                device='cpu', max_wall_s=10., teacher_protocol=teacher,
                generation_protocol=generation, out_dir=root/'runs',
                max_batch_rows=4, seeds=1, field_temperature=None,
                charter_timing=None, onset_fusion=None, guidance=None, weights='raw')
            with self.assertRaisesRegex(SystemExit, 'exact --plan'):
                b2.checkpoint_run(args_b2)
            args_cb = SimpleNamespace(plan=plan, checkpoint=checkpoint, root=root,
                                      device='cpu', weights='raw')
            with self.assertRaisesRegex(SystemExit, 'exact --plan'):
                cb.checkpoint_setup(args_cb)

    def test_both_benchmark_entry_points_reject_evolve_window_halo_mismatch(self):
        from scripts import run_benchmark_v2 as b2
        from scripts import run_continuation_benchmark as cb
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root/'step-000008.pt'
            torch.save(dict(schema='beatfcn.evolve-checkpoint.v1', config={},
                vocabulary={}, window_mode='legacy', halo_us=4_000_000,
                base_plan_sha256='base', updates=8), checkpoint)
            plan = root/'plan.json'
            plan.write_text(json.dumps(dict(id='p', config={}, vocabulary={},
                request_window=True, halo_us=0, tape='tape.json',
                mel_normalization='none', accum_steps=4)))
            teacher = root/'teacher.json'; teacher.write_text('{}')
            generation = root/'generation.json'; generation.write_text('{}')
            args_b2 = SimpleNamespace(plan=plan, checkpoint=checkpoint, root=root,
                device='cpu', max_wall_s=10., teacher_protocol=teacher,
                generation_protocol=generation, out_dir=root/'runs',
                max_batch_rows=4, seeds=1, field_temperature=None,
                charter_timing=None, onset_fusion=None, guidance=None, weights='raw')
            with self.assertRaisesRegex(SystemExit, 'window_mode'):
                b2.checkpoint_run(args_b2)
            args_cb = SimpleNamespace(plan=plan, checkpoint=checkpoint, root=root,
                                      device='cpu', weights='raw')
            with self.assertRaisesRegex(SystemExit, 'window_mode'):
                cb.checkpoint_setup(args_cb)

    def test_legacy_evolve_checkpoint_requires_opt_in_in_eval_entries(self):
        from unittest.mock import patch
        from scripts import run_benchmark_v2 as b2
        from scripts import run_continuation_benchmark as cb
        from scripts import run_workflow_benchmark as wb
        from beatfcn.model.full_event_codec import EventVocabulary
        from beatfcn.model.full_event_model import FullEventModel
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tape = root/'tape.json'; tape.write_text('{"tape": 1}')
            tape_sha = __import__('hashlib').sha256(tape.read_bytes()).hexdigest()
            torch.manual_seed(0)
            cfg = FullEventConfig(d=8, heads=2, kv_heads=1, ffn=16, encoder_layers=1,
                                  decoder_layers=1, tap_dim=4, taps=2, bands=1,
                                  band_slots=1, dropout=0.)
            model = FullEventModel(cfg, EventVocabulary())
            plan_path = root/'plan.json'
            plan_path.write_text(json.dumps(dict(
                id='p', config=asdict(cfg), vocabulary={}, halo_us=4_000_000,
                tape='tape.json', inputs_sha256={'tape.json': tape_sha},
                mel_normalization='none', accum_steps=4)))
            checkpoint = root/'step-000012.pt'
            torch.save(dict(schema='beatfcn.evolve-checkpoint.v1', config=asdict(cfg),
                vocabulary={}, weights='ema', model=model.state_dict(), raw=model.state_dict(),
                ema=dict(decay=.9, updates=3), updates=12, init='base.pt'), checkpoint)
            (root/'teacher.json').write_text('{}')
            (root/'generation.json').write_text('{}')
            args = SimpleNamespace(plan=plan_path, checkpoint=checkpoint, root=root,
                                   device='cpu', weights='ema', max_wall_s=10.,
                                   tape='tape.json', teacher_protocol=root/'teacher.json',
                                   generation_protocol=root/'generation.json',
                                   out_dir=root/'runs', max_batch_rows=4, seeds=1,
                                   field_temperature=None, charter_timing=None,
                                   onset_fusion=None, guidance=None)
            with patch('beatfcn.train.training_panel.build_training_panel',
                       return_value=SimpleNamespace(features=object(), records=[], charts=[])):
                with self.assertRaisesRegex(SystemExit, 'allow-legacy-plan-window'):
                    cb.checkpoint_setup(args)
                with self.assertRaisesRegex(SystemExit, 'allow-legacy-plan-window'):
                    wb.checkpoint_model(args)
                with self.assertRaisesRegex(SystemExit, 'allow-legacy-plan-window'):
                    b2.checkpoint_run(args)
            args.allow_legacy_plan_window = True
            with patch('beatfcn.train.training_panel.build_training_panel',
                       return_value=SimpleNamespace(features=object(), records=[], charts=[])), \
                 patch('beatfcn.train.periodic_requirements.run_periodic_screen',
                       return_value=dict(complete=True)):
                with self.assertWarnsRegex(RuntimeWarning, 'Legacy evolve checkpoint'):
                    cb.checkpoint_setup(args)
                with self.assertWarnsRegex(RuntimeWarning, 'Legacy evolve checkpoint'):
                    wb.checkpoint_model(args)
                with self.assertWarnsRegex(RuntimeWarning, 'Legacy evolve checkpoint'):
                    b2.checkpoint_run(args)

    def test_benchmark_uses_effective_halo_from_validated_spec_override(self):
        from unittest.mock import patch
        from scripts import run_benchmark_v2 as b2
        from scripts import run_continuation_benchmark as cb
        from scripts import run_workflow_benchmark as wb
        from beatfcn.model.full_event_codec import EventVocabulary
        from beatfcn.model.full_event_model import FullEventModel
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tape = root/'tape.json'; tape.write_text('{"tape": 1}')
            tape_sha = __import__('hashlib').sha256(tape.read_bytes()).hexdigest()
            torch.manual_seed(0)
            cfg = FullEventConfig(d=8, heads=2, kv_heads=1, ffn=16, encoder_layers=1,
                                  decoder_layers=1, tap_dim=4, taps=2, bands=1,
                                  band_slots=1, dropout=0.)
            model = FullEventModel(cfg, EventVocabulary())
            plan_path = root/'plan.json'
            plan_path.write_text(json.dumps(dict(
                id='p', config=asdict(cfg), vocabulary={}, halo_us=4_000_000,
                tape='tape.json', inputs_sha256={'tape.json': tape_sha},
                mel_normalization='none', accum_steps=4, request_window=False)))
            plan_sha = __import__('hashlib').sha256(plan_path.read_bytes()).hexdigest()
            checkpoint = root/'step-000012.pt'
            torch.save(dict(schema='beatfcn.evolve-checkpoint.v1', config=asdict(cfg),
                vocabulary={}, weights='ema', model=model.state_dict(), raw=model.state_dict(),
                ema=dict(decay=.9, updates=3), updates=12, init='base.pt',
                window_mode='legacy', halo_us=2_000_000, base_plan_halo_us=4_000_000,
                halo_range_us=None, song_style=None, base_plan_halo_range_us=None,
                base_plan_song_style=None, base_plan_sha256=plan_sha), checkpoint)
            seen = []
            def fake_panel(root, plan):
                seen.append(plan.get('halo_us'))
                return SimpleNamespace(features=object(), records=[], charts=[])
            args = SimpleNamespace(plan=plan_path, checkpoint=checkpoint, root=root,
                                   device='cpu', weights='ema', max_wall_s=10.,
                                   tape='tape.json',
                                   teacher_protocol=root/'teacher.json',
                                   generation_protocol=root/'generation.json',
                                   out_dir=root/'runs', max_batch_rows=4, seeds=1,
                                   field_temperature=None, charter_timing=None,
                                   onset_fusion=None, guidance=None)
            (root/'teacher.json').write_text('{}')
            (root/'generation.json').write_text('{}')
            with patch('beatfcn.train.training_panel.build_training_panel', fake_panel):
                cb.checkpoint_setup(args)
                wb.checkpoint_model(args)
                with patch('beatfcn.train.periodic_requirements.run_periodic_screen',
                           return_value=dict(complete=True)):
                    b2.checkpoint_run(args)
            self.assertEqual(seen, [2_000_000, 2_000_000, 2_000_000])


if __name__ == '__main__':
    unittest.main()
