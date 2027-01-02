from copy import deepcopy
from dataclasses import asdict
import unittest

from beatfcn.model.full_event_model import FullEventConfig
from beatfcn.train.checkpoint_resume import validate_resume


class ResumeTests(unittest.TestCase):
    def fixture(self):
        parent = dict(config={}, steps=300000, accum_steps=16, device='cuda',
                      seed=1, inputs_sha256={'data': 'frozen'}, loss={'type_weight': .1})
        plan = dict(parent, compile_loss=True, output='new.json', max_train_wall_s=100,
                    resume_checkpoint=dict(sha256='checkpoint', parent_plan_sha256='parent'))
        saved = dict(config=asdict(FullEventConfig()), updates=1504,
                     progress=dict(updates=1504, optimizer_updates=94), optimizer={'state': {}},
                     cpu_rng='cpu', cuda_rng=['gpu'], plan_sha256='parent')
        return plan, parent, saved

    def check(self, plan, parent, saved):
        return validate_resume(plan, parent, saved, parent_sha='parent', checkpoint_sha='checkpoint')

    def test_execution_changes_preserve_exact_next_exposure(self):
        self.assertEqual(self.check(*self.fixture()), 1504)

    def test_physical_microbatch_three_is_allowed(self):
        plan, parent, saved = self.fixture()
        plan['physical_microbatch_requests'] = parent['physical_microbatch_requests'] = 3
        self.assertEqual(self.check(plan, parent, saved), 1504)
        plan, parent, saved = self.fixture()
        plan['physical_microbatch_requests'] = parent['physical_microbatch_requests'] = 5
        with self.assertRaisesRegex(ValueError, 'Unsupported physical microbatch'):
            self.check(plan, parent, saved)

    def test_physical_microbatch_change_is_rejected_with_dropout(self):
        plan, parent, saved = self.fixture()
        parent['physical_microbatch_requests'] = 4
        plan['physical_microbatch_requests'] = 2
        with self.assertRaisesRegex(ValueError, 'physical_microbatch_requests.*dropout'):
            self.check(plan, parent, saved)
        # Same physical microbatch with dropout still resumes.
        plan, parent, saved = self.fixture()
        plan['physical_microbatch_requests'] = parent['physical_microbatch_requests'] = 3
        self.assertEqual(self.check(plan, parent, saved), 1504)

    def test_physical_microbatch_change_is_allowed_with_zero_dropout(self):
        for parent_mb, plan_mb in ((4, 1), (4, 2), (4, 3), (2, 8), (16, 4)):
            plan, parent, saved = self.fixture()
            config = asdict(FullEventConfig(dropout=0.))
            plan['config'] = parent['config'] = config
            saved['config'] = config
            parent['physical_microbatch_requests'] = parent_mb
            plan['physical_microbatch_requests'] = plan_mb
            self.assertEqual(self.check(plan, parent, saved), 1504)

    def test_missing_physical_microbatch_defaults_to_runner_value_two(self):
        # Parent omits the field (runner default 2); child explicit 4 is a change.
        plan, parent, saved = self.fixture()
        plan['physical_microbatch_requests'] = 4
        with self.assertRaisesRegex(ValueError, 'physical_microbatch_requests.*dropout'):
            self.check(plan, parent, saved)
        # Parent explicit 2 -> child omits (actual 2) is the same physical microbatch.
        plan, parent, saved = self.fixture()
        parent['physical_microbatch_requests'] = 2
        self.assertEqual(self.check(plan, parent, saved), 1504)
        # Parent explicit 4 -> child omits (actual 2) is rejected.
        plan, parent, saved = self.fixture()
        parent['physical_microbatch_requests'] = 4
        with self.assertRaisesRegex(ValueError, 'physical_microbatch_requests.*dropout'):
            self.check(plan, parent, saved)
        # Both omitted are equal (2), not the old default 4.
        plan, parent, saved = self.fixture()
        self.assertEqual(self.check(plan, parent, saved), 1504)

    def test_data_loss_and_optimizer_changes_are_rejected(self):
        for field in ['seed', 'loss', 'inputs_sha256', 'optimizer']:
            plan, parent, saved = self.fixture()
            plan[field] = 'changed'
            with self.assertRaisesRegex(ValueError, 'scientific field'):
                self.check(plan, parent, saved)

    def test_recipe_v2_fields_are_scientific(self):
        changes = dict(vocabulary=dict(relative_blocks=True), ema=dict(decay=.99, evaluate=True),
                       counterfactual=dict(treatment_mix=[1], condition_dropout=dict(all_probability=.5)),
                       counterfactual_curve_cell_us=500_000, onset_supervision=dict(scope='core'),
                       optimizer_updates=99, request_window=True)
        for field, value in changes.items():
            plan, parent, saved = self.fixture()
            plan[field] = value
            with self.assertRaisesRegex(ValueError, 'scientific field: '+field):
                self.check(plan, parent, saved)

    def test_default_vocabulary_spellings_are_equal_and_checkpoint_vocab_is_checked(self):
        from beatfcn.model.full_event_codec import EventVocabulary
        plan, parent, saved = self.fixture()
        plan['vocabulary'], parent['vocabulary'] = {}, None
        saved['vocabulary'] = asdict(EventVocabulary())
        self.assertEqual(self.check(plan, parent, saved), 1504)
        plan, parent, saved = self.fixture()
        plan['vocabulary'] = parent['vocabulary'] = dict(relative_blocks=True, tail_query=True)
        saved['vocabulary'] = asdict(EventVocabulary())
        with self.assertRaisesRegex(ValueError, 'vocabulary mismatch'):
            self.check(plan, parent, saved)

    def test_ema_plan_requires_ema_state(self):
        plan, parent, saved = self.fixture()
        plan['ema'] = parent['ema'] = dict(decay=.999, evaluate=True)
        with self.assertRaisesRegex(ValueError, 'EMA'):
            self.check(plan, parent, saved)
        saved['ema'] = dict(decay=.999)
        self.assertEqual(self.check(plan, parent, saved), 1504)

    def test_partial_accumulation_or_weights_only_are_rejected(self):
        plan, parent, saved = self.fixture()
        saved['updates'] = 1505
        with self.assertRaisesRegex(ValueError, 'optimizer boundary'):
            self.check(plan, parent, saved)
        plan, parent, saved = self.fixture()
        saved['optimizer'] = None
        with self.assertRaisesRegex(ValueError, 'optimizer and RNG'):
            self.check(plan, parent, saved)

    def test_wrong_parent_is_rejected(self):
        plan, parent, saved = self.fixture()
        saved['plan_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'parent plan'):
            self.check(plan, parent, saved)

    def test_legacy_config_missing_new_default_fields_is_accepted(self):
        plan, parent, saved = self.fixture()
        saved['config'] = asdict(FullEventConfig())
        for key in ('beat_features', 'onset_head', 'timed_intensity'):
            saved['config'].pop(key, None)
        self.assertEqual(self.check(plan, parent, saved), 1504)
        saved['config']['dropout'] = .5
        with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
            self.check(plan, parent, saved)

    def test_light_checkpoint_without_progress_has_a_clear_error(self):
        plan, parent, saved = self.fixture()
        saved.pop('progress')
        with self.assertRaisesRegex(ValueError, 'progress'):
            self.check(plan, parent, saved)

    def test_stage_legacy_config_missing_new_default_fields_is_accepted(self):
        from beatfcn.train.checkpoint_resume import validate_stage
        parent = dict(config={}, steps=8, accum_steps=4, device='cpu', seed=1,
                      inputs_sha256={'a': 'b'}, loss={'type_weight': .1})
        plan = dict(parent, stage_from=dict(checkpoint='c.pt', parent_plan='p.json',
                                            sha256='ckpt', parent_plan_sha256='parent', updates=4))
        saved = dict(model={'w': 1}, plan_sha256='parent', config=asdict(FullEventConfig()),
                     progress=dict(updates=4, optimizer_updates=1, halo_us=4_000_000),
                     optimizer={'state': {}}, cpu_rng='x', updates=4)
        for key in ('beat_features', 'onset_head', 'timed_intensity'):
            saved['config'].pop(key, None)
        self.assertEqual(validate_stage(plan, parent, saved, parent_sha='parent',
                                        checkpoint_sha='ckpt'), 4)

    def test_missing_or_none_saved_config_is_rejected_everywhere(self):
        from beatfcn.train.checkpoint_resume import (config_matches,
            validate_checkpoint_plan, validate_stage)
        self.assertFalse(config_matches(None, {}))
        self.assertFalse(config_matches([], {}))
        self.assertTrue(config_matches({}, {}))
        for bad in (None, 'not-a-dict'):
            plan, parent, saved = self.fixture()
            saved['config'] = bad
            with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
                self.check(plan, parent, saved)
        plan, parent, saved = self.fixture()
        saved.pop('config')
        with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
            self.check(plan, parent, saved)
        bind_plan = dict(config={}, vocabulary={}, halo_us=4_000_000)
        bind_saved = dict(plan_sha256='plan-sha', config=asdict(FullEventConfig()),
                          vocabulary={}, progress=dict(halo_us=4_000_000))
        validate_checkpoint_plan(bind_saved, bind_plan, 'plan-sha')
        for bad in (None, []):
            with self.assertRaisesRegex(ValueError, 'config disagrees'):
                validate_checkpoint_plan(dict(bind_saved, config=bad), bind_plan, 'plan-sha')
        stage_parent = dict(config={}, steps=8, accum_steps=4, device='cpu', seed=1,
                            inputs_sha256={'a': 'b'}, loss={'type_weight': .1})
        stage_plan = dict(stage_parent, stage_from=dict(checkpoint='c.pt',
            parent_plan='p.json', sha256='ckpt', parent_plan_sha256='parent', updates=4))
        stage_saved = dict(model={'w': 1}, plan_sha256='parent',
                           config=asdict(FullEventConfig()),
                           progress=dict(updates=4, optimizer_updates=1, halo_us=4_000_000),
                           optimizer={'state': {}}, cpu_rng='x', updates=4)
        for bad in (None, 3):
            with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
                validate_stage(stage_plan, stage_parent, dict(stage_saved, config=bad),
                               parent_sha='parent', checkpoint_sha='ckpt')
        without = dict(stage_saved); without.pop('config')
        with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
            validate_stage(stage_plan, stage_parent, without,
                           parent_sha='parent', checkpoint_sha='ckpt')

    def test_evolve_request_window_truthiness_is_consistent(self):
        from beatfcn.train.checkpoint_resume import validate_evolve_checkpoint_metadata
        saved = dict(window_mode='request', halo_us=4_000_000,
                     base_plan_sha256='plan-sha', halo_range_us=None, song_style=None)
        plan = dict(request_window=1, halo_us=4_000_000)
        validate_evolve_checkpoint_metadata(saved, plan, 'plan-sha')
        with self.assertRaisesRegex(ValueError, 'window_mode'):
            validate_evolve_checkpoint_metadata(dict(saved, window_mode='legacy'),
                                                plan, 'plan-sha')

    def test_evolve_resume_rejects_removed_overrides_without_base_fallback(self):
        from beatfcn.train.checkpoint_resume import validate_evolve_checkpoint_metadata
        saved = dict(window_mode='legacy', halo_us=2_000_000, halo_range_us=[0, 2_000_000],
                     song_style={'p': .5}, base_plan_sha256='plan-sha',
                     base_plan_halo_us=4_000_000, base_plan_halo_range_us=None,
                     base_plan_song_style=None)
        base = dict(request_window=False, halo_us=4_000_000)
        # Export/eval with the pinned base plan may use the saved effective overrides.
        validate_evolve_checkpoint_metadata(saved, base, 'plan-sha', allow_base_override=True)
        for changed, pattern in (
                (dict(base, halo_us=2_000_000, halo_range_us=[0, 2_000_000],
                      song_style={'p': .5}), None),
                (dict(base, halo_us=2_000_000, halo_range_us=None, song_style={'p': .5}),
                 'halo_range_us'),
                (dict(base, halo_us=2_000_000, halo_range_us=[0, 2_000_000], song_style=None),
                 'song_style')):
            if pattern is None:
                # Resume with the exact same effective recipe passes.
                validate_evolve_checkpoint_metadata(saved, changed, 'plan-sha')
                continue
            # Resume (no base fallback) rejects removing an override.
            with self.assertRaisesRegex(ValueError, pattern):
                validate_evolve_checkpoint_metadata(saved, changed, 'plan-sha')
        # Removing every override (back to the base plan values) is rejected on resume.
        with self.assertRaisesRegex(ValueError, 'halo_us'):
            validate_evolve_checkpoint_metadata(saved, base, 'plan-sha')

    def test_evolve_legacy_partial_metadata_warns_and_adopts_effective_recipe(self):
        from beatfcn.train.checkpoint_resume import validate_evolve_checkpoint_metadata
        legacy = dict(window_mode='legacy', halo_us=2_000_000,
                      base_plan_sha256='plan-sha')
        recipe = dict(request_window=False, halo_us=2_000_000,
                      halo_range_us=[0, 2_000_000], song_style={'p': .7})
        with self.assertWarnsRegex(RuntimeWarning, 'halo_range_us.*song_style'):
            validate_evolve_checkpoint_metadata(legacy, recipe, 'plan-sha')
        with self.assertRaisesRegex(ValueError, 'base_plan_sha256'):
            validate_evolve_checkpoint_metadata(legacy, recipe, 'other-sha')
        # Present fields stay strict even on legacy checkpoints.
        with self.assertRaisesRegex(ValueError, 'halo_us'):
            validate_evolve_checkpoint_metadata(legacy, dict(recipe, halo_us=4_000_000),
                                                'plan-sha')

    def test_evolve_partial_new_metadata_is_rejected_not_legacy(self):
        from beatfcn.train.checkpoint_resume import (evolve_checkpoint_has_metadata,
            validate_evolve_checkpoint_metadata)
        saved = dict(window_mode='legacy', halo_us=2_000_000,
                     halo_range_us=[0, 2_000_000], song_style={'p': .5},
                     base_plan_sha256='plan-sha', base_plan_halo_us=4_000_000,
                     base_plan_halo_range_us=None, base_plan_song_style=None)
        plan = dict(request_window=False, halo_us=2_000_000,
                    halo_range_us=[0, 2_000_000], song_style={'p': .5})
        validate_evolve_checkpoint_metadata(saved, plan, 'plan-sha')
        self.assertTrue(evolve_checkpoint_has_metadata(saved))
        self.assertTrue(evolve_checkpoint_has_metadata(dict(base_plan_halo_us=None)))
        self.assertFalse(evolve_checkpoint_has_metadata(dict(schema='x', config={})))
        for field in ('halo_us', 'halo_range_us', 'song_style'):
            tampered = dict(saved)
            tampered.pop(field)
            with self.assertRaisesRegex(ValueError, field):
                validate_evolve_checkpoint_metadata(tampered, plan, 'plan-sha')
        for field in ('base_plan_halo_us', 'base_plan_halo_range_us', 'base_plan_song_style'):
            tampered = dict(saved)
            tampered.pop(field)
            with self.assertRaisesRegex(ValueError, 'base-plan metadata'):
                validate_evolve_checkpoint_metadata(tampered, plan, 'plan-sha')
        # An old-schema checkpoint missing halo_us is rejected too, never skipped.
        with self.assertRaisesRegex(ValueError, 'halo_us'):
            validate_evolve_checkpoint_metadata(
                dict(window_mode='legacy', base_plan_sha256='plan-sha'), plan, 'plan-sha')

    def test_evolve_legacy_halo_override_export_accepts_pinned_base_plan(self):
        from beatfcn.train.checkpoint_resume import (checkpoint_effective_halo,
            validate_checkpoint_plan)
        saved = dict(schema='beatfcn.evolve-checkpoint.v1', config={}, vocabulary={},
                     updates=12, window_mode='legacy', halo_us=2_000_000,
                     base_plan_sha256='base-sha')
        base_plan = dict(config={}, vocabulary={}, request_window=False,
                         halo_us=4_000_000)
        with self.assertWarnsRegex(RuntimeWarning, 'base_plan_halo_us'):
            validate_checkpoint_plan(saved, base_plan, 'base-sha')
        self.assertEqual(checkpoint_effective_halo(saved, base_plan), 2_000_000)
        with self.assertRaisesRegex(ValueError, 'base_plan_sha256'):
            validate_checkpoint_plan(saved, base_plan, 'other-sha')
        # Complete metadata still rejects a plan halo that is neither saved
        # effective nor its recorded base-plan halo.
        complete = dict(saved, base_plan_halo_us=4_000_000, halo_range_us=None,
                        song_style=None, base_plan_halo_range_us=None,
                        base_plan_song_style=None)
        with self.assertRaisesRegex(ValueError, 'halo_us'):
            validate_checkpoint_plan(complete, dict(base_plan, halo_us=3_000_000),
                                     'base-sha')
