from dataclasses import asdict
import unittest

from beatfcn.model.full_event_codec import EventVocabulary
from beatfcn.model.full_event_model import FullEventConfig, FullEventModel
from scripts.generate_control_arms import build_model


class ControlArmsModelVocabularyTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(d=32, heads=4, kv_heads=2, ffn=48, encoder_layers=1,
                           decoder_layers=2, tap_dim=16, taps=2, bands=1,
                           dropout=0.1, intensity_dim=3)
        self.vocab = EventVocabulary(relative_blocks=True, tail_query=True)

    def saved(self, vocab, config=None, **extra):
        config = self.config if config is None else config
        return dict(config=asdict(FullEventConfig(**config)),
                    vocabulary=asdict(vocab),
                    model=FullEventModel(FullEventConfig(**config), vocab).state_dict(),
                    **extra)

    def test_control_arms_build_model_with_plan_vocabulary(self):
        plan = dict(config=self.config,
                    vocabulary=dict(relative_blocks=True, tail_query=True))
        model = build_model(plan, self.saved(self.vocab))
        self.assertEqual(model.vocab, self.vocab)
        self.assertTrue(model.vocab.relative_blocks)
        self.assertTrue(model.vocab.tail_query)

    def test_control_arms_reject_checkpoint_vocabulary_mismatch(self):
        plan = dict(config=self.config,
                    vocabulary=dict(relative_blocks=True, tail_query=True))
        saved = self.saved(EventVocabulary())
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            build_model(plan, saved)
        saved.pop('vocabulary')
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            build_model(plan, saved)

    def test_control_arms_accept_legacy_default_checkpoint(self):
        plan = dict(config=self.config)
        saved = self.saved(EventVocabulary())
        saved.pop('vocabulary')
        model = build_model(plan, saved)
        self.assertEqual(model.vocab, EventVocabulary())

    def test_control_arms_reject_plan_config_halo_and_sha_mismatch(self):
        plan = dict(config=self.config, halo_us=None,
                    vocabulary=dict(relative_blocks=True, tail_query=True))
        saved = self.saved(self.vocab, progress=dict(halo_us=4_000_000),
                           plan_sha256='a'*64)
        self.assertIsNotNone(build_model(plan, saved, plan_sha256='a'*64))
        self.assertIsNotNone(build_model(dict(plan, halo_us=0),
                                         self.saved(self.vocab, progress=dict(halo_us=0))))
        with self.assertRaisesRegex(ValueError, 'exact plan'):
            build_model(plan, saved, plan_sha256='b'*64)
        changed = dict(self.config, dropout=0.2)
        with self.assertRaisesRegex(ValueError, 'config disagrees'):
            build_model(plan, self.saved(self.vocab, config=changed,
                                         progress=dict(halo_us=4_000_000)))
        with self.assertRaisesRegex(ValueError, 'halo_us disagrees'):
            build_model(plan, self.saved(self.vocab, progress=dict(halo_us=0)))

    def test_control_arms_accept_legacy_config_missing_new_default_fields(self):
        plan = dict(config=self.config, vocabulary=dict(relative_blocks=True, tail_query=True))
        saved = self.saved(self.vocab)
        for key in ('beat_features', 'onset_head', 'timed_intensity'):
            saved['config'].pop(key, None)
        self.assertIsNotNone(build_model(plan, saved))
        saved['config']['dropout'] = 0.9
        with self.assertRaisesRegex(ValueError, 'config disagrees'):
            build_model(plan, saved)


if __name__ == '__main__':
    unittest.main()
