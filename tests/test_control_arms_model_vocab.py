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

    def saved(self, vocab, **extra):
        return dict(config=asdict(FullEventConfig(**self.config)),
                    vocabulary=asdict(vocab),
                    model=FullEventModel(FullEventConfig(**self.config), vocab).state_dict(),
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


if __name__ == '__main__':
    unittest.main()