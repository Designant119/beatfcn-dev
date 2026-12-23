from dataclasses import asdict
import unittest

from beatfcn.model.full_event_codec import EventVocabulary
from beatfcn.model.full_event_model import FullEventConfig, FullEventModel
from scripts.generate_requirement_benchmark import build_model


class RequirementBenchmarkModelVocabularyTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(d=32, heads=4, kv_heads=2, ffn=48, encoder_layers=1,
                           decoder_layers=2, tap_dim=16, taps=2, bands=1,
                           dropout=0.1, intensity_dim=3)
        self.vocab = EventVocabulary(relative_blocks=True, tail_query=True)

    def test_benchmark_model_uses_the_plan_vocabulary(self):
        source = FullEventModel(FullEventConfig(**self.config), self.vocab)
        plan = dict(config=self.config,
                    vocabulary=dict(relative_blocks=True, tail_query=True))
        saved = dict(vocabulary=asdict(self.vocab), model=source.state_dict())
        model = build_model(plan, saved)
        self.assertEqual(model.vocab, self.vocab)
        self.assertTrue(model.vocab.relative_blocks)
        self.assertTrue(model.vocab.tail_query)

    def test_benchmark_rejects_checkpoint_vocabulary_mismatch(self):
        plan = dict(config=self.config,
                    vocabulary=dict(relative_blocks=True, tail_query=True))
        saved = dict(vocabulary=asdict(EventVocabulary()),
                     model=FullEventModel(FullEventConfig(**self.config)).state_dict())
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            build_model(plan, saved)
        # A legacy checkpoint without a vocabulary field is the default layout.
        saved.pop('vocabulary')
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            build_model(plan, saved)


if __name__ == '__main__':
    unittest.main()
