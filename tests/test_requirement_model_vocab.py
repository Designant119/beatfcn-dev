from dataclasses import asdict
import unittest

from beatfcn.model.event_canvas import RhythmEvent
from beatfcn.model.full_event_codec import EventRequest, EventVocabulary, encode_events, teacher_sequence
from beatfcn.model.full_event_model import FullEventConfig
from beatfcn.train.requirement_screen import teacher_sequence_for
from scripts.evaluate_requirement_panel import build_model


class RequirementModelVocabularyTests(unittest.TestCase):
    def test_teacher_sequence_uses_model_vocabulary(self):
        request = EventRequest('phira', 4_000_000, 10_000_000, 10_000_000)
        events = [RhythmEvent(4_500_000, 4_500_000, 'tap', -1)]
        vocab = EventVocabulary(relative_blocks=True, tail_query=True)

        class Model:
            pass
        model = Model(); model.vocab = vocab
        got = teacher_sequence_for(model, events, request)
        expected = teacher_sequence(encode_events(events, request, vocab=vocab), request, vocab=vocab)
        self.assertEqual(list(got['targets']), list(expected['targets']))

        model.vocab = EventVocabulary()
        default = teacher_sequence_for(model, events, request)
        self.assertNotEqual(list(default['targets']), list(got['targets']))

    def test_requirement_eval_builds_model_with_plan_vocabulary(self):
        config = dict(d=32, heads=4, kv_heads=2, ffn=48, encoder_layers=1, decoder_layers=2,
                      tap_dim=16, taps=2, bands=1, dropout=0.1, intensity_dim=3)
        plan = dict(config=config, vocabulary=dict(relative_blocks=True, tail_query=True),
                    halo_us=0)
        saved = dict(vocabulary=asdict(EventVocabulary(relative_blocks=True, tail_query=True)),
                     progress=dict(halo_us=0))
        model = build_model(plan, saved)
        self.assertTrue(model.vocab.relative_blocks)
        self.assertTrue(model.vocab.tail_query)

        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            build_model(plan, dict(saved, vocabulary=asdict(EventVocabulary())))
        with self.assertRaisesRegex(ValueError, 'halo_us disagrees'):
            build_model(plan, dict(saved, progress=dict(halo_us=4_000_000)))


if __name__ == '__main__':
    unittest.main()
