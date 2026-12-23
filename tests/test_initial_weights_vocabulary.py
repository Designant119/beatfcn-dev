from dataclasses import asdict
import unittest

from beatfcn.model.full_event_codec import EventVocabulary
from beatfcn.train.exposure_loader import make_vocabulary
from scripts.run_local_song_baseline import validate_weights_vocabulary


class InitialWeightsVocabularyTests(unittest.TestCase):
    def test_same_vocabulary_is_accepted(self):
        vocab = make_vocabulary(dict(relative_blocks=True, tail_query=True))
        validate_weights_vocabulary(dict(vocabulary=asdict(vocab)), vocab)

    def test_other_vocabulary_is_rejected(self):
        vocab = make_vocabulary(dict(relative_blocks=True, tail_query=True))
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            validate_weights_vocabulary(dict(vocabulary=asdict(EventVocabulary())), vocab)

    def test_missing_vocabulary_means_the_historical_default(self):
        default = make_vocabulary({})
        validate_weights_vocabulary({}, default)
        with self.assertRaisesRegex(ValueError, 'vocabulary disagrees'):
            validate_weights_vocabulary({}, make_vocabulary(dict(relative_blocks=True)))


if __name__ == '__main__':
    unittest.main()
