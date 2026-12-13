from collections import Counter
import unittest

from beatfcn.train.local_sampling import LocalRequestSampler, batch_modes, parse_ratio


class LocalRequestSamplerTests(unittest.TestCase):
    def records(self, modes=('phira', 'mania_4k')):
        return [dict(mode=mode, component=f'{mode}:{song}', chart_id=f'{mode}:{song}:{chart}',
                     split=split, stratum='test')
                for mode in modes for split in ('train', 'val')
                for song, variants, windows in [('short', 1, 1), ('long', 5, 20)]
                for chart in range(variants) for _ in range(windows)]

    def test_song_exposure_is_independent_of_length_and_variant_count(self):
        rows = self.records()
        sampler = LocalRequestSampler(rows, seed=1)
        seen = [i for _ in range(100) for i in sampler.next_batch()]
        self.assertTrue(all(rows[i]['split'] == 'train' for i in seen))
        self.assertEqual(Counter(rows[i]['mode'] for i in seen), {'phira': 300, 'mania_4k': 100})
        self.assertEqual(sampler.exposure['song'],
            {'phira:short': 150, 'phira:long': 150, 'mania_4k:short': 50, 'mania_4k:long': 50})
        self.assertEqual([sampler.exposure['chart'][f'phira:long:{i}'] for i in range(5)], [30]*5)

    def test_resume_replays_the_same_next_requests(self):
        rows = self.records()
        a, b = LocalRequestSampler(rows, seed=9), LocalRequestSampler(rows, seed=9)
        for _ in range(7):
            a.next_batch()
        b.load_state_dict(a.state_dict())
        self.assertEqual([a.next_batch() for _ in range(9)], [b.next_batch() for _ in range(9)])

    def test_ratio_controls_the_mode_mix(self):
        rows = self.records()
        sampler = LocalRequestSampler(rows, seed=3, ratio=parse_ratio('2:2'))
        seen = [i for _ in range(40) for i in sampler.next_batch()]
        self.assertEqual(Counter(rows[i]['mode'] for i in seen), {'phira': 80, 'mania_4k': 80})
        self.assertEqual(len(sampler.next_batch()), 4)

    def test_ratio_asking_for_absent_mode_is_an_error(self):
        with self.assertRaises(ValueError):
            LocalRequestSampler(self.records(modes=('phira',)), seed=1, ratio=parse_ratio('2:2'))
        # The default mix still degrades to four phira slots, as it always did.
        self.assertEqual(batch_modes(('phira',)), ('phira',) * 4)

    def test_ratio_must_fill_four_slots(self):
        with self.assertRaises(ValueError):
            batch_modes(('phira', 'mania_4k'), parse_ratio('3:0'))
        with self.assertRaises(ValueError):
            parse_ratio('3')

    def test_default_mix_refills_when_one_mode_is_absent(self):
        # Only mania data: the three default phira slots still have to be filled.
        self.assertEqual(batch_modes(('mania_4k',)), ('mania_4k',) * 4)
        self.assertEqual(len(batch_modes(('phira', 'mania_4k',))), 4)

    def test_resume_rejects_another_ratio(self):
        rows = self.records()
        a = LocalRequestSampler(rows, seed=5)
        b = LocalRequestSampler(rows, seed=5, ratio=parse_ratio('2:2'))
        with self.assertRaises(ValueError):
            b.load_state_dict(a.state_dict())
