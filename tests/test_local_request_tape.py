import os
import unittest

from beatfcn.events.canonical import Event, LaneLoc
from scripts.prepare_local_request_tape import requests_for_chart


class LocalRequestTapeTests(unittest.TestCase):
    def setUp(self):
        # These cases pin the legacy fixed-step tape; phrase cutting is covered separately below.
        self._saved = os.environ.get('BEATFCN_CORE_US')
        os.environ['BEATFCN_CORE_US'] = '8000000'

    def tearDown(self):
        if self._saved is None:
            os.environ.pop('BEATFCN_CORE_US', None)
        else:
            os.environ['BEATFCN_CORE_US'] = self._saved

    def test_complete_song_keeps_silence_tail_and_incoming_hold_without_hidden_val_controls(self):
        events = [Event('hold', 7_000_000, 9_000_000, 'hold', LaneLoc(0)),
                  Event('tap', 8_100_000, 8_100_000, 'tap', LaneLoc(1))]
        rows, tokens, targets = requests_for_chart(events, 'mania_4k', 18_000_000, 'val')
        self.assertEqual(len(rows), 3)
        self.assertEqual([r['event_count'] for r in rows], [1, 1, 0])
        self.assertEqual(rows[0]['crossing_outgoing_holds'], 1)
        self.assertEqual(rows[1]['incoming_holds'], 1)
        self.assertEqual(rows[-1]['request']['end_us'], 18_000_000)
        self.assertEqual(rows[-1]['request']['start_us'], 16_000_000)
        self.assertEqual(len(targets['onset_us']), 2)
        self.assertEqual(sum(r['tokens'] for r in rows), len(tokens))
        self.assertTrue(all(not any(c[2] for c in r['controls']) and r['bands'] is None for r in rows))

    def test_training_occupancy_includes_known_incoming_holds(self):
        events = [Event('hold', 7_000_000, 12_000_000, 'hold', LaneLoc(0))]
        rows, _, _ = requests_for_chart(events, 'mania_4k', 16_000_000, 'train')
        self.assertGreater(rows[1]['bands']['hold_occupancy_ratio'][1], 0)
        with self.assertRaisesRegex(ValueError, 'never clip'):
            requests_for_chart(events, 'mania_4k', 10_000_000, 'train')

    def test_legacy_tape_pipeline_applies_keep4_filter(self):
        from scripts.prepare_local_request_tape import keep4_events
        events = [Event(f'e{i}', 1_000_000, 1_000_000, 'tap', LaneLoc(0)) for i in range(6)]
        kept = keep4_events(events)
        self.assertEqual([e.event_id for e in kept], ['e0', 'e1', 'e2', 'e3'])

    def test_phrase_bounds_become_requests_when_no_cap_is_set(self):
        os.environ.pop('BEATFCN_CORE_US', None)
        events = [Event('a', 2_000_000, 2_000_000, 'tap', LaneLoc(0)),
                  Event('b', 20_000_000, 20_000_000, 'tap', LaneLoc(1)),
                  Event('c', 52_000_000, 52_000_000, 'tap', LaneLoc(2))]
        rows, _, _ = requests_for_chart(events, 'mania_4k', 60_000_000, 'train',
                                        bounds=[11_500_000, 30_000_000])
        self.assertEqual([(r['request']['start_us'], r['request']['end_us']) for r in rows],
                         [(0, 11_500_000), (11_500_000, 30_000_000), (30_000_000, 60_000_000)])
        self.assertEqual([r['event_count'] for r in rows], [1, 1, 1])

    def test_dense_phrase_is_split_within_event_and_token_limits_without_losing_notes(self):
        os.environ.pop('BEATFCN_CORE_US', None)
        # 5000 taps at 1 ms spacing fit one <96 s span but exceed EventRequest's
        # 4096-event / 32768-token guard. The request builder must split them,
        # not raise and abort the whole tape build.
        events = [Event(f't{i}', i * 1_000, i * 1_000, 'tap', LaneLoc(0))
                  for i in range(5_000)]
        rows, tokens, targets = requests_for_chart(events, 'mania_4k', 5_100_000, 'train')
        self.assertGreater(len(rows), 1)
        self.assertEqual(sum(r['event_count'] for r in rows), len(events))
        self.assertTrue(all(r['event_count'] <= 4096 for r in rows))
        self.assertTrue(all(r['tokens'] <= 32768 for r in rows))
        self.assertEqual(len(targets['onset_us']), len(events))
        self.assertEqual(sum(r['tokens'] for r in rows), len(tokens))

    def test_natural_phrase_longer_than_96s_is_not_hard_cut_without_a_cap(self):
        os.environ.pop('BEATFCN_CORE_US', None)
        events = [Event('a', 10_000_000, 10_000_000, 'tap', LaneLoc(0)),
                  Event('b', 105_000_000, 105_000_000, 'tap', LaneLoc(1))]
        rows, _, _ = requests_for_chart(events, 'mania_4k', 120_000_000, 'train',
                                        bounds=[100_000_000])
        self.assertEqual([(r['request']['start_us'], r['request']['end_us']) for r in rows],
                         [(0, 100_000_000), (100_000_000, 120_000_000)])
        self.assertEqual([r['event_count'] for r in rows], [1, 1])

    def test_core_cap_splits_a_long_phrase_without_crossing_the_boundary(self):
        os.environ['BEATFCN_CORE_US'] = '8000000'
        events = [Event('a', 2_000_000, 2_000_000, 'tap', LaneLoc(0))]
        rows, _, _ = requests_for_chart(events, 'mania_4k', 60_000_000, 'train',
                                        bounds=[11_500_000, 30_000_000])
        spans = [(r['request']['start_us'], r['request']['end_us']) for r in rows]
        self.assertTrue(all(b - a <= 8_000_000 for a, b in spans))
        self.assertIn((8_000_000, 11_500_000), spans)
        self.assertIn((27_500_000, 30_000_000), spans)
