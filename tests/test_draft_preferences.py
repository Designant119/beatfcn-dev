import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import scripts.draft_song as ds


def args(**kw):
    base = dict(mode='phira', hold_head_ratio=None, chord_ratio=None, drag_ratio=None, flick_ratio=None, hold_occupancy_ratio=None)
    return SimpleNamespace(**{**base, **kw})


class StyleValuesTest(unittest.TestCase):
    def test_value_is_kept_exact(self):
        self.assertEqual(ds.style_values(args(hold_head_ratio=.35)), {'hold_head_ratio': .35})

    def test_empty_when_nothing_is_requested(self):
        self.assertEqual(ds.style_values(args()), {})

    def test_field_of_the_other_mode_is_refused(self):
        with self.assertRaises(SystemExit):
            ds.kind_bias(args(mode='mania_4k', flick_ratio=.1))

    def test_kind_share_maps_to_a_bias_with_the_right_sign(self):
        up, down = ds.kind_bias(args(drag_ratio=.15)), ds.kind_bias(args(flick_ratio=.02))
        self.assertGreater(up['drag'], .5)
        self.assertLess(down['flick'], -.5)

    def test_value_out_of_range_is_refused(self):
        with self.assertRaises(SystemExit):
            ds.style_values(args(chord_ratio=1.5))


class DensityParseTest(unittest.TestCase):
    def test_explicit_zero_density_is_allowed_but_negative_and_nan_are_refused(self):
        common = ['--audio', 'x.wav', '--out-dir', '/tmp/out', '--model', 'm.pt', '--mode', 'phira']
        self.assertEqual(ds.parse_args(common + ['--density', '0']).density, 0.)
        for bad in ('-1', 'nan', 'inf'):
            with self.assertRaises(SystemExit):
                ds.parse_args(common + ['--density', bad])


class DensityProviderRecordTest(unittest.TestCase):
    def test_constant_density_record_carries_segments_so_rerank_sees_the_request(self):
        from beatfcn.model.full_event_codec import EventRequest
        from beatfcn.model.rerank import score_song
        request = EventRequest('phira', 2_000_000, 12_000_000, 120_000_000)
        provider = ds.constant_density_provider(6.5, cell_us=100_000,
                                                record=dict(label='charter_intent_density', density=6.5))
        out = provider(dict(mode='phira'), request)
        self.assertEqual(out['record']['segments'],
                         [dict(start_us=2_000_000, end_us=12_000_000, density=6.5)])
        from beatfcn.train.event_conditions import CONTROL_FIELDS
        i = CONTROL_FIELDS.index('density_notes_per_second')
        self.assertEqual(out['inputs']['controls'][i, 2], 1.)
        state = dict(duration_us=120_000_000, complete=True, failure=None, events=[], cores=[
            dict(start_us=2_000_000, end_us=12_000_000, complete=True, condition=out['record'])])
        _, parts = score_song(state, core_us=120_000_000)
        self.assertAlmostEqual(parts['sum_density'], 6.5)


class DensityCurveProviderTest(unittest.TestCase):
    def test_full_coverage_curve_fills_mean_density_control_and_partial_does_not(self):
        import math
        from beatfcn.model.full_event_codec import EventRequest
        from beatfcn.train.event_conditions import CONTROL_FIELDS
        request = EventRequest('phira', 2_000_000, 12_000_000, 120_000_000)
        i = CONTROL_FIELDS.index('density_notes_per_second')
        segments = [dict(start_s=0, end_s=5, density=2.), dict(start_s=5, end_s=12, density=6.)]
        out = ds.curve_style_provider(segments, {}, cell_us=100_000)(dict(mode='phira'), request)
        self.assertAlmostEqual(out['record']['values']['density_notes_per_second'], 4.8, places=4)
        self.assertEqual(out['inputs']['controls'][i, 2], 1.)
        self.assertAlmostEqual(float(out['inputs']['controls'][i, 0]),
                               math.log1p(4.8) / math.log1p(64.), places=4)
        partial = ds.curve_style_provider([dict(start_s=0, end_s=5, density=2.)], {},
                                         cell_us=100_000)(dict(mode='phira'), request)
        self.assertEqual(partial['inputs']['controls'][i, 2], 0.)
        self.assertNotIn('density_notes_per_second', partial['record']['values'])


class DensityCurveFileTest(unittest.TestCase):
    def test_curve_cannot_mix_with_a_level_request(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'curve.json'
            f.write_text(json.dumps([dict(start_s=0, end_s=8, density=4.)]))
            a = args(density_curve=f, tier='low', density=None, phira_level=None, mania_star=None, guidance=None)
            with self.assertRaises(SystemExit):
                ds.condition_request(a, SimpleNamespace(c=SimpleNamespace(intensity_dim=1)), 100_000)


if __name__ == '__main__':
    unittest.main()
