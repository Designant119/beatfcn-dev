"""CUDA Graph pre-capture must cover every training microbatch/grouped signature."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from beatfcn.train.local_panel import collate
from scripts.run_local_song_baseline import (_graph_batch_signature, graph_signature_plan,
                                             precapture_graph, _GraphSignatureScanner)


def row(tokens):
    sequence = dict(tokens=np.zeros(tokens, np.int64), fields=np.zeros(tokens, np.int64),
                    times=np.zeros(tokens, np.float32), targets=np.zeros(tokens, np.int64),
                    allowed=np.ones((tokens, 4), bool), valid=np.ones(tokens, bool))
    inputs = dict(local=np.ones((2, 2, 1, 4), np.float32),
                  local_times=np.zeros(2, np.float32),
                  local_valid=np.ones(2, bool),
                  song=np.ones((1, 4), np.float32),
                  song_times=np.zeros(1, np.float32),
                  song_valid=np.ones(1, bool),
                  reference=np.zeros((1, 12), np.float32),
                  reference_times=np.zeros(1, np.float32),
                  reference_valid=np.ones(1, bool),
                  controls=np.zeros((7, 6), np.float32),
                  mode=np.asarray(1, np.int64))
    return dict(inputs=inputs, sequence=sequence)


class FakeGraphStep:
    def __init__(self):
        self.captured = []
        self.signatures = []
        self.type_groups = []

    def set_scale(self, scale):
        pass

    def set_type_group(self, requests):
        self.type_groups.append(requests)

    def capture(self, inputs, sequence):
        self.captured.append((int(inputs['mode'].shape[0]),
                              int(sequence['targets'].shape[1])))
        self.signatures.append(_graph_batch_signature(inputs, sequence))


def exposure_for(tokens):
    flat = ([t for step in tokens for t in step] if tokens and isinstance(tokens[0], list)
            else list(tokens))
    steps = [dict(indices=list(range(start, start + 4)), effective_update=start//4 + 1,
                  specified_condition_fields=[[] for _ in range(4)])
             for start in range(0, len(flat), 4)]
    panel = SimpleNamespace(records=[dict(tokens=t) for t in flat])
    return panel, dict(steps=steps)


def run_case(microbatch, tokens, buckets, grouped_max_tokens):
    panel, exposure = exposure_for(tokens)
    plan = dict(sequence_buckets=buckets, grouped_max_tokens=grouped_max_tokens)

    def prepare_step(update):
        prepared = []
        for offset in range(0, 4, microbatch):
            ids = update['indices'][offset:offset+microbatch]
            if not ids:
                continue
            rows = [row(panel.records[i]['tokens']) for i in ids]
            inputs, sequence = collate(rows, sequence_buckets=plan.get('sequence_buckets'))
            prepared.append((ids, inputs, sequence))
        return prepared

    graph = FakeGraphStep()
    captured_buckets = precapture_graph(
        graph, exposure, panel, plan, microbatch, max(1, microbatch//4),
        prepare_step, lambda inputs, sequence: (inputs, sequence), None)
    return graph, captured_buckets, panel, exposure, plan, prepare_step


class GraphPrecaptureTests(unittest.TestCase):
    def test_mb3_covers_both_split_sizes_and_every_bucket(self):
        tokens = [[100, 100, 100, 100], [100, 100, 100, 200], [100, 100, 200, 100]]
        graph, captured_buckets, panel, exposure, plan, prepare_step = run_case(
            3, tokens, [128, 256], None)
        self.assertEqual(set(graph.captured), {(3, 128), (1, 128), (1, 256), (3, 256)})
        self.assertEqual(captured_buckets, [128, 256])

    def test_mb8_captures_merged_and_fallback_signatures(self):
        tokens = [[100, 100, 100, 100], [150, 100, 100, 100],
                  [100, 100, 100, 100], [300, 100, 100, 100]]
        graph, captured_buckets, *_ = run_case(8, tokens, [128, 256, 384], 256)
        self.assertEqual(set(graph.captured), {(8, 256), (4, 128), (4, 384)})
        self.assertEqual(captured_buckets, [128, 256, 384])

    def test_mb16_captures_merged_and_fallback_signatures(self):
        tokens = ([[100, 100, 100, 100]] * 3 + [[150, 100, 100, 100]]
                  + [[100, 100, 100, 100]] * 3 + [[300, 100, 100, 100]])
        graph, captured_buckets, *_ = run_case(16, tokens, [128, 256, 384], 256)
        self.assertEqual(set(graph.captured), {(16, 256), (4, 128), (4, 384)})
        self.assertEqual(captured_buckets, [128, 256, 384])


class RealDatasetGraphPrecaptureTests(unittest.TestCase):
    """Pre-capture must use the real loader items, not native panel token counts."""

    def capture_real(self, dataset, exposure, panel, microbatch, plan):
        graph = FakeGraphStep()
        buckets = precapture_graph(
            graph, exposure, panel, plan, microbatch, max(1, microbatch // 4),
            None, lambda inputs, sequence: (inputs, sequence), None, dataset=dataset)
        actual = set()
        for index in range(len(dataset)):
            for _, inputs, sequence in dataset[index]['batches']:
                actual.add(_graph_batch_signature(inputs, sequence))
        self.assertEqual(actual, set(graph.signatures))
        return graph, buckets

    def test_counterfactual_edited_targets_are_captured(self):
        from beatfcn.train.counterfactual_exposure import build_exposure
        from beatfcn.train.exposure_loader import CounterfactualExposureDataset
        from tests.test_history_context import ChartPanel
        panel = ChartPanel()
        mix = [dict(name='x2.0', multiplier=2.0, probability=1.0)]
        exposure = build_exposure(list(range(8)), steps=2, seed=3, mix=mix,
                                  unconditional_native=False)
        buckets = [128, 256, 512, 1024]
        plan = dict(sequence_buckets=buckets, grouped_max_tokens=None)
        for microbatch in (1, 2, 3, 4):
            dataset = CounterfactualExposureDataset(
                panel, exposure, microbatch=microbatch, sequence_buckets=buckets)
            graph, captured = self.capture_real(dataset, exposure, panel, microbatch, plan)
            needed = graph_signature_plan(exposure, panel, microbatch, 1, buckets, None,
                                          dataset=dataset)
            self.assertEqual(set(needed), {(len(ids), 512) for index in range(len(dataset))
                                           for ids, _, _ in dataset[index]['batches']})
            native = max(len(panel.sequence(i)['targets']) for i in range(4))
            self.assertEqual(captured, [512])
            self.assertGreater(512, native)
            self.assertTrue(all(bucket == 512 for _, bucket in graph.captured))
            if microbatch == 4:
                self.assertIn((4, 512), set(graph.captured))

    def test_grouped_8_and_16_cover_merged_and_max_tokens_fallback(self):
        from beatfcn.train.counterfactual_exposure import build_exposure
        from beatfcn.train.exposure_loader import build_exposure_loader
        from tests.test_history_context import ChartPanel
        panel = ChartPanel()
        buckets = [128, 256, 512]
        plan = dict(sequence_buckets=buckets, grouped_max_tokens=384, loss=None)
        cases = ((8, 4, 4, [dict(name='native', multiplier=None, probability=.5),
                            dict(name='x2.0', multiplier=2.0, probability=.5)]),
                 (16, 8, 27, [dict(name='native', multiplier=None, probability=.75),
                              dict(name='x2.0', multiplier=2.0, probability=.25)]))
        for microbatch, steps, seed, mix in cases:
            exposure = build_exposure(list(range(8)), steps=steps, seed=seed, mix=mix,
                                      unconditional_native=False)
            loader = build_exposure_loader(
                panel, exposure, microbatch=microbatch, num_workers=0, pin_memory=False,
                sequence_buckets=buckets, grouped_max_tokens=384)
            graph, captured = self.capture_real(
                loader.dataset, exposure, panel, microbatch, plan)
            self.assertIn(256, captured)
            self.assertIn(512, captured)
            # Both the merged 8/16-row batch and the 4-row max_tokens fallback exist.
            input_shapes = { {key: shape for key, shape, _ in signature[0]}['mode'][0]
                             for signature in graph.signatures}
            self.assertIn(microbatch, input_shapes)
            self.assertIn(4, input_shapes)

    def test_context_inputs_are_captured_from_real_dataset(self):
        from beatfcn.train.counterfactual_exposure import build_exposure
        from beatfcn.train.exposure_loader import CounterfactualExposureDataset
        from tests.test_alternative_context import SiblingPanel
        panel = SiblingPanel()
        train = [i for i, row in enumerate(panel.records) if row['split'] == 'train']
        mix = [dict(name='native', multiplier=None, probability=1.0)]
        exposure = build_exposure(train, steps=2, seed=3, mix=mix)
        buckets = [128, 256, 512]
        plan = dict(sequence_buckets=buckets, grouped_max_tokens=None, loss=None)
        dataset = CounterfactualExposureDataset(
            panel, exposure, microbatch=4, sequence_buckets=buckets,
            history_context=dict(p=1.0), alternative_context=dict(p=1.0))
        graph, _ = self.capture_real(dataset, exposure, panel, 4, plan)
        keys = {key for inputs, _ in graph.signatures for key, _, _ in inputs}
        self.assertIn('reference', keys)
        self.assertIn('reference_valid', keys)
        reference_shapes = { {key: shape for key, shape, _ in inputs}['reference']
                             for inputs, _ in graph.signatures}
        self.assertGreater(len(reference_shapes), 1)

    def test_charter_timing_beat_input_is_captured(self):
        import json
        import tempfile
        from pathlib import Path
        from beatfcn.train.counterfactual_exposure import build_exposure
        from beatfcn.train.exposure_loader import CounterfactualExposureDataset
        from tests.test_history_context import ChartPanel
        panel = ChartPanel()
        mix = [dict(name='x2.0', multiplier=2.0, probability=1.0)]
        exposure = build_exposure(list(range(4)), steps=1, seed=3, mix=mix,
                                  unconditional_native=False)
        buckets = [128, 256, 512]
        plan = dict(sequence_buckets=buckets, grouped_max_tokens=None, loss=None)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'timing.json'
            path.write_text(json.dumps(dict(
                schema='chart-timing-table-v1', settings={}, coverage={},
                charts={'phira:1': dict(valid=True, status='valid',
                                        segments=[[0., 500_000., 4]]),
                        'mania:2': dict(valid=True, status='valid',
                                        segments=[[0., 500_000., 4]])})))
            dataset = CounterfactualExposureDataset(
                panel, exposure, microbatch=4, sequence_buckets=buckets, mel_bins=2,
                charter_timing=dict(path=str(path), dropout=0.))
            graph, _ = self.capture_real(dataset, exposure, panel, 4, plan)
        keys = {key for inputs, _ in graph.signatures for key, _, _ in inputs}
        self.assertIn('beat', keys)

    def test_onset_supervision_sequence_keys_match_scanner(self):
        from beatfcn.train.counterfactual_exposure import build_exposure
        from beatfcn.train.exposure_loader import (CounterfactualExposureDataset,
                                                   build_exposure_loader)
        from beatfcn.model.full_event_model import ONSET_CHANNELS
        from tests.test_history_context import ChartPanel
        panel = ChartPanel()
        mix = [dict(name='x2.0', multiplier=2.0, probability=1.0)]
        exposure = build_exposure(list(range(8)), steps=2, seed=3, mix=mix,
                                  unconditional_native=False)
        buckets = [128, 256, 512, 1024]
        plan = dict(sequence_buckets=buckets, grouped_max_tokens=None, loss=None)
        for mel_bins, frames in ((2, 1200), (0, 300)):
            for microbatch in (1, 4):
                dataset = CounterfactualExposureDataset(
                    panel, exposure, microbatch=microbatch, sequence_buckets=buckets,
                    onset={}, mel_bins=mel_bins)
                graph, _ = self.capture_real(dataset, exposure, panel, microbatch, plan)
                self.assertTrue(graph.signatures)
                for inputs, sequence in graph.signatures:
                    seq = {key: (shape, dtype) for key, shape, dtype in sequence}
                    self.assertEqual(seq['onset_targets'],
                                     ((microbatch, frames, ONSET_CHANNELS), 'torch.float32'))
                    self.assertEqual(seq['onset_valid'], ((microbatch, frames), 'torch.bool'))
        # Grouped microbatches merge the onset rows to the merged audio stream length.
        exposure = build_exposure(list(range(8)), steps=4, seed=3, mix=mix,
                                  unconditional_native=False)
        loader = build_exposure_loader(
            panel, exposure, microbatch=8, num_workers=0, pin_memory=False,
            sequence_buckets=buckets, grouped_max_tokens=384, onset={}, mel_bins=2)
        graph, _ = self.capture_real(loader.dataset, exposure, panel, 8, plan)
        for inputs, sequence in graph.signatures:
            input_map = {key: shape for key, shape, _ in inputs}
            seq = {key: (shape, dtype) for key, shape, dtype in sequence}
            self.assertEqual(seq['onset_targets'][0][1:],
                             (input_map['mel'][1], ONSET_CHANNELS))
            self.assertEqual(seq['onset_valid'][0][1], input_map['mel'][1])

    def test_signature_collection_does_not_load_features_per_item(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from beatfcn.train.counterfactual_exposure import build_exposure
        from beatfcn.train.exposure_loader import CounterfactualExposureDataset
        from tests.test_loader_pipeline import make_panel
        from beatfcn.model import features as FE
        saved_core, saved_halo = FE.CORE_US, FE.HALO_US
        try:
            with tempfile.TemporaryDirectory() as folder:
                panel = make_panel(Path(folder))
                train = list(range(len(panel.records)))
                mix = [dict(name='native', multiplier=None, probability=.5),
                       dict(name='x2.0', multiplier=2.0, probability=.5)]
                exposure = build_exposure(train, steps=20, seed=3, mix=mix,
                                          unconditional_native=False)
                buckets = [128, 256, 512, 1024]
                dataset = CounterfactualExposureDataset(
                    panel, exposure, microbatch=4, sequence_buckets=buckets)
                with patch.object(panel.features, 'window', side_effect=panel.features.window) as window:
                    scanner = _GraphSignatureScanner(dataset)
                    order, representatives, _ = scanner.collect(64)
                    self.assertEqual(window.call_count, 0)
                    # graph_signature_plan also only scans lightweight metadata.
                    graph_signature_plan(exposure, panel, 4, 1, buckets, None,
                                         dataset=dataset)
                    self.assertEqual(window.call_count, 0)
                    graph = FakeGraphStep()
                    buckets_captured = precapture_graph(
                        graph, exposure, panel, dict(sequence_buckets=buckets), 4, 1,
                        None, lambda inputs, sequence: (inputs, sequence), None,
                        dataset=dataset)
                # One representative item per signature; each item loads at most
                # one window per request (4), never every exposure step.
                self.assertLessEqual(window.call_count, len(order)*4)
                self.assertLess(window.call_count, len(dataset))
                self.assertEqual(len(graph.captured), len(order))
                self.assertTrue(buckets_captured)
                actual = set()
                for index in range(len(dataset)):
                    for _, inputs, sequence in dataset[index]['batches']:
                        actual.add(_graph_batch_signature(inputs, sequence))
                self.assertEqual(actual, set(graph.signatures))
        finally:
            FE.set_core_us(saved_core)
            FE.set_halo_us(saved_halo)

    def test_signature_limit_warns_and_falls_back_to_eager(self):
        from beatfcn.train.counterfactual_exposure import build_exposure
        from beatfcn.train.exposure_loader import CounterfactualExposureDataset
        from tests.test_alternative_context import SiblingPanel
        panel = SiblingPanel()
        train = [i for i, row in enumerate(panel.records) if row['split'] == 'train']
        exposure = build_exposure(train, steps=8, seed=3,
                                  mix=[dict(name='native', multiplier=None, probability=1.0)])
        buckets = [128, 256, 512]
        dataset = CounterfactualExposureDataset(
            panel, exposure, microbatch=4, sequence_buckets=buckets,
            history_context=dict(p=1.0), alternative_context=dict(p=1.0))
        graph = FakeGraphStep()
        with self.assertWarnsRegex(RuntimeWarning, 'falling back to eager'):
            captured = precapture_graph(
                graph, exposure, panel, dict(sequence_buckets=buckets), 4, 1,
                None, lambda inputs, sequence: (inputs, sequence), None,
                dataset=dataset, max_signatures=2)
        self.assertEqual(captured, [])
        self.assertEqual(graph.captured, [])
        self.assertTrue(graph.precapture_disabled)
        # A fixed reference shape collapses variable context signatures.
        fixed = CounterfactualExposureDataset(
            panel, exposure, microbatch=4, input_shapes=dict(reference=4096),
            sequence_buckets=buckets, history_context=dict(p=1.0),
            alternative_context=dict(p=1.0))
        scanner = _GraphSignatureScanner(fixed)
        order, _, _ = scanner.collect(None)
        self.assertLessEqual(len(order), 2)
        graph_fixed = FakeGraphStep()
        precapture_graph(graph_fixed, exposure, panel,
                         dict(sequence_buckets=buckets, input_shapes=dict(reference=4096)),
                         4, 1, None, lambda inputs, sequence: (inputs, sequence), None,
                         dataset=fixed, max_signatures=2)
        self.assertTrue(graph_fixed.signatures)
        self.assertFalse(getattr(graph_fixed, 'precapture_disabled', False))

    def test_repeated_signatures_are_captured_once(self):
        from beatfcn.train.counterfactual_exposure import build_exposure
        from beatfcn.train.exposure_loader import CounterfactualExposureDataset
        from tests.test_history_context import ChartPanel
        panel = ChartPanel()
        exposure = build_exposure(list(range(8)), steps=12, seed=3,
                                  mix=[dict(name='native', multiplier=None, probability=1.0)])
        buckets = [128, 256, 512]
        dataset = CounterfactualExposureDataset(
            panel, exposure, microbatch=4, sequence_buckets=buckets)
        scanner = _GraphSignatureScanner(dataset)
        order, representatives, _ = scanner.collect(64)
        graph = FakeGraphStep()
        captured = precapture_graph(
            graph, exposure, panel, dict(sequence_buckets=buckets), 4, 1,
            None, lambda inputs, sequence: (inputs, sequence), None,
            dataset=dataset, max_signatures=64)
        self.assertEqual(len(order), 1)
        self.assertEqual(len(graph.captured), 1)
        self.assertEqual(len(graph.signatures), 1)
        self.assertEqual(len(captured), 1)
        self.assertIn(captured[0], buckets)


if __name__ == '__main__':
    unittest.main()
