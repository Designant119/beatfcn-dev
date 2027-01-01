"""CUDA Graph pre-capture must cover every training microbatch/grouped signature."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from beatfcn.train.local_panel import collate
from scripts.run_local_song_baseline import (_graph_batch_signature, graph_signature_plan,
                                             precapture_graph)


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


if __name__ == '__main__':
    unittest.main()
