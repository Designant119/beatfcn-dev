"""CUDA Graph pre-capture must cover every training microbatch/grouped signature."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from beatfcn.train.local_panel import collate
from scripts.run_local_song_baseline import graph_signature_plan, precapture_graph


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
        self.type_groups = []

    def set_scale(self, scale):
        pass

    def set_type_group(self, requests):
        self.type_groups.append(requests)

    def capture(self, inputs, sequence):
        self.captured.append((int(inputs['mode'].shape[0]),
                              int(sequence['targets'].shape[1])))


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


if __name__ == '__main__':
    unittest.main()
