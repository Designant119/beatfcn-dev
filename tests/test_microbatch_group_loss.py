"""Sparse auxiliary losses must not depend on physical microbatch size."""
import unittest

import torch

from beatfcn.model.full_event_codec import FIELDS
from beatfcn.train.training_objective import (exposure_group_loss, objective_terms,
    onset_loss, training_loss)
from scripts.run_local_song_baseline import microbatch_group_context


def group_sequence():
    # Three requests carry kind tokens; the fourth is an x0-style empty-target
    # request whose only legal token is the final group END decision.
    fields = torch.full((4, 4), FIELDS.index('head_ms'), dtype=torch.long)
    fields[:, 0] = FIELDS.index('group')
    fields[:3, 1:3] = FIELDS.index('kind')
    valid = torch.ones(4, 4, dtype=torch.bool)
    valid[3, 1:] = False
    targets = torch.zeros(4, 4, dtype=torch.long)
    allowed = torch.ones(4, 4, 8, dtype=torch.bool)
    return dict(tokens=targets.clone(), fields=fields, times=torch.zeros(4, 4),
                targets=targets, allowed=allowed, valid=valid)


def rows(mapping, index):
    return {key: value[index:index+1] for key, value in mapping.items()}


class MicrobatchGroupLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.settings = dict(type_weight=.1, z_weight=1e-4, first_token_weight=1.)
        self.sequence = group_sequence()
        self.logits = torch.randn(4, 4, 8)

    def test_type_ce_microbatches_match_complete_group(self):
        full = training_loss(self.logits, self.sequence, self.settings)
        singles = sum(
            training_loss(self.logits[i:i+1], rows(self.sequence, i), self.settings,
                          type_ce_group_requests=3) * .25
            for i in range(4))
        pairs = sum(
            training_loss(self.logits[i:i+2], {k: v[i:i+2] for k, v in self.sequence.items()},
                          self.settings, type_ce_group_requests=3) * .5
            for i in (0, 2))
        triple_and_single = (
            training_loss(self.logits[:3], {k: v[:3] for k, v in self.sequence.items()},
                          self.settings, type_ce_group_requests=3) * .75
            + training_loss(self.logits[3:4], rows(self.sequence, 3),
                            self.settings, type_ce_group_requests=3) * .25)
        torch.testing.assert_close(singles, full, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(pairs, full, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(triple_and_single, full, atol=1e-6, rtol=1e-6)
        # Without group context the sparse type denominator shrinks the term.
        ungrouped = sum(
            training_loss(self.logits[i:i+1], rows(self.sequence, i), self.settings) * .25
            for i in range(4))
        self.assertGreater(abs(float((ungrouped - full).detach())), 1e-4)

    def test_group_context_helper_collects_counts_and_onset_weights(self):
        sequence = group_sequence()
        frames = 5
        sequence['onset_targets'] = torch.rand(4, frames, 3)
        sequence['onset_valid'] = torch.ones(4, frames, dtype=torch.bool)
        prepared = [( [i], {}, rows({**sequence, 'onset_targets': sequence['onset_targets'],
                                    'onset_valid': sequence['onset_valid']}, i))
                    for i in range(4)]
        plan = dict(loss=dict(type_weight=.1, onset_weight=.5, z_weight=0., first_token_weight=0.))
        requests, pos_weight = microbatch_group_context(prepared, plan, {'scope': 'window'})
        self.assertEqual(requests, 3)
        self.assertEqual(tuple(pos_weight.shape), (3,))
        targets = sequence['onset_targets'].float()
        valid = sequence['onset_valid'].float()[..., None]
        positive = (targets*valid).sum((0, 1))
        negative = ((1-targets)*valid).sum((0, 1))
        expected = (negative/positive.clamp_min(1e-6)).clamp(1., 100.).detach()
        torch.testing.assert_close(pos_weight, expected)

    def test_onset_loss_microbatches_match_complete_group_with_group_pos_weight(self):
        frames = 5
        self.sequence['onset_targets'] = torch.rand(4, frames, 3)
        self.sequence['onset_valid'] = torch.ones(4, frames, dtype=torch.bool)
        aux = dict(onset_logits=torch.randn(4, frames, 3), onset_valid=self.sequence['onset_valid'])
        settings = dict(type_weight=0., z_weight=0., first_token_weight=0., onset_weight=.5)
        targets = self.sequence['onset_targets'].float()
        valid = self.sequence['onset_valid'].float()[..., None]
        positive = (targets*valid).sum((0, 1))
        negative = ((1-targets)*valid).sum((0, 1))
        pos_weight = (negative/positive.clamp_min(1e-6)).clamp(1., 100.).detach()
        current = dict(type_weight=.1, z_weight=1e-4, first_token_weight=1.)
        full_terms = objective_terms(self.logits, self.sequence, aux=aux, **settings)
        full = training_loss(self.logits, self.sequence, current, aux=aux,
                             onset_pos_weight=None)
        # Compare the onset term directly: per-request mean BCE averaged over
        # the complete group with one group-level positive weight.
        full_onset = onset_loss(aux, self.sequence, pos_weight=pos_weight)
        micros = []
        for i in range(4):
            micros.append(onset_loss(
                {k: v[i:i+1] for k, v in aux.items()}, rows(self.sequence, i),
                pos_weight=pos_weight) * .25)
        torch.testing.assert_close(sum(micros), full_onset, atol=1e-6, rtol=1e-6)
        self.assertIn('onset_bce', full_terms)

    def test_exposure_group_loss_rejects_group_context_for_full_groups(self):
        logits = torch.randn(8, 4, 8)
        sequence = {k: v.repeat(2, *([1]*(v.ndim-1))) for k, v in self.sequence.items()}
        with self.assertRaisesRegex(ValueError, 'incomplete exposure-group'):
            exposure_group_loss(logits, sequence, self.settings, type_ce_group_requests=3)


if __name__ == '__main__':
    unittest.main()
