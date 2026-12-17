"""Mixed-precision option plumbing: fp16 for pre-Ampere GPUs (V100/T4), bf16 default."""
import unittest
from unittest.mock import patch

import torch

from beatfcn.model.full_event_generate import _autocast_context
from beatfcn.train.amp import cuda_amp


class AutocastOptionTests(unittest.TestCase):
    def test_none_is_a_noop_context(self):
        before = torch.get_autocast_dtype('cpu')
        with _autocast_context('cpu', None):
            self.assertEqual(torch.get_autocast_dtype('cpu'), before)

    def test_bf16_and_fp16_select_the_requested_dtype(self):
        before = torch.get_autocast_dtype('cpu')
        for flag, dtype in (('bf16', torch.bfloat16), ('fp16', torch.float16)):
            with _autocast_context('cpu', flag):
                self.assertEqual(torch.get_autocast_dtype('cpu'), dtype)
            self.assertEqual(torch.get_autocast_dtype('cpu'), before)

    def test_unknown_autocast_rejected(self):
        with self.assertRaises(ValueError):
            _autocast_context('cpu', 'fp8')


class CudaAmpHelperTests(unittest.TestCase):
    """Evaluation/probe paths: bf16 on Ampere+, fp16 on pre-Ampere (V100/T4), noop elsewhere."""

    def test_non_cuda_and_disabled_are_noops(self):
        before = torch.get_autocast_dtype('cuda')
        with cuda_amp('cpu'):
            self.assertEqual(torch.get_autocast_dtype('cuda'), before)
        with patch.object(torch.cuda, 'is_available', return_value=True):
            with cuda_amp(None, enabled=False):
                self.assertEqual(torch.get_autocast_dtype('cuda'), before)

    def test_ampere_plus_keeps_bf16(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'is_bf16_supported', return_value=True):
            with cuda_amp(None):
                self.assertEqual(torch.get_autocast_dtype('cuda'), torch.bfloat16)

    def test_pre_ampere_falls_back_to_fp16(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'is_bf16_supported', return_value=False):
            with cuda_amp(None):
                self.assertEqual(torch.get_autocast_dtype('cuda'), torch.float16)


if __name__ == '__main__':
    unittest.main()