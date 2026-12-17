"""Mixed-precision option plumbing: fp16 for pre-Ampere GPUs (V100/T4), bf16 default."""
import unittest
from unittest.mock import patch

import torch

from beatfcn.model.full_event_generate import _autocast_context
from beatfcn.train.amp import cuda_amp
from beatfcn.audio.mert2 import resolve_dtype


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


class Mert2DtypeTests(unittest.TestCase):
    """FrozenMert2 weight dtype: bf16 normally, fp16 on pre-Ampere CUDA (V100/T4)."""

    def test_default_is_bf16_on_cpu(self):
        self.assertIs(resolve_dtype('cpu'), torch.bfloat16)

    def test_cuda_without_bf16_uses_fp16(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'is_bf16_supported', return_value=False):
            self.assertIs(resolve_dtype('cuda'), torch.float16)

    def test_cuda_with_bf16_keeps_bf16(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'is_bf16_supported', return_value=True):
            self.assertIs(resolve_dtype('cuda'), torch.bfloat16)

    def test_explicit_override_and_validation(self):
        self.assertIs(resolve_dtype('cpu', 'fp16'), torch.float16)
        self.assertIs(resolve_dtype('cpu', 'bf16'), torch.bfloat16)
        self.assertIs(resolve_dtype('cpu', torch.float16), torch.float16)
        with self.assertRaises(ValueError):
            resolve_dtype('cpu', 'fp8')
        with self.assertRaises(ValueError):
            resolve_dtype('cpu', torch.float32)


if __name__ == '__main__':
    unittest.main()