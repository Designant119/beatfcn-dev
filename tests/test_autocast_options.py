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

    def test_bf16_requested_on_pre_ampere_cuda_is_rejected_early(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'get_device_capability', return_value=(7, 0)):
            with self.assertRaisesRegex(ValueError, 'fp16'):
                _autocast_context('cuda', 'bf16')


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
        # is_bf16_supported is patched only so torch.autocast's own constructor
        # guard can run on a CPU-only test box; the choice itself uses capability.
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'get_device_capability', return_value=(8, 6)), \
                patch.object(torch.cuda, 'is_bf16_supported', return_value=True):
            with cuda_amp(None):
                self.assertEqual(torch.get_autocast_dtype('cuda'), torch.bfloat16)

    def test_pre_ampere_falls_back_to_fp16(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'get_device_capability', return_value=(7, 0)):
            with cuda_amp(None):
                self.assertEqual(torch.get_autocast_dtype('cuda'), torch.float16)

    def test_emulated_bf16_report_does_not_fool_the_check(self):
        # torch>=2.7 is_bf16_supported() defaults to including_emulation=True and
        # returns True on V100/T4; compute capability must win so we still use fp16.
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'get_device_capability', return_value=(7, 5)), \
                patch.object(torch.cuda, 'is_bf16_supported', return_value=True):
            with cuda_amp(None):
                self.assertEqual(torch.get_autocast_dtype('cuda'), torch.float16)


class Mert2DtypeTests(unittest.TestCase):
    """FrozenMert2 weight dtype: bf16 normally, fp16 on pre-Ampere CUDA (V100/T4)."""

    def test_default_is_bf16_on_cpu(self):
        self.assertIs(resolve_dtype('cpu'), torch.bfloat16)

    def test_cuda_without_bf16_uses_fp16(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'get_device_capability', return_value=(7, 0)):
            self.assertIs(resolve_dtype('cuda'), torch.float16)

    def test_cuda_with_bf16_keeps_bf16(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'get_device_capability', return_value=(9, 0)):
            self.assertIs(resolve_dtype('cuda'), torch.bfloat16)

    def test_emulated_bf16_on_v100_still_uses_fp16(self):
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'get_device_capability', return_value=(7, 0)), \
                patch.object(torch.cuda, 'is_bf16_supported', return_value=True):
            self.assertIs(resolve_dtype('cuda'), torch.float16)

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