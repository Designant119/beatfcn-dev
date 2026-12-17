"""Mixed-precision option plumbing: fp16 for pre-Ampere GPUs (V100/T4), bf16 default."""
import unittest

import torch

from beatfcn.model.full_event_generate import _autocast_context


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


if __name__ == '__main__':
    unittest.main()