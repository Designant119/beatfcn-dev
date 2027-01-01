import subprocess
import unittest
from unittest.mock import patch

from beatfcn.data_prep import gpu_util


class GpuUsageTests(unittest.TestCase):
    def test_nvidia_smi_sample(self):
        result = subprocess.CompletedProcess([], 0, stdout='87, 4096\n')
        with patch.object(gpu_util.shutil, 'which', return_value='/usr/bin/nvidia-smi'), \
             patch.object(gpu_util.subprocess, 'run', return_value=result):
            self.assertEqual(gpu_util.read_gpu_usage(), (87.0, 4096))

    def test_amd_sysfs_sample_preferred_without_rocm_smi_call(self):
        with patch.object(gpu_util.shutil, 'which', return_value=None), \
             patch.object(gpu_util, '_amd_sysfs_usage', return_value=(42.0, 1024)), \
             patch.object(gpu_util, '_rocm_smi_usage') as rocm:
            self.assertEqual(gpu_util.read_gpu_usage(), (42.0, 1024))
            rocm.assert_not_called()

    def test_rocm_smi_text_fallback(self):
        out = 'GPU[0]          : GPU use (%): 35\n'
        result = subprocess.CompletedProcess([], 0, stdout=out)
        with patch.object(gpu_util.subprocess, 'run', return_value=result):
            self.assertEqual(gpu_util._rocm_smi_usage(), (35.0, None))

    def test_no_gpu_backend_returns_none(self):
        with patch.object(gpu_util.shutil, 'which', return_value=None), \
             patch.object(gpu_util, '_amd_sysfs_usage', return_value=None):
            self.assertIsNone(gpu_util.read_gpu_usage())


if __name__ == '__main__':
    unittest.main()
