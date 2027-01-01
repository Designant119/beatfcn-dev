import subprocess
import time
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

    def test_gpu_util_falls_back_to_amd_when_nvidia_smi_fails(self):
        class FailedProc:
            def __init__(self):
                self.stdout = iter(['NVIDIA-SMI has failed\n'])

            def terminate(self):
                pass

        with patch.object(gpu_util.shutil, 'which',
                          side_effect=lambda name: '/usr/bin/nvidia-smi'
                          if name == 'nvidia-smi' else None), \
             patch.object(gpu_util.subprocess, 'Popen', return_value=FailedProc()), \
             patch.object(gpu_util, 'read_gpu_usage', return_value=(42.0, 1024)), \
             patch.object(gpu_util.glob, 'glob',
                          return_value=['/sys/class/drm/card0/device/gpu_busy_percent']):
            monitor = gpu_util.GpuUtil(period_ms=20)
            try:
                deadline = time.monotonic() + 2
                sample = monitor.take()
                while sample['samples'] == 0 and time.monotonic() < deadline:
                    time.sleep(0.02)
                    sample = monitor.take()
                self.assertGreater(sample['samples'], 0)
                self.assertEqual(sample['util_mean'], 42.0)
            finally:
                monitor.close()

    def test_gpu_util_keeps_nvidia_samples_when_process_outputs_them(self):
        class GoodProc:
            def __init__(self):
                self.stdout = iter(['87\n', '90\n'])

            def terminate(self):
                pass

        with patch.object(gpu_util.shutil, 'which',
                          side_effect=lambda name: '/usr/bin/nvidia-smi'
                          if name == 'nvidia-smi' else None), \
             patch.object(gpu_util.subprocess, 'Popen', return_value=GoodProc()), \
             patch.object(gpu_util.glob, 'glob', return_value=[]):
            monitor = gpu_util.GpuUtil(period_ms=20)
            try:
                deadline = time.monotonic() + 2
                sample = monitor.take()
                while sample['samples'] < 2 and time.monotonic() < deadline:
                    time.sleep(0.02)
                    sample = monitor.take()
                self.assertEqual(sample['samples'], 2)
                self.assertEqual(sample['util_mean'], 88.5)
            finally:
                monitor.close()


if __name__ == '__main__':
    unittest.main()
