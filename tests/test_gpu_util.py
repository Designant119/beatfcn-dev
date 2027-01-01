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

    def test_gpu_util_does_not_mix_amd_samples_after_valid_nvidia_stream(self):
        class GoodProc:
            def __init__(self):
                self.stdout = iter(['87\n', '90\n'])
                self.terminated = False

            def terminate(self):
                self.terminated = True

        with patch.object(gpu_util.shutil, 'which',
                          side_effect=lambda name: '/usr/bin/nvidia-smi'
                          if name == 'nvidia-smi' else None), \
             patch.object(gpu_util.subprocess, 'Popen', return_value=GoodProc()), \
             patch.object(gpu_util.glob, 'glob',
                          return_value=['/sys/class/drm/card0/device/gpu_busy_percent']), \
             patch.object(gpu_util, 'read_gpu_usage',
                          side_effect=AssertionError('AMD poll must not start')) as amd:
            monitor = gpu_util.GpuUtil(period_ms=20)
            try:
                time.sleep(0.15)
                sample = monitor.take()
                self.assertEqual(sample['samples'], 2)
                self.assertEqual(sample['util_mean'], 88.5)
                self.assertFalse(monitor._amd_started)
                amd.assert_not_called()
            finally:
                monitor.close()

    def test_gpu_util_skips_invalid_leading_lines_and_keeps_later_samples(self):
        for bad in ('\n', 'N/A\n', 'header\n'):
            class BadFirstProc:
                def __init__(self, lines=bad):
                    self.stdout = iter([lines, '87\n', '90\n'])
                    self.terminated = False

                def terminate(self):
                    self.terminated = True

            with patch.object(gpu_util.shutil, 'which',
                              side_effect=lambda name: '/usr/bin/nvidia-smi'
                              if name == 'nvidia-smi' else None), \
                 patch.object(gpu_util.subprocess, 'Popen', return_value=BadFirstProc()), \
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
                    self.assertFalse(monitor._proc.terminated)
                finally:
                    monitor.close()

    def test_amd_only_polling_does_not_probe_nvidia_smi(self):
        with patch.object(gpu_util.shutil, 'which', return_value='/usr/bin/nvidia-smi'), \
             patch.object(gpu_util, '_amd_sysfs_usage', return_value=(42.0, 1024)), \
             patch.object(gpu_util.subprocess, 'run') as run:
            self.assertEqual(gpu_util.read_gpu_usage(amd_only=True), (42.0, 1024))
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
