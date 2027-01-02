import contextlib
import os
import subprocess
import time
import unittest
from unittest.mock import patch

from beatfcn.data_prep import gpu_util


@contextlib.contextmanager
def visible_env(**values):
    names = ('CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES')
    saved = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ.pop(name, None)
        for name, value in values.items():
            if value is not None:
                os.environ[name] = value
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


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

    def test_nvidia_sampling_filters_by_cuda_visible_devices(self):
        result = subprocess.CompletedProcess(
            [], 0, stdout='10, 100\n20, 200\n30, 300\n')
        with patch.object(gpu_util.shutil, 'which', return_value='/usr/bin/nvidia-smi'), \
             patch.object(gpu_util.subprocess, 'run', return_value=result):
            with visible_env():
                self.assertEqual(gpu_util.read_gpu_usage(), (10.0, 100))
            with visible_env(CUDA_VISIBLE_DEVICES='1'):
                self.assertEqual(gpu_util.read_gpu_usage(), (20.0, 200))
            with visible_env(CUDA_VISIBLE_DEVICES='2,0'):
                self.assertEqual(gpu_util.read_gpu_usage(), (30.0, 300))
            with visible_env(CUDA_VISIBLE_DEVICES='GPU-1234-5678'):
                self.assertEqual(gpu_util.read_gpu_usage(), (10.0, 100))
            with visible_env(CUDA_VISIBLE_DEVICES='not-a-gpu'), \
                 patch.object(gpu_util, '_amd_gpu_usage', return_value=None):
                self.assertIsNone(gpu_util.read_gpu_usage())
            with visible_env(CUDA_VISIBLE_DEVICES='9'), \
                 patch.object(gpu_util, '_amd_gpu_usage', return_value=None):
                self.assertIsNone(gpu_util.read_gpu_usage())

    def test_empty_cuda_visible_devices_skips_nvidia_and_falls_back_amd(self):
        with visible_env(CUDA_VISIBLE_DEVICES=''):
            with patch.object(gpu_util.shutil, 'which',
                              side_effect=lambda name: '/usr/bin/nvidia-smi'
                              if name == 'nvidia-smi' else None), \
                 patch.object(gpu_util.subprocess, 'run') as run, \
                 patch.object(gpu_util, '_amd_sysfs_usage', return_value=(42.0, 1024)):
                self.assertEqual(gpu_util.read_gpu_usage(), (42.0, 1024))
                run.assert_not_called()

    def test_nvidia_selection_parses_indices_uuids_and_mig_ids(self):
        mig = 'MIG-GPU-12345678-1234-1234-1234-123456789012/1/0'
        cases = [
            (None, ('default', None)),
            ('', ('none', None)),
            ('0', ('index', 0)),
            ('12', ('index', 12)),
            ('-1', ('none', None)),
            ('GPU-1234-5678', ('id', 'GPU-1234-5678')),
            (mig, ('id', mig)),
            (mig + ',0', ('id', mig)),
            ('MIG-GPU-12345678-1234-1234-1234-123456789012/0/1',
             ('id', 'MIG-GPU-12345678-1234-1234-1234-123456789012/0/1')),
            ('MIG-1234-5678', ('id', 'MIG-1234-5678')),
            ('²', ('none', None)),
            ('١٢', ('none', None)),
            ('not-a-gpu', ('none', None)),
            ('MIG-GPU-uuid/1', ('none', None)),
            ('MIG-GPU-uuid/1/0/2', ('none', None)),
            ('GPU-uuid/1/0', ('none', None)),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                with visible_env(CUDA_VISIBLE_DEVICES=value):
                    self.assertEqual(gpu_util._nvidia_selection(), expected)

    def test_nvidia_sampling_accepts_mig_uuid_and_falls_back_on_bad_env(self):
        mig = 'MIG-GPU-12345678-1234-1234-1234-123456789012/1/0'
        result = subprocess.CompletedProcess([], 0, stdout='55, 1024\n')
        commands = []

        def run(command, **kwargs):
            commands.append(command)
            return result

        with patch.object(gpu_util.shutil, 'which', return_value='/usr/bin/nvidia-smi'), \
             patch.object(gpu_util.subprocess, 'run', side_effect=run):
            with visible_env(CUDA_VISIBLE_DEVICES=mig):
                self.assertEqual(gpu_util.read_gpu_usage(), (55.0, 1024))
                self.assertIn('-i', commands[-1])
                self.assertEqual(commands[-1][commands[-1].index('-i') + 1], mig)
            with visible_env(CUDA_VISIBLE_DEVICES='²'), \
                 patch.object(gpu_util, '_amd_gpu_usage', return_value=(42.0, 1024)) as amd:
                self.assertEqual(gpu_util.read_gpu_usage(), (42.0, 1024))
                amd.assert_called_once()

    def test_bad_nvidia_selection_falls_back_without_crashing(self):
        with patch.object(gpu_util.shutil, 'which', return_value='/usr/bin/nvidia-smi'), \
             patch.object(gpu_util, '_nvidia_selection', side_effect=ValueError('bad')), \
             patch.object(gpu_util, '_amd_gpu_usage', return_value=(42.0, 1024)), \
             patch.object(gpu_util.subprocess, 'run') as run:
            self.assertEqual(gpu_util.read_gpu_usage(), (42.0, 1024))
            run.assert_not_called()
        with patch.object(gpu_util.shutil, 'which',
                          side_effect=lambda name: '/usr/bin/nvidia-smi'
                          if name == 'nvidia-smi' else None), \
             patch.object(gpu_util, '_nvidia_selection', side_effect=ValueError('bad')), \
             patch.object(gpu_util.subprocess, 'Popen') as popen, \
             patch.object(gpu_util.glob, 'glob', return_value=[]):
            monitor = gpu_util.GpuUtil(period_ms=20)
            try:
                self.assertIsNone(monitor._proc)
                popen.assert_not_called()
            finally:
                monitor.close()

    def test_gpu_util_constructs_nvidia_command_for_mig_uuid(self):
        mig = 'MIG-GPU-12345678-1234-1234-1234-123456789012/1/0'
        commands = []

        class GoodProc:
            def __init__(self):
                self.stdout = iter(['77\n'])

            def terminate(self):
                pass

        def popen(command, **kwargs):
            commands.append(command)
            return GoodProc()

        with visible_env(CUDA_VISIBLE_DEVICES=mig), \
             patch.object(gpu_util.shutil, 'which',
                          side_effect=lambda name: '/usr/bin/nvidia-smi'
                          if name == 'nvidia-smi' else None), \
             patch.object(gpu_util.subprocess, 'Popen', side_effect=popen), \
             patch.object(gpu_util.glob, 'glob', return_value=[]):
            monitor = gpu_util.GpuUtil(period_ms=20)
            try:
                deadline = time.monotonic() + 2
                sample = monitor.take()
                while sample['samples'] == 0 and time.monotonic() < deadline:
                    time.sleep(0.02)
                    sample = monitor.take()
                self.assertEqual(sample['util_mean'], 77.0)
                self.assertIn('-i', commands[0])
                self.assertEqual(commands[0][commands[0].index('-i') + 1], mig)
            finally:
                monitor.close()

    def test_amd_visible_devices_reject_non_decimal_unicode(self):
        with visible_env(ROCR_VISIBLE_DEVICES='²'):
            self.assertIsNone(gpu_util._amd_sysfs_usage())
        out = 'GPU[0] : GPU use (%): 35\n'
        result = subprocess.CompletedProcess([], 0, stdout=out)
        with visible_env(ROCR_VISIBLE_DEVICES='²'), \
             patch.object(gpu_util.subprocess, 'run', return_value=result):
            self.assertIsNone(gpu_util._rocm_smi_usage())

    def test_amd_sysfs_filters_by_rocr_visible_devices(self):
        paths = [f'/sys/class/drm/card{i}/device/gpu_busy_percent' for i in range(3)]
        values = {'card0': '11', 'card1': '22', 'card2': '33'}

        def read_text(path_self, *args, **kwargs):
            text = str(path_self)
            if text.endswith('gpu_busy_percent'):
                return values[text.split('/')[-3]]
            if text.endswith('mem_info_vram_used'):
                return str(1024 * 1024)
            raise OSError(text)

        with patch.object(gpu_util.glob, 'glob', return_value=list(reversed(paths))), \
             patch.object(gpu_util.Path, 'read_text', read_text):
            with visible_env():
                self.assertEqual(gpu_util._amd_sysfs_usage(), (11.0, 1))
            with visible_env(ROCR_VISIBLE_DEVICES='1'):
                self.assertEqual(gpu_util._amd_sysfs_usage(), (22.0, 1))
            with visible_env(ROCR_VISIBLE_DEVICES='2,0'):
                self.assertEqual(gpu_util._amd_sysfs_usage(), (33.0, 1))
            with visible_env(ROCR_VISIBLE_DEVICES=''):
                self.assertIsNone(gpu_util._amd_sysfs_usage())
            with visible_env(ROCR_VISIBLE_DEVICES='gpu-uuid'):
                self.assertIsNone(gpu_util._amd_sysfs_usage())
            with visible_env(ROCR_VISIBLE_DEVICES='9'):
                self.assertIsNone(gpu_util._amd_sysfs_usage())

    def test_rocm_smi_filters_by_rocr_visible_devices(self):
        out = ('GPU[0] : GPU use (%): 35\n'
               'GPU[1] : GPU use (%): 77\n')
        result = subprocess.CompletedProcess([], 0, stdout=out)
        with patch.object(gpu_util.subprocess, 'run', return_value=result):
            with visible_env():
                self.assertEqual(gpu_util._rocm_smi_usage(), (35.0, None))
            with visible_env(ROCR_VISIBLE_DEVICES='1'):
                self.assertEqual(gpu_util._rocm_smi_usage(), (77.0, None))
            with visible_env(ROCR_VISIBLE_DEVICES=''):
                self.assertIsNone(gpu_util._rocm_smi_usage())
            with visible_env(ROCR_VISIBLE_DEVICES='gpu-uuid'):
                self.assertIsNone(gpu_util._rocm_smi_usage())

    def test_gpu_util_polls_only_the_visible_nvidia_gpu(self):
        commands = []

        class GoodProc:
            def __init__(self):
                self.stdout = iter(['77\n'])

            def terminate(self):
                pass

        def popen(command, **kwargs):
            commands.append(command)
            return GoodProc()

        with visible_env(CUDA_VISIBLE_DEVICES='1'), \
             patch.object(gpu_util.shutil, 'which',
                          side_effect=lambda name: '/usr/bin/nvidia-smi'
                          if name == 'nvidia-smi' else None), \
             patch.object(gpu_util.subprocess, 'Popen', side_effect=popen), \
             patch.object(gpu_util.glob, 'glob', return_value=[]):
            monitor = gpu_util.GpuUtil(period_ms=20)
            try:
                deadline = time.monotonic() + 2
                sample = monitor.take()
                while sample['samples'] == 0 and time.monotonic() < deadline:
                    time.sleep(0.02)
                    sample = monitor.take()
                self.assertEqual(sample['samples'], 1)
                self.assertEqual(sample['util_mean'], 77.0)
                self.assertIn('-i', commands[0])
                self.assertEqual(commands[0][commands[0].index('-i') + 1], '1')
            finally:
                monitor.close()

    def test_gpu_util_empty_cuda_visible_devices_uses_amd_poll(self):
        with visible_env(CUDA_VISIBLE_DEVICES=''), \
             patch.object(gpu_util.shutil, 'which',
                          side_effect=lambda name: '/usr/bin/nvidia-smi'
                          if name == 'nvidia-smi' else None), \
             patch.object(gpu_util.subprocess, 'Popen',
                          side_effect=AssertionError('nvidia-smi must not start')), \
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


if __name__ == '__main__':
    unittest.main()
