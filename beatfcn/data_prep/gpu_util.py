"""GPU utilisation sampler (NVIDIA nvidia-smi, AMD amdgpu sysfs/rocm-smi).

  mon = GpuUtil(); ...; mon.take()  -> {'util_mean': 87.3, 'util_p10': 60.0, 'samples': 120} since last take
"""
from __future__ import annotations
import glob
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path


def _visible_tokens(name):
    """Env var unset -> None; empty/invalid whitespace -> []; else first-class tokens."""
    if name not in os.environ:
        return None
    raw = os.environ.get(name, '').strip()
    if not raw:
        return []
    return [token.strip() for token in raw.split(',') if token.strip()]


def _decimal_index(token):
    """Non-negative ASCII decimal index, or None (rejects '²' and other Unicode digits)."""
    if token.isascii() and token.isdecimal():
        return int(token)
    return None


def _nvidia_selection():
    """(kind, value): default/all, no-visible, physical index, or explicit id."""
    tokens = _visible_tokens('CUDA_VISIBLE_DEVICES')
    if tokens is None:
        return 'default', None
    if not tokens:
        return 'none', None
    token = tokens[0]
    index = _decimal_index(token)
    if index is not None:
        return 'index', index
    if re.fullmatch(r'GPU-[A-Za-z0-9-]+', token):
        return 'id', token
    if re.fullmatch(r'MIG-(?:GPU-)?[A-Za-z0-9-]+(?:/[0-9]+/[0-9]+)?', token):
        return 'id', token
    return 'none', None


def _amd_sysfs_usage():
    """Read AMD GPU busy % and used VRAM (MiB) from amdgpu sysfs."""
    paths = glob.glob('/sys/class/drm/card[0-9]*/device/gpu_busy_percent')
    paths.sort(key=lambda p: int(re.search(r'card(\d+)', p).group(1)))
    tokens = _visible_tokens('ROCR_VISIBLE_DEVICES')
    if tokens is not None:
        index = _decimal_index(tokens[0]) if tokens else None
        if index is None or not 0 <= index < len(paths):
            return None
        paths = [paths[index]]
    for busy_path in paths:
        try:
            util = float(Path(busy_path).read_text().strip())
        except (OSError, ValueError):
            continue
        mem_mib = None
        try:
            used = int((Path(busy_path).parent / 'mem_info_vram_used').read_text().strip())
            mem_mib = int(round(used / (1024 * 1024)))
        except (OSError, ValueError):
            pass
        return util, mem_mib
    return None


def _rocm_smi_usage():
    try:
        out = subprocess.run(['rocm-smi', '--showuse'], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    matches = re.findall(r'GPU\[(\d+)\]\s*:\s*GPU use \(%\)\s*:\s*([0-9.]+)', out)
    if not matches:
        return None
    tokens = _visible_tokens('ROCR_VISIBLE_DEVICES')
    if tokens is not None:
        index = _decimal_index(tokens[0]) if tokens else None
        if index is None:
            return None
        match = next((item for item in matches if int(item[0]) == index), None)
        if match is None:
            return None
        return float(match[1]), None
    return float(matches[0][1]), None


def _amd_gpu_usage():
    """AMD-only sampling (sysfs first, then rocm-smi); never probes nvidia-smi."""
    sample = _amd_sysfs_usage()
    if sample is not None:
        return sample
    if shutil.which('rocm-smi'):
        return _rocm_smi_usage()
    return None


def read_gpu_usage(*, amd_only=False):
    """Return (utilisation_percent, vram_used_mib_or_None), or None if unavailable."""
    if not amd_only and shutil.which('nvidia-smi'):
        try:
            kind, value = _nvidia_selection()
        except Exception:
            kind, value = 'none', None
        if kind != 'none':
            try:
                command = ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                           '--format=csv,noheader,nounits']
                if kind in ('index', 'id'):
                    command += ['-i', str(value)]
                out = subprocess.run(command, capture_output=True, text=True,
                                     timeout=5).stdout.strip()
                lines = out.splitlines()
                # Real nvidia-smi -i returns one line; a mocked/older stream may
                # still contain all GPUs, so map the physical index when needed.
                if kind == 'index' and len(lines) > 1:
                    lines = [lines[value]] if 0 <= value < len(lines) else []
                if lines:
                    util, mem = lines[0].split(',')[:2]
                    return float(util), int(float(mem))
            except (OSError, subprocess.SubprocessError, IndexError, ValueError):
                pass
    return _amd_gpu_usage()


class GpuUtil:
    def __init__(self, period_ms: int = 500):
        self._vals, self._lock = [], threading.Lock()
        self._proc = None
        self._stop = threading.Event()
        self._period_s = max(period_ms / 1000.0, 0.05)
        self._amd_started = False
        if shutil.which('nvidia-smi'):
            try:
                kind, value = _nvidia_selection()
            except Exception:
                kind, value = 'none', None
            if kind != 'none':
                command = ['nvidia-smi', '--query-gpu=utilization.gpu',
                           '--format=csv,noheader,nounits', f'-lms={period_ms}']
                if kind in ('index', 'id'):
                    command += ['-i', str(value)]
                try:
                    self._proc = subprocess.Popen(
                        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                except OSError:
                    self._proc = None
                if self._proc is not None:
                    threading.Thread(target=self._read, daemon=True).start()
                    return
        self._start_amd_poll()

    def _start_amd_poll(self):
        with self._lock:
            if self._amd_started:
                return
            self._amd_started = True
        if _visible_tokens('ROCR_VISIBLE_DEVICES') == []:
            return
        if glob.glob('/sys/class/drm/card[0-9]*/device/gpu_busy_percent') or shutil.which('rocm-smi'):
            threading.Thread(target=self._poll_amd, daemon=True).start()

    def _read(self):
        saw_sample = False
        for line in self._proc.stdout:
            try:
                v = float(line.strip().split(',')[0])
            except (ValueError, IndexError):
                # nvidia-smi may emit a blank/header/error line before (or
                # instead of) valid samples; skip it rather than discarding the
                # rest of the stream.
                continue
            saw_sample = True
            with self._lock:
                self._vals.append(v)
        # Only fall back to AMD when the NVIDIA stream produced no valid sample.
        if not saw_sample and not self._stop.is_set():
            self._start_amd_poll()

    def _poll_amd(self):
        while not self._stop.is_set():
            sample = read_gpu_usage(amd_only=True)
            if sample is not None:
                with self._lock:
                    self._vals.append(float(sample[0]))
            self._stop.wait(self._period_s)

    def take(self) -> dict:
        with self._lock:
            vals, self._vals = self._vals, []
        if not vals:
            return {'util_mean': None, 'util_p10': None, 'samples': 0}
        s = sorted(vals)
        return {'util_mean': round(sum(vals) / len(vals), 1), 'util_p10': s[len(s) // 10], 'samples': len(vals)}

    def peek(self) -> float | None:
        """Mean utilisation since the last take(), without resetting."""
        with self._lock:
            vals = list(self._vals)
        return round(sum(vals) / len(vals), 1) if vals else None

    def close(self):
        self._stop.set()
        if self._proc:
            self._proc.terminate()
