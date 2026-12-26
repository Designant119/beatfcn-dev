"""MERT receipt windows for the event model; same contract as LocalFeatureStore.

Reads the immutable per-song MERT receipts (L12/L23 float16, per-frame clock,
mel10_complete) straight from the mounted volume.  No copy into the image and no
local download: windows are sliced from mmapped arrays.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from beatfcn.audio.mert2 import CELL_SAMPLES, REVISION, SR
from beatfcn.train.worker_cache import WorkerCacheMixin

MERT_FEATURE_FILES = {'L12.npy', 'L23.npy', 'times_s.npy', 'intervals_s.npy', 'mel10_complete.npy'}


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


FRAME_US = 40_000
MEL_HOP_US = 10_000
SUMMARY_US = 500_000


class MertFeatureStore(WorkerCacheMixin):
    """Panel-facing MERT windows: local [2,T,1,1024], song [S,1024], mel [T2,128]."""
    worker_cache_specs = (('_cache', '_open', 128), ('_summary', '_build_summary', 384))

    def __init__(self, root, features_root, *, request_window=False):
        self.root = Path(root)
        features_root = Path(features_root)
        # Same rule as LocalFeatureStore: a relative root is relative to the repo root,
        # not the process CWD (the Modal worker runs from /root).
        self.features_root = features_root if features_root.is_absolute() else self.root / features_root
        self.request_window = bool(request_window)
        self.records = {}
        self._cache = lru_cache(maxsize=128)(self._open)
        self._summary = lru_cache(maxsize=384)(self._build_summary)

    def ensure(self, audio):
        if audio in self.records:
            return self.records[audio]
        folder = self.features_root / audio
        receipt = json.loads((folder / 'receipt.json').read_text())
        if receipt.get('complete') is not True:
            raise ValueError('MERT receipt is incomplete: ' + audio)
        if receipt.get('audio_sha256') != audio:
            raise ValueError('MERT receipt audio identity differs: ' + audio)
        metadata = receipt.get('metadata') or {}
        if metadata.get('revision') != REVISION:
            raise ValueError('MERT receipt revision differs: ' + audio)
        samples = metadata.get('real_samples')
        if type(samples) is not int or samples <= 0:
            raise ValueError('MERT receipt lacks positive real_samples: ' + audio)
        decoded = receipt.get('decoded_samples')
        if decoded is not None and decoded != samples:
            raise ValueError('MERT receipt real_samples/decoded_samples differ: ' + audio)
        frames = (samples + CELL_SAMPLES - 1) // CELL_SAMPLES
        if receipt.get('frames') is not None and receipt.get('frames') != frames:
            raise ValueError('MERT receipt frame count differs: ' + audio)
        files = receipt.get('files')
        if not isinstance(files, dict) or set(files) != MERT_FEATURE_FILES:
            raise ValueError('MERT receipt file closure differs: ' + audio)
        for name in sorted(MERT_FEATURE_FILES):
            info = files.get(name)
            path = folder / name
            if (not isinstance(info, dict) or not path.is_file()
                    or path.stat().st_size != info.get('bytes')
                    or not info.get('sha256')
                    or _file_sha256(path) != info['sha256']):
                raise ValueError('MERT receipt file hash/closure mismatch: ' + audio + '/' + name)
        self.records[audio] = dict(duration_us=samples * 1_000_000 // SR, real_samples=samples)
        return self.records[audio]

    def _open(self, audio):
        folder = self.features_root / audio
        self.ensure(audio)
        l12 = np.load(folder / 'L12.npy', mmap_mode='r', allow_pickle=False)
        l23 = np.load(folder / 'L23.npy', mmap_mode='r', allow_pickle=False)
        times = np.load(folder / 'times_s.npy', allow_pickle=False)
        mel = np.load(folder / 'mel10_complete.npy', mmap_mode='r', allow_pickle=False)
        if l12.shape != l23.shape or l12.ndim != 2 or l12.shape[1] != 1024:
            raise ValueError('MERT retained-layer shape changed: ' + audio)
        if l12.dtype != np.float16 or l23.dtype != np.float16 or mel.dtype != np.float16:
            raise ValueError('MERT retained-layer dtype changed: ' + audio)
        frames = (self.records[audio]['real_samples']+CELL_SAMPLES-1)//CELL_SAMPLES
        if (len(l12) != frames or times.shape != (frames,) or not np.isfinite(times).all()
                or (np.diff(times) <= 0).any() or mel.shape != (frames*4, 128)):
            raise ValueError('MERT/mel frame clock or coverage changed: ' + audio)
        return l12, l23, times, mel

    def mel_frames(self, audio):
        return self._cache(audio)[3][:math.ceil(self.records[audio]['real_samples']/240)]

    def _build_summary(self, audio):
        _, l23, _, _ = self._cache(audio)
        step = SUMMARY_US // FRAME_US
        frames = l23.shape[0]
        # Bound conversion to chunks instead of one Python allocation per cell
        # or a full-song FP32 temporary. Preserve the original 12-frame recipe.
        cells = np.empty(((frames + step - 1)//step, l23.shape[1]), np.float32)
        block_cells = 64
        for first in range(0, frames//step, block_cells):
            count = min(block_cells, frames//step-first)
            block = np.asarray(l23[first*step:(first+count)*step], np.float32)
            cells[first:first+count] = block.reshape(count, step, -1).mean(axis=1)
        if frames % step:
            cells[-1] = np.asarray(l23[frames//step*step:], np.float32).mean(axis=0)
        if not np.isfinite(cells).all():
            raise ValueError('Nonfinite MERT song summary: ' + audio)
        return cells

    def window(self, audio, start_us, end_us, *, halo_us=None):
        l12, l23, times, mel = self._cache(audio)
        record = self.records[audio]
        if not 0 <= start_us < end_us <= record['duration_us']:
            raise ValueError('Request lies outside the decoded song')
        from beatfcn.model import features as FE
        frames = len(times)
        # 4 s halo on each side. Legacy fixed-core plans read one global CORE_US
        # starting at start_us; request-window plans read [start-4 s, end+4 s]
        # from this request's own length, so short phrases never inherit the
        # longest phrase of the whole tape.
        halo = FE.HALO_US if halo_us is None else int(halo_us)
        if halo < 0 or halo % FRAME_US:
            raise ValueError('halo_us must be a nonnegative multiple of 40 ms')
        halo_frames = halo // FRAME_US
        lo = max(0, int(start_us // FRAME_US) - halo_frames)
        # Cover the whole right edge, not floor(start) + ceil(length): MERT frame
        # centres are 15 ms after the 40 ms grid, so phrase boundaries from
        # times_s are often unaligned and the old formula dropped the last
        # 15 ms (up to 39 ms for arbitrary bounds) of local and mel features.
        right_us = int(end_us) if self.request_window else int(start_us) + int(FE.CORE_US)
        hi = min(frames, -(-(right_us + halo) // FRAME_US))
        if hi <= lo:
            raise ValueError('Empty local window')
        local = np.stack([l12[lo:hi], l23[lo:hi]]).astype(np.float32, copy=False)[:, :, None, :]
        local_times = np.asarray(times[lo:hi], np.float64) - start_us/1e6
        mlo, mhi = lo * 4, min(len(mel), hi * 4)
        mel_values = np.asarray(mel[mlo:mhi], np.float32)
        indices = np.arange(mlo, mhi)
        samples = record['real_samples']
        mel_valid = indices*240 < samples
        mel_times = (indices*240+np.minimum((indices+1)*240, samples))/(2*SR)-start_us/1e6
        if not np.isfinite(local).all() or not np.isfinite(mel_values).all():
            raise ValueError('Nonfinite MERT/mel window values: ' + audio)
        summary = self._summary(audio)
        step = SUMMARY_US//FRAME_US
        summary_times = np.asarray([times[i:i+step].mean() for i in range(0, len(times), step)])-start_us/1e6
        return dict(
            local=local,
            local_times=local_times.astype(np.float32),
            local_valid=np.ones(hi - lo, bool),
            song=summary,
            song_times=np.asarray(summary_times, np.float32),
            song_valid=np.ones(len(summary), bool),
            mel=mel_values,
            mel_times=mel_times.astype(np.float32),
            mel_valid=mel_valid)
