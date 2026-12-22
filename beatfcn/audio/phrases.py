"""Song phrase boundaries from frozen MERT2 features and Foote checkerboard novelty.

The model core is a fixed-length window; a song is rolled out core by core. Cutting
the song at musical phrase boundaries instead of at fixed multiples of the core
length keeps whole sentences inside one core, which is what the chart decoder saw
during training on real charts.

Pure numpy; no torch beyond what the caller already needed to run MERT2.
"""
from __future__ import annotations

import numpy as np

__all__ = ['pool_features', 'self_similarity', 'foote_novelty', 'pick_boundaries',
           'mert_phrase_bounds_s']


def pool_features(layers, stride=4):
    """[L,T,D] float16 -> [T//stride, D] float32, mean over layers then mean-pooled over time."""
    x = np.asarray(layers, dtype=np.float32).mean(axis=0)          # [T, D]
    t = (x.shape[0] // stride) * stride
    x = x[:t].reshape(-1, stride, x.shape[-1]).mean(axis=1)         # [T', D]
    return x


def self_similarity(x):
    """Cosine self-similarity of L2-normalised frames -> [T', T'] in [-1, 1]."""
    n = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(n, 1e-8)
    return x @ x.T


def foote_kernel(radius, sigma):
    """Checkerboard kernel: sign-quadrant layout times a Gaussian envelope. Shape (2R, 2R)."""
    n = 2 * radius
    g = np.arange(n, dtype=np.float32) - (n - 1) / 2.0
    env = np.exp(-0.5 * (g / sigma) ** 2)
    return np.outer(np.sign(g), np.sign(g)) * np.outer(env, env)


def foote_novelty(s, radius=25, sigma=8):
    """Sliding checkerboard response along the main diagonal of S."""
    k = foote_kernel(radius, sigma)
    n = s.shape[0]
    out = np.zeros(n, dtype=np.float32)
    for i in range(radius, n - radius):
        out[i] = float(np.sum(s[i - radius:i + radius, i - radius:i + radius] * k))
    return out


def pick_boundaries(nov, times_s, *, min_gap_s=6.0, max_count=None, rel_threshold=0.0,
                    drop_edges_s=2.0):
    """Local maxima of novelty, greedily thinned by ``min_gap_s``.

    Peak picking is by decreasing novelty, so the strongest structural changes win.
    ``max_count`` caps how many boundaries a song may have (None = only the
    ``rel_threshold`` floor applies). ``rel_threshold`` is measured against the
    robust spread of the curve (median + k * 3 MAD).
    """
    nov = np.asarray(nov, dtype=np.float32)
    if nov.size == 0:
        return []
    # Greedy novelty ordering must still only consider actual local maxima: an
    # uncapped count (count=None) walks the whole curve, and treating every
    # positive frame as a candidate would otherwise pack boundaries at min_gap
    # across slopes/plateaus that contain no structural change.
    local_peak = np.ones(nov.size, dtype=bool)
    local_peak[1:] &= nov[1:] >= nov[:-1]
    local_peak[:-1] &= nov[:-1] > nov[1:]
    valid = np.isfinite(nov) & (nov > 0) & local_peak
    if not np.any(valid):
        return []
    floor = -np.inf
    if rel_threshold > 0:
        med = float(np.median(nov))
        mad = float(np.median(np.abs(nov - med))) or 1e-6
        floor = med + rel_threshold * 3.0 * mad
    order = np.argsort(np.where(valid, nov, -np.inf))[::-1]
    picked = []
    for i in order:
        if not valid[i]:
            break
        v = float(nov[i])
        if v < floor:
            break
        t = float(times_s[i])
        if t < drop_edges_s or t > float(times_s[-1]) - drop_edges_s:
            continue
        if any(abs(t - p) < min_gap_s for p in picked):
            continue
        picked.append(t)
        if max_count is not None and len(picked) >= max_count:
            break
    return sorted(picked)


def mert_phrase_bounds_s(wave, *, mert, sr, stride=4, radius_frames=25, sigma=8.0,
                         min_gap_s=6.0, max_count=12, rel_threshold=0.0):
    """Full pipeline: waveform -> MERT2 -> pooled SSM -> Foote novelty -> boundary seconds.

    ``radius_frames`` is in pooled frames (stride * 40 ms each), so the default
    radius 25 with stride 4 spans 50 pooled frames = 8 s of audio, i.e. a 4 s
    half-window on each side of the candidate boundary.
    """
    enc = mert.encode(wave)
    layers = enc['layers']                                            # [L,T,1024] fp16
    x = pool_features(layers, stride=stride)
    s = self_similarity(x)
    nov = foote_novelty(s, radius=radius_frames, sigma=sigma)
    idx = np.arange(x.shape[0]) * stride
    frame_s = np.asarray(enc['times_s'], dtype=np.float64)[: layers.shape[1]][idx]
    bounds = pick_boundaries(nov, frame_s, min_gap_s=min_gap_s, max_count=max_count,
                             rel_threshold=rel_threshold)
    return bounds, dict(stride=stride, radius_frames=radius_frames, sigma=sigma,
                        pooled_frames=int(x.shape[0]), novelty=nov, times_s=frame_s)


def bounds_from_features(features_dir, audio_sha, duration_us, *, stride=4, radius_frames=25,
                         sigma=8.0, count=10, gap=6.0, max_phrase_us=None, max_rounds=8,
                         direct_dir=False):
    """Phrase boundaries (us) from an existing MERT feature cache; no encoder pass.

    Same recipe as the decode-time path (L12+L23 -> mean -> mean-pool -> cosine SSM ->
    Foote checkerboard), so a training tape and a decode agree on where a phrase starts.
    ``count=None`` or ``count=0`` means no cap on the number of boundaries.
    ``max_phrase_us`` re-picks from the SAME novelty curve with more cuts and a tighter gap.
    By default ``features_dir`` is the parent containing a ``features/`` subdirectory
    (legacy layout); ``direct_dir=True`` treats it as the directory of ``<audio>/`` folders.
    """
    import json
    from pathlib import Path

    import numpy as np

    if count is not None:
        count = int(count)
        if count < 0:
            raise ValueError('phrase boundary count must be nonnegative or None')
        if count == 0:
            count = None
    base = Path(features_dir)
    folder = base / audio_sha if direct_dir else base / 'features' / audio_sha
    l12 = np.load(folder / 'L12.npy', mmap_mode='r', allow_pickle=False)
    l23 = np.load(folder / 'L23.npy', mmap_mode='r', allow_pickle=False)
    times = np.load(folder / 'times_s.npy', allow_pickle=False)
    n = min(l12.shape[0], l23.shape[0], times.shape[0])
    layers = np.stack([np.asarray(l12[:n], dtype=np.float32),
                       np.asarray(l23[:n], dtype=np.float32)])
    x = pool_features(layers, stride=stride)
    ssm = self_similarity(x)
    nov = foote_novelty(ssm, radius=radius_frames, sigma=sigma)
    frame_s = times[np.arange(x.shape[0]) * stride]

    if not np.any(nov > 0):
        # Shorter than one checkerboard window or no positive structural change:
        # returning [] leaves the song as a single phrase instead of letting
        # pick_boundaries pick an arbitrary frame from zero/negative values.
        return [], dict(method='mert2 L12+L23 -> mean -> mean-pool -> cosine SSM -> Foote checkerboard',
                        stride=stride, radius_frames=radius_frames, sigma=sigma,
                        min_gap_s=gap, max_count=count, refinements=0,
                        longest_phrase_s=round(duration_us / 1e6, 2), pooled_frames=int(x.shape[0]),
                        bounds_s=[], bounds_us=[], segments_s=[[0.0, round(duration_us / 1e6, 3)]],
                        lengths_s=[round(duration_us / 1e6, 2)])
    picks, gap_used, refinements = [], gap, 0
    longest = duration_us / 1e6
    for _ in range(max_rounds):
        picks = pick_boundaries(nov, frame_s, min_gap_s=gap_used, max_count=count)
        edges = [0.0] + picks + [duration_us / 1e6]
        longest = max(b - a for a, b in zip(edges[:-1], edges[1:]))
        if max_phrase_us is None or longest * 1e6 <= max_phrase_us:
            break
        if count is not None:
            count = int(count * 1.6) + 2
        gap_used = max(1.5, gap_used * 0.75)
        refinements += 1
    bounds_s = [float(t) for t in picks if 0 < t * 1e6 < duration_us]
    edges = [0.0] + bounds_s + [duration_us / 1e6]
    record = dict(method='mert2 L12+L23 -> mean -> mean-pool -> cosine SSM -> Foote checkerboard',
                  stride=stride, radius_frames=radius_frames, sigma=sigma,
                  min_gap_s=gap_used, max_count=count, refinements=refinements,
                  longest_phrase_s=round(longest, 2), pooled_frames=int(x.shape[0]),
                  bounds_s=[round(t, 3) for t in bounds_s],
                  bounds_us=[int(round(t * 1e6)) for t in bounds_s],
                  segments_s=[[round(edges[i], 3), round(edges[i + 1], 3)] for i in range(len(edges) - 1)],
                  lengths_s=[round(edges[i + 1] - edges[i], 2) for i in range(len(edges) - 1)])
    if refinements:
        record['refine_reason'] = (f'refined {refinements}x to keep every phrase under '
                                   f'{max_phrase_us/1e6:.1f}s')
    return record['bounds_us'], record
