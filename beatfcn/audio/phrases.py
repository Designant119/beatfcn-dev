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
    floor = -np.inf
    if rel_threshold > 0:
        med = float(np.median(nov))
        mad = float(np.median(np.abs(nov - med))) or 1e-6
        floor = med + rel_threshold * 3.0 * mad
    order = np.argsort(nov)[::-1]
    picked = []
    for i in order:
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
