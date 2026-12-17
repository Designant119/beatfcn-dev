"""Mixed-precision autocast helper for evaluation / probe paths.

Prefers bf16 where the GPU has native bf16 (Ampere and newer); falls back to
fp16 on older CUDA cards such as V100 (sm70) / T4 (sm75), which have no bf16
hardware. On a supported GPU this is exactly the historical
``torch.autocast('cuda', dtype=torch.bfloat16)``.
"""
from contextlib import nullcontext

import torch


def gpu_supports_bf16(device=None):
    """True only when the CUDA GPU has native bf16 hardware (compute capability >= 8.0).

    Deliberately does NOT call torch.cuda.is_bf16_supported() with its default
    arguments: since torch 2.7 that helper defaults to including_emulation=True,
    whose probe is just ``torch.tensor([1.0], dtype=torch.bfloat16, device=...)``.
    Tensor creation succeeds on V100/T4 too, so it would report True there and
    leave us running slow/broken emulated bf16 instead of fp16.
    """
    if torch.version.hip:
        return torch.cuda.is_available() and bool(torch.cuda.is_bf16_supported())
    if not torch.cuda.is_available():
        return False
    try:
        return int(torch.cuda.get_device_capability(device)[0]) >= 8
    except Exception:
        return False


def cuda_amp(device=None, enabled=True):
    """The historical bf16 autocast context, with fp16 on pre-Ampere CUDA GPUs."""
    if not enabled:
        return nullcontext()
    if device is not None and torch.device(device).type != 'cuda':
        return nullcontext()
    if not torch.cuda.is_available():
        return nullcontext()
    dtype = torch.bfloat16 if gpu_supports_bf16(device) else torch.float16
    return torch.autocast('cuda', dtype=dtype)