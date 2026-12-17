"""Mixed-precision autocast helper for evaluation / probe paths.

Prefers bf16 where the GPU has native bf16 (Ampere and newer); falls back to
fp16 on older CUDA cards such as V100 (sm70) / T4 (sm75), which have no bf16
hardware. On a supported GPU this is exactly the historical
``torch.autocast('cuda', dtype=torch.bfloat16)``.
"""
from contextlib import nullcontext

import torch


def cuda_amp(device=None, enabled=True):
    """The historical bf16 autocast context, with fp16 on pre-Ampere CUDA GPUs."""
    if not enabled:
        return nullcontext()
    if device is not None and torch.device(device).type != 'cuda':
        return nullcontext()
    if not torch.cuda.is_available():
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast('cuda', dtype=dtype)