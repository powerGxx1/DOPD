from __future__ import annotations

import os
from contextlib import contextmanager
from collections.abc import Iterator

import torch


def categorical_sample(probs: torch.Tensor, generator=None) -> torch.Tensor:
    """Sample one categorical index using CUDA kernels available on sm_89."""
    if probs.ndim not in {1, 2}:
        raise ValueError("categorical_sample expects a 1D or 2D probability tensor.")
    squeeze = probs.ndim == 1
    rows = probs.unsqueeze(0) if squeeze else probs
    cdf = rows.cumsum(dim=-1)
    total = cdf[:, -1:]
    if torch.any(total <= 0):
        raise RuntimeError("Categorical probabilities must have a positive sum.")
    uniform = torch.rand(
        (rows.shape[0], 1),
        device=rows.device,
        dtype=rows.dtype,
        generator=generator,
    )
    sampled = torch.searchsorted(cdf, uniform * total, right=False)
    sampled = sampled.clamp_max(rows.shape[-1] - 1)
    return sampled.squeeze(0) if squeeze else sampled


def needs_cuda_multinomial_fallback(device: torch.device | str) -> bool:
    mode = os.environ.get("DOPD_CUDA_MULTINOMIAL_FALLBACK", "auto").lower()
    if mode in {"1", "true", "yes", "on"}:
        return True
    if mode in {"0", "false", "no", "off"}:
        return False
    if mode != "auto":
        raise ValueError("DOPD_CUDA_MULTINOMIAL_FALLBACK must be auto, 0, or 1.")

    resolved = torch.device(device)
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return False
    index = resolved.index if resolved.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(index)
    return capability == (8, 9) and "sm_89" not in torch.cuda.get_arch_list()


@contextmanager
def cuda_multinomial_compatibility(device: torch.device | str) -> Iterator[None]:
    """Patch one-sample CUDA multinomial only for incompatible sm_89 wheels."""
    if not needs_cuda_multinomial_fallback(device):
        yield
        return

    original = torch.multinomial

    def compatible_multinomial(
        input: torch.Tensor,
        num_samples: int,
        replacement: bool = False,
        *,
        generator=None,
        out=None,
    ) -> torch.Tensor:
        if input.is_cuda and num_samples == 1 and out is None:
            return categorical_sample(input, generator=generator)
        return original(
            input,
            num_samples,
            replacement=replacement,
            generator=generator,
            out=out,
        )

    torch.multinomial = compatible_multinomial
    try:
        yield
    finally:
        torch.multinomial = original
