"""Table 4 feature controls from frozen WavLM activations and fitted adapters."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def early_statistics(conv: Tensor) -> Tensor:
    """Pool one or more crops before the transformer, along the frame axis."""
    if conv.ndim < 2 or conv.shape[-1] != 512 or conv.shape[-2] == 0:
        raise ValueError("Expected [..., frames, 512] convolutional activations")
    return torch.cat((conv.mean(-2), conv.std(-2, correction=0)), dim=-1)


def duplicated_late(late: Tensor) -> Tensor:
    """Duplicate the first 512 values of a time-averaged late vector."""
    if late.ndim < 1 or late.shape[-1] not in (512, 768):
        raise ValueError("Expected a 768-d late vector or its first 512 values")
    return torch.cat((late[..., :512], late[..., :512]), dim=-1)


def project_extra(
    extra: Tensor, mean: Tensor, scale: Tensor, weight: Tensor, bias: Tensor
) -> Tensor:
    """Apply one fitted branch to each crop with frozen training statistics."""
    if extra.shape[-1:] != (1024,) or mean.shape != (1024,) or scale.shape != (1024,):
        raise ValueError("Expected a 1024-d input and two 1024-d normalization vectors")
    if weight.shape != (64, 1024) or bias.shape != (64,):
        raise ValueError("The fitted adapter must map 1024 features to 64")
    if not (torch.isfinite(mean).all() and torch.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError("Invalid training mean or scale")
    return F.gelu(F.linear((extra - mean) / scale, weight, bias))


def _unit(x: Tensor, eps: float = 1e-8) -> Tensor:
    """Preserve equal energy, including a deterministic fallback for a zero block."""
    y = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    norm = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    fallback = torch.zeros_like(y)
    fallback[..., 0] = 1
    unit = torch.where(norm > eps, y / norm.clamp_min(eps), fallback)
    return unit.to(x.dtype)


def combine_blocks(deep: Tensor, new: Tensor) -> Tensor:
    """Combine two aligned raw blocks after separate unit normalization."""
    if deep.shape[:-1] != new.shape[:-1] or deep.shape[-1:] != (256,) or new.shape[-1:] != (64,):
        raise ValueError("Expected aligned 256-d and 64-d blocks")
    return torch.cat((_unit(deep), _unit(new)), dim=-1) / math.sqrt(2)


def pool_crops(deep: Tensor, new: Tensor | None = None) -> Tensor:
    """Export the 256-d baseline or the 320-d augmented representation per clip."""
    if deep.shape[-2:] != (3, 256) or (new is not None and new.shape != (*deep.shape[:-1], 64)):
        raise ValueError("Expected [..., 3, 256] and optionally [..., 3, 64]")

    # The evaluation export accumulated raw crops in float64 and stored each
    # mean in float32 before converting it back to float64 for the readouts.
    def average(x):
        return x.double().mean(-2).float().double()

    dm = average(deep)
    if new is None:
        return dm
    return combine_blocks(dm, average(new))
