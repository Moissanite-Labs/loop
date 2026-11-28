"""0-ULP canonical fixed-shape binary reduction trees and IEEE-754 float32 helpers."""

from __future__ import annotations

import math
import struct
from typing import Sequence

from .errors import SililoopError


def f32(x: float) -> float:
    """Round value strictly to IEEE-754 float32."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    """Return IEEE-754 float32 bit pattern as unsigned 32-bit int."""
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def tree_reduce_128(tile: Sequence[float]) -> float:
    """Fixed-shape 7-stage pairwise binary reduction tree over 128 float32 lanes (0-ULP)."""
    if len(tile) != 128:
        raise SililoopError("TREE_LEN", f"Expected 128 lanes, got {len(tile)}")
    buf = [f32(v) for v in tile]
    half = 64
    while half >= 1:
        for t in range(half):
            buf[t] = f32(buf[t] + buf[t + half])
        half >>= 1
    return buf[0]


def canonical_tree_sum_block128(vals: Sequence[float]) -> float:
    """Block-128 hierarchical float32 reduction matching C11/C++20 bit-for-bit (0-ULP)."""
    n = len(vals)
    if n == 0:
        return f32(0.0)
    n_blocks = (n + 127) // 128
    if n_blocks > 128:
        raise SililoopError("TREE_MAX_BLOCKS", f"Vector exceeds 16384 elements: {n}")
    outer = [f32(0.0)] * 128
    for b in range(n_blocks):
        tile = [f32(0.0)] * 128
        base = b * 128
        lim = min(128, n - base)
        for t in range(lim):
            v = float(vals[base + t])
            if not math.isfinite(v):
                raise SililoopError("NONFINITE_INPUT", f"Non-finite value at index {base + t}")
            tile[t] = f32(v)
        outer[b] = tree_reduce_128(tile)
    return tree_reduce_128(outer)


def canonical_tree_rmsnorm(
    x: Sequence[float],
    gamma: Sequence[float] | None = None,
    *,
    eps: float = 1.0e-6,
) -> list[float]:
    """Canonical RMSNorm using block-128 fixed reduction trees."""
    d = len(x)
    if d == 0 or (gamma is not None and len(gamma) != d):
        raise SililoopError("RMSNORM_DIM", "Invalid RMSNorm dimensions")
    sq = [f32(f32(v) * f32(v)) for v in x]
    ss = canonical_tree_sum_block128(sq)
    mean_sq = f32(ss / f32(float(d)))
    inv_rms = f32(1.0 / math.sqrt(float(f32(mean_sq + f32(eps)))))
    out: list[float] = []
    for i, xv in enumerate(x):
        g = f32(gamma[i]) if gamma is not None else f32(1.0)
        out.append(f32(f32(f32(xv) * inv_rms) * g))
    return out
