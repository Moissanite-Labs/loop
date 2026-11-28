"""LoopCD-Hidden pre-coda extrapolation (1.000x FLOPs) & outlier-channel FP32 detection/guard."""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

from .errors import SililoopError
from .tree_reduce import canonical_tree_sum_block128, f32


@dataclasses.dataclass(frozen=True)
class OutlierReport:
    """Diagnostic summary of high-magnitude outlier channels (e.g. d_2027) vs RMS."""

    rms: float
    threshold_limit: float
    outlier_indices: tuple[int, ...]
    peak_index: int
    peak_abs: float
    peak_ratio: float


def detect_outlier_channels(
    h_cur: Sequence[float],
    *,
    outlier_rms_thresh: float = 8.0,
    eps: float = 1.0e-6,
) -> OutlierReport:
    """Detect FP32 activation outlier channels satisfying |h[i]| > outlier_rms_thresh * rms(h)."""
    dim = len(h_cur)
    if dim == 0:
        raise SililoopError("EMPTY_HIDDEN", "h_cur must be non-empty")
    if not math.isfinite(outlier_rms_thresh) or outlier_rms_thresh <= 0.0:
        raise SililoopError("BAD_OUTLIER_THRESH", f"Invalid outlier_rms_thresh={outlier_rms_thresh}")
    sq = [f32(f32(v) * f32(v)) for v in h_cur]
    ss = canonical_tree_sum_block128(sq)
    rms = f32(math.sqrt(float(f32(ss / f32(float(dim)) + f32(eps)))))
    lim = f32(f32(outlier_rms_thresh) * rms)

    outliers: list[int] = []
    peak_idx = 0
    peak_abs = -1.0
    for idx, val in enumerate(h_cur):
        av = abs(f32(val))
        if av > peak_abs:
            peak_abs = av
            peak_idx = idx
        if av > lim:
            outliers.append(idx)
    peak_ratio = (peak_abs / rms) if rms > 0.0 else 0.0
    return OutlierReport(
        rms=float(rms),
        threshold_limit=float(lim),
        outlier_indices=tuple(outliers),
        peak_index=peak_idx,
        peak_abs=float(peak_abs),
        peak_ratio=float(peak_ratio),
    )


def loopcd_hidden_extrap(
    h_prev: Sequence[float],
    h_cur: Sequence[float],
    *,
    omega: float,
    outlier_rms_thresh: float = 8.0,
    eps: float = 1.0e-6,
) -> tuple[list[float], OutlierReport]:
    """Compute h' = h_R + omega * M_out(h_R - h_b) at 1.000x coda/head FLOPs.

    M_out zeroes extrapolation delta strictly on detected outlier channels
    (|h_R[i]| > outlier_rms_thresh * rms(h_R)), preserving FP32 outlier spikes
    such as d_2027 untouched.
    """
    dim = len(h_cur)
    if dim == 0 or len(h_prev) != dim:
        raise SililoopError("LOOPCD_SHAPE", f"Shape mismatch: h_prev={len(h_prev)}, h_cur={dim}")
    if not math.isfinite(omega):
        raise SililoopError("BAD_OMEGA", f"omega must be finite, got {omega!r}")

    om = f32(omega)
    if om == 0.0:
        rep = (
            detect_outlier_channels(h_cur, outlier_rms_thresh=outlier_rms_thresh, eps=eps)
            if outlier_rms_thresh > 0.0
            else OutlierReport(rms=0.0, threshold_limit=1.0e30, outlier_indices=(), peak_index=0, peak_abs=0.0, peak_ratio=0.0)
        )
        return [f32(v) for v in h_cur], rep

    if outlier_rms_thresh > 0.0:
        rep = detect_outlier_channels(h_cur, outlier_rms_thresh=outlier_rms_thresh, eps=eps)
        lim = f32(rep.threshold_limit)
    else:
        rep = OutlierReport(rms=0.0, threshold_limit=1.0e30, outlier_indices=(), peak_index=0, peak_abs=0.0, peak_ratio=0.0)
        lim = f32(1.0e30)

    out: list[float] = []
    for a, b in zip(h_prev, h_cur):
        af = f32(a)
        bf = f32(b)
        if not math.isfinite(af) or not math.isfinite(bf):
            raise SililoopError("NONFINITE_INPUT", "Non-finite value in loopcd_hidden_extrap")
        delta = f32(0.0) if abs(bf) > lim else f32(bf - af)
        out.append(f32(bf + f32(om * delta)))
    return out, rep
