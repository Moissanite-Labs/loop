"""Norm-gated adaptive halting (K in {1..5}) with outlier-cleaned step ratio & contraction guard."""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

from .errors import ContractionError, LoopTopologyError
from .loopcd import detect_outlier_channels
from .riccati import PHI_INV, RICCATI_RHO_MAX
from .tree_reduce import canonical_tree_sum_block128, f32

STEP_RATIO_MAX = 1.5
EXIT_COS_MIN = 0.75


@dataclasses.dataclass(frozen=True)
class AdaptiveHaltConfig:
    """Thresholds for norm-gated adaptive halting over K in {1..5} passes."""

    k_min: int = 1
    k_max: int = 5
    tau_res_k1: float = 0.850
    tau_res_k2: float = 1.150
    tau_cos_k1: float = 0.35
    tau_cos_k2: float = 0.35
    outlier_rms_thresh: float = 8.0
    rho_max: float = RICCATI_RHO_MAX
    step_ratio_max: float = STEP_RATIO_MAX
    exit_cos_min: float = EXIT_COS_MIN

    def __post_init__(self) -> None:
        if not (1 <= self.k_min <= self.k_max <= 5):
            raise LoopTopologyError("BAD_K_RANGE", f"Invalid K range [{self.k_min}..{self.k_max}] outside 1..5")
        if self.rho_max <= 0.0 or self.rho_max > RICCATI_RHO_MAX:
            raise ContractionError("BAD_RHO_MAX", f"rho_max={self.rho_max} exceeds {RICCATI_RHO_MAX}")


@dataclasses.dataclass(frozen=True)
class AdaptiveHaltDecision:
    """Deterministic halt verdict and metrics matching C11/C++20 0-ULP reductions."""

    pass_idx: int
    should_halt: bool
    rho_hat: float
    step_ratio: float
    sr_clean: float
    exit_cos: float
    outlier_count: int
    top_outlier_idx: int
    peak_outlier_ratio: float


def evaluate_norm_gated_halt(
    prev_exit: Sequence[float],
    cur_exit: Sequence[float],
    *,
    prev_delta: Sequence[float] | None = None,
    pass_idx: int,
    config: AdaptiveHaltConfig | None = None,
) -> AdaptiveHaltDecision:
    """Evaluate norm-gated adaptive halting over K in {1..5} with fail-closed instability checks."""
    cfg = config or AdaptiveHaltConfig()
    if pass_idx < 1 or pass_idx > 5:
        raise LoopTopologyError("LOOP_K_INVALID", f"pass_idx={pass_idx} outside [1, 5]")
    dim = len(prev_exit)
    if dim == 0 or len(cur_exit) != dim:
        raise LoopTopologyError("HALT_SHAPE", "prev_exit and cur_exit must have identical positive length")
    if pass_idx >= 3 and prev_delta is None:
        raise LoopTopologyError("MISSING_PREV_DELTA", "prev_delta required for pass_idx >= 3")
    if prev_delta is not None and len(prev_delta) != dim:
        raise LoopTopologyError("HALT_DELTA_SHAPE", "prev_delta length mismatch")

    rep = detect_outlier_channels(cur_exit, outlier_rms_thresh=cfg.outlier_rms_thresh if cfg.outlier_rms_thresh > 0.0 else 1.0e20)
    lim = f32(rep.threshold_limit) if cfg.outlier_rms_thresh > 0.0 else f32(1.0e30)

    sq_prev: list[float] = []
    sq_cur: list[float] = []
    sq_diff: list[float] = []
    dot_pc: list[float] = []
    sq_p_cln: list[float] = []
    sq_d_cln: list[float] = []
    sq_pd: list[float] = []

    for i in range(dim):
        a = f32(prev_exit[i])
        b = f32(cur_exit[i])
        if not math.isfinite(a) or not math.isfinite(b):
            raise ContractionError("NONFINITE_STATE", f"Non-finite activation at index {i}")
        d = f32(b - a)
        sq_prev.append(f32(a * a))
        sq_cur.append(f32(b * b))
        sq_diff.append(f32(d * d))
        dot_pc.append(f32(a * b))
        if abs(b) <= lim:
            sq_p_cln.append(f32(a * a))
            sq_d_cln.append(f32(d * d))
        else:
            sq_p_cln.append(f32(0.0))
            sq_d_cln.append(f32(0.0))
        if prev_delta is not None:
            pd = f32(prev_delta[i])
            if not math.isfinite(pd):
                raise ContractionError("NONFINITE_DELTA", f"Non-finite prev_delta at index {i}")
            sq_pd.append(f32(pd * pd))

    n_prev = f32(math.sqrt(float(canonical_tree_sum_block128(sq_prev))))
    n_cur = f32(math.sqrt(float(canonical_tree_sum_block128(sq_cur))))
    n_diff = f32(math.sqrt(float(canonical_tree_sum_block128(sq_diff))))
    dot_val = canonical_tree_sum_block128(dot_pc)
    n_p_cln = f32(math.sqrt(float(canonical_tree_sum_block128(sq_p_cln))))
    n_d_cln = f32(math.sqrt(float(canonical_tree_sum_block128(sq_d_cln))))

    step_ratio = f32(n_diff / f32(n_prev + f32(1.0e-6)))
    sr_clean = f32(n_d_cln / f32(n_p_cln + f32(1.0e-6)))

    if n_prev > 0.0 and n_cur > 0.0:
        raw_cos = float(dot_val) / (float(n_prev) * float(n_cur))
        exit_cos = f32(max(-1.0, min(1.0, raw_cos)))
    elif n_prev == 0.0 and n_cur == 0.0:
        exit_cos = f32(1.0)
    else:
        exit_cos = f32(0.0)

    rho_hat = 0.0
    if prev_delta is not None:
        n_pd = f32(math.sqrt(float(canonical_tree_sum_block128(sq_pd))))
        if n_pd > 1.0e-12:
            rho_hat = float(n_diff) / float(n_pd)
        elif n_diff <= 1.0e-12:
            rho_hat = 0.0
        else:
            raise ContractionError("RHO_INFINITE", "Non-zero step with zero prev_delta norm")
        if not math.isfinite(rho_hat) or rho_hat >= cfg.rho_max:
            raise ContractionError(
                "RICCATI_RHO_GE_LIMIT",
                f"Pass {pass_idx} rho_hat={rho_hat:.6f} >= limit {cfg.rho_max} (phi^-1={PHI_INV:.6f})",
            )

    if not math.isfinite(exit_cos) or not math.isfinite(step_ratio) or step_ratio >= cfg.step_ratio_max or exit_cos < cfg.exit_cos_min:
        raise ContractionError(
            "RICCATI_STEP_DIVERGENCE",
            f"Pass {pass_idx} diverged: step_ratio={step_ratio:.4f} (max {cfg.step_ratio_max}), cos={exit_cos:.4f} (min {cfg.exit_cos_min})",
        )

    tau_r = cfg.tau_res_k1 if pass_idx <= 1 else cfg.tau_res_k2
    tau_c = cfg.tau_cos_k1 if pass_idx <= 1 else cfg.tau_cos_k2
    sr_eff = sr_clean if cfg.outlier_rms_thresh > 0.0 else step_ratio

    should_halt = False
    if pass_idx >= cfg.k_max:
        should_halt = True
    elif pass_idx >= cfg.k_min and sr_eff < tau_r and exit_cos >= tau_c:
        should_halt = True

    return AdaptiveHaltDecision(
        pass_idx=pass_idx,
        should_halt=should_halt,
        rho_hat=rho_hat,
        step_ratio=float(step_ratio),
        sr_clean=float(sr_clean),
        exit_cos=float(exit_cos),
        outlier_count=len(rep.outlier_indices),
        top_outlier_idx=rep.peak_index,
        peak_outlier_ratio=rep.peak_ratio,
    )
