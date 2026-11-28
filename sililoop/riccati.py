"""Double-GS QR orthonormal keep-subspace projector (<= 1e-7 leak) & Riccati-Cayley orbit damping."""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

from .errors import ContractionError, SubspaceLeakError
from .tree_reduce import canonical_tree_sum_block128, f32

PHI_INV = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.6180339887498949
RICCATI_RHO_MAX = 0.618034


def g3_noise_amplification(rho: float) -> float:
    """Return 3-pass noise amplification polynomial G_3(rho) = 1 + rho + rho^2 (<= 2 for rho <= phi^-1)."""
    if not math.isfinite(rho) or rho < 0.0:
        raise ContractionError("BAD_RHO", f"rho must be finite and >= 0, got {rho!r}")
    r = float(rho)
    return 1.0 + r + r * r


def orthonormalize_double_gs(columns: Sequence[Sequence[float]]) -> list[list[float]]:
    """Build orthonormal basis Q via two-pass Modified Gram-Schmidt (Double-GS QR) in FP64.

    Args:
        columns: List of `rank` vectors each of length `dim`.
    Returns:
        Orthonormal list of `rank` columns of length `dim`.
    """
    if not columns:
        raise SubspaceLeakError("EMPTY_BASIS", "columns must be non-empty")
    dim = len(columns[0])
    if dim == 0 or len(columns) > dim:
        raise SubspaceLeakError("BAD_BASIS_SHAPE", f"Invalid basis shape rank={len(columns)}, dim={dim}")
    q_cols: list[list[float]] = []
    for col in columns:
        if len(col) != dim:
            raise SubspaceLeakError("BASIS_DIM_MISMATCH", "Inconsistent column length")
        v = [float(x) for x in col]
        if any(not math.isfinite(x) for x in v):
            raise SubspaceLeakError("NONFINITE_BASIS", "Non-finite value in basis column")
        for _ in range(2):
            for prev in q_cols:
                dot = sum(p * x for p, x in zip(prev, v))
                v = [x - dot * p for p, x in zip(prev, v)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm <= 1.0e-12:
            raise SubspaceLeakError("RANK_DEFICIENT_BASIS", "Basis column collapsed during Double-GS QR")
        inv_n = 1.0 / norm
        q_cols.append([x * inv_n for x in v])
    return q_cols


def basis_orthonormality_error(q_cols: Sequence[Sequence[float]]) -> float:
    """Compute max |<q_i, q_j> - delta_ij| across basis columns."""
    max_err = 0.0
    for i, qi in enumerate(q_cols):
        for j, qj in enumerate(q_cols):
            dot = sum(float(a) * float(b) for a, b in zip(qi, qj))
            target = 1.0 if i == j else 0.0
            max_err = max(max_err, abs(dot - target))
    return max_err


def project_out_keep_subspace_dgs(
    vec: Sequence[float],
    q_cols: Sequence[Sequence[float]] | None,
) -> list[float]:
    """Apply Double-GS projection v <- (I - Q Q^T)^2 v in FP64 so leak <= 1e-7."""
    out = [float(v) for v in vec]
    if not q_cols:
        return out
    dim = len(out)
    for _ in range(2):
        coeffs = [sum(float(q[i]) * out[i] for i in range(dim)) for q in q_cols]
        for i in range(dim):
            sub = sum(float(q[i]) * c for q, c in zip(q_cols, coeffs))
            out[i] -= sub
    return out


def measure_subspace_leak(vec: Sequence[float], q_cols: Sequence[Sequence[float]]) -> float:
    """Return ||Q^T vec||_2 / ||vec||_2 orthogonal leakage ratio."""
    if not q_cols or not vec:
        return 0.0
    vnorm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if vnorm <= 1.0e-12:
        return 0.0
    proj_sq = sum(sum(float(a) * float(b) for a, b in zip(q, vec)) ** 2 for q in q_cols)
    return math.sqrt(proj_sq) / vnorm


def invert_8x8_woodbury(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    """Invert 8x8 Woodbury coupling matrix via FP64 partial-pivoted Gauss-Jordan."""
    if len(mat) != 8 or any(len(row) != 8 for row in mat):
        raise ContractionError("WOODBURY_SHAPE", "Expected 8x8 matrix")
    aug = [[float(mat[r][c]) for c in range(8)] + [1.0 if r == c else 0.0 for c in range(8)] for r in range(8)]
    for col in range(8):
        piv = max(range(col, 8), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1.0e-12:
            raise ContractionError("SINGULAR_WOODBURY", "8x8 Woodbury matrix is singular")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        inv_d = 1.0 / aug[col][col]
        aug[col] = [x * inv_d for x in aug[col]]
        for r in range(8):
            if r != col:
                f = aug[r][col]
                aug[r] = [aug[r][c] - f * aug[col][c] for c in range(16)]
    return [row[8:] for row in aug]


@dataclasses.dataclass(frozen=True)
class RiccatiDampResult:
    """Result of contractive Riccati-Cayley orbit damping step."""

    h_next: list[float]
    keep_subspace_leak: float
    rho_hat: float
    g3_bound: float


def riccati_cayley_damp(
    h_prev: Sequence[float],
    f_raw: Sequence[float],
    *,
    prev_delta: Sequence[float] | None = None,
    q_keep_cols: Sequence[Sequence[float]] | None = None,
    u8: Sequence[Sequence[float]] | None = None,
    v8: Sequence[Sequence[float]] | None = None,
    inv8x8: Sequence[Sequence[float]] | None = None,
    eta_p: float = 0.25,
    alpha_cay: float = 0.0,
    rho_guard: float = 0.60,
    contract_keep_scale: float = 1.0,
    rho_total_guard: float = 0.0,
    max_leak: float = 1.0e-7,
) -> RiccatiDampResult:
    """Apply Double-GS keep-subspace preservation + contractive Riccati-Cayley orbit damping."""
    dim = len(h_prev)
    if dim == 0 or len(f_raw) != dim:
        raise ContractionError("RICCATI_SHAPE", "h_prev and f_raw must have identical positive length")
    if prev_delta is not None and len(prev_delta) != dim:
        raise ContractionError("RICCATI_DELTA_SHAPE", "prev_delta length mismatch")
    if rho_total_guard >= RICCATI_RHO_MAX:
        raise ContractionError(
            "RHO_GUARD_EXCEEDS_PHI_INV",
            f"rho_total_guard={rho_total_guard} >= phi^-1 limit {RICCATI_RHO_MAX}",
        )

    delta = [float(b) - float(a) for a, b in zip(h_prev, f_raw)]
    proj_raw = project_out_keep_subspace_dgs(delta, q_keep_cols)
    d_keep = [d - p for d, p in zip(delta, proj_raw)]

    n_proj = math.sqrt(float(canonical_tree_sum_block128([f32(p * p) for p in proj_raw])))
    n_pd = (
        math.sqrt(float(canonical_tree_sum_block128([f32(float(x) * float(x)) for x in prev_delta])))
        if prev_delta is not None
        else 0.0
    )

    scale = float(eta_p)
    if prev_delta is not None and rho_guard > 0.0 and n_proj > 1.0e-12:
        max_step = float(rho_guard) * n_pd
        if (scale * n_proj) > max_step:
            scale = max_step / n_proj

    if u8 is not None and v8 is not None and inv8x8 is not None and alpha_cay != 0.0:
        v_tx = [sum(float(v8[r][i]) * proj_raw[i] for i in range(dim)) for r in range(8)]
        inv_vtx = [sum(float(inv8x8[r][c]) * v_tx[c] for c in range(8)) for r in range(8)]
        cand_perp = [
            scale * (proj_raw[i] - float(alpha_cay) * sum(float(u8[r][i]) * inv_vtx[r] for r in range(8)))
            for i in range(dim)
        ]
    else:
        cand_perp = [scale * p for p in proj_raw]

    cand_perp = project_out_keep_subspace_dgs(cand_perp, q_keep_cols)
    leak = measure_subspace_leak(cand_perp, q_keep_cols) if q_keep_cols else 0.0
    if q_keep_cols and leak > max_leak:
        raise SubspaceLeakError("SUBSPACE_LEAK_EXCEEDED", f"Orthogonal leak {leak:.3e} > {max_leak:.3e}")

    step_vec = [float(contract_keep_scale) * dk + cp for dk, cp in zip(d_keep, cand_perp)]
    total_sc = 1.0
    if prev_delta is not None and rho_total_guard > 0.0:
        n_step = math.sqrt(float(canonical_tree_sum_block128([f32(x * x) for x in step_vec])))
        if n_step > 1.0e-12 and n_step > float(rho_total_guard) * n_pd:
            total_sc = (float(rho_total_guard) * n_pd) / n_step

    final_step = [total_sc * x for x in step_vec]
    h_next = [f32(float(a) + ds) for a, ds in zip(h_prev, final_step)]
    rho_hat = (math.sqrt(sum(x * x for x in final_step)) / n_pd) if (prev_delta is not None and n_pd > 1.0e-12) else 0.0
    if prev_delta is not None and rho_total_guard > 0.0 and rho_hat >= RICCATI_RHO_MAX:
        raise ContractionError("RHO_EXCEEDED", f"Damped rho_hat={rho_hat:.6f} >= {RICCATI_RHO_MAX}")

    return RiccatiDampResult(
        h_next=h_next,
        keep_subspace_leak=leak,
        rho_hat=rho_hat,
        g3_bound=g3_noise_amplification(rho_hat),
    )
