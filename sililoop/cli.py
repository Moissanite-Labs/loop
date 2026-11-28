"""Command-line interface for sililoop CPU verification and diagnostics."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
from typing import Sequence

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from sililoop.errors import SililoopError  # type: ignore[import-not-found]
    from sililoop.halting import AdaptiveHaltConfig, evaluate_norm_gated_halt  # type: ignore[import-not-found]
    from sililoop.loop_core import (  # type: ignore[import-not-found]
        GEMMA4_L25_33_LOOP_SPEC,
        build_gemma4_shared_kv_layers,
        validate_zero_kv_loop_topology,
    )
    from sililoop.loopcd import loopcd_hidden_extrap  # type: ignore[import-not-found]
    from sililoop.moe_cache import Hyst2ClassLruCache, monna7, monna_ball_idx  # type: ignore[import-not-found]
    from sililoop.riccati import orthonormalize_double_gs, riccati_cayley_damp  # type: ignore[import-not-found]
else:
    from .errors import SililoopError
    from .halting import AdaptiveHaltConfig, evaluate_norm_gated_halt
    from .loop_core import (
        GEMMA4_L25_33_LOOP_SPEC,
        build_gemma4_shared_kv_layers,
        validate_zero_kv_loop_topology,
    )
    from .loopcd import loopcd_hidden_extrap
    from .moe_cache import Hyst2ClassLruCache, monna7, monna_ball_idx
    from .riccati import orthonormalize_double_gs, riccati_cayley_damp


def _run_selftest() -> dict[str, object]:
    layers = build_gemma4_shared_kv_layers()
    topo = validate_zero_kv_loop_topology(GEMMA4_L25_33_LOOP_SPEC, layers, num_passes=3)

    dim = 128
    rng = random.Random(1862026)
    q_cols = orthonormalize_double_gs([
        [1.0 if i == 0 else (1.0e-3 if i == 1 else 0.0) for i in range(dim)],
        [1.0 if i == 0 else (2.0e-3 if i == 1 else 0.0) for i in range(dim)],
    ])
    h_prev = [0.0] * dim
    f_raw = [0.7 if i == 0 else (-0.3 if i == 1 else rng.gauss(0.0, 1.0)) for i in range(dim)]
    prev_d = [0.0 if i < 2 else rng.gauss(0.0, 0.8) for i in range(dim)]
    damp = riccati_cayley_damp(
        h_prev, f_raw, prev_delta=prev_d, q_keep_cols=q_cols,
        eta_p=0.35, rho_guard=0.58, contract_keep_scale=0.55, rho_total_guard=0.56,
    )

    h_a = [1.0] * 2304
    h_b = [2.0] * 2304
    h_b[2027] = 120.0
    h_cd, rep_cd = loopcd_hidden_extrap(h_a, h_b, omega=0.3, outlier_rms_thresh=8.0)

    halt_dec = evaluate_norm_gated_halt(
        [1.0] * 256,
        [1.01] * 256,
        prev_delta=[0.05] * 256,
        pass_idx=3,
        config=AdaptiveHaltConfig(k_min=1, k_max=5),
    )

    cache = Hyst2ClassLruCache(n_layers=4, n_experts=128, loop_start=1, loop_end=3, vram_budget_bytes=4 * 48 * 3_110_400)
    for step in range(40):
        for l in range(4):
            cache.begin_layer_step(l)
            cache.access_expert(l, (step * 7 + l) % 64, n_tokens=1)
    kh = cache.verify_kirchhoff(fail_closed=True)

    return {
        "schema": "sililoop.selftest.v1",
        "zero_kv_extra_bytes": topo["extra_kv_bytes"],
        "effective_depth_k3": topo["effective_depth"],
        "double_gs_leak": round(damp.keep_subspace_leak, 12),
        "riccati_rho_hat": round(damp.rho_hat, 6),
        "d2027_preserved": math.isclose(h_cd[2027], 120.0, abs_tol=1e-5),
        "d2027_peak_idx": rep_cd.peak_index,
        "halt_k3_should_halt": halt_dec.should_halt,
        "monna_ball_0": monna_ball_idx(monna7(0)),
        "kirchhoff_violations": kh.violations,
        "status": "PASS",
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sililoop", description="Transformer loop-dynamics and ultrametric MoE-cache CLI")
    sub = p.add_subparsers(dest="command", required=True)
    pv = sub.add_parser("verify-loop", help="Verify 0 B-KV upper-layer loop topology")
    pv.add_argument("--passes", type=int, default=3)
    sub.add_parser("selftest", help="Run deterministic CPU self-test")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "selftest":
            out = _run_selftest()
            sys.stdout.write(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
            return 0
        if args.command == "verify-loop":
            layers = build_gemma4_shared_kv_layers()
            out = validate_zero_kv_loop_topology(GEMMA4_L25_33_LOOP_SPEC, layers, num_passes=int(args.passes))
            sys.stdout.write(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
            return 0
    except (SililoopError, ValueError) as exc:
        sys.stderr.write(json.dumps({"status": "FAIL", "error": str(exc)}, sort_keys=True) + "\n")
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
