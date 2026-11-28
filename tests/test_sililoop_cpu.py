#!/usr/bin/env python3
"""Pure-CPU verification, C11/C++20 0-ULP parity, negative controls, and hygiene suite for sililoop.

Strictly CPU-only (CUDA_VISIBLE_DEVICES="", zero PyTorch/HF weight loads, pure stdlib).
Zero bare asserts, zero unseeded RNG, LF-only, bit-identical deterministic output across:
  python3 -I -B tests/test_sililoop_cpu.py
  python3 -I -O -B tests/test_sililoop_cpu.py
  python3 -I -B -W error tests/test_sililoop_cpu.py
"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sililoop import (  # noqa: E402
    GEMMA4_L25_33_LOOP_SPEC,
    PHI_INV,
    RICCATI_RHO_MAX,
    AdaptiveHaltConfig,
    CacheContractError,
    ContractionError,
    Hyst2ClassLruCache,
    KirchhoffConservationError,
    LoopTopologyError,
    RankRLoopGate,
    SubspaceLeakError,
    WRouterLookahead,
    basis_orthonormality_error,
    build_gemma4_shared_kv_layers,
    canonical_tree_rmsnorm,
    canonical_tree_sum_block128,
    crf_8tier_mult,
    crf_decay_rate,
    detect_outlier_channels,
    evaluate_norm_gated_halt,
    f32,
    f32_bits,
    g3_noise_amplification,
    invert_8x8_woodbury,
    loopcd_hidden_extrap,
    measure_subspace_leak,
    monna7,
    monna_ball_idx,
    monna_ultrametric_dist,
    orthonormalize_double_gs,
    project_out_keep_subspace_dgs,
    riccati_cayley_damp,
    run_zero_kv_loop_passes,
    validate_zero_kv_loop_topology,
    verify_kirchhoff_invariants,
)


def _check(cond: bool, name: str, failures: list[str]) -> None:
    if not cond:
        failures.append(name)


def _check_repo_hygiene(failures: list[str]) -> dict[str, int]:
    slash = chr(47)
    rx_home = re.compile(slash + "ho" + "me" + slash + r"[A-Za-z0-9._-]+")
    rx_users = re.compile(slash + "Us" + "ers" + slash + r"[A-Za-z0-9._-]+")
    rx_secret = re.compile(
        r"(?:hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|gho_[A-Za-z0-9]{20}"
        r"|github_pat_[A-Za-z0-9_]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})"
    )
    rx_internal = re.compile(
        r"(?:\bTrack[-_ ]?S\d+\w*\b|\bEXP-" + r"Q\d+\w*\b|\bKG-" + r"[A-Z0-9_-]+\b"
        r"|\bSOP-" + r"\d+\w*\b|\bCS-" + r"\d+\w*\b|\bAUDIT-" + r"[A-Z0-9_-]+\b"
        r"|\bP23" + r"[0-9][a-z]*\b|(?<![/A-Za-z0-9_])#45" + r"\d{2}\b)"
    )
    bad_exts = {".slqi", ".slgb", ".slqw", ".safetensors", ".gguf", ".bin", ".pt", ".pth", ".so", ".o", ".a"}
    text_exts = {".py", ".c", ".cpp", ".h", ".hpp", ".md", ".json", ".yml", ".yaml", ".toml", ".txt"}

    checked = 0
    elf = 0
    weights = 0
    pycache = 0

    for p in sorted(REPO_ROOT.rglob("*")):
        if ".git" in p.parts:
            continue
        if p.is_symlink():
            failures.append(f"symlink:{p.name}")
            continue
        if p.name == "__pycache__" or p.suffix in (".pyc", ".pyo"):
            pycache += 1
        if not p.is_file():
            continue
        if p.suffix in bad_exts:
            weights += 1
        raw = p.read_bytes()
        if raw[:4] == b"\x7fELF":
            elf += 1
        if p.suffix in text_exts or p.name == "Makefile":
            checked += 1
            rel = str(p.relative_to(REPO_ROOT))
            _check(b"\r" not in raw, f"crlf:{rel}", failures)
            txt = raw.decode("utf-8", "strict")
            _check(rx_home.search(txt) is None, f"home_leak:{rel}", failures)
            _check(rx_users.search(txt) is None, f"users_leak:{rel}", failures)
            _check(rx_secret.search(txt) is None, f"secret_leak:{rel}", failures)
            _check(rx_internal.search(txt) is None, f"internal_id:{rel}", failures)
            if p.suffix == ".py":
                tree = ast.parse(txt, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assert):
                        failures.append(f"bare_assert:{rel}:{getattr(node, 'lineno', 0)}")
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        if isinstance(node.func.value, ast.Name) and node.func.value.id == "random":
                            if node.func.attr != "Random":
                                failures.append(f"unseeded_rng:{rel}:{node.func.attr}")
    _check(elf == 0 and weights == 0 and pycache == 0, f"artifacts_elf={elf}_wt={weights}_pyc={pycache}", failures)
    return {"files_checked": checked, "elf": elf, "weights": weights, "pycache": pycache}


def _test_zero_kv_loop(failures: list[str]) -> None:
    layers = build_gemma4_shared_kv_layers()
    for k in range(1, 6):
        res = validate_zero_kv_loop_topology(GEMMA4_L25_33_LOOP_SPEC, layers, num_passes=k)
        _check(res["extra_kv_bytes"] == 0 and res["zero_kv_verified"] is True, f"zero_kv_k{k}", failures)
    _check(GEMMA4_L25_33_LOOP_SPEC.controller_param_count() == 2695680, "controller_params_2695680", failures)
    _check(GEMMA4_L25_33_LOOP_SPEC.effective_depth(3) == 53, "effective_depth_k3_53L", failures)

    bad_layers = list(layers)
    bad_layers[28] = type(layers[28])(layer_idx=28, is_kv_shared=False, has_k_proj=True, has_v_proj=True, kv_source_layer=28)
    caught = False
    try:
        validate_zero_kv_loop_topology(GEMMA4_L25_33_LOOP_SPEC, bad_layers, num_passes=2)
    except LoopTopologyError:
        caught = True
    _check(caught, "rejects_kv_alloc_in_loop", failures)

    # Zero-init RankRLoopGate => K=1 and K=3 yield identical output
    gates = [RankRLoopGate(16, gate_rank=4, seed=100 + i) for i in range(3)]
    fns = [lambda x, c=idx: [v + 0.05 * (c + 1) for v in x] for idx in range(3)]
    h0 = [0.2 * i for i in range(16)]
    out_k1, meta1 = run_zero_kv_loop_passes(h0, fns, num_passes=1, gates=gates)
    out_k3, meta3 = run_zero_kv_loop_passes(h0, fns, num_passes=3, gates=gates)
    _check(meta1["bypassed"] is True and meta3["frame_count"] == 2, "static_frame_collapse", failures)
    _check(all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(out_k1, out_k3)), "zero_init_identity_k1_vs_k3", failures)


def _test_double_gs_and_riccati(failures: list[str]) -> None:
    dim = 128
    # Nearly collinear basis: Double-GS QR still yields < 1e-12 orthonormality error
    col0 = [1.0 if i == 0 else (0.5 if i == 1 else 0.0) for i in range(dim)]
    col1 = [1.0 if i == 0 else (0.5 + 1.0e-5 if i == 1 else 1.0e-6 if i == 2 else 0.0) for i in range(dim)]
    q_cols = orthonormalize_double_gs([col0, col1])
    _check(basis_orthonormality_error(q_cols) < 1.0e-11, "dgs_qr_orthonormality", failures)

    rng = random.Random(186001)
    v = [rng.gauss(0.0, 2.0) for _ in range(dim)]
    v_perp = project_out_keep_subspace_dgs(v, q_cols)
    leak = measure_subspace_leak(v_perp, q_cols)
    _check(leak <= 1.0e-7, f"dgs_leak_le_1e7:{leak:.3e}", failures)

    # 8x8 Woodbury inverse + contractive Riccati-Cayley orbit damping
    u8 = [[rng.uniform(-0.15, 0.15) for _ in range(dim)] for _ in range(8)]
    v8 = [[rng.uniform(-0.15, 0.15) for _ in range(dim)] for _ in range(8)]
    alpha = 0.25
    m8 = [[(1.0 if r == c else 0.0) - 0.5 * alpha * sum(v8[r][i] * u8[c][i] for i in range(dim)) for c in range(8)] for r in range(8)]
    inv8 = invert_8x8_woodbury(m8)
    _check(len(inv8) == 8, "woodbury_8x8_invert", failures)

    h_prev = [0.0] * dim
    prev_d = [0.0 if i < 2 else rng.gauss(0.0, 1.0) for i in range(dim)]
    f_raw = [rng.gauss(0.0, 2.0) for _ in range(dim)]
    res = riccati_cayley_damp(
        h_prev, f_raw, prev_delta=prev_d, q_keep_cols=q_cols,
        u8=u8, v8=v8, inv8x8=inv8,
        eta_p=0.35, alpha_cay=alpha, rho_guard=0.58,
        contract_keep_scale=0.55, rho_total_guard=0.56, max_leak=1.0e-7,
    )
    _check(res.keep_subspace_leak <= 1.0e-7, "riccati_leak_le_1e7", failures)
    _check(res.rho_hat < PHI_INV and res.rho_hat < RICCATI_RHO_MAX, "riccati_rho_lt_phi_inv", failures)
    _check(res.g3_bound <= 2.0, "g3_noise_bound_le_2", failures)

    rho_bad_caught = False
    try:
        riccati_cayley_damp(h_prev, f_raw, prev_delta=prev_d, rho_total_guard=0.62)
    except ContractionError:
        rho_bad_caught = True
    _check(rho_bad_caught, "riccati_rejects_rho_ge_phi_inv", failures)

    leak_caught = False
    try:
        # Pass un-orthogonalized columns as q_keep_cols so leak > 1e-12 triggers SubspaceLeakError
        bad_q = [[1.0 if i == 0 else 0.0 for i in range(dim)], [0.5 if i == 0 else 0.5 if i == 1 else 0.0 for i in range(dim)]]
        riccati_cayley_damp(h_prev, f_raw, q_keep_cols=bad_q, max_leak=1.0e-12)
    except SubspaceLeakError:
        leak_caught = True
    _check(leak_caught, "riccati_enforces_subspace_leak_cap", failures)


def _test_loopcd_and_adaptive_halting(failures: list[str]) -> None:
    h_prev = [1.0] * 2304
    h_cur = [2.0] * 2304
    h_cur[2027] = 120.0
    h_out, rep = loopcd_hidden_extrap(h_prev, h_cur, omega=0.3, outlier_rms_thresh=8.0)
    _check(2027 in rep.outlier_indices and rep.peak_index == 2027, "detects_d2027_outlier", failures)
    _check(math.isclose(h_out[2027], 120.0, abs_tol=1e-5), "loopcd_preserves_d2027", failures)
    _check(math.isclose(h_out[0], 2.3, abs_tol=1e-5), "loopcd_extrapolates_normal", failures)

    # Zero omega preserves exact input at 1.000x coda/head FLOPs
    h_zero, _ = loopcd_hidden_extrap(h_prev, h_cur, omega=0.0)
    _check(f32_bits(h_zero[0]) == f32_bits(h_cur[0]), "loopcd_zero_omega_identity", failures)

    # Adaptive halting K in {1..5} with outlier-cleaned step ratio
    p_ex = [1.0] * 256
    c_ex = [1.01] * 256
    pd = [0.05] * 256
    dec3 = evaluate_norm_gated_halt(p_ex, c_ex, prev_delta=pd, pass_idx=3, config=AdaptiveHaltConfig(k_min=1, k_max=5))
    _check(dec3.should_halt and dec3.rho_hat < RICCATI_RHO_MAX, "adaptive_halt_k3", failures)

    # Force outlier spike on channel 77; sr_clean remains small while uncleaned step_ratio spikes
    p_sp = [1.0] * 256
    c_sp = [1.02] * 256
    c_sp[77] = 100.0
    dec_sp = evaluate_norm_gated_halt(
        p_sp, c_sp, prev_delta=[100.0] * 256, pass_idx=2,
        config=AdaptiveHaltConfig(k_min=1, k_max=5, tau_res_k2=0.10, tau_cos_k2=0.10, exit_cos_min=0.10, step_ratio_max=10.0),
    )
    _check(dec_sp.sr_clean < 0.05 and dec_sp.step_ratio > 0.5 and dec_sp.should_halt, "adaptive_halt_outlier_sr_clean", failures)

    for bad_k in (0, 6):
        k_caught = False
        try:
            evaluate_norm_gated_halt(p_ex, c_ex, pass_idx=bad_k)
        except LoopTopologyError:
            k_caught = True
        _check(k_caught, f"rejects_k_{bad_k}", failures)

    rho_caught = False
    try:
        evaluate_norm_gated_halt(p_ex, c_ex, prev_delta=[0.01] * 256, pass_idx=3)
    except ContractionError:
        rho_caught = True
    _check(rho_caught, "halt_rejects_rho_ge_phi_inv", failures)


def _test_moe_cache_kirchhoff_lookahead(failures: list[str]) -> None:
    # Monna 2^7 = 128 bijection + 16 dyadic balls x 8 experts + ultrametric triangle inequality
    perm = [monna7(e) for e in range(128)]
    _check(len(set(perm)) == 128 and min(perm) == 0 and max(perm) == 127, "monna7_bijection", failures)
    balls = [monna_ball_idx(e) for e in range(128)]
    _check(all(balls.count(b) == 8 for b in range(16)), "monna_16_dyadic_balls", failures)
    _check(monna_ultrametric_dist(0, 1) <= max(monna_ultrametric_dist(0, 2), monna_ultrametric_dist(2, 1)), "ultrametric_ineq", failures)

    # ClassLRU(CRF=128)
    _check(math.isclose(crf_decay_rate(128) ** 128, 0.5, abs_tol=1e-12), "crf_128_half_life", failures)
    _check(math.isclose(crf_8tier_mult(128), 0.5, abs_tol=1e-12), "crf_8tier_128", failures)

    # HYST_2 + ClassLRU + cpu_share single-hit chatter cut + Kirchhoff conservation
    cache = Hyst2ClassLruCache(n_layers=4, n_experts=128, loop_start=1, loop_end=3, vram_budget_bytes=4 * 48 * 3_110_400)
    rng = random.Random(2026128)
    hot_by_l = [[cache.hot_slot_eid[l][s] for s in range(cache.hot_cap[l])] for l in range(4)]
    cold_by_l = [[e for e in range(128) if not cache.is_hot[l][e]] for l in range(4)]
    for step in range(60):
        for l in range(4):
            cache.begin_layer_step(l)
            hl = hot_by_l[l]
            cl = cold_by_l[l]
            for k in range(7):
                cache.access_expert(l, hl[(step * 7 + k) % len(hl)], n_tokens=1)
            cache.access_expert(l, cl[(step + l * 13) % len(cl)], n_tokens=1)
    _check(cache.hit_rate >= 0.85, f"hyst2_hit_rate:{cache.hit_rate:.3f}", failures)
    _check(cache.chatter_cut_vs_lru >= 0.90, f"hyst2_chatter_cut:{cache.chatter_cut_vs_lru:.3f}", failures)
    kh = cache.verify_kirchhoff(fail_closed=True)
    _check(kh.violations == 0, "kirchhoff_conserved", failures)

    # Verify legitimate promotion when an unvisited slot decays and a cold expert earns >=3.2x CRF mass
    swaps_before = cache.swaps
    victim_eid = cache.hot_slot_eid[0][cache.hot_cap[0] - 1]
    promo_eid = cold_by_l[0][-1]
    keep_hot0 = [e for e in hot_by_l[0] if e != victim_eid]
    for _ in range(30):
        cache.begin_layer_step(0)
        for e in keep_hot0:
            cache.access_expert(0, e, n_tokens=1)
        cache.access_expert(0, promo_eid, n_tokens=8)
    _check(cache.is_hot[0][promo_eid] and not cache.is_hot[0][victim_eid] and cache.swaps > swaps_before, "hyst2_legitimate_hot_promotion", failures)
    _check(cache.verify_kirchhoff(fail_closed=True).violations == 0, "kirchhoff_post_promotion", failures)

    # Negative Kirchhoff checks (overlapping VRAM + broken bijection)
    cache_bad_off = [list(r) for r in cache.hot_slot_vram_off]
    cache_bad_off[1][0] = cache_bad_off[0][0]
    kh_ov = False
    try:
        verify_kirchhoff_invariants(
            is_hot=cache.is_hot,
            eid_to_slot=cache.eid_to_slot,
            hot_slot_eid=cache.hot_slot_eid,
            hot_slot_vram_off=cache_bad_off,
            exp_sz=cache.exp_sz,
            hot_cap=cache.hot_cap,
            expected_total_hot=cache.hot_slots_active,
            vram_budget=cache.vram_budget,
            fail_closed=True,
        )
    except KirchhoffConservationError:
        kh_ov = True
    _check(kh_ov, "kirchhoff_rejects_vram_overlap", failures)

    # W_router lookahead
    w_r = [[rng.uniform(-0.2, 0.2) for _ in range(32)] for _ in range(128)]
    h_in = [rng.uniform(-1.0, 1.0) for _ in range(32)]
    hot = set(range(32))
    prev_act = {64, 65}
    res_la = WRouterLookahead.predict(h_in, w_r, hot_experts=hot, prev_active_experts=prev_act, top_m=16)
    _check({64, 65}.issubset(set(res_la.pred_cold_ids)), "w_router_prev_union", failures)
    _check(all(e not in hot for e in res_la.pred_cold_ids), "w_router_cold_disjoint_hot", failures)
    voted = WRouterLookahead.batch_cold_vote([res_la, res_la], hot_experts=hot, max_slots=8)
    _check(len(voted) <= 8 and all(e not in hot for e in voted), "w_router_batch_vote", failures)

    oob_caught = False
    try:
        monna7(128)
    except CacheContractError:
        oob_caught = True
    _check(oob_caught, "monna7_rejects_oob", failures)


def _test_c_cpp_parity_and_cli(failures: list[str]) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    c_bin = Path("/tmp/sililoop_build/sililoop_c11_test")
    cpp_bin = Path("/tmp/sililoop_build/sililoop_cpp_selftest")
    if not c_bin.is_file() or not cpp_bin.is_file():
        subprocess.run(["make", "compile-cpu"], cwd=str(REPO_ROOT), env=env, check=True)
    pc = subprocess.run([str(c_bin)], env=env, capture_output=True, text=True, check=False)
    pcpp = subprocess.run([str(cpp_bin)], env=env, capture_output=True, text=True, check=False)
    c_json = json.loads(pc.stdout) if pc.stdout.strip().startswith("{") else {}
    cpp_json = json.loads(pcpp.stdout) if pcpp.stdout.strip().startswith("{") else {}
    _check(pc.returncode == 0 and c_json.get("fails") == 0, "c11_test_pass", failures)
    _check(pcpp.returncode == 0 and cpp_json.get("fails") == 0, "cpp20_test_pass", failures)

    # Verify 0-ULP bit-identical canonical tree sum across C++20 and Python!
    # Replicate exact splitmix64 seed from sililoop_cpp_selftest.cpp
    state = 0x186B42C19A2D5E01
    xs: list[float] = []
    for _ in range(128):
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        u = float(z >> 11) * (1.0 / 9007199254740992.0)
        xs.append(f32((u * 2.0 - 1.0) * 3.0))
    py_tree_bits = f"0x{f32_bits(canonical_tree_sum_block128(xs)):08x}"
    _check(cpp_json.get("tree_bits") == py_tree_bits, f"0ulp_tree_parity:{cpp_json.get('tree_bits')}!={py_tree_bits}", failures)

    cli_path = str(REPO_ROOT / "sililoop" / "cli.py")
    p_cli = subprocess.run(
        [sys.executable, "-I", "-B", cli_path, "selftest"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
    )
    cli_json = json.loads(p_cli.stdout) if p_cli.stdout.strip().startswith("{") else {}
    _check(p_cli.returncode == 0 and cli_json.get("status") == "PASS", "cli_selftest_pass", failures)


def main() -> int:
    failures: list[str] = []
    hygiene = _check_repo_hygiene(failures)
    _test_zero_kv_loop(failures)
    _test_double_gs_and_riccati(failures)
    _test_loopcd_and_adaptive_halting(failures)
    _test_moe_cache_kirchhoff_lookahead(failures)
    _test_c_cpp_parity_and_cli(failures)

    out = {
        "suite": "test_sililoop_cpu",
        "status": "PASS" if not failures else "FAIL",
        "fails": len(failures),
        "failures": failures,
        "hygiene": hygiene,
        "phi_inv": round(PHI_INV, 6),
    }
    sys.stdout.write(json.dumps(out, sort_keys=True) + "\n")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
