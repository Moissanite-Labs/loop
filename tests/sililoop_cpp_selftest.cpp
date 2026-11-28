// SPDX-License-Identifier: Apache-2.0
#include "sililoop_core.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

uint64_t splitmix64(uint64_t& s) noexcept {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand_f32(uint64_t& s, float amp) noexcept {
    const double u = static_cast<double>(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(amp));
}

} // namespace

int main() {
    int fails = 0;
    auto chk = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "[FAIL] sililoop_cpp_selftest: %s\n", msg);
            ++fails;
        }
    };

    // 1. 0 B-KV upper-layer recurrent loop (L25..L33)
    sililoop::ZeroKvLoopSpec spec{};
    std::vector<sililoop::LoopLayerDesc> layers(spec.total_layers);
    for (uint32_t l = 0u; l < spec.total_layers; ++l) {
        const bool shared = (l >= spec.first_shared_layer);
        layers[l] = {l, static_cast<uint8_t>(shared ? 1u : 0u), shared ? -1 : 0, shared ? -1 : 0,
                     shared ? (((l % 5u) == 4u) ? 14u : 13u) : l};
    }
    uint64_t extra_kv = 999ULL;
    chk(sililoop::validate_zero_kv_loop_topology(spec, layers, 3u, extra_kv) == SILILOOP_OK && extra_kv == 0ULL,
        "L25..L33 0 B-KV loop valid");
    chk(sililoop::compute_loop_controller_params(spec) == 2695680ULL, "2,695,680 loop controller params");
    layers[27].k_proj_idx = 5;
    chk(sililoop::validate_zero_kv_loop_topology(spec, layers, 3u, extra_kv) == SILILOOP_ERR_KV_GROWTH_FORBIDDEN,
        "rejects KV allocation inside loop");

    // 2. Double-GS QR orthonormal keep-subspace projector (<= 1e-7 leak) + Riccati-Cayley contraction
    const size_t dim = 128u;
    const uint32_t rank = 2u;
    std::vector<double> raw_basis(dim * rank, 0.0), q_d;
    raw_basis[0 * rank + 0] = 1.0;
    raw_basis[0 * rank + 1] = 1.0;
    raw_basis[1 * rank + 1] = 1.0e-4; // Nearly collinear! Double-GS handles cleanly.
    chk(sililoop::orthonormalize_double_gs_f64(raw_basis.data(), dim, rank, q_d) == SILILOOP_OK,
        "Double-GS QR succeeds on nearly collinear basis");
    std::vector<float> q_f32(dim * rank);
    for (size_t i = 0u; i < dim * rank; ++i) q_f32[i] = static_cast<float>(q_d[i]);

    std::vector<float> h_prev(dim, 0.0f), f_raw(dim, 0.0f), prev_d(dim, 0.0f), h_p3(dim, 0.0f), h_p4(dim, 0.0f);
    prev_d[2] = 1.0f;
    f_raw[0] = 0.7f;
    f_raw[1] = -0.3f;
    f_raw[2] = 2.0f;
    f_raw[3] = 2.0f;
    chk(sililoop::riccati_cayley_extrapolate_f32(
            h_prev.data(), f_raw.data(), prev_d.data(), q_f32.data(),
            nullptr, nullptr, nullptr, h_p3.data(), dim, rank,
            0.35f, 0.0f, 0.60f, 1.0f, 0.0f) == SILILOOP_OK,
        "Riccati p=3 OK");
    chk(std::fabs(h_p3[0] - 0.7f) < 1.0e-6f && std::fabs(h_p3[1] + 0.3f) < 1.0e-6f,
        "Riccati p=3 keeps Q_keep untouched");

    // Measure orthogonal leak of perpendicular update directly
    std::vector<float> test_v(dim, 1.25f);
    sililoop::project_out_double_gs_f32(test_v.data(), q_f32.data(), dim, rank);
    chk(sililoop::measure_subspace_leak_f32(test_v.data(), q_f32.data(), dim, rank) <= 1.0e-7,
        "Double-GS leak <= 1e-7");

    chk(sililoop::riccati_cayley_extrapolate_f32(
            h_prev.data(), f_raw.data(), prev_d.data(), q_f32.data(),
            nullptr, nullptr, nullptr, h_p4.data(), dim, rank,
            0.35f, 0.0f, 0.56f, 0.55f, 0.56f) == SILILOOP_OK,
        "Riccati p=4 OK");
    double ss_p4 = 0.0;
    for (float v : h_p4) ss_p4 += static_cast<double>(v) * static_cast<double>(v);
    chk(std::sqrt(ss_p4) < SILILOOP_RHO_MAX, "Riccati p=4 rho < 0.618034");
    chk(sililoop::riccati_cayley_extrapolate_f32(
            h_prev.data(), f_raw.data(), prev_d.data(), q_f32.data(),
            nullptr, nullptr, nullptr, h_p4.data(), dim, rank,
            0.35f, 0.0f, 0.56f, 0.55f, 0.65f) == SILILOOP_ERR_RHO_GE_LIMIT,
        "Riccati rejects rho_total_guard >= 0.618034");

    // 3. HYST_2 + ClassLRU(CRF=128) + Monna 2^7 + Physical Kirchhoff Conservation + W_router Lookahead
    static sililoop::Hyst2ClassLruCache<4u, 128u> cache;
    uint64_t exp_bytes[4][128]{};
    for (size_t l = 0u; l < 4u; ++l)
        for (size_t e = 0u; e < 128u; ++e)
            exp_bytes[l][e] = 3110400ULL;
    cache.init(1u, 3u, 4ULL * 48ULL * 3110400ULL, exp_bytes, 64u);
    for (uint32_t step = 0u; step < 30u; ++step) {
        for (uint32_t l = 0u; l < 4u; ++l) {
            cache.begin_layer(l);
            cache.access(l, (step * 5u + l) & 63u, 1u);
        }
    }
    const auto kh = cache.verify_kirchhoff();
    chk(kh.violations == 0ULL && cache.kirchhoff_imbalance == 0ULL, "HYST_2 Kirchhoff conservation == 0");

    // Negative Kirchhoff check: overlap two VRAM slots
    cache.hot_slot_vram_off[1][0] = cache.hot_slot_vram_off[0][0];
    chk(cache.verify_kirchhoff().violations > 0ULL, "Kirchhoff catches overlapping VRAM spans");

    // W_router Lookahead parity + canonical sum bit pattern
    uint64_t rng = 0x186B42C19A2D5E01ULL;
    std::array<float, 128> tree_vec{};
    for (float& v : tree_vec) v = rand_f32(rng, 3.0f);
    float tree_sum = 0.0f;
    chk(sililoop_canonical_sum_block128_f32(tree_vec.data(), 128u, &tree_sum) == SILILOOP_OK, "tree sum OK");

    std::vector<float> h_in(64u), w_r(128u * 64u);
    for (float& v : h_in) v = rand_f32(rng, 1.0f);
    for (float& v : w_r) v = rand_f32(rng, 0.25f);
    const uint32_t hot_m[4] = {0xFFFFFFFFu, 0u, 0u, 0u};
    const uint32_t prev_m[4] = {0u, 1u, 0u, 0u};
    const auto pred = sililoop::predict_w_router_lookahead(
        h_in.data(), nullptr, w_r.data(), nullptr, hot_m, prev_m, true, 64u, 24u);
    chk((pred.pred_cold_bm[1] & 1u) != 0u, "W_router union includes prev_active cold expert");

    std::printf("{\"target\":\"sililoop_cpp_selftest\",\"fails\":%d,\"tree_bits\":\"0x%08x\",\"hot_slots\":%u}\n",
                fails, sililoop_f32_bits(tree_sum), cache.hot_slots_active);
    return fails == 0 ? 0 : 1;
}
