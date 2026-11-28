// SPDX-License-Identifier: Apache-2.0
// sililoop_core.hpp - C++20 Header-Only Core for:
//   1. 0 B-KV Upper-Layer Recurrent Loop Topology (L25..L33) & Static Frame Collapse
//   2. Double-GS QR Orthonormal Keep-Subspace Projector (<= 1e-7 leak)
//   3. Contractive Riccati-Cayley Orbit Damper (rho_hat < phi^-1 = 0.618034)
//   4. LoopCD-Hidden Pre-Coda Extrapolation & Outlier-Channel (d_2027) FP32 Guard
//   5. Norm-Gated Adaptive Halting (K in {1..5})
//   6. HYST_2 + ClassLRU(CRF=128) + Monna 2^7=128 Cache + Kirchhoff Verifier + W_router Lookahead

#ifndef SILILOOP_CORE_HPP
#define SILILOOP_CORE_HPP

#include "sililoop_c_abi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sililoop {

// ----------------------------------------------------------------------------
// 1. 0 B-KV Upper-Layer Recurrent Loop Topology Validator
// ----------------------------------------------------------------------------

struct LoopLayerDesc {
    uint32_t layer_idx = 0u;
    uint8_t  is_kv_shared = 0u;
    int32_t  k_proj_idx = -1;
    int32_t  v_proj_idx = -1;
    uint32_t kv_source_layer = 0u;
};

struct ZeroKvLoopSpec {
    uint32_t total_layers = 35u;
    uint32_t first_shared_layer = 15u;
    uint32_t loop_start = 25u;
    uint32_t loop_end = 33u; // inclusive [25..33]
    uint32_t hidden_size = 1536u;
    uint32_t gate_rank = 16u;
    uint32_t num_gates = 3u; // q, mlp, ple
};

inline uint64_t compute_loop_controller_params(const ZeroKvLoopSpec& spec) noexcept {
    const uint64_t span = static_cast<uint64_t>(spec.loop_end - spec.loop_start + 1u);
    const uint64_t proj_params = span * spec.num_gates * 4ULL * spec.gate_rank * spec.hidden_size;
    const uint64_t query_params = span * spec.num_gates * spec.hidden_size;
    return proj_params + query_params;
}

inline SililoopStatus validate_zero_kv_loop_topology(
    const ZeroKvLoopSpec& spec,
    const std::vector<LoopLayerDesc>& layers,
    uint32_t num_passes,
    uint64_t& out_extra_kv_bytes
) noexcept {
    out_extra_kv_bytes = 0ULL;
    if (num_passes < SILILOOP_MIN_PASSES || num_passes > SILILOOP_MAX_PASSES) {
        return SILILOOP_ERR_LOOP_K_INVALID;
    }
    if (layers.size() != spec.total_layers) {
        return SILILOOP_ERR_BAD_DIMS;
    }
    if (spec.first_shared_layer > spec.loop_start || spec.loop_end >= spec.total_layers ||
        spec.loop_start > spec.loop_end) {
        return SILILOOP_ERR_BAD_DIMS;
    }
    for (uint32_t l = spec.loop_start; l <= spec.loop_end; ++l) {
        const auto& ld = layers[l];
        if (ld.layer_idx != l || ld.is_kv_shared == 0u) return SILILOOP_ERR_KV_GROWTH_FORBIDDEN;
        if (ld.k_proj_idx >= 0 || ld.v_proj_idx >= 0) return SILILOOP_ERR_KV_GROWTH_FORBIDDEN;
        if (ld.kv_source_layer >= spec.loop_start) return SILILOOP_ERR_KV_GROWTH_FORBIDDEN;
    }
    return SILILOOP_OK;
}

// ----------------------------------------------------------------------------
// 2. Double-GS QR Orthonormal Keep-Subspace Projector (<= 1e-7 Leak)
// ----------------------------------------------------------------------------

inline SililoopStatus orthonormalize_double_gs_f64(
    const double* basis_in, // [dim, rank] row-major
    size_t dim,
    size_t rank,
    std::vector<double>& q_out // [dim, rank] row-major
) {
    if (basis_in == nullptr) return SILILOOP_ERR_NULL_PTR;
    if (dim == 0u || rank == 0u || rank > dim) return SILILOOP_ERR_BAD_DIMS;
    q_out.assign(dim * rank, 0.0);
    for (size_t i = 0u; i < dim * rank; ++i) {
        if (!std::isfinite(basis_in[i])) return SILILOOP_ERR_NONFINITE;
        q_out[i] = basis_in[i];
    }
    for (size_t c = 0u; c < rank; ++c) {
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t prev = 0u; prev < c; ++prev) {
                double dot = 0.0;
                for (size_t i = 0u; i < dim; ++i) {
                    dot += q_out[i * rank + prev] * q_out[i * rank + c];
                }
                for (size_t i = 0u; i < dim; ++i) {
                    q_out[i * rank + c] -= dot * q_out[i * rank + prev];
                }
            }
        }
        double norm_sq = 0.0;
        for (size_t i = 0u; i < dim; ++i) {
            const double v = q_out[i * rank + c];
            norm_sq += v * v;
        }
        if (norm_sq <= 1.0e-24) return SILILOOP_ERR_BAD_DIMS;
        const double inv_n = 1.0 / std::sqrt(norm_sq);
        for (size_t i = 0u; i < dim; ++i) {
            q_out[i * rank + c] *= inv_n;
        }
    }
    return SILILOOP_OK;
}

inline void project_out_double_gs_f32(
    float* vec,
    const float* q_keep, // [dim, rank_keep] row-major orthonormal basis
    size_t dim,
    uint32_t rank_keep
) {
    if (vec == nullptr || q_keep == nullptr || rank_keep == 0u || dim == 0u) return;
    std::vector<double> coeffs(rank_keep, 0.0);
    for (int gs = 0; gs < 2; ++gs) {
        std::fill(coeffs.begin(), coeffs.end(), 0.0);
        for (uint32_t r = 0u; r < rank_keep; ++r) {
            double acc = 0.0;
            for (size_t i = 0u; i < dim; ++i) {
                acc += static_cast<double>(q_keep[i * rank_keep + r]) * static_cast<double>(vec[i]);
            }
            coeffs[r] = acc;
        }
        for (size_t i = 0u; i < dim; ++i) {
            double sub = 0.0;
            for (uint32_t r = 0u; r < rank_keep; ++r) {
                sub += static_cast<double>(q_keep[i * rank_keep + r]) * coeffs[r];
            }
            vec[i] = static_cast<float>(static_cast<double>(vec[i]) - sub);
        }
    }
}

inline double measure_subspace_leak_f32(
    const float* vec,
    const float* q_keep,
    size_t dim,
    uint32_t rank_keep
) {
    if (vec == nullptr || q_keep == nullptr || rank_keep == 0u || dim == 0u) return 0.0;
    double vec_sq = 0.0;
    for (size_t i = 0u; i < dim; ++i) {
        vec_sq += static_cast<double>(vec[i]) * static_cast<double>(vec[i]);
    }
    const double vec_norm = std::sqrt(vec_sq);
    if (vec_norm <= 1.0e-12) return 0.0;
    double proj_sq = 0.0;
    for (uint32_t r = 0u; r < rank_keep; ++r) {
        double d = 0.0;
        for (size_t i = 0u; i < dim; ++i) {
            d += static_cast<double>(q_keep[i * rank_keep + r]) * static_cast<double>(vec[i]);
        }
        proj_sq += d * d;
    }
    return std::sqrt(proj_sq) / vec_norm;
}

// ----------------------------------------------------------------------------
// 3. Contractive Riccati-Cayley Orbit Damper (rho_hat < 0.618034)
// ----------------------------------------------------------------------------

inline double g3_noise_amplification(double rho) noexcept {
    return 1.0 + rho + rho * rho;
}

inline bool invert_woodbury_8x8(const float mat64[64], float inv_out[64]) noexcept {
    double a[8][16]{};
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) a[r][c] = static_cast<double>(mat64[r * 8 + c]);
        a[r][r + 8] = 1.0;
    }
    for (int col = 0; col < 8; ++col) {
        int piv = col;
        double best = std::fabs(a[col][col]);
        for (int r = col + 1; r < 8; ++r) {
            const double cand = std::fabs(a[r][col]);
            if (cand > best) {
                best = cand;
                piv = r;
            }
        }
        if (best < 1.0e-12) return false;
        if (piv != col) {
            for (int c = 0; c < 16; ++c) std::swap(a[col][c], a[piv][c]);
        }
        const double inv_d = 1.0 / a[col][col];
        for (int c = 0; c < 16; ++c) a[col][c] *= inv_d;
        for (int r = 0; r < 8; ++r) {
            if (r == col) continue;
            const double f = a[r][col];
            for (int c = 0; c < 16; ++c) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) inv_out[r * 8 + c] = static_cast<float>(a[r][c + 8]);
    }
    return true;
}

inline SililoopStatus riccati_cayley_extrapolate_f32(
    const float* h_prev,
    const float* f_raw,
    const float* prev_delta,
    const float* q_keep_col, // [dim, rank_keep] row-major or nullptr
    const float* u8,         // [dim, 8] or nullptr
    const float* v8,         // [dim, 8] or nullptr
    const float* inv64,      // [8, 8] or nullptr
    float* h_next_out,
    size_t dim,
    uint32_t rank_keep,
    float eta_p,
    float alpha_cay,
    float rho_guard,
    float contract_keep_scale = 1.0f,
    float rho_total_guard = 0.0f
) {
    if (h_prev == nullptr || f_raw == nullptr || h_next_out == nullptr) return SILILOOP_ERR_NULL_PTR;
    if (dim == 0u || dim > 16384u) return SILILOOP_ERR_BAD_DIMS;
    if (rho_total_guard >= static_cast<float>(SILILOOP_RHO_MAX)) return SILILOOP_ERR_RHO_GE_LIMIT;

    std::vector<float> delta(dim), proj(dim), d_keep(dim), cand_perp(dim), sq_proj(dim), sq_pd(dim);
    for (size_t i = 0u; i < dim; ++i) {
        if (!std::isfinite(h_prev[i]) || !std::isfinite(f_raw[i])) return SILILOOP_ERR_NONFINITE;
        delta[i] = f_raw[i] - h_prev[i];
        proj[i] = delta[i];
        if (prev_delta != nullptr) {
            if (!std::isfinite(prev_delta[i])) return SILILOOP_ERR_NONFINITE;
            sq_pd[i] = prev_delta[i] * prev_delta[i];
        }
    }

    project_out_double_gs_f32(proj.data(), q_keep_col, dim, rank_keep);
    for (size_t i = 0u; i < dim; ++i) {
        d_keep[i] = delta[i] - proj[i];
        sq_proj[i] = proj[i] * proj[i];
    }

    float ss_proj = 0.0f, ss_pd = 0.0f;
    if (sililoop_canonical_sum_block128_f32(sq_proj.data(), dim, &ss_proj) != SILILOOP_OK) {
        return SILILOOP_ERR_NONFINITE;
    }
    if (prev_delta != nullptr && sililoop_canonical_sum_block128_f32(sq_pd.data(), dim, &ss_pd) != SILILOOP_OK) {
        return SILILOOP_ERR_NONFINITE;
    }
    const float n_proj = std::sqrt(ss_proj);
    const float n_pd = std::sqrt(ss_pd);
    float scale = eta_p;
    if (prev_delta != nullptr && rho_guard > 0.0f && n_proj > 1.0e-12f) {
        const float max_step = rho_guard * n_pd;
        if ((scale * n_proj) > max_step) scale = max_step / n_proj;
    }

    if (u8 != nullptr && v8 != nullptr && inv64 != nullptr && alpha_cay != 0.0f) {
        double vTx[8]{};
        for (uint32_t j = 0u; j < SILILOOP_WOODBURY_RANK; ++j) {
            for (size_t i = 0u; i < dim; ++i) {
                vTx[j] += static_cast<double>(v8[i * SILILOOP_WOODBURY_RANK + j]) * static_cast<double>(proj[i]);
            }
        }
        double inv_vTx[8]{};
        for (uint32_t r = 0u; r < SILILOOP_WOODBURY_RANK; ++r) {
            for (uint32_t c = 0u; c < SILILOOP_WOODBURY_RANK; ++c) {
                inv_vTx[r] += static_cast<double>(inv64[r * SILILOOP_WOODBURY_RANK + c]) * vTx[c];
            }
        }
        for (size_t i = 0u; i < dim; ++i) {
            double corr = 0.0;
            for (uint32_t j = 0u; j < SILILOOP_WOODBURY_RANK; ++j) {
                corr += static_cast<double>(u8[i * SILILOOP_WOODBURY_RANK + j]) * inv_vTx[j];
            }
            cand_perp[i] = static_cast<float>(static_cast<double>(scale) * (static_cast<double>(proj[i]) - static_cast<double>(alpha_cay) * corr));
        }
    } else {
        for (size_t i = 0u; i < dim; ++i) cand_perp[i] = scale * proj[i];
    }

    project_out_double_gs_f32(cand_perp.data(), q_keep_col, dim, rank_keep);

    std::vector<float> step_vec(dim), sq_step(dim);
    for (size_t i = 0u; i < dim; ++i) {
        step_vec[i] = contract_keep_scale * d_keep[i] + cand_perp[i];
        sq_step[i] = step_vec[i] * step_vec[i];
    }
    float total_sc = 1.0f;
    if (prev_delta != nullptr && rho_total_guard > 0.0f) {
        float ss_step = 0.0f;
        if (sililoop_canonical_sum_block128_f32(sq_step.data(), dim, &ss_step) != SILILOOP_OK) {
            return SILILOOP_ERR_NONFINITE;
        }
        const float n_step = std::sqrt(ss_step);
        if (n_step > 1.0e-12f && n_step > (rho_total_guard * n_pd)) {
            total_sc = (rho_total_guard * n_pd) / n_step;
        }
    }
    for (size_t i = 0u; i < dim; ++i) {
        h_next_out[i] = h_prev[i] + total_sc * step_vec[i];
    }
    return SILILOOP_OK;
}

// ----------------------------------------------------------------------------
// 4. Physical Kirchhoff Conservation Verifier, HYST_2 + ClassLRU(CRF=128) + Monna
// ----------------------------------------------------------------------------

struct KirchhoffReport {
    uint64_t violations = 0ULL;
    uint64_t total_hot_slots = 0ULL;
    uint64_t total_vram_bytes = 0ULL;
};

template <size_t Layers, size_t Experts>
inline KirchhoffReport verify_hyst2_kirchhoff_invariants(
    const bool (&is_hot)[Layers][Experts],
    const int32_t (&eid_to_slot)[Layers][Experts],
    const uint16_t (&hot_slot_eid)[Layers][Experts],
    const uint64_t (&hot_slot_vram_off)[Layers][Experts],
    const uint64_t (&exp_sz)[Layers][Experts],
    const uint32_t (&hot_cap)[Layers],
    uint32_t expected_total_hot,
    uint64_t vram_budget
) noexcept {
    KirchhoffReport rep{};
    struct Span {
        uint64_t off;
        uint64_t end;
    };
    std::vector<Span> spans;
    spans.reserve(expected_total_hot + 16u);

    for (size_t l = 0u; l < Layers; ++l) {
        const uint32_t cap = hot_cap[l];
        if (cap > Experts) {
            ++rep.violations;
            continue;
        }
        uint32_t layer_hot = 0u;
        for (size_t e = 0u; e < Experts; ++e) {
            if (is_hot[l][e]) {
                ++layer_hot;
                const int32_t slot = eid_to_slot[l][e];
                if (slot < 0 || static_cast<uint32_t>(slot) >= cap ||
                    hot_slot_eid[l][slot] != static_cast<uint16_t>(e)) {
                    ++rep.violations;
                }
            } else if (eid_to_slot[l][e] != -1) {
                ++rep.violations;
            }
        }
        if (layer_hot != cap) ++rep.violations;
        for (uint32_t s = 0u; s < cap; ++s) {
            const uint16_t eid = hot_slot_eid[l][s];
            if (eid >= Experts || !is_hot[l][eid] || eid_to_slot[l][eid] != static_cast<int32_t>(s)) {
                ++rep.violations;
                continue;
            }
            const uint64_t sz = exp_sz[l][eid];
            const uint64_t off = hot_slot_vram_off[l][s];
            if (sz == 0ULL || off > vram_budget || sz > vram_budget - off) {
                ++rep.violations;
            } else {
                spans.push_back({off, off + sz});
                rep.total_vram_bytes += sz;
            }
        }
        rep.total_hot_slots += layer_hot;
    }
    if (rep.total_hot_slots != static_cast<uint64_t>(expected_total_hot)) {
        ++rep.violations;
    }
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
        return (a.off != b.off) ? (a.off < b.off) : (a.end < b.end);
    });
    for (size_t i = 1u; i < spans.size(); ++i) {
        if (spans[i].off < spans[i - 1u].end) ++rep.violations;
    }
    return rep;
}

template <size_t Layers, size_t Experts = 128u>
class Hyst2ClassLruCache {
public:
    static constexpr uint32_t kLoopWeight = 3u;
    static constexpr uint32_t kEdgeWeight = 1u;

    bool     is_hot[Layers][Experts]{};
    int32_t  eid_to_slot[Layers][Experts]{};
    uint16_t hot_slot_eid[Layers][Experts]{};
    uint64_t hot_slot_vram_off[Layers][Experts]{};
    uint64_t exp_sz[Layers][Experts]{};
    uint32_t hot_cap[Layers]{};

    double   crf_scores[Layers][Experts]{};
    double   ball_mass[Layers][16]{};
    uint32_t step_seq[Layers]{};
    uint32_t ontime[Layers][Experts]{};
    uint32_t hits_exp[Layers][Experts]{};
    uint32_t unvisited[Layers][Experts]{};
    uint64_t cpu_share_ghost[Layers][2]{};

    uint32_t hot_slots_active = 0u;
    uint64_t vram_budget = 0ULL;
    uint32_t max_batch_bypass = 64u;
    uint64_t hits = 0ULL;
    uint64_t misses = 0ULL;
    uint64_t swaps = 0ULL;
    uint64_t filtered_chatter = 0ULL;
    uint64_t kirchhoff_imbalance = 0ULL;

    void init(
        uint32_t loop_start,
        uint32_t loop_end,
        uint64_t budget_bytes,
        const uint64_t (&expert_bytes)[Layers][Experts],
        uint32_t batch_bypass = 64u
    ) {
        loop_start_ = loop_start;
        loop_end_ = loop_end;
        vram_budget = budget_bytes;
        max_batch_bypass = batch_bypass;
        struct Cand {
            double sc;
            uint32_t l;
            uint32_t e;
            uint64_t sz;
        };
        std::vector<Cand> cands;
        cands.reserve(Layers * Experts);

        for (uint32_t l = 0u; l < Layers; ++l) {
            hot_cap[l] = 0u;
            step_seq[l] = 0u;
            cpu_share_ghost[l][0] = cpu_share_ghost[l][1] = 0ULL;
            for (uint32_t b = 0u; b < 16u; ++b) ball_mass[l][b] = 0.0;
            const double mult = (l >= loop_start_ && l < loop_end_) ? 1.45 : 1.0;
            for (uint32_t e = 0u; e < Experts; ++e) {
                exp_sz[l][e] = expert_bytes[l][e];
                is_hot[l][e] = false;
                eid_to_slot[l][e] = -1;
                crf_scores[l][e] = 0.0;
                ontime[l][e] = 0u;
                hits_exp[l][e] = 0u;
                unvisited[l][e] = 0u;
                cands.push_back({mult / static_cast<double>(e + 16u), l, e, exp_sz[l][e]});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.sc != b.sc) return a.sc > b.sc;
            if (a.l != b.l) return a.l < b.l;
            return a.e < b.e;
        });
        uint64_t off = 0ULL;
        hot_slots_active = 0u;
        for (const auto& c : cands) {
            if (off + c.sz <= vram_budget) {
                const uint32_t s = hot_cap[c.l]++;
                is_hot[c.l][c.e] = true;
                ontime[c.l][c.e] = 24u;
                hot_slot_eid[c.l][s] = static_cast<uint16_t>(c.e);
                hot_slot_vram_off[c.l][s] = off;
                eid_to_slot[c.l][c.e] = static_cast<int32_t>(s);
                off += c.sz;
                ++hot_slots_active;
            }
        }
        hits = misses = swaps = filtered_chatter = kirchhoff_imbalance = 0ULL;
    }

    void begin_layer(uint32_t l) {
        const double decay = sililoop_crf_decay_rate(SILILOOP_CRF_HALF_LIFE);
        step_seq[l] += 1u;
        for (uint32_t s = 0u; s < hot_cap[l]; ++s) {
            const uint16_t veid = hot_slot_eid[l][s];
            ontime[l][veid] += 1u;
            unvisited[l][veid] += 1u;
        }
        for (uint32_t e = 0u; e < Experts; ++e) crf_scores[l][e] *= decay;
        for (uint32_t b = 0u; b < 16u; ++b) ball_mass[l][b] *= decay;
        if ((step_seq[l] & 255u) == 0u) {
            cpu_share_ghost[l][0] = 0ULL;
            cpu_share_ghost[l][1] = 0ULL;
        }
    }

    bool access(uint32_t l, uint32_t eid, uint32_t n_tokens) {
        const uint32_t nt = std::max(1u, n_tokens);
        const double w_mult = (l >= loop_start_ && l < loop_end_) ? static_cast<double>(kLoopWeight) : static_cast<double>(kEdgeWeight);
        const double crf_inc = w_mult * static_cast<double>(nt);
        crf_scores[l][eid] += crf_inc;
        hits_exp[l][eid] += nt;
        unvisited[l][eid] = 0u;
        ball_mass[l][sililoop_monna_ball_idx(eid)] += crf_inc;

        if (is_hot[l][eid]) {
            hits += nt;
            return true;
        }
        misses += nt;

        const uint32_t gw = eid >> 6;
        const uint64_t gb = 1ULL << (eid & 63u);
        if ((cpu_share_ghost[l][gw] & gb) == 0ULL && nt < 2u) {
            cpu_share_ghost[l][gw] |= gb;
            ++filtered_chatter;
            return false;
        }
        cpu_share_ghost[l][gw] |= gb;
        if (hits_exp[l][eid] < 2u) {
            ++filtered_chatter;
            return false;
        }
        if (nt >= max_batch_bypass && hits_exp[l][eid] < 8u) {
            ++filtered_chatter;
            return false;
        }

        int32_t best_zero = -1;
        double min_zero = 1.0e30;
        int32_t best_unv = -1;
        double min_unv = 1.0e30;
        int32_t best_any = -1;
        double min_any = 1.0e30;

        for (uint32_t s = 0u; s < hot_cap[l]; ++s) {
            const uint16_t veid = hot_slot_eid[l][s];
            const double veff = crf_scores[l][veid] + 0.5 * (ball_mass[l][sililoop_monna_ball_idx(veid)] / 128.0);
            if ((hits_exp[l][veid] == 0u && ontime[l][veid] >= 4u) ||
                (hits_exp[l][veid] <= 1u && unvisited[l][veid] >= 8u && ontime[l][veid] >= 8u)) {
                if (veff < min_zero) {
                    min_zero = veff;
                    best_zero = static_cast<int32_t>(s);
                }
            }
            if (ontime[l][veid] < 24u) continue;
            if (unvisited[l][veid] >= 2u && veff < min_unv) {
                min_unv = veff;
                best_unv = static_cast<int32_t>(s);
            }
            if (veff < min_any) {
                min_any = veff;
                best_any = static_cast<int32_t>(s);
            }
        }

        int32_t best_slot = -1;
        if (best_zero >= 0) {
            best_slot = best_zero;
        } else if (hits_exp[l][eid] >= 5u) {
            const int32_t cand = (best_unv >= 0) ? best_unv : best_any;
            const double min_sc = (best_unv >= 0) ? min_unv : min_any;
            const double cand_eff = crf_scores[l][eid] + 0.5 * (ball_mass[l][sililoop_monna_ball_idx(eid)] / 128.0);
            if (cand >= 0 && cand_eff >= min_sc * 3.2) best_slot = cand;
        }

        if (best_slot >= 0) {
            const uint32_t s = static_cast<uint32_t>(best_slot);
            const uint16_t veid = hot_slot_eid[l][s];
            // Conservation check: only swap when candidate size matches slot capacity.
            if (exp_sz[l][eid] == exp_sz[l][veid]) {
                is_hot[l][veid] = false;
                eid_to_slot[l][veid] = -1;
                ontime[l][veid] = 0u;
                is_hot[l][eid] = true;
                eid_to_slot[l][eid] = static_cast<int32_t>(s);
                hot_slot_eid[l][s] = static_cast<uint16_t>(eid);
                ontime[l][eid] = 0u;
                unvisited[l][eid] = 0u;
                ++swaps;
            } else {
                ++kirchhoff_imbalance;
            }
        } else {
            ++filtered_chatter;
        }
        return false;
    }

    KirchhoffReport verify_kirchhoff() const noexcept {
        return verify_hyst2_kirchhoff_invariants(
            is_hot, eid_to_slot, hot_slot_eid, hot_slot_vram_off,
            exp_sz, hot_cap, hot_slots_active, vram_budget);
    }

private:
    uint32_t loop_start_ = 6u;
    uint32_t loop_end_ = 18u;
};

// ----------------------------------------------------------------------------
// 5. W_router Lookahead Predictor (Top-M + Prev-Active Union + Score-Gated B=1)
// ----------------------------------------------------------------------------

struct LookaheadPrediction {
    uint32_t pred_all_bm[4]{};
    uint32_t pred_cold_bm[4]{};
    int32_t  b1_top_cold[2]{-1, -1};
    uint32_t b1_top_cold_count = 0u;
};

inline LookaheadPrediction predict_w_router_lookahead(
    const float* h_in,
    const float* norm_gamma,
    const float* w_router, // [128, dim] row-major
    const float* router_bias,
    const uint32_t hot_mask[4],
    const uint32_t prev_active_bm[4],
    bool has_prev_active,
    size_t dim,
    uint32_t top_m = 24u,
    float eps = SILILOOP_RMS_EPS
) {
    LookaheadPrediction out{};
    if (h_in == nullptr || w_router == nullptr || dim == 0u || dim > 16384u) return out;
    std::vector<float> sq(dim), x_norm(dim);
    for (size_t i = 0u; i < dim; ++i) sq[i] = h_in[i] * h_in[i];
    float ss = 0.0f;
    if (sililoop_canonical_sum_block128_f32(sq.data(), dim, &ss) != SILILOOP_OK) return out;
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    for (size_t i = 0u; i < dim; ++i) {
        const float g = (norm_gamma != nullptr) ? norm_gamma[i] : 1.0f;
        x_norm[i] = h_in[i] * inv_rms * g;
    }
    std::array<float, 128> scores{};
    for (uint32_t e = 0u; e < 128u; ++e) {
        double dot = 0.0;
        const float* row = w_router + static_cast<size_t>(e) * dim;
        for (size_t i = 0u; i < dim; ++i) dot += static_cast<double>(row[i]) * static_cast<double>(x_norm[i]);
        const float sig = 1.0f / (1.0f + std::exp(static_cast<float>(-dot)));
        scores[e] = sig + ((router_bias != nullptr) ? router_bias[e] : 0.0f);
    }
    const uint32_t m_lim = std::min<uint32_t>(top_m, 128u);
    std::array<bool, 128> picked{};
    for (uint32_t t = 0u; t < m_lim; ++t) {
        uint32_t bi = 0u;
        float bv = -1.0e30f;
        for (uint32_t e = 0u; e < 128u; ++e) {
            if (!picked[e] && scores[e] > bv) {
                bv = scores[e];
                bi = e;
            }
        }
        picked[bi] = true;
        out.pred_all_bm[bi >> 5] |= (1u << (bi & 31u));
        const bool is_hot = (hot_mask != nullptr) && (((hot_mask[bi >> 5] >> (bi & 31u)) & 1u) != 0u);
        if (!is_hot) {
            if (out.b1_top_cold_count == 0u || (out.b1_top_cold_count == 1u && t < 6u)) {
                out.b1_top_cold[out.b1_top_cold_count++] = static_cast<int32_t>(bi);
            }
        }
    }
    for (uint32_t w = 0u; w < 4u; ++w) {
        uint32_t bm = out.pred_all_bm[w];
        if (has_prev_active && prev_active_bm != nullptr) bm |= prev_active_bm[w];
        out.pred_all_bm[w] = bm;
        const uint32_t hm = (hot_mask != nullptr) ? hot_mask[w] : 0u;
        out.pred_cold_bm[w] = bm & ~hm;
    }
    return out;
}

} // namespace sililoop

#endif // SILILOOP_CORE_HPP
