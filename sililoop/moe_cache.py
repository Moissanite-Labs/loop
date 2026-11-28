"""HYST_2 + ClassLRU(CRF=128) + Monna 2^7=128 ultrametric MoE cache, Kirchhoff verifier & W_router lookahead."""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

from .errors import CacheContractError, KirchhoffConservationError
from .tree_reduce import canonical_tree_rmsnorm


def monna7(e: int) -> int:
    """Monna 2^7 = 128 2-adic bit-reversal bijection mapping [0..127] -> [0..127]."""
    if isinstance(e, bool) or not isinstance(e, int) or e < 0 or e >= 128:
        raise CacheContractError("BAD_EXPERT_ID", f"Expert ID must be in [0, 127], got {e!r}")
    r = 0
    for b in range(7):
        if (e >> b) & 1:
            r |= 1 << (6 - b)
    return r


def monna_ball_idx(e: int) -> int:
    """Map expert ID in [0..127] to its 8-expert dyadic ball index in [0..15]."""
    return monna7(e & 127) >> 3


def monna_ultrametric_dist(a: int, b: int) -> float:
    """2-adic ultrametric distance on Monna bit-reversed expert index space."""
    ma = monna7(a)
    mb = monna7(b)
    diff = ma ^ mb
    if diff == 0:
        return 0.0
    tz = (diff & -diff).bit_length() - 1
    return 2.0 ** (-tz)


def crf_decay_rate(half_life: int = 128) -> float:
    """Exact ClassLRU CRF exponential per-step decay exp(-ln(2)/half_life)."""
    hl = half_life if half_life > 0 else 128
    return math.exp(-math.log(2.0) / float(hl))


def crf_8tier_mult(age_steps: int) -> float:
    """8-tier ClassLRU CRF(half_life=128) decay multiplier 2^(-tier/2)."""
    if age_steps < 0:
        raise CacheContractError("BAD_AGE", f"age_steps must be >= 0, got {age_steps}")
    tiers = (
        1.0,
        0.7071067811865476,
        0.5,
        0.3535533905932738,
        0.25,
        0.1767766952966369,
        0.125,
        0.08838834764831845,
    )
    tier = min(7, age_steps >> 6)
    return tiers[tier]


@dataclasses.dataclass(frozen=True)
class KirchhoffReport:
    """Non-tautological physical slot conservation and VRAM span disjointness audit."""

    violations: int
    total_hot_slots: int
    total_vram_bytes: int
    reasons: tuple[str, ...]


def verify_kirchhoff_invariants(
    *,
    is_hot: Sequence[Sequence[bool]],
    eid_to_slot: Sequence[Sequence[int]],
    hot_slot_eid: Sequence[Sequence[int]],
    hot_slot_vram_off: Sequence[Sequence[int]],
    exp_sz: Sequence[Sequence[int]],
    hot_cap: Sequence[int],
    expected_total_hot: int,
    vram_budget: int,
    fail_closed: bool = False,
) -> KirchhoffReport:
    """Verify exact bijection, hot-slot count conservation, and disjoint VRAM arena spans."""
    n_layers = len(hot_cap)
    if not (len(is_hot) == len(eid_to_slot) == len(hot_slot_eid) == len(hot_slot_vram_off) == len(exp_sz) == n_layers):
        raise KirchhoffConservationError("KIRCHHOFF_SHAPE", "Mismatched layer dimensions in cache state")

    violations = 0
    reasons: list[str] = []
    counted_hot = 0
    total_vram = 0
    spans: list[tuple[int, int, int, int]] = []

    for l in range(n_layers):
        n_exp = len(is_hot[l])
        cap = int(hot_cap[l])
        if cap < 0 or cap > n_exp:
            violations += 1
            reasons.append(f"L{l}:invalid_cap={cap}")
            continue
        layer_hot = 0
        for e in range(n_exp):
            if is_hot[l][e]:
                layer_hot += 1
                slot = int(eid_to_slot[l][e])
                if slot < 0 or slot >= cap or int(hot_slot_eid[l][slot]) != e:
                    violations += 1
                    reasons.append(f"L{l}:broken_forward_bijection_e{e}")
            elif int(eid_to_slot[l][e]) != -1:
                violations += 1
                reasons.append(f"L{l}:cold_nonzero_slot_e{e}")
        if layer_hot != cap:
            violations += 1
            reasons.append(f"L{l}:layer_hot={layer_hot}!=cap={cap}")
        for s in range(cap):
            eid = int(hot_slot_eid[l][s])
            if eid < 0 or eid >= n_exp or not is_hot[l][eid] or int(eid_to_slot[l][eid]) != s:
                violations += 1
                reasons.append(f"L{l}:broken_reverse_bijection_s{s}")
                continue
            sz = int(exp_sz[l][eid])
            off = int(hot_slot_vram_off[l][s])
            if sz <= 0 or off < 0 or off > vram_budget or sz > vram_budget - off:
                violations += 1
                reasons.append(f"L{l}:oob_span_s{s}")
            else:
                spans.append((off, off + sz, l, s))
                total_vram += sz
        counted_hot += layer_hot

    if counted_hot != expected_total_hot:
        violations += 1
        reasons.append(f"total_hot={counted_hot}!=expected={expected_total_hot}")

    spans.sort(key=lambda item: (item[0], item[1]))
    for idx in range(1, len(spans)):
        if spans[idx][0] < spans[idx - 1][1]:
            violations += 1
            reasons.append(f"overlap:{spans[idx - 1]}vs{spans[idx]}")

    rep = KirchhoffReport(
        violations=violations,
        total_hot_slots=counted_hot,
        total_vram_bytes=total_vram,
        reasons=tuple(reasons[:16]),
    )
    if fail_closed and violations > 0:
        raise KirchhoffConservationError(
            "KIRCHHOFF_CONSERVATION_FAILED",
            f"Kirchhoff imbalance={violations}: {', '.join(rep.reasons)}",
        )
    return rep


class Hyst2ClassLruCache:
    """HYST_2 + ClassLRU(CRF=128) + Monna 2^7=128 ball-slab MoE hot/cold cache simulator."""

    def __init__(
        self,
        *,
        n_layers: int = 24,
        n_experts: int = 128,
        loop_start: int = 6,
        loop_end: int = 18,
        vram_budget_bytes: int,
        expert_sizes: Sequence[Sequence[int]] | None = None,
        default_expert_bytes: int = 3_110_400,
        max_batch_bypass: int = 64,
    ) -> None:
        if n_layers <= 0 or n_experts != 128:
            raise CacheContractError("BAD_CACHE_DIMS", "Hyst2ClassLruCache requires n_layers > 0 and n_experts == 128")
        if vram_budget_bytes <= 0:
            raise CacheContractError("BAD_BUDGET", "vram_budget_bytes must be positive")
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.vram_budget = int(vram_budget_bytes)
        self.max_batch_bypass = int(max_batch_bypass)

        if expert_sizes is not None:
            self.exp_sz = [[int(expert_sizes[l][e]) for e in range(n_experts)] for l in range(n_layers)]
        else:
            self.exp_sz = [[int(default_expert_bytes) for _ in range(n_experts)] for _ in range(n_layers)]

        self.is_hot: list[list[bool]] = [[False] * n_experts for _ in range(n_layers)]
        self.eid_to_slot: list[list[int]] = [[-1] * n_experts for _ in range(n_layers)]
        self.hot_slot_eid: list[list[int]] = [[0] * n_experts for _ in range(n_layers)]
        self.hot_slot_vram_off: list[list[int]] = [[0] * n_experts for _ in range(n_layers)]
        self.hot_cap: list[int] = [0] * n_layers

        self.crf_scores: list[list[float]] = [[0.0] * n_experts for _ in range(n_layers)]
        self.ball_mass: list[list[float]] = [[0.0] * 16 for _ in range(n_layers)]
        self.step_seq: list[int] = [0] * n_layers
        self.ontime: list[list[int]] = [[0] * n_experts for _ in range(n_layers)]
        self.hits_exp: list[list[int]] = [[0] * n_experts for _ in range(n_layers)]
        self.unvisited: list[list[int]] = [[0] * n_experts for _ in range(n_layers)]
        self.cpu_share_ghost: list[int] = [0] * n_layers

        # Baseline 1-hit LRU shadow per layer for chatter_cut telemetry
        self._baseline_lru: list[list[int]] = [[] for _ in range(n_layers)]
        self.baseline_lru_swaps = 0

        self.hot_slots_active = 0
        self.hits = 0
        self.misses = 0
        self.swaps = 0
        self.filtered_chatter = 0
        self._init_greedy_slots()

    def _init_greedy_slots(self) -> None:
        cands: list[tuple[float, int, int, int]] = []
        for l in range(self.n_layers):
            mult = 1.45 if self.loop_start <= l < self.loop_end else 1.0
            for e in range(self.n_experts):
                cands.append((mult / float(e + 16), -l, -e, self.exp_sz[l][e]))
        cands.sort(key=lambda item: (-item[0], -item[1], -item[2]))
        off = 0
        for _sc, neg_l, neg_e, sz in cands:
            l = -neg_l
            e = -neg_e
            if off + sz <= self.vram_budget:
                s = self.hot_cap[l]
                self.hot_cap[l] += 1
                self.is_hot[l][e] = True
                self.ontime[l][e] = 24
                self.hot_slot_eid[l][s] = e
                self.hot_slot_vram_off[l][s] = off
                self.eid_to_slot[l][e] = s
                self._baseline_lru[l].append(e)
                off += sz
                self.hot_slots_active += 1

    def begin_layer_step(self, layer_idx: int) -> None:
        l = int(layer_idx)
        decay = crf_decay_rate(128)
        self.step_seq[l] += 1
        for s in range(self.hot_cap[l]):
            veid = self.hot_slot_eid[l][s]
            self.ontime[l][veid] += 1
            self.unvisited[l][veid] += 1
        for e in range(self.n_experts):
            self.crf_scores[l][e] *= decay
        for b in range(16):
            self.ball_mass[l][b] *= decay
        if (self.step_seq[l] & 255) == 0:
            self.cpu_share_ghost[l] = 0

    def access_expert(self, layer_idx: int, expert_id: int, n_tokens: int = 1) -> bool:
        """Process expert route and return True iff hot-cache hit."""
        l = int(layer_idx)
        eid = int(expert_id)
        if eid < 0 or eid >= self.n_experts:
            raise CacheContractError("BAD_EXPERT_ID", f"expert_id={eid} out of range")
        nt = max(1, int(n_tokens))

        # Track baseline 1-hit LRU swaps for comparison
        blru = self._baseline_lru[l]
        if eid in blru:
            blru.remove(eid)
            blru.append(eid)
        elif self.hot_cap[l] > 0:
            if len(blru) >= self.hot_cap[l]:
                blru.pop(0)
            blru.append(eid)
            self.baseline_lru_swaps += 1

        w_mult = 3.0 if self.loop_start <= l < self.loop_end else 1.0
        crf_inc = w_mult * float(nt)
        self.crf_scores[l][eid] += crf_inc
        self.hits_exp[l][eid] += nt
        self.unvisited[l][eid] = 0
        self.ball_mass[l][monna_ball_idx(eid)] += crf_inc

        if self.is_hot[l][eid]:
            self.hits += nt
            return True
        self.misses += nt

        # ClassLRU cpu_share zero-slot miss bitmask: first-time single-hit cold outlier stays on CPU
        bit = 1 << eid
        if (self.cpu_share_ghost[l] & bit) == 0 and nt < 2:
            self.cpu_share_ghost[l] |= bit
            self.filtered_chatter += 1
            return False
        self.cpu_share_ghost[l] |= bit
        if self.hits_exp[l][eid] < 2:
            self.filtered_chatter += 1
            return False
        if nt >= self.max_batch_bypass and self.hits_exp[l][eid] < 8:
            self.filtered_chatter += 1
            return False

        best_zero = -1
        min_zero = 1.0e30
        best_unv = -1
        min_unv = 1.0e30
        best_any = -1
        min_any = 1.0e30

        for s in range(self.hot_cap[l]):
            veid = self.hot_slot_eid[l][s]
            veff = self.crf_scores[l][veid] + 0.5 * (self.ball_mass[l][monna_ball_idx(veid)] / 128.0)
            if (self.hits_exp[l][veid] == 0 and self.ontime[l][veid] >= 4) or (
                self.hits_exp[l][veid] <= 1 and self.unvisited[l][veid] >= 8 and self.ontime[l][veid] >= 8
            ):
                if veff < min_zero:
                    min_zero = veff
                    best_zero = s
            if self.ontime[l][veid] < 24:
                continue
            if self.unvisited[l][veid] >= 2 and veff < min_unv:
                min_unv = veff
                best_unv = s
            if veff < min_any:
                min_any = veff
                best_any = s

        best_slot = -1
        if best_zero >= 0:
            best_slot = best_zero
        elif self.hits_exp[l][eid] >= 5:
            cand = best_unv if best_unv >= 0 else best_any
            min_sc = min_unv if best_unv >= 0 else min_any
            cand_eff = self.crf_scores[l][eid] + 0.5 * (self.ball_mass[l][monna_ball_idx(eid)] / 128.0)
            if cand >= 0 and cand_eff >= min_sc * 3.2:
                best_slot = cand

        if best_slot >= 0:
            veid = self.hot_slot_eid[l][best_slot]
            if self.exp_sz[l][eid] != self.exp_sz[l][veid]:
                raise KirchhoffConservationError(
                    "SLOT_SIZE_CONSERVATION",
                    f"Cannot swap size {self.exp_sz[l][eid]} into slot size {self.exp_sz[l][veid]}",
                )
            self.is_hot[l][veid] = False
            self.eid_to_slot[l][veid] = -1
            self.ontime[l][veid] = 0
            self.is_hot[l][eid] = True
            self.eid_to_slot[l][eid] = best_slot
            self.hot_slot_eid[l][best_slot] = eid
            self.ontime[l][eid] = 0
            self.unvisited[l][eid] = 0
            self.swaps += 1
        else:
            self.filtered_chatter += 1
        return False

    @property
    def hit_rate(self) -> float:
        tot = self.hits + self.misses
        return float(self.hits) / float(tot) if tot > 0 else 1.0

    @property
    def chatter_cut_vs_lru(self) -> float:
        if self.baseline_lru_swaps <= 0:
            return 1.0 if self.swaps == 0 else 0.0
        return max(0.0, 1.0 - float(self.swaps) / float(self.baseline_lru_swaps))

    def verify_kirchhoff(self, *, fail_closed: bool = True) -> KirchhoffReport:
        return verify_kirchhoff_invariants(
            is_hot=self.is_hot,
            eid_to_slot=self.eid_to_slot,
            hot_slot_eid=self.hot_slot_eid,
            hot_slot_vram_off=self.hot_slot_vram_off,
            exp_sz=self.exp_sz,
            hot_cap=self.hot_cap,
            expected_total_hot=self.hot_slots_active,
            vram_budget=self.vram_budget,
            fail_closed=fail_closed,
        )


@dataclasses.dataclass(frozen=True)
class RouterLookaheadResult:
    """Predicted active and cold-prefetch expert sets from W_router lookahead."""

    pred_all_ids: tuple[int, ...]
    pred_cold_ids: tuple[int, ...]
    b1_top_cold_ids: tuple[int, ...]
    scores: tuple[float, ...]


class WRouterLookahead:
    """Exact (l-1) normed-residual x W_router[nl] lookahead + (p-1) active union predictor."""

    @staticmethod
    def predict(
        h_in: Sequence[float],
        w_router: Sequence[Sequence[float]],
        *,
        norm_gamma: Sequence[float] | None = None,
        router_bias: Sequence[float] | None = None,
        hot_experts: Sequence[int] | set[int] = (),
        prev_active_experts: Sequence[int] | set[int] = (),
        top_m: int = 24,
        eps: float = 1.0e-6,
    ) -> RouterLookaheadResult:
        n_exp = len(w_router)
        if n_exp != 128:
            raise CacheContractError("ROUTER_EXPERTS", f"Expected 128 router rows, got {n_exp}")
        dim = len(h_in)
        if dim == 0 or any(len(row) != dim for row in w_router):
            raise CacheContractError("ROUTER_DIM", "Inconsistent hidden_size in W_router")
        if not (1 <= top_m <= 128):
            raise CacheContractError("BAD_TOPM", f"top_m={top_m} out of [1, 128]")

        x_norm = canonical_tree_rmsnorm(h_in, norm_gamma, eps=eps)
        scores: list[float] = []
        for e in range(n_exp):
            dot = sum(float(w_router[e][i]) * float(x_norm[i]) for i in range(dim))
            sig = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, dot))))
            bias = float(router_bias[e]) if router_bias is not None else 0.0
            scores.append(sig + bias)

        ranked = sorted(range(n_exp), key=lambda idx: (-scores[idx], idx))
        hot_set = set(int(e) for e in hot_experts)
        prev_set = set(int(e) for e in prev_active_experts)

        top_m_ids = ranked[:top_m]
        b1_cold: list[int] = []
        for rank_idx, eid in enumerate(top_m_ids):
            if eid not in hot_set:
                if len(b1_cold) == 0 or (len(b1_cold) == 1 and rank_idx < 6):
                    b1_cold.append(eid)

        all_set = sorted(set(top_m_ids) | prev_set)
        cold_set = sorted(e for e in all_set if e not in hot_set)
        return RouterLookaheadResult(
            pred_all_ids=tuple(all_set),
            pred_cold_ids=tuple(cold_set),
            b1_top_cold_ids=tuple(b1_cold),
            scores=tuple(scores),
        )

    @staticmethod
    def batch_cold_vote(
        per_item_results: Sequence[RouterLookaheadResult],
        *,
        hot_experts: Sequence[int] | set[int] = (),
        max_slots: int = 16,
    ) -> tuple[int, ...]:
        """Batch cold-weighted voting (+8 cold candidate, +2 predicted all)."""
        votes: dict[int, int] = {}
        hot_set = set(int(e) for e in hot_experts)
        for res in per_item_results:
            for e in res.pred_all_ids:
                if e not in hot_set:
                    votes[e] = votes.get(e, 0) + 2
            for e in res.pred_cold_ids:
                if e not in hot_set:
                    votes[e] = votes.get(e, 0) + 8
        ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
        return tuple(eid for eid, _ in ranked[:max_slots])
