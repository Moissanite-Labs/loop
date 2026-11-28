"""0 B-KV upper-layer recurrent looping (L25..L33), static frame collapse, and zero-init rank-r gates."""

from __future__ import annotations

import dataclasses
import math
import random
from typing import Any, Callable, Sequence

from .errors import LoopTopologyError
from .tree_reduce import canonical_tree_rmsnorm


@dataclasses.dataclass(frozen=True)
class LoopLayerDesc:
    """Layer descriptor tracking shared-KV reuse and KV projection presence."""

    layer_idx: int
    is_kv_shared: bool
    has_k_proj: bool
    has_v_proj: bool
    kv_source_layer: int


@dataclasses.dataclass(frozen=True)
class ZeroKvLoopSpec:
    """Topology specification for 0 B-KV upper-layer recurrent looping."""

    total_layers: int = 35
    first_shared_layer: int = 15
    loop_start: int = 25
    loop_end: int = 33
    hidden_size: int = 1536
    gate_rank: int = 16
    gate_names: tuple[str, ...] = ("q", "mlp", "ple")
    max_passes: int = 5

    def __post_init__(self) -> None:
        if not (0 <= self.first_shared_layer <= self.loop_start <= self.loop_end < self.total_layers):
            raise LoopTopologyError(
                "INVALID_LOOP_SPAN",
                f"Invalid loop span [{self.loop_start}..{self.loop_end}] with shared>={self.first_shared_layer} / L={self.total_layers}",
            )
        if self.hidden_size <= 0 or self.gate_rank <= 0 or not self.gate_names:
            raise LoopTopologyError("INVALID_GATE_DIMS", "hidden_size, gate_rank, and gate_names must be valid")
        if self.max_passes < 1 or self.max_passes > 5:
            raise LoopTopologyError("INVALID_MAX_PASSES", f"max_passes must be in 1..5, got {self.max_passes}")

    @property
    def loop_layer_count(self) -> int:
        return self.loop_end - self.loop_start + 1

    def effective_depth(self, num_passes: int) -> int:
        if num_passes < 1 or num_passes > self.max_passes:
            raise LoopTopologyError("LOOP_K_INVALID", f"num_passes={num_passes} not in [1, {self.max_passes}]")
        return self.total_layers + (num_passes - 1) * self.loop_layer_count

    def controller_param_count(self) -> int:
        """Exact parameter count for Rank-r tanh message gates + message queries."""
        span = self.loop_layer_count
        n_g = len(self.gate_names)
        # Per gate: down_proj [r, 2h] + forget [h, r] + gain [h, r] = 4*r*h; plus query [h]
        return span * n_g * (4 * self.gate_rank * self.hidden_size + self.hidden_size)

    def controller_bf16_bytes(self) -> int:
        return self.controller_param_count() * 2


GEMMA4_L25_33_LOOP_SPEC = ZeroKvLoopSpec(
    total_layers=35,
    first_shared_layer=15,
    loop_start=25,
    loop_end=33,
    hidden_size=1536,
    gate_rank=16,
    gate_names=("q", "mlp", "ple"),
    max_passes=5,
)


def build_gemma4_shared_kv_layers() -> list[LoopLayerDesc]:
    """Construct canonical 35L Gemma-4 shared-KV descriptors (L15..34 read L13/L14)."""
    layers: list[LoopLayerDesc] = []
    for l_idx in range(35):
        is_full = (l_idx % 5) == 4
        is_shared = l_idx >= 15
        kv_src = (14 if is_full else 13) if is_shared else l_idx
        layers.append(
            LoopLayerDesc(
                layer_idx=l_idx,
                is_kv_shared=is_shared,
                has_k_proj=not is_shared,
                has_v_proj=not is_shared,
                kv_source_layer=kv_src,
            )
        )
    return layers


def validate_zero_kv_loop_topology(
    spec: ZeroKvLoopSpec,
    layers: Sequence[LoopLayerDesc],
    num_passes: int,
) -> dict[str, int | bool]:
    """Fail-closed verifier guaranteeing 0 B extra KV allocation across loop passes."""
    if num_passes < 1 or num_passes > spec.max_passes:
        raise LoopTopologyError("LOOP_K_INVALID", f"num_passes={num_passes} outside [1, {spec.max_passes}]")
    if len(layers) != spec.total_layers:
        raise LoopTopologyError("LAYER_COUNT_MISMATCH", f"Expected {spec.total_layers} layers, got {len(layers)}")
    for l_idx in range(spec.loop_start, spec.loop_end + 1):
        ld = layers[l_idx]
        if ld.layer_idx != l_idx:
            raise LoopTopologyError("LAYER_INDEX_MISMATCH", f"Layer slot {l_idx} has layer_idx={ld.layer_idx}")
        if not ld.is_kv_shared or ld.has_k_proj or ld.has_v_proj:
            raise LoopTopologyError(
                "KV_ALLOCATION_FORBIDDEN",
                f"Loop layer {l_idx} allocates KV projections; 0 B-KV looping violated",
            )
        if ld.kv_source_layer >= spec.loop_start:
            raise LoopTopologyError(
                "KV_SOURCE_IN_LOOP",
                f"Loop layer {l_idx} reads KV source {ld.kv_source_layer} >= loop_start {spec.loop_start}",
            )
    return {
        "loop_start": spec.loop_start,
        "loop_end": spec.loop_end,
        "loop_layers": spec.loop_layer_count,
        "num_passes": num_passes,
        "effective_depth": spec.effective_depth(num_passes),
        "extra_kv_bytes": 0,
        "controller_params": spec.controller_param_count(),
        "controller_bf16_bytes": spec.controller_bf16_bytes(),
        "zero_kv_verified": True,
    }


class RankRLoopGate:
    """Pure-Python reference for zero-init rank-r tanh message controller."""

    def __init__(self, hidden_size: int, gate_rank: int = 16, *, seed: int = 182400) -> None:
        if hidden_size <= 0 or gate_rank <= 0:
            raise LoopTopologyError("INVALID_GATE_DIMS", "hidden_size and gate_rank must be positive")
        self.hidden_size = int(hidden_size)
        self.gate_rank = int(gate_rank)
        rng = random.Random(int(seed))
        std = 1.0 / math.sqrt(float(2 * self.hidden_size))
        self.w_down: list[list[float]] = [
            [rng.gauss(0.0, std) for _ in range(2 * self.hidden_size)] for _ in range(self.gate_rank)
        ]
        self.w_forget: list[list[float]] = [[0.0] * self.gate_rank for _ in range(self.hidden_size)]
        self.w_gain: list[list[float]] = [[0.0] * self.gate_rank for _ in range(self.hidden_size)]

    def forward(self, h: Sequence[float], m: Sequence[float], *, eps: float = 1.0e-6) -> list[float]:
        if len(h) != self.hidden_size or len(m) != self.hidden_size:
            raise LoopTopologyError("GATE_DIM_MISMATCH", f"Expected length {self.hidden_size}")
        hn = canonical_tree_rmsnorm(h, eps=eps)
        mn = canonical_tree_rmsnorm(m, eps=eps)
        cat = [*hn, *mn]
        z = [sum(row[j] * cat[j] for j in range(2 * self.hidden_size)) for row in self.w_down]
        out: list[float] = []
        for i in range(self.hidden_size):
            f_val = math.tanh(sum(self.w_forget[i][r] * z[r] for r in range(self.gate_rank)))
            g_val = math.tanh(sum(self.w_gain[i][r] * z[r] for r in range(self.gate_rank)))
            out.append((1.0 - f_val) * float(h[i]) + g_val * float(m[i]))
        return out


@dataclasses.dataclass
class StaticLoopFrame:
    """O(1)-in-K static pre-loop + rotating exit frame state."""

    h_pre: list[float]
    prev_exit: list[float]
    prev_delta: list[float] | None = None
    frame_count: int = 2


def run_zero_kv_loop_passes(
    h_pre: Sequence[float],
    layer_fns: Sequence[Callable[[list[float]], list[float]]],
    *,
    num_passes: int,
    gates: Sequence[RankRLoopGate] | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Execute K-pass recurrence with K=1 exact bypass and O(1) static frame collapse."""
    if num_passes < 1 or num_passes > 5:
        raise LoopTopologyError("LOOP_K_INVALID", f"num_passes={num_passes} must be in 1..5")
    if not layer_fns:
        raise LoopTopologyError("EMPTY_LAYERS", "layer_fns must be non-empty")

    def _run_block(x_init: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        cur = [float(v) for v in x_init]
        states: list[list[float]] = []
        for fn in layer_fns:
            cur = [float(v) for v in fn(cur)]
            states.append(cur)
        return cur, states

    if num_passes == 1:
        h_out, _ = _run_block(h_pre)
        return h_out, {"passes_run": 1, "bypassed": True, "frame_count": 1, "extra_kv_bytes": 0}

    prev_exit, prev_states = _run_block(h_pre)
    frame = StaticLoopFrame(h_pre=[float(v) for v in h_pre], prev_exit=prev_exit, frame_count=2)
    for _pass_idx in range(1, num_passes):
        cur = list(frame.h_pre)
        next_states: list[list[float]] = []
        for li, fn in enumerate(layer_fns):
            if gates is not None and li < len(gates):
                cur = gates[li].forward(cur, prev_states[li])
            cur = [float(v) for v in fn(cur)]
            next_states.append(cur)
        cur_exit = next_states[-1]
        frame.prev_delta = [b - a for a, b in zip(frame.prev_exit, cur_exit)]
        frame.prev_exit = cur_exit
        prev_states = next_states

    return list(frame.prev_exit), {
        "passes_run": num_passes,
        "bypassed": False,
        "frame_count": frame.frame_count,
        "extra_kv_bytes": 0,
    }
