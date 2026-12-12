"""Exact routing trees and unit-cost demand paging with mandatory admission."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MappingView, Sequence, Set
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations, product
from typing import TypeVar

T = TypeVar("T")
Trace = tuple[int, ...]
Matrix = tuple[tuple[Fraction, ...], ...]
POLICIES = ("lru", "lfu", "tree_lru", "tree_lfu", "ultra")


def _ordered(items: Iterable[T]) -> tuple[T, ...]:
    if not isinstance(items, Iterable) or isinstance(
        items, (str, bytes, bytearray, memoryview, Mapping, MappingView, Set)
    ):
        raise ValueError("expected ordered entries")
    return tuple(items)


def _rational(value: int | Fraction) -> Fraction:
    if type(value) not in (int, Fraction):
        raise ValueError("expected int or Fraction")
    return Fraction(value)


@dataclass(frozen=True, init=False)
class Ultrametric:
    """A validated distance matrix on expert IDs 0 through n-1."""

    d: Matrix
    _balls: tuple[tuple[tuple[int, int], ...], ...] = field(repr=False)

    def __init__(self, matrix: Sequence[Sequence[int | Fraction]]):
        d = tuple(tuple(map(_rational, _ordered(row))) for row in _ordered(matrix))
        n = len(d)
        if not n or any(len(row) != n for row in d):
            raise ValueError("expected a nonempty square matrix")
        for i, row in enumerate(d):
            if row[i] != 0:
                raise ValueError("nonzero self distance")
            for j in range(i):
                if row[j] <= 0 or row[j] != d[j][i]:
                    raise ValueError("distinct experts require positive symmetric distances")

        # Ranking preserves all order comparisons, even for very large rationals.
        ranks = {r: k for k, r in enumerate(sorted({x for row in d for x in row}))}
        rank = tuple(tuple(ranks[x] for x in row) for row in d)
        for i, j, k in combinations(range(n), 3):
            a, b, c = rank[i][j], rank[i][k], rank[j][k]
            if a > max(b, c) or b > max(a, c) or c > max(a, b):
                raise ValueError(f"unique largest distance in triangle {(i, j, k)}")

        # A closed ball at a fixed radius is an equivalence class. Name it by
        # its least expert ID. Omit the root shared by all eviction candidates.
        levels = range(len(ranks) - 2, -1, -1)
        balls = tuple(
            tuple((r, next(j for j, x in enumerate(row) if x <= r)) for r in levels)
            for row in rank
        )
        object.__setattr__(self, "d", d)
        object.__setattr__(self, "_balls", balls)

    @classmethod
    def from_paths(
        cls, paths: Iterable[Iterable[int]], radii: Sequence[int | Fraction] | None = None
    ) -> Ultrametric:
        """Assign radius r[k] at the first unequal symbol, defaulting to 2**(-k)."""
        leaves = tuple(_ordered(path) for path in _ordered(paths))
        if not leaves or any(not p or any(type(x) is not int for x in p) for p in leaves):
            raise ValueError("expected nonempty paths of integer symbols")
        depth = max(map(len, leaves))
        rs = (tuple(Fraction(1, 1 << k) for k in range(depth)) if radii is None
              else tuple(map(_rational, _ordered(radii))))
        if len(rs) != depth or rs[-1] <= 0 or any(a < b for a, b in zip(rs, rs[1:])):
            raise ValueError("need a positive nonincreasing radius for each level")
        d = [[0] * len(leaves) for _ in leaves]
        for i, j in combinations(range(len(leaves)), 2):
            for k, (x, y) in enumerate(zip(leaves[i], leaves[j])):
                if x != y:
                    d[i][j] = d[j][i] = rs[k]
                    break
            else:
                raise ValueError("leaf paths must be distinct and prefix-free")
        return cls(d)


def monna_paths(*, balls: bool = False) -> tuple[tuple[int, ...], ...]:
    """The 2-adic distance reads reversed IDs low bit first, slot groups high bit first."""
    if type(balls) is not bool:
        raise ValueError("balls must be boolean")
    bits = range(7) if balls else range(6, -1, -1)
    return tuple(tuple((e >> i) & 1 for i in bits) for e in range(128))


def _requests(trace: Iterable[int], capacity: int) -> Trace:
    trace = _ordered(trace)
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    if any(type(x) is not int or x < 0 for x in trace):
        raise ValueError("expected nonnegative integer expert IDs")
    return trace


def belady(trace: Iterable[int], capacity: int) -> int:
    """Offline minimum from an empty cache, using farthest next request."""
    trace = _requests(trace, capacity)
    n = len(trace)
    seen = {}
    future = [n] * n
    for t in reversed(range(n)):
        x = trace[t]
        future[t] = seen.get(x, n)
        seen[x] = t
    resident = {}
    misses = 0
    for t, x in enumerate(trace):
        if x not in resident:
            misses += 1
            if len(resident) == capacity:
                del resident[max(resident, key=resident.get)]
        resident[x] = future[t]
    return misses


def offline_dp(trace: Iterable[int], capacity: int) -> int:
    """Independent small-instance optimum over all reachable cache contents."""
    states = {frozenset(): 0}
    for x in _requests(trace, capacity):
        layer = {}
        for hot, cost in states.items():
            new_cost = cost + (x not in hot)
            loaded = hot | {x}
            options = [loaded] if len(loaded) <= capacity else (loaded - {y} for y in hot)
            for state in options:
                layer[state] = min(new_cost, layer.get(state, new_cost))
        states = layer
    return min(states.values())


def costs(tree: Ultrametric, trace: Iterable[int], capacity: int) -> dict[str, int]:
    """Unit misses. Recency and frequency include all requests through the arrival.

    Tree policies compare enclosing balls from coarsest to finest. Ultra
    evicts the farthest resident from the arrival. Ties go to the oldest.
    """
    trace = _requests(trace, capacity)
    if not isinstance(tree, Ultrametric):
        raise ValueError("expected a validated routing tree")
    if any(x >= len(tree.d) for x in trace):
        raise ValueError("expert outside tree")
    resident = {p: set() for p in POLICIES}
    misses = dict.fromkeys(POLICIES, 0)
    last, freq = {}, {}
    for t, x in enumerate(trace):
        for key in (x, *tree._balls[x]):
            last[key] = t
            freq[key] = freq.get(key, 0) + 1
        for policy, hot in resident.items():
            if x in hot:
                continue
            misses[policy] += 1
            if len(hot) == capacity:
                if policy == "ultra":
                    victim = min(hot, key=lambda y: (-tree.d[x][y], last[y]))
                elif policy == "lru":
                    victim = min(hot, key=last.get)
                elif policy == "lfu":
                    victim = min(hot, key=lambda y: (freq[y], last[y]))
                else:
                    score = last if policy == "tree_lru" else freq
                    victim = min(hot, key=lambda y: (tuple(score[b] for b in tree._balls[y]), last[y]))
                hot.remove(victim)
            hot.add(x)
    misses["opt"] = belady(trace, capacity)
    return misses


def ratios(tree: Ultrametric, trace: Iterable[int], capacity: int) -> dict[str, Fraction]:
    """Return each online policy's exact cost/OPT on a nonempty trace."""
    misses = costs(tree, trace, capacity)
    opt = misses["opt"]
    if opt == 0:
        raise ValueError("the empty trace has no cost ratio")
    return {p: Fraction(misses[p], opt) for p in POLICIES}


@dataclass(frozen=True)
class Envelope:
    """Maximum cost/OPT and shortest lexicographic witnesses within a finite horizon."""

    count: int
    ratios: dict[str, Fraction]
    worst: dict[str, Trace]
    ultra_win: Trace | None
    lru_win: Trace | None


def exhaustive(tree: Ultrametric, capacity: int, horizon: int) -> Envelope:
    """Check every nonempty trace of length at most horizon. Exponential in horizon."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(tree, Ultrametric):
        raise ValueError("expected a validated routing tree")
    ratios = dict.fromkeys(POLICIES, Fraction(0))
    worst = {}
    ultra_win = lru_win = None
    count = 0
    for length in range(1, horizon + 1):
        for trace in product(range(len(tree.d)), repeat=length):
            count += 1
            misses = costs(tree, trace, capacity)
            opt = misses["opt"]
            if opt != offline_dp(trace, capacity) or opt != min(misses.values()):
                raise ArithmeticError(f"inconsistent offline bound on {trace}")
            for policy in POLICIES:
                ratio = Fraction(misses[policy], opt)
                if ratio > ratios[policy]:
                    ratios[policy] = ratio
                    worst[policy] = trace
            if ultra_win is None and misses["ultra"] < misses["lru"]:
                ultra_win = trace
            if lru_win is None and misses["lru"] < misses["ultra"]:
                lru_win = trace
    return Envelope(count, ratios, worst, ultra_win, lru_win)


def two_slot_factor(tree: Ultrametric) -> Fraction:
    """Uniform upper bound on ultra/OPT and tree_lru/OPT with two slots.

    The potential proof uses ranks of positive distances. A single distance
    level can use the two-level bound. A tree fitting in cache incurs only
    compulsory misses. See WHY_ANALYSIS.md for the matching family.
    """
    if not isinstance(tree, Ultrametric):
        raise ValueError("expected a validated routing tree")
    if len(tree.d) <= 2:
        return Fraction(1)
    levels = len({x for row in tree.d for x in row if x})
    return 3 - Fraction(2, max(2, levels))
