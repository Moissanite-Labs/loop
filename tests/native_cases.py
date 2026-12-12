"""Independent rational decisions and byte-exact test vectors for the C executable."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from random import Random
from struct import pack, unpack
import os
import subprocess

from exact_cert.cache import Ultrametric, monna_paths
from exact_cert.linear import stein
from exact_cert.projection import project
from sililoop.loopcd import loopcd_hidden_extrap
from sililoop.tree_reduce import f32

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "csrc/sililoop_exact_cert.c"
INVALID, OVERFLOW, NO, YES = -2, -1, 0, 1


def build(target, *, source=SOURCE, flags=("-O3",), driver="exact_driver.c"):
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-ffp-contract=off", *flags, "-I", ROOT / "include", source,
                    ROOT / "tests" / driver, "-o", target], check=True)


def _rows(flat, n, den=1):
    return [[F(x, den) for x in flat[i:i+n]] for i in range(0, len(flat), n)]


def _ints(xs):
    return pack(f"={len(xs)}q", *xs)


def _stein(n, a, p, ad=1, pd=1, dn=1, dd=2, *, overflow=False):
    data = pack("=cI", b"S", n) + _ints((*a, *p, ad, pd, dn, dd))
    try:
        if min(ad, pd, dd) <= 0:
            raise ValueError("bad scale")
        result = stein(_rows(a, n, ad), _rows(p, n, pd), F(dn, dd))
        expected = int(result.ok)
    except ValueError:
        expected = INVALID
    if overflow:
        if expected == INVALID:
            raise ArithmeticError("overflow control requires mathematically valid inputs")
        expected = OVERFLOW
    return "stein", data, pack("=i", expected)


def linear_cases():
    # Zero rows, indefinite metrics, singular residuals, rational scalings and signs.
    for a in product((-1, 0, 1), repeat=4):
        for p in [(1, 0, 0, 1), (2, -1, -1, 2), (1, 2, 2, 4), (1, 2, 2, 3)]:
            yield _stein(2, a, p, 2, 3)
    for p in range(30, 34):
        yield _stein(2, [1, 4, 0, 1], [1, 0, 0, p], 2)
    # The control step in the two-state example has gain (1/5,4/5).
    yield _stein(2, [1, 4, 0, 5], [1, 0, 0, 1], 10)
    yield _stein(2, [0]*4, [1, 0, 1, 1])
    for ad, pd, dn, dd in [(0, 1, 1, 2), (1, -1, 1, 2), (1, 1, 0, 2),
                           (1, 1, 1, 0), (1, 1, 1, 1), (1, 1, 3, 2)]:
        yield _stein(1, [0], [1], ad, pd, dn, dd)
    rng = Random(314159)
    for n in (3, 4):
        for _ in range(96):
            a = [rng.randint(-3, 3) for _ in range(n*n)]
            v = [rng.randint(-2, 2) for _ in range(n)]
            p = [x*y + (i == j) for i, x in enumerate(v) for j, y in enumerate(v)]
            yield _stein(n, a, p, rng.randrange(2, 15), 7, rng.randrange(1, 5), 5)
    for n in (3, 32):
        identity = [int(i == j) for i in range(n) for j in range(n)]
        yield _stein(n, [0]*(n*n), identity)
    big = 2**63 - 1
    yield _stein(1, [-big-1], [1], 1, 1, 1, 1)
    yield _stein(1, [-big-1], [1], overflow=True)
    yield _stein(1, [big], [1], 1, 1, 2, 3, overflow=True)
    yield _stein(1, [0], [1], big, 1, 1, 4, overflow=True)
    yield _stein(1, [big], [big], overflow=True)
    yield _stein(1, [big], [big], dd=1, overflow=True)
    # The residual and the two products in the Schur update can overflow separately.
    c, d = 5 * 2**60, 2_000_000_000
    yield _stein(2, [c, -c, 0, 0], [2, 1, 1, 2], 11 * 2**59, overflow=True)
    yield _stein(2, [d*d, -d*d, d, d], [2, 0, 0, 2], 2*d*d+1, 1, 3, 4, overflow=True)
    yield _stein(2, [0, c, 1, 3 * 2**60], [1, 0, 0, 1], 2, 1, 2, 3, overflow=True)
    yield _stein(1, [0], [big], big, overflow=True)
    yield _stein(3, [0]*9, [big, 0, 0, 0, big, 0, 0, 0, big], overflow=True)
    yield _stein(3, [big, 0, 0]*3, [1, 0, 0, 0, 1, 0, 0, 0, 1], dd=1, overflow=True)
    # Prefix overflow in P A followed by cancellation. The final dot product fits.
    a = [(3 if i < 6 else -3) * 2**60 if j == 0 else 0 for i in range(12) for j in range(12)]
    p = [big - 1 + (i == j and i > 0) for i in range(12) for j in range(12)]
    yield _stein(12, a, p, dd=1, overflow=True)


def _metric(d, n, paths=None, levels=None):
    data = pack("=cI", b"D" if paths is None else b"B", n) + _ints(d)
    if paths is not None:
        data += pack("=I", len(levels)) + bytes(x for path in paths for x in path) + _ints(levels)
    try:
        metric = Ultrametric(_rows(d, n, 7))
        ok = paths is None or metric.d == Ultrametric.from_paths(paths, [F(x, 7) for x in levels]).d
    except ValueError:
        ok = False
    return "tree" if paths is not None else "metric", data, pack("=i", int(ok))


def tree_cases():
    for x, y, z in product(range(-1, 5), repeat=3):
        yield _metric([0, x, y, x, 0, z, y, z, 0], 3)
    yield _metric([1], 1)
    yield _metric([0], 1)
    yield _metric([0, 1, 2, 0], 2)
    for balls in (False, True):
        paths = monna_paths(balls=balls)
        d = [int(x * 64) for row in Ultrametric.from_paths(paths).d for x in row]
        yield _metric(d, 128)
        yield _metric(d, 128, paths, [64, 32, 16, 8, 4, 2, 1])
    for paths in [((0, 0), (0, 1)), ((0, 0), (1, 0)), ((0, 0), (0, 0))]:
        for r in [(2, 1), (2, 0), (1, 2), (1, 1)]:
            for d in [1, 2]:
                yield _metric([0, d, d, 0], 2, paths, r)
    yield _metric([0, 1, 2, 0], 2, [(0,), (1,)], [1])
    yield _metric([1], 1, [(0,)], [1])


def _projection(a, b, omega, limit, output):
    n = len(a)
    data = pack(f"=I{2+2*n}f", n, omega, limit, *a, *b)
    expected = pack("=i", INVALID) if output is None else pack(f"=i{n}f", YES, *output)
    for tag in (b"F", b"V"):
        yield "scalar" if tag == b"F" else "dispatch", tag + data, expected


def projection_cases():
    # Dyadic small integers give exact products and sums even at the cutoff.
    for n in (1, 7, 15, 16, 17, 31, 32, 33, 129, 2304):
        a = [F(i % 9 - 3, 2) for i in range(n)]
        b = [F(i % 11 - 5, 2) for i in range(n)]
        for omega in (F(-1), F(0), F(3, 8), F(1)):
            bound = project(a, b, omega, 2)
            if bound.increment_sq > bound.bound_sq:
                raise ArithmeticError("masked increment expanded")
            yield from _projection(a, b, omega, 2, bound.output)
    # Non-dyadic inputs rounded at each operation by the original FP32 reference.
    rng = Random(401)
    for n in (17, 2304, 16384):
        a = [f32(rng.uniform(-3, 3)) for _ in range(n)]
        b = [f32(rng.uniform(-2, 2)) for _ in range(n)]
        b[min(n-1, 2027)] = -120
        output, report = loopcd_hidden_extrap(a, b, omega=0.3)
        yield from _projection(a, b, 0.3, report.threshold_limit, output)
    for omega, limit in [(2, 1), (-2, 1), (0, -1), (float("nan"), 2), (1, float("inf"))]:
        yield from _projection([1], [1], omega, limit, None)
        yield from _projection([1]*16, [1]*16, omega, limit, None)
    for a, b in [(float("inf"), 2), (0, float("nan")), (-3e38, 3e38)]:
        yield from _projection([a]*17, [b]*17, 1, 3.1e38, None)


def cases():
    return [*linear_cases(), *tree_cases(), *projection_cases()]


def run(program, corpus, *, fallback=False):
    """Reject any differing bit, truncated record, runtime failure or trailing byte."""
    data = b"".join(raw for _, raw, _ in corpus)
    result = subprocess.run([program], input=data, stdout=subprocess.PIPE, timeout=30, check=True)
    feature, = unpack("=i", result.stdout[:4])
    if feature not in (0, 1) or (fallback and feature):
        raise AssertionError("incorrect feature dispatch")
    pos = 4
    for i, (kind, _, expected) in enumerate(corpus):
        actual = result.stdout[pos:pos+len(expected)]
        if actual != expected:
            raise AssertionError(f"case {i} {kind}: {actual[:20]!r} != {expected[:20]!r}")
        pos += len(expected)
    if pos != len(result.stdout):
        raise AssertionError("trailing output")
    return feature, dict(Counter(kind for kind, _, _ in corpus))
