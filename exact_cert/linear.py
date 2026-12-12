"""Exact energy, Riccati and two-pass projection certificates.

Matrices use rows except where an argument is named columns. Supply integers
or Fraction values. For a recorded binary float, use Fraction.from_float
explicitly to distinguish its stored value from an intended decimal.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

Vector = tuple[Fraction, ...]
Matrix = tuple[Vector, ...]


def _rational(value):
    if type(value) not in (int, Fraction):
        raise TypeError("expected an integer or Fraction")
    return Fraction(value)


def _sequence(items):
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes, bytearray, memoryview)):
        raise TypeError("expected an ordered sequence of rows or entries")
    return items


def _matrix(rows) -> Matrix:
    m = tuple(tuple(_rational(x) for x in _sequence(row)) for row in _sequence(rows))
    if not m or not m[0] or any(len(row) != len(m[0]) for row in m):
        raise ValueError("expected a nonempty rectangular matrix")
    return m


def _transpose(m):
    return tuple(zip(*m, strict=True))


def _dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))


def _mul(a, b):
    columns = _transpose(b)
    return tuple(tuple(_dot(row, col) for col in columns) for row in a)


def _add(a, b, scale=1):
    return tuple(
        tuple(x + scale * y for x, y in zip(u, v, strict=True))
        for u, v in zip(a, b, strict=True)
    )


@dataclass(frozen=True)
class LDL:
    ok: bool
    pivots: Vector
    witness: Vector | None


def _backsolve(u, x, stop):
    """Lift a trailing vector through the first stop unit-upper rows."""
    for k in reversed(range(stop)):
        x[k] -= _dot(u[k][k + 1:], x[k + 1:])
    return tuple(x)


def _factor(m, strict):
    if m != _transpose(m):
        raise ValueError("expected a symmetric matrix")
    n = len(m)
    work = [list(row) for row in m]
    pivots = []
    for k, row in enumerate(work):
        pivot = row[k]
        pivots.append(pivot)
        tail = range(k + 1, n)
        if pivot <= 0:
            x = [Fraction(0)] * n
            x[k] = Fraction(1)
            if pivot == 0 and not strict:
                # A zero diagonal in a PSD Schur complement forces a zero row.
                j = next((i for i in tail if row[i]), None)
                if j is None:
                    continue
                # x^T S x = S_jj + 2 S_kj x_k = -1.
                x[j] = Fraction(1)
                x[k] = -(work[j][j] + 1) / (2 * row[j])
            return LDL(False, tuple(pivots), _backsolve(work, x, k)), work
        for j in tail:
            row[j] /= pivot
        for i in tail:
            for j in range(i, n):
                work[i][j] -= pivot * row[i] * row[j]
    return LDL(True, tuple(pivots), None), work


def ldl(matrix, *, strict=False) -> LDL:
    """Test PSD (PD if strict). Failure gives x with xᵀMx < 0 (≤ 0 if strict)."""
    if type(strict) is not bool:
        raise TypeError("strict must be a boolean")
    return _factor(_matrix(matrix), strict)[0]


def _positive(m, name, *, strict=True):
    result, upper = _factor(m, strict)
    if not result.ok:
        raise ValueError(f"{name} must be positive {'definite' if strict else 'semidefinite'}")
    return result.pivots, upper


def _remaining(delta):
    delta = _rational(delta)
    if delta <= 0:
        raise ValueError("delta must be positive")
    return 1 - delta


def _stein(a, p, delta):
    apa = _mul(_transpose(a), _mul(p, a))
    # The residual is also the Schur complement of P in
    # [[P, PA], [AᵀP, (1-delta)P]].
    residual = _add(tuple(tuple(-v for v in row) for row in apa), p, _remaining(delta))
    return _factor(residual, False)[0]


def stein(a, p, delta) -> LDL:
    """Certify (1-δ)P - AᵀPA ≥ 0 for an SPD metric P."""
    p = _matrix(p)
    _positive(p, "P")
    return _stein(_matrix(a), p, delta)


@dataclass(frozen=True)
class Violation:
    step: int
    before: Vector
    after: Vector
    energy_before: Fraction
    energy_after: Fraction
    excess: Fraction


def first_violation(states, p, delta) -> Violation | None:
    """Return the shortest prefix's failing edge, counting edges from one."""
    states, p = _matrix(states), _matrix(p)
    if len(states) < 2:
        raise ValueError("expected at least two states")
    _positive(p, "P")
    remaining = _remaining(delta)

    def energy(x):
        return _dot(x, (_dot(row, x) for row in p))

    before = energy(states[0])
    for step, state in enumerate(states[1:], 1):
        after = energy(state)
        excess = after - remaining * before
        if excess > 0:
            return Violation(step, states[step - 1], state, before, after, excess)
        before = after
    return None


@dataclass(frozen=True)
class RiccatiStep:
    value: Matrix
    gain: Matrix
    closed_loop: Matrix
    control_pivots: Vector
    contraction: LDL


def _riccati(a, b, q, r, p):
    _positive(p, "P")
    _positive(q, "Q", strict=False)
    _positive(r, "R")
    if len(a) != len(a[0]):
        raise ValueError("A must be square")
    bt_p = _mul(_transpose(b), p)
    s = _add(r, _mul(bt_p, b))
    c = _mul(bt_p, a)
    pivots, u = _positive(s, "control block")

    # Solve SK = C with S = UᵀDU, one right-hand side at a time.
    def solve(column):
        y = list(column)
        for i in range(len(y)):
            y[i] -= sum(u[j][i] * y[j] for j in range(i))
        z = [v / d for v, d in zip(y, pivots, strict=True)]
        return _backsolve(u, z, len(z))

    gain = _transpose(tuple(solve(col) for col in _transpose(c)))
    closed = _add(a, _mul(b, gain), -1)
    # Schur complement of S in [[S,C],[Cᵀ,Q+AᵀPA]].
    base = _add(q, _mul(_transpose(a), _mul(p, a)))
    value = _add(base, _mul(_transpose(c), gain), -1)
    return value, gain, closed, pivots


def riccati_step(a, b, q, r, p, delta) -> RiccatiStep:
    """Return F(P) for Q PSD, P,R PD and test the feedback A-BK in P."""
    p = _matrix(p)
    value, gain, closed, pivots = _riccati(*map(_matrix, (a, b, q, r)), p)
    return RiccatiStep(value, gain, closed, pivots, _stein(closed, p, delta))


@dataclass(frozen=True)
class PairBound:
    ok: bool
    before_sq: Fraction
    after_sq: Fraction


def riccati_pair(a, b, q, r, p, s, factor) -> PairBound:
    """Check ||F(P)-F(S)||_F ≤ factor ||P-S||_F for this pair alone."""
    factor = _rational(factor)
    if not 0 <= factor < 1:
        raise ValueError("factor must be in [0, 1)")
    args = tuple(map(_matrix, (a, b, q, r)))
    p, s = _matrix(p), _matrix(s)
    fp = _riccati(*args, p)[0]
    fs = _riccati(*args, s)[0]

    def distance_sq(x, y):
        return sum(_dot(row, row) for row in _add(x, y, -1))

    before = distance_sq(p, s)
    after = distance_sq(fp, fs)
    return PairBound(after <= factor**2 * before, before, after)


def _columns(columns):
    cols = _matrix(columns)
    if len(cols) > len(cols[0]):
        raise ValueError("too many columns")
    return cols


def double_gs(columns) -> Matrix:
    """Two exact modified Gram-Schmidt passes, keeping columns unnormalized.

    The diagonal of UᵀU records squared norms. Dividing each column by its
    norm would give QᵀQ = I even when the norms themselves are irrational.
    """
    basis = []
    for v in _columns(columns):
        for _ in range(2):
            for u in basis:
                coeff = _dot(u, v) / _dot(u, u)
                v = tuple(x - coeff * y for x, y in zip(v, u, strict=True))
        if not any(v):
            raise ValueError("dependent columns")
        basis.append(v)
    return tuple(basis)


@dataclass(frozen=True)
class QRDefect:
    ok: bool
    max_entry: Fraction
    row_bound: Fraction

    @property
    def leak_factor(self) -> Fraction:
        """Bounds ||Qᵀ(I-QQᵀ)²x||₂ relative to ||Qᵀx||₂."""
        return self.row_bound**2


def qr_defect(columns, tolerance) -> QRDefect:
    """Test max |(QᵀQ-I)ᵢⱼ| ≤ tolerance for supplied normalized columns.

    E = QᵀQ-I is symmetric, so its maximum absolute row sum bounds ||E||₂.
    Two projection passes give Qᵀ(I-QQᵀ)² = E² Qᵀ.
    """
    tolerance = _rational(tolerance)
    if tolerance < 0:
        raise ValueError("negative tolerance")
    cols = _columns(columns)
    gram = _mul(cols, _transpose(cols))
    errors = tuple(tuple(abs(x - (i == j)) for j, x in enumerate(row))
                   for i, row in enumerate(gram))
    maximum = max(map(max, errors))
    return QRDefect(maximum <= tolerance, maximum, max(map(sum, errors)))
