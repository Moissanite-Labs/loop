"""Rational analogue of the masked hidden-state increment with a fixed cutoff."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Projection:
    output: tuple[Fraction, ...]
    outliers: tuple[int, ...]
    increment_sq: Fraction
    bound_sq: Fraction


def project(previous, current, omega, limit) -> Projection:
    """Bound the next squared step by omega² times the previous squared step."""
    if type(previous) not in (tuple, list) or type(current) not in (tuple, list):
        raise TypeError("expected lists or tuples")
    if not current or len(previous) != len(current):
        raise ValueError("expected nonempty vectors of equal length")
    if any(type(x) not in (int, Fraction) for x in (omega, limit, *previous, *current)):
        raise TypeError("expected integers or Fractions")
    if abs(omega) > 1 or limit < 0:
        raise ValueError("require |omega| <= 1 and a nonnegative cutoff")
    out, mask = [], []
    before = after = Fraction(0)
    for i, (a, b) in enumerate(zip(previous, current)):
        change = Fraction(b) - a
        before += change**2
        if abs(b) > limit:
            mask.append(i)
            change = 0
        step = omega * change
        out.append(Fraction(b) + step)
        after += step**2
    return Projection(tuple(out), tuple(mask), after, omega**2 * before)
